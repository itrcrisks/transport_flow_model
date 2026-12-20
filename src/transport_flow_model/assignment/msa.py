"""The ``"msa"`` method: user equilibrium by the method of successive
averages."""

from __future__ import annotations

import time
import warnings
from collections.abc import Iterator
from typing import Any, NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from transport_flow_model import core
from transport_flow_model.assignment.results import (
    MSAReport,
    as_float64,
    link_flows_table,
    reprice_paths,
    with_congested_costs,
)
from transport_flow_model.convergence import ConvergenceWarning
from transport_flow_model.cost_models import (
    LinkCostModel,
    as_cost_model,
)
from transport_flow_model.costs import BPR, CostFunction
from transport_flow_model.demand import Demand
from transport_flow_model.network import Network
from transport_flow_model.paths import (
    INDEX_PATH,
    merge_paths,
)
from transport_flow_model.schemas import UNASSIGNED_COLUMNS


class _MSAIterate(NamedTuple):
    """One method-of-successive-averages iteration.

    Attributes
    ----------
    k : int
        Iteration number, equal to the number of all-or-nothing passes
        performed so far.
    flows : numpy.ndarray
        Current link flows, ``float64`` in network link order.
    gap : float or None
        Relative gap measured during pass ``k``. ``None`` for ``k == 1``,
        where no second load exists to measure against.

        While the loop continues this is the gap of the iterate *entering*
        the pass, since ``flows`` has since been averaged. On the final
        iterate no averaging happens — whichever way the loop stops — so
        the last ``gap`` is always exactly the gap of its ``flows``.
    stop : str or None
        Why the loop ended: ``"converged"``, ``"time_limit"`` or
        ``"max_iterations"``. ``None`` on every iterate but the last.
    """

    k: int
    flows: np.ndarray
    gap: float | None
    stop: str | None = None


class _PassPaths:
    """The paths of every all-or-nothing pass of an MSA run, summed.

    With step ``1/k``, the MSA flows after ``m`` passes are the plain average
    of those passes' all-or-nothing loads, so each OD pair's path flows are
    the sum of its flows on each path over the passes, divided by ``m``:
    an exact path split of the link flows. The last pass is kept apart, as a
    run that stops after measuring its gap does not average it in.
    """

    #: Passes to buffer before summing them into one table.
    MERGE_EVERY = 8

    def __init__(self) -> None:
        self._summed: list[pa.Table] = []
        self._last: pa.Table | None = None
        self.passes = 0

    def add(self, paths: pa.Table) -> None:
        """Record the next pass's paths."""
        if self._last is not None:
            self._summed.append(self._last)
            if len(self._summed) > self.MERGE_EVERY:
                self._summed = [_sum_paths(self._summed)]
        self._last = paths.select(
            ["origin_id", "destination_id", "flow", INDEX_PATH, "cost"]
        )
        self.passes += 1

    def average(self, passes: int) -> pa.Table:
        """Path flows averaged over the first ``passes`` passes: all passes,
        or all but the last."""
        if passes == self.passes:
            tables = [*self._summed, self._last]
        elif passes == self.passes - 1:
            tables = list(self._summed)
        else:
            raise ValueError(f"cannot average {passes} of {self.passes} passes")
        summed = _sum_paths([table for table in tables if table is not None])
        return summed.set_column(
            summed.column_names.index("flow"),
            "flow",
            pc.divide(pc.cast(summed["flow"], pa.float64()), float(passes)),
        )


def _sum_paths(tables: list[pa.Table]) -> pa.Table:
    """One row per OD pair and path, flows summed, in order of first appearance."""
    paths = pa.concat_tables(tables, promote_options="permissive")
    return merge_paths(paths)


def _prune_paths(paths: pa.Table, min_share: float) -> tuple[pa.Table, dict[str, Any]]:
    """Drop paths carrying less than ``min_share`` of their OD pair's flow,
    moving that flow to the pair's other paths in proportion to theirs."""
    if not 0 <= min_share < 1:
        raise ValueError(
            f"min_path_share must be at least 0 and below 1, got {min_share}"
        )
    frame = paths.select(["origin_id", "destination_id", "flow"]).to_pandas()
    keys = [frame["origin_id"], frame["destination_id"]]
    total = frame["flow"].groupby(keys, sort=False).transform("sum")
    keep = (frame["flow"] >= min_share * total).to_numpy()
    kept_total = (
        frame["flow"].where(keep, 0.0).groupby(keys, sort=False).transform("sum")
    )
    scale = np.where(kept_total > 0, total / kept_total.where(kept_total > 0, 1.0), 1.0)
    moved = float(frame["flow"][~keep].sum())
    flows = frame["flow"].to_numpy() * scale
    pruned = paths.set_column(
        paths.column_names.index("flow"), "flow", pa.array(flows, pa.float64())
    ).filter(pa.array(keep))
    return pruned, {"paths_dropped": int((~keep).sum()), "path_flow_moved": moved}


class _MSAContext:
    """Inputs of an MSA run, parsed once and reused by every iteration.

    Holds the link table, a :class:`~transport_flow_model.core.PreparedNetwork`
    built from it, the OD table in the column layout ``core.allocate``
    wants, and the cost model. :meth:`aon` is one all-or-nothing load at
    a given set of link costs.
    """

    __slots__ = (
        "background",
        "cost_model",
        "directed",
        "links",
        "od",
        "paths",
        "prepared",
        "tie_seed",
        "unassigned",
    )

    def __init__(
        self,
        network: Network,
        demand: Demand,
        *,
        cost_model: LinkCostModel | CostFunction | None = None,
        distance_cost: float = 0.0,
        directed: bool = True,
        track_paths: bool = False,
        tie_seed: int | None = None,
    ):
        self.tie_seed = tie_seed
        self.links = network.to_table()
        # The allocator adds a link "flow" column to its link totals; each
        # pass must return its own load only, with background flow kept
        # apart in ``self.background``.
        self.prepared = core.prepare(
            self.links.drop_columns(["flow"])
            if "flow" in self.links.column_names
            else self.links
        )
        self.od = demand.to_table().select(["origin_id", "destination_id", "flow"])
        self.cost_model = as_cost_model(
            cost_model or BPR.from_network(network, distance_cost=distance_cost)
        )
        self.directed = directed
        #: Demand that no path can carry; set by the first :meth:`aon` call.
        self.unassigned: pa.Table | None = None
        #: Each pass's paths, when the run is to return path flows.
        self.paths: _PassPaths | None = _PassPaths() if track_paths else None
        #: Flow already on each link (a ``flow`` link column), which takes
        #: part in the congested costs but is not assigned.
        self.background = (
            np.asarray(
                pc.fill_null(pc.cast(self.links["flow"], pa.float64()), 0.0).to_numpy(
                    zero_copy_only=False
                ),
                dtype="float64",
            )
            if "flow" in self.links.column_names
            else np.zeros(self.links.num_rows)
        )

    def aon(self, costs: np.ndarray) -> np.ndarray:
        """All-or-nothing link loads at ``costs``, in network link order.

        Records ``unassigned`` from the first call only: reachability
        depends on the topology, not on the costs, so it never changes.
        """
        self.prepared.set_costs(costs)
        result = self.prepared.allocate(
            self.od,
            capacity_constrained=False,
            directed=self.directed,
            include_paths=self.paths is not None,
            index_paths=True,
            tie_seed=self.tie_seed,
        )
        if self.paths is not None:
            self.paths.add(result["od_flows"])
        if self.unassigned is None:
            self.unassigned = as_float64(
                result["unassigned_od"].select(list(UNASSIGNED_COLUMNS))
            )
        flows = link_flows_table(self.links, result["network_flows"])
        return flows["flow"].to_numpy(zero_copy_only=False).astype("float64")

    def skims(self, costs: np.ndarray) -> pa.Table:
        """Least-cost travel time per OD pair at ``costs``."""
        self.prepared.set_costs(costs)
        return self.prepared.skim(
            self.od.select(["origin_id", "destination_id"]), directed=self.directed
        )


def _msa_iterates(
    network: Network,
    demand: Demand,
    *,
    max_iterations: int = 50,
    target_gap: float = 1.0e-4,
    time_limit_s: float | None = None,
    cost_model: LinkCostModel | CostFunction | None = None,
    distance_cost: float = 0.0,
    directed: bool = True,
    context: _MSAContext | None = None,
) -> Iterator[_MSAIterate]:
    """Yield one :class:`_MSAIterate` per all-or-nothing pass.

    The loop the ``"msa"`` backend runs, exposed so that tests can check
    each reported gap against an independent
    :func:`~transport_flow_model.relative_gap` evaluation of the iterate it
    belongs to. Pass a ``context`` to keep hold of the prepared network and
    the unassigned demand after the loop finishes; one is built if you do
    not.

    Raises :class:`ValueError` if the shortest-path travel time of an
    all-or-nothing load is not positive, as
    :func:`~transport_flow_model.relative_gap` does.
    """
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be at least 1, got {max_iterations}")
    if context is None:
        context = _MSAContext(
            network,
            demand,
            cost_model=cost_model,
            distance_cost=distance_cost,
            directed=directed,
        )
    start = time.perf_counter()

    def travel_time(x: Any) -> np.ndarray:
        # Costs see the background flow as well as the flow assigned.
        return context.cost_model.cost(context.background + x)

    x = context.aon(travel_time(0))
    if max_iterations == 1:
        yield _MSAIterate(1, x, None, "max_iterations")
        return
    yield _MSAIterate(1, x, None)

    for k in range(2, max_iterations + 1):
        t = travel_time(x)
        y = context.aon(t)
        # The all-or-nothing load y puts every OD pair's demand on its
        # min-cost path at costs t, so dot(t, y) is exactly the
        # shortest-path travel time term of the relative gap at flows x.
        shortest_path_total = float(np.dot(t, y))
        if shortest_path_total <= 0.0:
            raise ValueError("Total shortest-path travel time is zero or negative")
        gap = float(np.dot(t, x)) / shortest_path_total - 1.0
        out_of_time = (
            time_limit_s is not None and time.perf_counter() - start >= time_limit_s
        )
        # Every exit stops *before* averaging, so the gap just measured is
        # the gap of the flows handed back. Averaging once more would leave
        # the reported gap describing the previous iterate.
        if gap <= target_gap:
            yield _MSAIterate(k, x, gap, "converged")
            return
        if out_of_time:
            yield _MSAIterate(k, x, gap, "time_limit")
            return
        if k == max_iterations:
            yield _MSAIterate(k, x, gap, "max_iterations")
            return
        x = x + (y - x) / k
        yield _MSAIterate(k, x, gap)


def _assign_msa(
    network: Network,
    demand: Demand,
    *,
    include_paths: bool = False,
    max_iterations: int = 50,
    target_gap: float = 1.0e-4,
    time_limit_s: float | None = None,
    cost_model: LinkCostModel | CostFunction | None = None,
    distance_cost: float = 0.0,
    directed: bool = True,
    min_path_share: float | None = None,
    tie_seed: int | None = None,
) -> dict:
    """Method of successive averages: user equilibrium by averaged AON loads.

    Each iteration loads all demand on the least-cost paths at the current
    congested costs (an all-or-nothing pass) and averages that load into the
    running solution with step ``1/k``. The averaging is what makes it
    converge; it converges slowly near the optimum, which is why it is the
    baseline other equilibrium methods are measured against rather than the
    method of choice.

    Parameters
    ----------
    max_iterations : int
        All-or-nothing passes to perform at most.
    target_gap : float
        Stop once the relative gap is at or below this. Boyce et al. (2004)
        recommend 1e-4 before trusting flow differences between scenarios.
    time_limit_s : float, optional
        Wall-clock budget. Checked after each gap evaluation, so at least
        two passes run when it is set.
    cost_model : LinkCostModel or CostFunction, optional
        What links cost at given flows: a cost model such as
        :class:`~transport_flow_model.GeneralisedCost`, or a volume-delay
        function; defaults to :meth:`~transport_flow_model.BPR.from_network`.
    distance_cost : float
        Generalized-cost weight on the ``length`` attribute, passed to that
        default and unused when ``cost_model`` is given.
    directed : bool
        Treat links as one-way.

    Notes
    -----
    **The gap is free.** Iteration ``k`` needs an all-or-nothing load ``y``
    at the current costs ``t`` anyway, and that load puts every OD pair's
    demand on its min-cost path — so ``dot(t, y)`` *is* the shortest-path
    travel time term of the relative gap at the current flows ``x``, and the
    gap is ``dot(t, x) / dot(t, y) - 1``. No extra skim, and no separate
    :func:`~transport_flow_model.relative_gap` call, is needed to decide
    when to stop.

    That gap belongs to the iterate *entering* the pass, so however the loop
    stops it stops before averaging again. The reported ``relative_gap`` is
    therefore always a measurement of the flows handed back, whichever of
    the three exits was taken — the target, the time limit, or the iteration
    budget. Averaging once more on the last pass would leave the reported
    gap describing the previous iterate instead.

    **An unconverged run warns.** If the loop stops without reaching
    ``target_gap`` it emits a
    :class:`~transport_flow_model.ConvergenceWarning` naming the passes
    performed, the gap reached and which budget ran out. The result is still
    returned and still usable — a partly converged flow pattern is the right
    answer to a screening run — but at the default 50 passes SiouxFalls
    reaches a gap of around 2e-2, two orders above the default target, and
    a caller who is not told that will read too much into the flows.
    ``max_iterations=1`` is all-or-nothing with no second pass to measure a
    gap against, so it warns that no gap was measured.

    When some demand is unassigned because its destination is unreachable,
    the gap is over the **assigned** demand only: unassigned demand loads no
    links, so it appears in neither ``dot(t, x)`` nor ``dot(t, y)``.
    :func:`~transport_flow_model.relative_gap` would instead raise on such a
    network, since a pair with no path has no shortest-path cost.

    **Paths.** With ``include_paths=True``, ``paths`` splits each OD pair's
    demand over the paths the passes used: the flows are the average of the
    passes' all-or-nothing loads, so a path's flow is the pair's demand
    times the share of averaged passes that used it. The split is exact
    (path flows add up to the link flows) and is what makes an ``"msa"``
    result usable as a :func:`~transport_flow_model.disrupt` baseline. Paths
    are priced at the final congested costs. Recording them costs memory in
    proportion to the distinct paths used; ``min_path_share`` drops paths
    carrying less than that share of their pair's flow and moves it to the
    pair's other paths (then path flows match link flows only
    approximately; ``report`` records the paths dropped and flow moved).

    Converge well before using the result as a disruption baseline. Losses
    compare a pair's new cost with its mean baseline cost; short of
    equilibrium a pair's paths differ in cost, so a detour can undercut that
    mean and some losses come out negative. On SiouxFalls they are 1.6% of
    the positive losses at a gap of 2e-2 and 0.02% at 4e-4.
    """
    if min_path_share is not None and not include_paths:
        raise ValueError("min_path_share needs include_paths=True")
    context = _MSAContext(
        network,
        demand,
        cost_model=cost_model,
        distance_cost=distance_cost,
        directed=directed,
        track_paths=include_paths,
        tie_seed=tie_seed,
    )
    gap_history: list[float] = []
    iterate = None
    for iterate in _msa_iterates(
        network,
        demand,
        max_iterations=max_iterations,
        target_gap=target_gap,
        time_limit_s=time_limit_s,
        directed=directed,
        context=context,
    ):
        if iterate.gap is not None:
            gap_history.append(iterate.gap)
    assert iterate is not None  # _msa_iterates always yields at least once
    if iterate.stop != "converged":
        warnings.warn(
            _unconverged_message(iterate, target_gap),
            ConvergenceWarning,
            stacklevel=3,
        )

    # Link totals include any background flow; paths are the assigned part.
    flows = context.background + iterate.flows
    assert context.unassigned is not None  # set by the first all-or-nothing pass
    link_flows = with_congested_costs(
        link_flows_table(
            context.links,
            pa.table(
                {
                    "link_id": context.links["link_id"],
                    "flow": pa.array(flows, type=pa.float64()),
                }
            ),
        ),
        context.cost_model,
        flows,
    )
    paths = None
    pruned: dict[str, Any] = {}
    if context.paths is not None:
        # The flows handed back average every pass but a last one that only
        # measured the gap (a run of one pass has no such pass).
        averaged = 1 if iterate.k == 1 else iterate.k - 1
        paths = reprice_paths(context.paths.average(averaged), link_flows)
        if min_path_share:
            paths, pruned = _prune_paths(paths, min_path_share)
    return {
        "link_flows": link_flows,
        "report": MSAReport(
            stop=iterate.stop or "max_iterations",
            gap_history=tuple(gap_history),
            **pruned,
        ),
        "skims": context.skims(context.cost_model.cost(flows)),
        "unassigned": context.unassigned,
        "paths": paths,
        "iterations": iterate.k,
        "relative_gap": iterate.gap,
        "capacity": "soft",
        "directed": directed,
    }


def _unconverged_message(iterate: _MSAIterate, target_gap: float) -> str:
    """What an MSA run that missed its target should say about itself."""
    passes = f"{iterate.k} pass" + ("" if iterate.k == 1 else "es")
    budget = (
        "the wall-clock budget ran out"
        if iterate.stop == "time_limit"
        else "max_iterations reached"
    )
    if iterate.gap is None:
        reached = "with no gap measured (a gap needs a second pass)"
    else:
        reached = (
            f"at relative gap {iterate.gap:.3e}, above the target {target_gap:.3e}"
        )
    return (
        f"msa stopped after {passes} {reached}; {budget}. "
        "Raise max_iterations or relax target_gap; "
        "provenance.relative_gap and report.gap_history record what was reached."
    )
