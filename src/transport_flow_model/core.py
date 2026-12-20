"""Core wrappers around extension module."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from transport_flow_model import _core


def version() -> str:
    """Return the extension version."""
    return _core.version()


class PreparedNetwork:
    """A network parsed once, for callers that make many calls against it.

    Each of the module-level functions parses its link table, interns
    identifiers and rebuilds the graph before doing any work, and that is
    most of what a call costs. Loops over origins or over disruption
    scenarios pay it every iteration; preparing the network once and
    calling methods on the result pays it once::

        prepared = core.prepare(links)
        for costs in congested_costs:
            prepared.set_costs(costs)
            prepared.allocate(od)

    The prepared network is a cache of parsed inputs, not a new
    interchange format: it is built from an Arrow table and every method
    returns Arrow tables. Anything reachable through it is also reachable
    through the module-level functions.
    """

    __slots__ = ("_inner",)

    def __init__(self, network: pa.Table | pa.RecordBatch | pd.DataFrame):
        self._inner = _core.PreparedNetwork(_to_table(network))

    @property
    def n_links(self) -> int:
        return self._inner.n_links

    @property
    def n_nodes(self) -> int:
        """Nodes reached by the network's own links."""
        return self._inner.n_nodes

    def set_costs(
        self, costs: np.ndarray | pa.Array | pa.ChunkedArray | Sequence[float]
    ) -> None:
        """Replace every link's cost, in network link order.

        ``costs`` holds one finite value per link, in the order of the link
        table passed to :func:`prepare`. It may be a numpy array, a pyarrow
        ``Array`` or ``ChunkedArray``, or any sequence of floats.

        This exists so an iterative method — which recomputes congested
        costs every iteration — can update them without re-parsing the link
        table, which is most of what a call across the boundary costs. The
        prepared network keeps its own copy of the costs: the table it was
        built from is not touched.

        Raises :class:`ValueError` if the length does not match the number
        of links, or if any value is not finite (an infinite cost would
        silently make a link unreachable and a NaN would poison every path
        through it).
        """
        if isinstance(costs, (pa.Array, pa.ChunkedArray)):
            costs = costs.to_numpy(zero_copy_only=False)
        values = np.asarray(costs, dtype="float64")
        if values.ndim != 1:
            raise ValueError(f"costs must be one-dimensional, got {values.ndim} dims")
        self._inner.set_costs(values)

    def set_flows(
        self, flows: np.ndarray | pa.Array | pa.ChunkedArray | Sequence[float]
    ) -> None:
        """Replace every link's existing flow, in network link order.

        Capacity-constrained allocation counts a link's existing flow as
        capacity already taken. Like :meth:`set_costs`, this lets an
        iterative method update the network between rounds without
        re-parsing it. Raises :class:`ValueError` for a wrong length or a
        value that is negative or not finite.
        """
        if isinstance(flows, (pa.Array, pa.ChunkedArray)):
            flows = flows.to_numpy(zero_copy_only=False)
        values = np.asarray(flows, dtype="float64")
        if values.ndim != 1:
            raise ValueError(f"flows must be one-dimensional, got {values.ndim} dims")
        self._inner.set_flows(values)

    def allocate(
        self,
        od: pa.Table | pa.RecordBatch | pd.DataFrame,
        *,
        capacity_constrained: bool = False,
        directed: bool = True,
        max_rounds: int | None = None,
        residual_tolerance: float = 0.0,
        min_residual_flow: float = 0.0,
        threads: int | None = None,
        progress: Callable[[dict[str, Any]], object] | None = None,
        include_paths: bool = True,
        index_paths: bool = False,
        tie_seed: int | None = None,
    ) -> dict[str, Any]:
        """Allocate OD demand; see :func:`allocate`."""
        result = self._inner.allocate(
            _to_table(od),
            capacity_constrained,
            directed,
            max_rounds,
            residual_tolerance,
            min_residual_flow,
            threads,
            progress,
            include_paths,
            index_paths,
            tie_seed,
        )
        report = result.pop("report")
        tables = {name: _from_ffi_stream(payload) for name, payload in result.items()}
        return {**tables, "report": report}

    def skim(
        self,
        od_pairs: pa.Table | pa.RecordBatch | pd.DataFrame,
        *,
        directed: bool = True,
    ) -> pa.Table:
        """Least-cost travel time per OD pair; see :func:`skim`."""
        result = self._inner.skim(_to_table(od_pairs), directed)
        return _from_ffi_stream(result)

    def __repr__(self) -> str:
        return f"PreparedNetwork(n_links={self.n_links}, n_nodes={self.n_nodes})"


class PreparedDisruption:
    """A network and a baseline path set, both parsed once, for scenario runs.

    Reading the path table is the bulk of a scenario's cost — it is
    typically far larger than the link table — and none of it depends on
    which links fail. Preparing once, then evaluating every scenario in one
    :meth:`sweep` call, parses it once and runs the scenarios in parallel::

        prepared = core.prepare_disruption(links, base_paths)
        prepared.sweep([{"failed": ["AB"]}, {"failed": ["BC"]}], detail=True)
    """

    __slots__ = ("_inner",)

    def __init__(
        self,
        network: pa.Table | pa.RecordBatch | pd.DataFrame,
        od_flows: pa.Table | pa.RecordBatch | pd.DataFrame,
    ):
        self._inner = _core.PreparedDisruption(_to_table(network), _to_table(od_flows))

    def sweep(
        self,
        scenarios: Sequence[Mapping[str, Any]],
        *,
        measures: Sequence[Sequence[float]] = (),
        capacity_constrained: bool = True,
        directed: bool = True,
        reroute_changed: bool = False,
        skip_unaffected: bool = True,
        detail: bool = False,
        detail_paths: bool = True,
        threads: int | None = None,
        tie_seed: int | None = None,
        affected_baseline: bool = False,
    ) -> dict[str, Any]:
        """Evaluate many scenarios in parallel against the baseline paths.

        Each scenario is a mapping with ``failed`` (link ids to remove), and
        optionally ``cost_links`` and ``cost_values`` (new link costs) and
        ``measure_links`` and ``measure_values`` (one list per measure, new
        measure values). ``measures`` holds one value per link, in network
        link order, for each extra measure to report a loss in.

        Returns ``summary``, a dict of per-scenario lists (``evaluated``,
        ``affected_flow``, ``rerouted_flow``, ``isolated_flow``,
        ``repriced_flow``, ``rerouting_loss`` and ``measure_losses``, one
        list per measure), and with ``detail``, ``details``: per scenario,
        ``rerouted_flows``, ``isolated_od``, ``losses`` and ``repriced``
        tables, ``link_positions`` and ``link_flow_changes``, ``repriced_rows``
        (the baseline path row of each repriced row), and ``measure_initial``
        and ``measure_disrupted`` (per measure, each ``losses`` row's mean per
        trip before and after). With ``detail_paths=False`` the path tables
        and link changes are left empty.
        """
        result = self._inner.sweep(
            list(scenarios),
            [list(map(float, measure)) for measure in measures],
            capacity_constrained,
            directed,
            reroute_changed,
            skip_unaffected,
            detail,
            detail_paths,
            threads,
            tie_seed,
            affected_baseline,
        )
        if detail:
            result["details"] = [
                {
                    name: _from_ffi_stream(value)
                    if name not in _PLAIN_DETAIL
                    else value
                    for name, value in tables.items()
                }
                for tables in result["details"]
            ]
        return result


#: Detail entries the extension returns as Python lists, not tables.
_PLAIN_DETAIL = frozenset(
    {
        "link_positions",
        "link_flow_changes",
        "repriced_rows",
        "measure_initial",
        "measure_disrupted",
    }
)


def prepare(network: pa.Table | pa.RecordBatch | pd.DataFrame) -> PreparedNetwork:
    """Parse a link table once for reuse across many calls."""
    return PreparedNetwork(network)


def prepare_disruption(
    network: pa.Table | pa.RecordBatch | pd.DataFrame,
    od_flows: pa.Table | pa.RecordBatch | pd.DataFrame,
) -> PreparedDisruption:
    """Parse a network and baseline paths once for a run of scenarios."""
    return PreparedDisruption(network, od_flows)


def allocate(
    network: pa.Table | pa.RecordBatch | pd.DataFrame,
    od: pa.Table | pa.RecordBatch | pd.DataFrame,
    *,
    capacity_constrained: bool = False,
    directed: bool = True,
    max_rounds: int | None = None,
    residual_tolerance: float = 0.0,
    min_residual_flow: float = 0.0,
    threads: int | None = None,
    progress: Callable[[dict[str, Any]], object] | None = None,
    include_paths: bool = True,
    index_paths: bool = False,
    tie_seed: int | None = None,
) -> dict[str, Any]:
    """Allocate OD demand to least-cost paths.

    Returns ``od_flows`` (one row per OD pair and path), ``network_flows``
    and ``unassigned_od`` tables, and a ``report`` dict.

    With ``capacity_constrained``, allocation runs in rounds: each round
    routes the pending demand on least-cost paths among links with capacity
    left, loads what fits and carries the rest to the next round. The
    options bound that loop:

    - ``max_rounds``: stop after this many rounds; pending demand is
      unassigned.
    - ``residual_tolerance``: a pair's unloaded remainder of at most this
      share of its demand is unassigned rather than carried on.
    - ``min_residual_flow``: likewise for a remainder of at most this flow.

    ``threads`` sets the threads for the shortest-path searches (default:
    one per core); results do not depend on it. ``progress`` is called with
    a dict of round statistics after each round (``round``,
    ``origins_searched``, ``pairs_routed``, ``pairs_pending``, ``flow_pending``,
    ``flow_loaded``, ``links_saturated``, ``seconds``). An exception it
    raises, or Ctrl-C, stops the allocation after the round and is raised.

    Without ``include_paths``, ``od_flows`` keeps one row per OD pair and
    path, with its flow and cost, but with empty ``link_path`` lists: the
    path lists are often most of the output, and not needed for link flows
    or skims.

    With ``index_paths``, ``od_flows`` has ``link_index_path`` (lists of
    link positions in network link order, ``int32``) instead of
    ``link_path`` (lists of link ids).

    Of two paths that cost the same (to within ``1e-9``), the one whose
    links come earlier in the network table wins: at each node, the way in
    over the lower link position. ``tie_seed`` breaks ties by a random order
    of the links drawn from that seed instead, to test how much flows on
    parallel links depend on it.

    ``report`` holds ``rounds`` (the list of those dicts), and the flow
    unassigned because of the tolerances (``flow_below_tolerance``) or
    because the rounds ran out (``flow_at_max_rounds``).
    """
    return prepare(network).allocate(
        od,
        capacity_constrained=capacity_constrained,
        directed=directed,
        max_rounds=max_rounds,
        residual_tolerance=residual_tolerance,
        min_residual_flow=min_residual_flow,
        threads=threads,
        progress=progress,
        include_paths=include_paths,
        index_paths=index_paths,
        tie_seed=tie_seed,
    )


def skim(
    network: pa.Table | pa.RecordBatch | pd.DataFrame,
    od_pairs: pa.Table | pa.RecordBatch | pd.DataFrame,
    *,
    directed: bool = True,
) -> pa.Table:
    """Least-cost travel time for each OD pair, in input order.

    ``od_pairs`` needs ``origin_id`` and ``destination_id`` columns; any
    others (such as a demand ``flow``) are ignored. Returns a table of
    ``origin_id``, ``destination_id`` and ``cost``, with a null ``cost``
    where the destination cannot be reached.

    One shortest-path tree is built per distinct origin, so asking for many
    pairs at once costs one search per origin rather than one per pair.
    """
    return prepare(network).skim(od_pairs, directed=directed)


def _to_table(data: pa.Table | pa.RecordBatch | pd.DataFrame) -> pa.Table:
    if isinstance(data, pa.Table):
        return data
    if isinstance(data, pa.RecordBatch):
        return pa.Table.from_batches([data])
    if isinstance(data, pd.DataFrame):
        return pa.Table.from_pandas(data, preserve_index=False)
    raise TypeError(
        "data must be a pyarrow Table, pyarrow RecordBatch, or pandas DataFrame"
    )


def _from_ffi_stream(reader: pa.RecordBatchReader) -> pa.Table:
    """A table the extension returned, as a record batch reader."""
    return reader.read_all()
