"""Flow assignment: ``assign(network, demand, method=...)``.

Backends are registered by name so that new assignment methods (MSA,
Frank-Wolfe, STAQ, ...) can be added without changing the calling code.
Results are :class:`pyarrow.Table` values throughout, and every
:class:`AssignmentResult` carries :class:`Provenance` metadata so runs are
comparable and reproducible.

Implemented methods
-------------------

``"sequential"``
    All-or-nothing sequential loading, optionally capacity-constrained
    (``capacity_constrained``, ``directed``). One pass, no equilibrium.

``"congestion"``
    Loading in rounds with congested link costs recomputed between them,
    from a :class:`~transport_flow_model.LinkCostModel` (``cost_model``),
    optionally capacity-constrained and optionally in fixed demand slices
    (incremental assignment). Each round is a ``"sequential"`` loading
    round, with the same options and outputs. Without a cost model it is
    the Li et al. (2026) Great Britain road model. Options:
    ``cost_model``, ``capacity_constrained``, ``directed``, ``max_rounds``,
    ``slices``, ``saturation_share``, ``saturation_flow``,
    ``residual_tolerance``, ``min_residual_flow``, ``threads``,
    ``progress``, ``path_ids``, ``vehicle_type`` and ``max_iterations``
    (for the Li et al. model).

``"msa"``
    Method of successive averages: a user-equilibrium method that averages
    repeated all-or-nothing loads at congested costs with step ``1/k``.
    Options: ``max_iterations``, ``target_gap``, ``time_limit_s``,
    ``cost_model``, ``distance_cost``, ``directed``, ``path_ids``,
    ``min_path_share``. It reports a gap trajectory, gets each gap free from
    the next all-or-nothing pass, and with ``include_paths`` returns the
    exact path split of its averaged flows, so it can be a disruption
    baseline. Stopping short of ``target_gap`` warns with
    :class:`~transport_flow_model.ConvergenceWarning` rather than failing.

``"fw"``, ``"bfw"``, ``"staq"``
    Reserved names, registered to stubs that raise
    :class:`NotImplementedError` naming the workplan issue. They are filled
    in, never renamed; see ``docs/adr/0001-assignment-methods-are-registered-backends.md``.
"""

from __future__ import annotations

import inspect
import logging
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from transport_flow_model import core
from transport_flow_model.classes import (
    check_classes,
    class_shares,
    pair_totals,
    split_by_class,
)
from transport_flow_model.convergence import ConvergenceWarning
from transport_flow_model.cost_models import (
    PROHIBITIVE_COST,
    Li2026GB,
    LinkCostModel,
    as_cost_model,
)
from transport_flow_model.costs import BPR, CostFunction
from transport_flow_model.demand import Demand
from transport_flow_model.network import Network
from transport_flow_model.paths import (
    INDEX_PATH,
    merge_paths,
    path_columns,
    paths_to_ids,
    paths_to_index,
    sum_link_attributes,
)
from transport_flow_model.schemas import (
    SKIM_COLUMNS,
    UNASSIGNED_COLUMNS,
    empty,
)

logger = logging.getLogger(__name__)

#: Columns of the per-path table (``AssignmentResult.paths``).
#: Below this, a round's loaded flow counts as zero in ``"congestion"``.
FLOW_EPSILON = 1.0e-9


@dataclass(frozen=True)
class Provenance:
    """How an assignment result was produced."""

    method: str
    options: Mapping[str, Any] = field(default_factory=dict)
    iterations: int = 0
    relative_gap: float | None = None
    wall_time_s: float | None = None
    seed: int | None = None
    package_version: str = ""
    core_version: str = ""


@dataclass(frozen=True)
class LoadingReport:
    """How a loading that respects link capacity ended (``"sequential"`` and
    ``"congestion"``).

    ``flow_below_tolerance`` is the flow left unassigned by
    ``residual_tolerance`` or ``min_residual_flow``; ``flow_at_max_rounds``
    the flow still pending when ``max_rounds`` ran out; ``stopped`` whether
    a progress callback stopped the run. Each also appears, per OD pair, in
    ``AssignmentResult.unassigned``.
    """

    flow_below_tolerance: float = 0.0
    flow_at_max_rounds: float = 0.0
    stopped: bool = False


@dataclass(frozen=True)
class MSAReport:
    """How an ``"msa"`` run ended.

    ``stop`` is why it stopped: ``"converged"`` (``target_gap`` reached),
    ``"max_iterations"`` or ``"time_limit"``. ``gap_history`` is the
    relative gap measured on each pass after the first, its last value
    ``provenance.relative_gap``. With ``min_path_share``,
    ``paths_dropped`` counts the paths it dropped and ``path_flow_moved``
    the flow it moved to their pairs' other paths.
    """

    stop: str
    gap_history: tuple[float, ...] = ()
    paths_dropped: int = 0
    path_flow_moved: float = 0.0


@dataclass(frozen=True)
class AssignmentResult:
    """Result of assigning demand to a network.

    All tables are :class:`pyarrow.Table`:

    - ``link_flows``: the network link table plus a ``flow`` column, in
      network link order.
    - ``skims``: per OD pair, the flow-weighted mean ``cost`` over its
      assigned paths.
    - ``unassigned``: OD demand (``origin_id``, ``destination_id``,
      ``value``) that could not be assigned, with a ``reason`` per row:
      ``no_path`` (unreachable even ignoring capacity), ``capacity`` (every
      path has a full link), ``tolerance`` (a remainder dropped by
      ``residual_tolerance`` or ``min_residual_flow``), ``max_rounds`` or
      ``stopped``. A pair can have one row per reason.
    - ``paths``: per-path detail (``origin_id``, ``destination_id``,
      ``flow``, ``edge_path``, ``cost``), one row per OD pair and path;
      only populated when ``assign(..., include_paths=True)``.
    - ``rounds``: for capacity-constrained ``"sequential"`` assignment, one
      row per loading round (``round``, ``origins_searched``,
      ``pairs_routed``, ``pairs_pending``, ``flow_pending``, ``flow_loaded``,
      ``links_saturated``, ``seconds``); ``None`` for other methods.

    ``report`` says how the method ended: a :class:`LoadingReport` for
    ``"sequential"`` and ``"congestion"``, an :class:`MSAReport` (with the
    gap history) for ``"msa"``, and ``None`` for tables reloaded with
    :meth:`from_tables`.

    ``capacity`` says how the method read link ``capacity``: ``"hard"`` (a
    limit no flow exceeds), ``"soft"`` (a cost-curve parameter, as in
    ``"msa"``) or ``"none"`` (ignored); ``None`` when unknown (tables
    reloaded without saying). ``method_options`` holds the options the
    method ran with, defaults included and live objects (a cost model, say)
    as given: what :func:`~transport_flow_model.disrupt` uses to reroute the
    way the baseline was assigned. ``provenance`` records the run in plain,
    serialisable values.
    """

    link_flows: pa.Table
    skims: pa.Table
    unassigned: pa.Table
    provenance: Provenance
    paths: pa.Table | None = None
    classes: tuple[str, ...] = ()
    rounds: pa.Table | None = None
    report: LoadingReport | MSAReport | None = None
    capacity: str | None = None
    method_options: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_tables(
        cls,
        link_flows: pa.Table,
        *,
        paths: pa.Table | None = None,
        skims: pa.Table | None = None,
        unassigned: pa.Table | None = None,
        provenance: Provenance | None = None,
        classes: Sequence[str] = (),
        capacity: str | None = None,
        method_options: Mapping[str, Any] | None = None,
    ) -> AssignmentResult:
        """Wrap previously saved tables (e.g. reloaded from CSV/Parquet).

        ``classes`` names the class columns of ``paths`` if it was assigned
        with ``classes``, so that disruption results are split the same way.
        ``capacity`` and ``method_options`` say how it was assigned (see
        the class docs), for disruption to follow.
        """
        if capacity not in (None, "hard", "soft", "none"):
            raise ValueError(
                f'capacity must be "hard", "soft" or "none", got {capacity!r}'
            )
        if skims is None and paths is not None:
            skims = _skims_from_paths(paths)
        return cls(
            link_flows=link_flows,
            skims=skims if skims is not None else empty(SKIM_COLUMNS),
            unassigned=(
                unassigned if unassigned is not None else empty(UNASSIGNED_COLUMNS)
            ),
            provenance=provenance or _provenance("loaded", {}, 0, None, None, None),
            paths=paths,
            classes=tuple(classes),
            capacity=capacity,
            method_options=dict(method_options or {}),
        )


#: A backend takes the network, the demand and ``include_paths``, plus its
#: own options, and returns a dict of outputs. Its paths may name links by
#: position (``edge_index_path``, as the built-in backends do) or by id;
#: :func:`assign` converts them to what the caller asked for.
AssignmentBackend = Callable[..., dict]

#: Registered assignment backends, keyed by method name.
METHODS: dict[str, AssignmentBackend] = {}


def register_method(name: str) -> Callable[[AssignmentBackend], AssignmentBackend]:
    """Register an assignment backend under ``name`` for :func:`assign`."""

    def decorator(backend: AssignmentBackend) -> AssignmentBackend:
        METHODS[name] = backend
        return backend

    return decorator


def assign(
    network: Network,
    demand: Demand,
    method: str = "sequential",
    *,
    include_paths: bool = False,
    path_ids: str = "id",
    path_attributes: Sequence[str] = (),
    background: AssignmentResult | None = None,
    classes: Sequence[str] = (),
    seed: int | None = None,
    **options: Any,
) -> AssignmentResult:
    """Assign OD demand to least-cost network paths.

    Parameters
    ----------
    network : Network
        Immutable network; must carry a ``cost`` link attribute (and
        ``capacity`` for capacity-constrained methods).
    demand : Demand
        OD demand; ids must be network node ids.
    method : str
        Assignment method name; see :data:`METHODS` for what is available.
        ``"sequential"`` and ``"msa"`` are implemented.
    include_paths : bool
        Also return per-path detail (costs memory on large problems). For
        ``"msa"`` this is the exact split of its averaged flows over the
        paths its passes used.
    path_ids : {"id", "index"}
        How ``paths`` names links: ``"id"`` (default) as ``edge_path``,
        lists of link ids; ``"index"`` as ``edge_index_path``, lists of link
        positions in network link order: about a quarter the size, and cheap
        to split into one row per link (see
        :class:`~transport_flow_model.LinkPathIndex`).
    path_attributes : sequence of str
        Link columns (such as ``"time_min"`` or ``"length_km"``) to sum
        along each path, as extra ``paths`` columns of the same name; see
        :func:`~transport_flow_model.sum_link_attributes`. Needs
        ``include_paths``.
    background : AssignmentResult, optional
        A previous result whose link flows are already on the network (for
        example trips of another kind assigned first). They take up
        capacity, and are returned separately from the flow assigned now;
        see below. ``"sequential"``, ``"congestion"`` and ``"msa"``.
    classes : sequence of str
        Demand columns that classify trips, such as ``"purpose"`` or
        ``"mode"``, without changing how they are routed. Each OD pair is
        routed on its total over its classes, and ``paths`` and
        ``unassigned`` come back split by class (with those columns), in
        proportion to the pair's demand in each class. The split is exact:
        a pair's paths and remainder are all scaled alike.
    seed : int, optional
        Random seed, recorded in provenance; deterministic methods ignore it.
    **options
        Method-specific options, declared by the backend:

        - ``"sequential"``: ``capacity_constrained``, ``directed``,
          ``max_rounds``, ``residual_tolerance``, ``min_residual_flow``,
          ``threads``, ``progress``.
        - ``"msa"``: ``max_iterations``, ``target_gap``, ``time_limit_s``,
          ``cost_model``, ``distance_cost``, ``directed``.

        An option the chosen method does not declare raises
        :class:`TypeError`.

    Flow already on the links before this assignment, given as a
    ``background_flow`` link column (or, as before, a ``flow`` column) or
    as ``background``, counts as capacity taken: capacity-constrained
    assignment only loads what fits in the rest. ``link_flows`` then holds
    ``background_flow``, ``assigned_flow`` (this assignment's) and ``flow``
    (their sum); without background flow it holds ``flow`` only. For
    ``"msa"`` background flow enters the congested costs; capacity is not a
    hard limit there.
    """
    try:
        backend = METHODS[method]
    except KeyError:
        raise ValueError(
            f"Unknown assignment method {method!r}; "
            f"available: {', '.join(sorted(METHODS))}"
        ) from None
    if path_attributes and not include_paths:
        raise ValueError("path_attributes needs include_paths=True")
    if path_ids not in ("id", "index"):
        raise ValueError(f'path_ids must be "id" or "index", got {path_ids!r}')
    if classes:
        check_classes(demand.to_table().column_names, classes)
        shares = class_shares(demand.to_table(), classes)
        demand = Demand(pair_totals(demand.to_table(), classes))
    background_flow = _background_flow(network, background)
    run_network = network
    if background_flow is not None:
        if method not in ("sequential", "congestion", "msa"):
            raise NotImplementedError(
                "background flow is only supported by the sequential, congestion "
                f"and msa methods, not {method!r}"
            )
        table = network.to_table()
        table = table.drop_columns(
            [name for name in ("flow", "background_flow") if name in table.column_names]
        )
        # The core counts a link "flow" column as capacity already taken.
        run_network = Network(table.append_column("flow", background_flow))
    start = time.perf_counter()
    output = backend(run_network, demand, include_paths=include_paths, **options)
    if background_flow is not None:
        output["link_flows"] = _split_background(output["link_flows"], background_flow)
    if path_attributes and output.get("paths") is not None:
        output["paths"] = sum_link_attributes(
            output["paths"], network.to_table(), path_attributes
        )
    if classes:
        if output.get("paths") is not None:
            output["paths"] = split_by_class(output["paths"], shares, classes, ["flow"])
        output["unassigned"] = split_by_class(
            output["unassigned"], shares, classes, ["value"]
        )
    if output.get("paths") is not None:
        # Backends write link positions; ids are converted once, here.
        convert = paths_to_ids if path_ids == "id" else paths_to_index
        output["paths"] = convert(output["paths"], network.to_table())
    wall_time_s = time.perf_counter() - start
    return AssignmentResult(
        link_flows=output["link_flows"],
        skims=output["skims"],
        unassigned=output["unassigned"],
        paths=output.get("paths"),
        classes=tuple(classes),
        rounds=output.get("rounds"),
        report=output.get("report"),
        capacity=output["capacity"],
        method_options=_method_options(backend, options, output),
        provenance=_provenance(
            method,
            options,
            output.get("iterations", 0),
            output.get("relative_gap"),
            wall_time_s,
            seed,
        ),
    )


def _method_options(
    backend: AssignmentBackend, options: Mapping[str, Any], output: Mapping[str, Any]
) -> dict[str, Any]:
    """The options a backend ran with: its parameter defaults, the options
    given, and what it resolved itself (``directed``)."""
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(backend).parameters.items()
        if parameter.default is not inspect.Parameter.empty and name not in _NOT_OPTIONS
    }
    return {**defaults, **options, "directed": output["directed"]}


#: Backend parameters that are not method options.
_NOT_OPTIONS = frozenset({"network", "demand", "include_paths"})


def _background_flow(
    network: Network, background: AssignmentResult | None
) -> pa.Array | None:
    """Flow already on each link (``float64``, network link order), or None."""
    table = network.to_table()
    columns = [
        name for name in ("background_flow", "flow") if name in table.column_names
    ]
    if len(columns) == 2:
        raise ValueError(
            "the network has both background_flow and flow columns; keep one"
        )
    if background is not None:
        if columns:
            raise ValueError(
                f"the network already has a {columns[0]} column; pass background flow "
                "either as a column or as background=, not both"
            )
        previous = background.link_flows
        positions = pc.index_in(table["edge_id"], previous["edge_id"].combine_chunks())
        flows = pc.take(pc.cast(previous["flow"], pa.float64()), positions)
        return pc.fill_null(flows, 0.0).combine_chunks()
    if not columns:
        return None
    return pc.fill_null(pc.cast(table[columns[0]], pa.float64()), 0.0).combine_chunks()


def _split_background(link_flows: pa.Table, background_flow: pa.Array) -> pa.Table:
    """Link flows with ``background_flow`` and ``assigned_flow`` columns
    before ``flow``, their sum."""
    total = pc.cast(link_flows["flow"], pa.float64())
    index = link_flows.column_names.index("flow")
    link_flows = link_flows.add_column(index, "background_flow", background_flow)
    return link_flows.add_column(
        index + 1, "assigned_flow", pc.subtract(total, background_flow)
    )


@register_method("sequential")
def _assign_sequential(
    network: Network,
    demand: Demand,
    *,
    include_paths: bool = False,
    capacity_constrained: bool = False,
    directed: bool = True,
    max_rounds: int | None = None,
    residual_tolerance: float = 0.0,
    min_residual_flow: float = 0.0,
    threads: int | None = None,
    progress: Callable[[dict[str, Any]], object] | None = None,
) -> dict:
    """All-or-nothing sequential loading, optionally capacity-constrained.

    Each OD pair is assigned to its least-cost path. With
    ``capacity_constrained=True``, loading runs in rounds against residual
    link capacity, so a pair's flow can split across successively costlier
    paths (an order-dependent heuristic); ``max_rounds``,
    ``residual_tolerance`` and ``min_residual_flow`` bound the rounds, and
    ``threads`` and ``progress`` are as for
    :func:`transport_flow_model.core.allocate`. Without a ``progress``
    callback, each round is logged at INFO level.
    """
    od = demand.to_table()
    core_demand = od.select(["origin_id", "destination_id", "value"]).rename_columns(
        ["origin_id", "destination_id", "flow"]
    )
    result = core.allocate(
        network.to_table(),
        core_demand,
        capacity_constrained=capacity_constrained,
        directed=directed,
        max_rounds=max_rounds,
        residual_tolerance=residual_tolerance,
        min_residual_flow=min_residual_flow,
        threads=threads,
        progress=progress or _log_round,
        include_paths=include_paths,
        index_paths=True,
    )
    report = result["report"]
    paths = as_float64(result["od_flows"].select(path_columns(result["od_flows"])))
    unassigned = as_float64(
        result["unassigned_od"].select(
            ["origin_id", "destination_id", "flow", "reason"]
        )
    ).rename_columns(["origin_id", "destination_id", "value", "reason"])
    return {
        "link_flows": link_flows_table(network.to_table(), result["network_flows"]),
        "skims": _skims_from_paths(paths),
        "unassigned": unassigned,
        "paths": paths if include_paths else None,
        "iterations": 1,
        "relative_gap": None,
        "capacity": "hard" if capacity_constrained else "none",
        "directed": directed,
        "rounds": _rounds_table(report["rounds"]),
        "report": LoadingReport(
            flow_below_tolerance=float(report["flow_below_tolerance"]),
            flow_at_max_rounds=float(report["flow_at_max_rounds"]),
            stopped=bool(report["stopped"]),
        ),
    }


#: Columns of :attr:`AssignmentResult.rounds`.
ROUND_COLUMNS = (
    "round",
    "origins_searched",
    "pairs_routed",
    "pairs_pending",
    "flow_pending",
    "flow_loaded",
    "links_saturated",
    "seconds",
)


def _rounds_table(rounds: list[dict[str, Any]]) -> pa.Table:
    columns = list(ROUND_COLUMNS)
    if rounds and "slice" in rounds[0]:
        columns.insert(1, "slice")
    return pa.table(
        {
            column: pa.array(
                [stats[column] for stats in rounds],
                type=pa.float64()
                if column in ("flow_pending", "flow_loaded", "seconds")
                else pa.int64(),
            )
            for column in columns
        }
    )


def _log_round(stats: dict[str, Any]) -> None:
    logger.info(
        "round %d: %d pairs (%.6g flow) pending; %d rerouted from %d origins; "
        "loaded %.6g; %d links saturated; %.2f s",
        stats["round"],
        stats["pairs_pending"],
        stats["flow_pending"],
        stats["pairs_routed"],
        stats["origins_searched"],
        stats["flow_loaded"],
        stats["links_saturated"],
        stats["seconds"],
    )


@register_method("congestion")
def _assign_congestion(
    network: Network,
    demand: Demand,
    *,
    include_paths: bool = False,
    capacity_constrained: bool = True,
    directed: bool | None = None,
    cost_model: LinkCostModel | CostFunction | None = None,
    vehicle_type: str = "car",
    max_rounds: int | None = None,
    max_iterations: int | None = None,
    slices: Sequence[float] | None = None,
    saturation_share: float | None = None,
    saturation_flow: float | None = None,
    residual_tolerance: float = 0.0,
    min_residual_flow: float = 0.0,
    threads: int | None = None,
    progress: Callable[[dict[str, Any]], object] | None = None,
) -> dict:
    """Load demand in rounds, recomputing congested link costs between them.

    Each round prices the links with ``cost_model`` at the flow loaded so
    far, routes the demand still pending on least-cost paths, and loads it:
    with ``capacity_constrained``, each pair scaled down by the tightest
    remaining capacity on its path, the rest pending for the next round.
    Rounds go on until all demand is loaded, nothing more fits, or
    ``max_rounds`` is reached. Each round is one loading round of the
    ``"sequential"`` allocator, so its options (``residual_tolerance``,
    ``min_residual_flow``, ``threads``, ``progress``) and
    outputs (unassigned ``reason``, ``rounds``) are the same.

    ``slices`` loads demand in fixed fractions instead of all at once, for
    example ``[0.4, 0.3, 0.2, 0.1]``: each slice is loaded in rounds, as
    above, before the next, so later slices see the congestion of earlier
    ones (incremental assignment). ``max_rounds`` then bounds the rounds of
    each slice.

    ``saturation_share`` and ``saturation_flow`` make links nearly full
    unattractive: a link whose remaining capacity is below that share of
    its capacity, or below that flow, costs
    :data:`~transport_flow_model.cost_models.PROHIBITIVE_COST` in the next round.

    ``cost_model`` is a :class:`~transport_flow_model.LinkCostModel` or a
    :class:`~transport_flow_model.CostFunction`. Without one, the method is
    the Li et al. (2026) Great Britain road model:
    :class:`~transport_flow_model.Li2026GB` costs for ``vehicle_type``,
    daily flows, at most 5 rounds, links nearly full below 1% or one
    vehicle of remaining capacity, and two-way links (``max_iterations`` is
    that model's name for ``max_rounds``). Links are one-way
    (``directed=True``) otherwise.

    Citation:
    Li, Y., Pant, R., Russell, T., Thomas, F., Hall, J. W., Oldham, P., ... & Young, P. J.
    (2026). Stress-testing road network resilience using counterfactual flood events
    (1953 - 2024) in Great Britain. Transportation Research Part D: Transport and Environment,
    155, 105292.
    """
    if max_iterations is not None:
        if max_rounds is not None:
            raise TypeError("pass max_rounds or max_iterations, not both")
        max_rounds = max_iterations
    if max_rounds is not None and (
        isinstance(max_rounds, bool)
        or not isinstance(max_rounds, int)
        or max_rounds < 1
    ):
        raise ValueError("max_rounds must be a positive integer")
    links = network.to_table()
    if cost_model is None:
        # The Li et al. (2026) model, as published.
        model = as_cost_model(Li2026GB.from_table(links, vehicle_type=vehicle_type))
        defaults = Li2026GB.METHOD_DEFAULTS
        directed = defaults["directed"] if directed is None else directed
        max_rounds = defaults["max_rounds"] if max_rounds is None else max_rounds
        if saturation_share is None:
            saturation_share = defaults["saturation_share"]
        if saturation_flow is None:
            saturation_flow = defaults["saturation_flow"]
    else:
        model = as_cost_model(cost_model)
        directed = True if directed is None else directed
    shares = _slice_shares(slices)

    od = demand.to_table()
    pending = od.select(["origin_id", "destination_id", "value"]).rename_columns(
        ["origin_id", "destination_id", "flow"]
    )
    if "flow" in links.column_names:
        flows = np.asarray(
            pc.fill_null(pc.cast(links["flow"], pa.float64()), 0.0).to_numpy(
                zero_copy_only=False
            ),
            dtype="float64",
        )
    else:
        flows = np.zeros(links.num_rows)
    capacity = (
        np.asarray(
            pc.fill_null(pc.cast(links["capacity"], pa.float64()), np.inf).to_numpy(
                zero_copy_only=False
            ),
            dtype="float64",
        )
        if capacity_constrained and "capacity" in links.column_names
        else np.full(links.num_rows, np.inf)
    )
    prepared = core.prepare(links)
    path_tables: list[pa.Table] = []
    unassigned_tables: list[pa.Table] = []
    rounds: list[dict[str, Any]] = []
    report = {"flow_below_tolerance": 0.0, "flow_at_max_rounds": 0.0, "stopped": False}

    for slice_index, share in enumerate(shares, start=1):
        slice_pending = pending.set_column(
            2, "flow", pc.multiply(pc.cast(pending["flow"], pa.float64()), share)
        )
        slice_rounds = 0
        while slice_pending.num_rows:
            if max_rounds is not None and slice_rounds >= max_rounds:
                left = slice_pending.append_column(
                    "reason", pa.array(["max_rounds"] * slice_pending.num_rows)
                )
                report["flow_at_max_rounds"] += _total_flow(slice_pending)
                unassigned_tables.append(left)
                break
            costs = np.array(model.cost(flows), dtype="float64")
            costs[_nearly_full(flows, capacity, saturation_share, saturation_flow)] = (
                PROHIBITIVE_COST
            )
            prepared.set_costs(costs)
            prepared.set_flows(flows)

            round_number = len(rounds) + 1
            reported = len(rounds)

            def forward(stats: dict[str, Any], number=round_number, index=slice_index):
                stats = {**stats, "round": number, "slice": index}
                rounds.append(stats)
                (progress or _log_round)(stats)

            started = time.perf_counter()
            result = prepared.allocate(
                slice_pending,
                capacity_constrained=capacity_constrained,
                directed=directed,
                max_rounds=1,
                residual_tolerance=residual_tolerance,
                min_residual_flow=min_residual_flow,
                threads=threads,
                progress=forward,
                include_paths=True,
                index_paths=True,
            )
            slice_rounds += 1
            new_flows = np.asarray(
                result["network_flows"]["flow"].to_numpy(zero_copy_only=False),
                dtype="float64",
            )
            loaded = float(new_flows.sum() - flows.sum())
            if len(rounds) == reported:
                # Unconstrained allocation is a single pass and reports no
                # rounds of its own.
                forward(
                    {
                        "origins_searched": len(pc.unique(slice_pending["origin_id"])),
                        "pairs_routed": slice_pending.num_rows,
                        "pairs_pending": slice_pending.num_rows,
                        "flow_pending": _total_flow(slice_pending),
                        "flow_loaded": loaded,
                        "links_saturated": 0,
                        "seconds": time.perf_counter() - started,
                    }
                )
            flows = new_flows
            if result["od_flows"].num_rows:
                path_tables.append(result["od_flows"])
            left = result["unassigned_od"]
            report["flow_below_tolerance"] += result["report"]["flow_below_tolerance"]
            still_pending = pc.equal(left["reason"], "max_rounds")
            unassigned_tables.append(left.filter(pc.invert(still_pending)))
            slice_pending = left.filter(still_pending).select(
                ["origin_id", "destination_id", "flow"]
            )
            if result["report"]["stopped"]:
                report["stopped"] = True
                unassigned_tables.append(
                    slice_pending.append_column(
                        "reason", pa.array(["stopped"] * slice_pending.num_rows)
                    )
                )
                slice_pending = slice_pending.slice(0, 0)
                break
            if loaded <= FLOW_EPSILON and slice_pending.num_rows:
                # Nothing more fits: what is left is blocked by capacity.
                unassigned_tables.append(
                    slice_pending.append_column(
                        "reason", pa.array(["capacity"] * slice_pending.num_rows)
                    )
                )
                slice_pending = slice_pending.slice(0, 0)
        if report["stopped"]:
            break

    link_flows = with_congested_costs(
        link_flows_table(links, pa.table({"edge_id": links["edge_id"], "flow": flows})),
        model,
        flows,
    )
    paths = _merge_round_paths(path_tables, links, od)
    # Price every path at the final congested costs, as the link flows are,
    # so skims and a disruption from this baseline compare like with like.
    paths = reprice_paths(paths, link_flows)
    unassigned = _merge_unassigned(unassigned_tables, od)
    return {
        "link_flows": link_flows,
        "skims": _skims_from_paths(paths),
        "unassigned": unassigned,
        "paths": paths if include_paths else None,
        "iterations": len(rounds),
        "relative_gap": None,
        "capacity": "hard" if capacity_constrained else "none",
        "directed": directed,
        "rounds": _rounds_table(rounds),
        "report": LoadingReport(**report),
    }


def _slice_shares(slices: Sequence[float] | None) -> list[float]:
    """Demand fractions to load in turn: ``slices`` checked, or all at once."""
    if slices is None:
        return [1.0]
    shares = [float(share) for share in slices]
    if not shares or any(not (share > 0) for share in shares):
        raise ValueError("slices must be positive fractions")
    if abs(sum(shares) - 1.0) > 1e-9:
        raise ValueError(f"slices must add up to 1, got {sum(shares)}")
    return shares


def _nearly_full(
    flows: np.ndarray,
    capacity: np.ndarray,
    share: float | None,
    flow: float | None,
) -> np.ndarray:
    """Capacity-limited links whose remaining capacity is below ``share`` of
    their capacity or below ``flow``."""
    limited = np.isfinite(capacity)
    full = np.zeros(len(flows), dtype=bool)
    if not limited.any() or (not share and not flow):
        return full
    remaining = np.maximum(capacity - flows, 0.0)
    if flow:
        full |= limited & (remaining < flow)
    if share:
        with np.errstate(divide="ignore", invalid="ignore"):
            full |= limited & (capacity > 0) & (remaining / capacity < share)
    return full


def _total_flow(table: pa.Table) -> float:
    return float(pc.sum(pc.cast(table["flow"], pa.float64())).as_py() or 0.0)


def _merge_round_paths(
    tables: list[pa.Table], links: pa.Table, od: pa.Table
) -> pa.Table:
    """Path rows from every round, one row per OD pair and path, in order of
    first appearance, with flows summed."""
    columns = ["origin_id", "destination_id", "flow", INDEX_PATH, "cost"]
    if not tables:
        return empty(
            ("origin_id", "destination_id", "flow", INDEX_PATH, "cost"),
            od["origin_id"].type,
            **{INDEX_PATH: pa.list_(pa.int32())},
        )
    paths = pa.concat_tables(
        [table.select(columns) for table in tables], promote_options="permissive"
    )
    if len(tables) == 1:
        return as_float64(paths)
    return as_float64(merge_paths(paths))


def _merge_unassigned(tables: list[pa.Table], od: pa.Table) -> pa.Table:
    """Unassigned rows from every round, summed per OD pair and reason."""
    tables = [table for table in tables if table.num_rows]
    if not tables:
        return empty(UNASSIGNED_COLUMNS, od["origin_id"].type)
    rows = pa.concat_tables(
        [
            table.select(["origin_id", "destination_id", "flow", "reason"]).cast(
                pa.schema(
                    [
                        ("origin_id", od["origin_id"].type),
                        ("destination_id", od["destination_id"].type),
                        ("flow", pa.float64()),
                        ("reason", pa.string()),
                    ]
                )
            )
            for table in tables
        ]
    )
    grouped = (
        rows.group_by(["origin_id", "destination_id", "reason"], use_threads=False)
        .aggregate([("flow", "sum")])
        .sort_by([("origin_id", "ascending"), ("destination_id", "ascending")])
    )
    return pa.table(
        {
            "origin_id": grouped["origin_id"],
            "destination_id": grouped["destination_id"],
            "value": grouped["flow_sum"],
            "reason": grouped["reason"],
        }
    )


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
    ):
        self.links = network.to_table()
        # The allocator adds a link "flow" column to its link totals; each
        # pass must return its own load only, with background flow kept
        # apart in ``self.background``.
        self.prepared = core.prepare(
            self.links.drop_columns(["flow"])
            if "flow" in self.links.column_names
            else self.links
        )
        self.od = (
            demand.to_table()
            .select(["origin_id", "destination_id", "value"])
            .rename_columns(["origin_id", "destination_id", "flow"])
        )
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
        )
        if self.paths is not None:
            self.paths.add(result["od_flows"])
        if self.unassigned is None:
            self.unassigned = as_float64(
                result["unassigned_od"].select(
                    ["origin_id", "destination_id", "flow", "reason"]
                )
            ).rename_columns(["origin_id", "destination_id", "value", "reason"])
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


@register_method("msa")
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
    reaches a gap of around 1.5e-2, two orders above the default target, and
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
    the positive losses at a gap of 2e-2 and vanish by 4e-4.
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
                    "edge_id": context.links["edge_id"],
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


def _not_implemented(name: str, issue: str) -> AssignmentBackend:
    def backend(*args: Any, **kwargs: Any) -> dict:
        raise NotImplementedError(
            f"Assignment method {name!r} is planned but not implemented yet "
            f"(workplan {issue})"
        )

    return backend


METHODS["fw"] = _not_implemented("fw", "ws2-03")
METHODS["bfw"] = _not_implemented("bfw", "ws2-03")
METHODS["staq"] = _not_implemented("staq", "ws2-06")


def link_flows_table(links: pa.Table, network_flows: pa.Table) -> pa.Table:
    """Attach per-link ``flow`` (``float64``) to a link table, preserving
    link order.

    Parameters
    ----------
    links : pyarrow.Table
        Link table to attach flows to; any existing ``flow`` column is
        replaced.
    network_flows : pyarrow.Table
        Per-link flows keyed by ``edge_id``; links not present get zero.
    """
    positions = pc.index_in(links["edge_id"], network_flows["edge_id"].combine_chunks())
    flows = pc.fill_null(pc.take(network_flows["flow"], positions), 0)
    if "flow" in links.column_names:
        links = links.drop_columns(["flow"])
    table = links.append_column("flow", flows)
    return as_float64(table, ("flow",))


def as_float64(
    table: pa.Table, columns: tuple[str, ...] = ("flow", "cost")
) -> pa.Table:
    """Cast the named numeric columns of ``table`` to ``float64``.

    Result tables always carry flows, costs and demand values as
    ``float64``, whatever the values happen to be, so that their types do
    not depend on the data (whole-number flows used to come back as
    ``int64``).
    """
    for name in columns:
        if name not in table.column_names:
            continue
        column = table[name]
        if column.type != pa.float64() and (
            pa.types.is_integer(column.type) or pa.types.is_floating(column.type)
        ):
            table = table.set_column(
                table.column_names.index(name), name, pc.cast(column, pa.float64())
            )
    return table


#: Link columns of a congested result: the cost model at the final flows.
CONGESTED_COLUMNS = ("congested_cost", "congested_time")


def with_congested_costs(
    link_flows: pa.Table, model: LinkCostModel, flows: Any
) -> pa.Table:
    """``link_flows`` with ``congested_cost`` and ``congested_time``: the
    cost model's link cost and travel time at ``flows``.

    A result that carries them is priced at congested costs, and
    :func:`~transport_flow_model.disrupt` reroutes from it at those costs.
    """
    flows = np.asarray(flows, dtype="float64")
    for name, values in (
        ("congested_cost", model.cost(flows)),
        ("congested_time", model.time(flows)),
    ):
        column = pa.array(np.asarray(values, dtype="float64"), type=pa.float64())
        if name in link_flows.column_names:
            link_flows = link_flows.set_column(
                link_flows.column_names.index(name), name, column
            )
        else:
            link_flows = link_flows.append_column(name, column)
    return link_flows


def reprice_paths(paths: pa.Table, link_flows: pa.Table) -> pa.Table:
    """``paths`` with ``cost`` the sum of ``congested_cost`` along each path."""
    if paths.num_rows == 0:
        return paths
    priced = sum_link_attributes(
        paths.drop_columns(["cost"]),
        link_flows.select(["edge_id", "congested_cost"]),
        ["congested_cost"],
    )
    cost = priced["congested_cost"]
    priced = priced.drop_columns(["congested_cost"])
    return priced.add_column(paths.column_names.index("cost"), "cost", cost)


def _skims_from_paths(paths: pa.Table) -> pa.Table:
    """Flow-weighted mean path cost per OD pair."""
    if paths.num_rows == 0:
        return empty(SKIM_COLUMNS, paths["origin_id"].type)
    weighted = paths.append_column(
        "_flow_cost",
        pc.multiply(
            pc.cast(paths["flow"], pa.float64()),
            pc.cast(paths["cost"], pa.float64()),
        ),
    )
    grouped = weighted.group_by(
        ["origin_id", "destination_id"], use_threads=False
    ).aggregate([("flow", "sum"), ("_flow_cost", "sum")])
    cost = pc.divide(
        grouped["_flow_cost_sum"], pc.cast(grouped["flow_sum"], pa.float64())
    )
    return pa.table(
        {
            "origin_id": grouped["origin_id"],
            "destination_id": grouped["destination_id"],
            "cost": cost,
        }
    )


def _provenance(
    method: str,
    options: Mapping[str, Any],
    iterations: int,
    relative_gap: float | None,
    wall_time_s: float | None,
    seed: int | None,
) -> Provenance:
    return Provenance(
        method=method,
        options={name: _describe(value) for name, value in options.items()},
        iterations=iterations,
        relative_gap=relative_gap,
        wall_time_s=wall_time_s,
        seed=seed,
        package_version=_package_version(),
        core_version=core.version(),
    )


def _describe(value: Any) -> Any:
    """``value`` as a plain, serialisable description: numbers, strings,
    and lists of them as they are; anything else by its class name."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)) and all(
        item is None or isinstance(item, (bool, int, float, str)) for item in value
    ):
        return list(value)
    return type(value).__name__


def _package_version() -> str:
    from transport_flow_model import __version__

    return __version__
