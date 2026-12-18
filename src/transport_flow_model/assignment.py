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
    Iterative loading with legacy capacity penalties: each round loads the
    remaining demand without capacity constraints, scales each OD flow by
    the tightest remaining-capacity ratio on its path, then penalises
    near-saturated links before rerouting the remainder. Options:
    ``capacity_constrained``, ``directed``, ``max_iterations``,
    ``vehicle_type``.

``"msa"``
    Method of successive averages: a user-equilibrium method that averages
    repeated all-or-nothing loads at congested costs with step ``1/k``.
    Options: ``max_iterations``, ``target_gap``, ``time_limit_s``,
    ``cost_function``, ``distance_cost``, ``directed``. It reports a gap
    trajectory, gets each gap free from the next all-or-nothing pass, and
    never returns per-OD paths. Stopping short of ``target_gap`` warns with
    :class:`~transport_flow_model.ConvergenceWarning` rather than failing.

``"fw"``, ``"bfw"``, ``"staq"``
    Reserved names, registered to stubs that raise
    :class:`NotImplementedError` naming the workplan issue. They are filled
    in, never renamed; see ``docs/adr/0001-assignment-methods-are-registered-backends.md``.
"""

from __future__ import annotations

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
from transport_flow_model.costs import BPR, CostFunction
from transport_flow_model.demand import Demand
from transport_flow_model.network import Network
from transport_flow_model.paths import path_columns, sum_link_attributes

logger = logging.getLogger(__name__)

#: Columns of the per-path table (``AssignmentResult.paths``).
PATH_COLUMNS = ("origin_id", "destination_id", "flow", "edge_path", "cost")
LEGACY_MILE_TO_KM = 1.60934
LEGACY_FUEL_PRICE_GBP_PER_LITRE = 1.4
LEGACY_COST_EPSILON = 1.0e-6
LEGACY_CAPACITY_EPSILON = 1.0e-9
LEGACY_SATURATED_EDGE_PENALTY = 1.0e18

LEGACY_VALUE_OF_TIME = {
    "car": 21.41,
    "lgv": 16.87,
    "ogv": 20.35,
    "psv": 13.15,
    "rail": 38.28,
}
LEGACY_FUEL_LITRE_PER_KM = {
    "car": (0.46693, 0.08257, -0.00088, 0.000006),
    "lgv": (0.40392, 0.15318, -0.00467, 0.000033),
    "ogv": (4.18094, 0.21864, -0.00298, 0.000023),
    "psv": (3.36019, 0.29525, -0.00321, 0.000024),
}
LEGACY_NON_FUEL_PENCE_PER_KM = {
    "car": (6.885, 188.486),
    "lgv": (10.001, 65.321),
    "ogv": (13.709, 535.418),
    "psv": (42.233, 962.974),
}
LEGACY_SPEED_REDUCTION = {
    "M": 0.033,
    "A_dual": 0.033,
    "A_single": 0.05,
    "B": 0.05,
    "B_dual": 0.05,
    "B_single": 0.05,
}


def _legacy_congestion_costs(
    links: pa.Table, flows: np.ndarray, vehicle_type: str
) -> np.ndarray:
    """Calculate legacy speed, time, operating, and toll costs per link."""
    if vehicle_type not in LEGACY_VALUE_OF_TIME:
        supported = ", ".join(LEGACY_VALUE_OF_TIME)
        raise ValueError(f"vehicle_type must be one of: {supported}")

    required_columns = {
        "length_mile",
        "initial_flow_speeds",
        "min_flow_speeds",
        "breakpoint_flows",
        "combined_label",
    }
    missing = sorted(required_columns - set(links.column_names))
    if missing:
        raise ValueError(
            f"Legacy congestion assignment requires link columns: {', '.join(missing)}"
        )

    def float_column(name: str) -> np.ndarray:
        return pc.cast(links[name], pa.float64()).to_numpy(zero_copy_only=False)

    labels = links["combined_label"].to_pylist()
    reduction_factors = np.fromiter(
        (LEGACY_SPEED_REDUCTION.get(label, 0.0) for label in labels),
        dtype="float64",
        count=links.num_rows,
    )
    initial_speeds = float_column("initial_flow_speeds")
    minimum_speeds = float_column("min_flow_speeds")
    breakpoints = float_column("breakpoint_flows")
    flow_per_hour = np.asarray(flows, dtype="float64") / 24.0
    excess_flow = np.maximum(flow_per_hour - breakpoints, 0.0)
    speeds = np.maximum(
        initial_speeds - reduction_factors * excess_flow, minimum_speeds
    )

    distance_miles = float_column("length_mile")
    distance_km = distance_miles * LEGACY_MILE_TO_KM
    time_hours = distance_miles / np.maximum(speeds, LEGACY_COST_EPSILON)
    speed_kmph = distance_km / np.maximum(time_hours, LEGACY_COST_EPSILON)

    occupancy = 1.06 if vehicle_type == "car" else 1.0
    time_cost = time_hours * LEGACY_VALUE_OF_TIME[vehicle_type] * occupancy
    operating_cost = np.zeros(links.num_rows, dtype="float64")
    if vehicle_type in ("car", "lgv", "ogv"):
        a, b, c, d = LEGACY_FUEL_LITRE_PER_KM[vehicle_type]
        fuel_litres_per_km = (
            a / np.maximum(speed_kmph, LEGACY_COST_EPSILON)
            + b
            + c * speed_kmph
            + d * speed_kmph**2
        )
        fuel_cost_per_km = fuel_litres_per_km * LEGACY_FUEL_PRICE_GBP_PER_LITRE
        non_fuel_a, non_fuel_b = LEGACY_NON_FUEL_PENCE_PER_KM[vehicle_type]
        non_fuel_cost_per_km = (
            non_fuel_a + non_fuel_b / np.maximum(speed_kmph, LEGACY_COST_EPSILON)
        ) / 100.0
        operating_cost = (fuel_cost_per_km + non_fuel_cost_per_km) * distance_km

    if "average_toll_cost" in links.column_names:
        toll_cost = float_column("average_toll_cost")
    else:
        toll_cost = np.zeros(links.num_rows, dtype="float64")
    return time_cost + operating_cost + toll_cost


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

    ``report`` holds method-specific totals; for ``"sequential"``, the flow
    left unassigned by its tolerances (``flow_below_tolerance``) and by
    running out of rounds (``flow_at_max_rounds``), and ``stopped``.
    """

    link_flows: pa.Table
    skims: pa.Table
    unassigned: pa.Table
    provenance: Provenance
    paths: pa.Table | None = None
    gap_history: tuple[float, ...] = ()
    classes: tuple[str, ...] = ()
    rounds: pa.Table | None = None
    report: Mapping[str, Any] = field(default_factory=dict)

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
    ) -> AssignmentResult:
        """Wrap previously saved tables (e.g. reloaded from CSV/Parquet).

        ``classes`` names the class columns of ``paths`` if it was assigned
        with ``classes``, so that disruption results are split the same way.
        """
        if skims is None and paths is not None:
            skims = _skims_from_paths(paths)
        return cls(
            link_flows=link_flows,
            skims=skims if skims is not None else _empty_skims(),
            unassigned=(unassigned if unassigned is not None else _empty_unassigned()),
            provenance=provenance or _provenance("loaded", {}, 0, None, None, None),
            paths=paths,
            classes=tuple(classes),
        )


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
        Also return per-path detail (costs memory on large problems). An
        equilibrium method has no single path per OD pair and rejects it.
    path_attributes : sequence of str
        Link columns (such as ``"time_min"`` or ``"length_km"``) to sum
        along each path, as extra ``paths`` columns of the same name; see
        :func:`~transport_flow_model.sum_link_attributes`. Needs
        ``include_paths``.
    background : AssignmentResult, optional
        A previous result whose link flows are already on the network (for
        example trips of another kind assigned first). They take up
        capacity, and are returned separately from the flow assigned now;
        see below. ``"sequential"`` only.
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
          ``threads``, ``progress``, ``path_ids``.
        - ``"msa"``: ``max_iterations``, ``target_gap``, ``time_limit_s``,
          ``cost_function``, ``distance_cost``, ``directed``.

        An option the chosen method does not declare raises
        :class:`TypeError`.

    Flow already on the links before this assignment, given as a
    ``background_flow`` link column (or, as before, a ``flow`` column) or
    as ``background``, counts as capacity taken: capacity-constrained
    assignment only loads what fits in the rest. ``link_flows`` then holds
    ``background_flow``, ``assigned_flow`` (this assignment's) and ``flow``
    (their sum); without background flow it holds ``flow`` only. Only
    ``"sequential"`` takes background flow.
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
    if classes:
        check_classes(demand.to_table().column_names, classes)
        shares = class_shares(demand.to_table(), classes)
        demand = Demand(pair_totals(demand.to_table(), classes))
    background_flow = _background_flow(network, background)
    run_network = network
    if background_flow is not None:
        if method != "sequential":
            raise NotImplementedError(
                f"background flow is only supported by the sequential method, not {method!r}"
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
    wall_time_s = time.perf_counter() - start
    return AssignmentResult(
        link_flows=output["link_flows"],
        skims=output["skims"],
        unassigned=output["unassigned"],
        paths=output.get("paths"),
        gap_history=tuple(output.get("gap_history", ())),
        classes=tuple(classes),
        rounds=output.get("rounds"),
        report=output.get("report", {}),
        provenance=_provenance(
            method,
            options,
            output.get("iterations", 0),
            output.get("relative_gap"),
            wall_time_s,
            seed,
        ),
    )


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
    path_ids: str = "id",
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

    ``path_ids="index"`` writes paths as ``edge_index_path``, lists of link
    positions in network link order, instead of ``edge_path`` lists of link
    ids: about a quarter the size, and cheap to split into one row per link.
    """
    if path_ids not in ("id", "index"):
        raise ValueError(f'path_ids must be "id" or "index", got {path_ids!r}')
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
        index_paths=path_ids == "index",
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
        "rounds": _rounds_table(report["rounds"]),
        "report": {key: value for key, value in report.items() if key != "rounds"},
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
    return pa.table(
        {
            column: pa.array(
                [stats[column] for stats in rounds],
                type=pa.float64()
                if column in ("flow_pending", "flow_loaded", "seconds")
                else pa.int64(),
            )
            for column in ROUND_COLUMNS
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
    directed: bool = False,
    max_iterations: int = 5,
    vehicle_type: str = "car",
) -> dict:
    """Iteratively load remaining demand with legacy capacity penalties.

    Each round assigns all remaining OD demand without capacity constraints, then
    scales each OD flow by the tightest remaining-capacity ratio along its path.
    Near-saturated links are penalized before costs and routes are recalculated for
    the residual demand. Links need the legacy speed (mph) and length fields (miles).

    Citation:
    Li, Y., Pant, R., Russell, T., Thomas, F., Hall, J. W., Oldham, P., ... & Young, P. J.
    (2026). Stress-testing road network resilience using counterfactual flood events
    (1953 - 2024) in Great Britain. Transportation Research Part D: Transport and Environment,
    155, 105292.
    """
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be a positive integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if vehicle_type not in LEGACY_VALUE_OF_TIME:
        supported = ", ".join(LEGACY_VALUE_OF_TIME)
        raise ValueError(f"vehicle_type must be one of: {supported}")

    links = network.to_table()
    od = demand.to_table()
    origin_ids = od["origin_id"].to_pylist()
    destination_ids = od["destination_id"].to_pylist()
    demand_values = pc.cast(od["value"], pa.float64()).to_numpy(zero_copy_only=False)

    # Combine duplicate OD rows so each pair has one remaining-demand balance.
    total_by_pair: dict[tuple[Any, Any], float] = {}
    for origin, destination, value in zip(origin_ids, destination_ids, demand_values):
        pair = (origin, destination)
        total_by_pair[pair] = total_by_pair.get(pair, 0.0) + float(value)
    remaining_by_pair = total_by_pair.copy()

    # Carry any existing link loads forward and align capacities to link order.
    if "flow" in links.column_names:
        cumulative_flows = pc.fill_null(
            pc.cast(links["flow"], pa.float64()), 0.0
        ).to_numpy(zero_copy_only=False)
    else:
        cumulative_flows = np.zeros(links.num_rows, dtype="float64")

    if capacity_constrained and "capacity" in links.column_names:
        capacities = pc.fill_null(
            pc.cast(links["capacity"], pa.float64()), np.inf
        ).to_numpy(zero_copy_only=False)
        capacities = np.where(
            np.isfinite(capacities), np.maximum(capacities, 0.0), np.inf
        )
    else:
        capacities = np.full(links.num_rows, np.inf, dtype="float64")
    edge_positions = {
        edge_id: index for index, edge_id in enumerate(links["edge_id"].to_pylist())
    }

    assigned_by_pair: dict[tuple[Any, Any], float] = {}
    skim_totals: dict[tuple[Any, Any], list[float]] = {}
    path_tables = []
    unreachable_pairs: set[tuple[Any, Any]] = set()
    iterations_run = 0

    for _ in range(max_iterations):
        # Route only demand that still has a feasible destination.
        batch_pairs = [
            pair
            for pair, flow in remaining_by_pair.items()
            if flow > LEGACY_CAPACITY_EPSILON and pair not in unreachable_pairs
        ]
        if not batch_pairs:
            break

        batch = pa.table(
            {
                "origin_id": pa.array(
                    [pair[0] for pair in batch_pairs], type=od["origin_id"].type
                ),
                "destination_id": pa.array(
                    [pair[1] for pair in batch_pairs],
                    type=od["destination_id"].type,
                ),
                "flow": pa.array(
                    [remaining_by_pair[pair] for pair in batch_pairs],
                    type=pa.float64(),
                ),
            }
        )

        costs = _legacy_congestion_costs(links, cumulative_flows, vehicle_type)
        remaining_capacity = np.maximum(capacities - cumulative_flows, 0.0)
        finite_capacity = np.isfinite(capacities)
        utilization_remaining = np.ones(links.num_rows, dtype="float64")
        np.divide(
            remaining_capacity,
            capacities,
            out=utilization_remaining,
            where=finite_capacity & (capacities > 0.0),
        )
        saturated_edges = finite_capacity & (
            (remaining_capacity < 1.0) | (utilization_remaining < 0.01)
        )
        # Make nearly exhausted links unattractive in the next shortest-path search.
        costs[saturated_edges] = LEGACY_SATURATED_EDGE_PENALTY
        if "cost" in links.column_names:
            working_links = links.set_column(
                links.column_names.index("cost"),
                "cost",
                pa.array(costs, type=pa.float64()),
            )
        else:
            working_links = links.append_column(
                "cost", pa.array(costs, type=pa.float64())
            )
        if "flow" in working_links.column_names:
            working_links = working_links.set_column(
                working_links.column_names.index("flow"),
                "flow",
                pa.array(cumulative_flows, type=pa.float64()),
            )
        else:
            working_links = working_links.append_column(
                "flow", pa.array(cumulative_flows, type=pa.float64())
            )

        # First find the best routes without capacity limits; scale them below.
        allocation = core.allocate(
            working_links,
            batch,
            capacity_constrained=False,
            directed=directed,
        )
        iterations_run += 1

        allocated = allocation["od_flows"]
        for origin, destination in zip(
            allocation["unassigned_od"]["origin_id"].to_pylist(),
            allocation["unassigned_od"]["destination_id"].to_pylist(),
        ):
            unreachable_pairs.add((origin, destination))

        proposed_by_edge = np.zeros(links.num_rows, dtype="float64")
        # The ratio denominator is total proposed flow across all OD pairs per edge.
        for edge_path, flow in zip(
            allocated["edge_path"].to_pylist(), allocated["flow"].to_pylist()
        ):
            for edge_id in edge_path:
                proposed_by_edge[edge_positions[edge_id]] += float(flow)

        accepted_by_edge = np.zeros(links.num_rows, dtype="float64")
        accepted_flows = []
        accepted_rows = []
        for row_index, (origin, destination, flow, edge_path, cost) in enumerate(
            zip(
                allocated["origin_id"].to_pylist(),
                allocated["destination_id"].to_pylist(),
                allocated["flow"].to_pylist(),
                allocated["edge_path"].to_pylist(),
                allocated["cost"].to_pylist(),
            )
        ):
            flow = float(flow)
            adjustment_ratio = 1.0
            if capacity_constrained:
                # An OD path is limited by its most constrained edge.
                for edge_id in edge_path:
                    edge_index = edge_positions[edge_id]
                    proposed = proposed_by_edge[edge_index]
                    if proposed > LEGACY_CAPACITY_EPSILON:
                        edge_ratio = min(remaining_capacity[edge_index] / proposed, 1.0)
                        adjustment_ratio = min(adjustment_ratio, max(edge_ratio, 0.0))

            accepted_flow = flow * adjustment_ratio
            if accepted_flow <= LEGACY_CAPACITY_EPSILON:
                continue

            pair = (origin, destination)
            assigned_by_pair[pair] = assigned_by_pair.get(pair, 0.0) + accepted_flow
            remaining_by_pair[pair] = max(remaining_by_pair[pair] - accepted_flow, 0.0)
            totals = skim_totals.setdefault(pair, [0.0, 0.0])
            totals[0] += accepted_flow
            totals[1] += accepted_flow * float(cost)
            accepted_flows.append(accepted_flow)
            accepted_rows.append(row_index)
            for edge_id in edge_path:
                accepted_by_edge[edge_positions[edge_id]] += accepted_flow

        # Keep path-level output consistent with the capacity-adjusted flow.
        if include_paths and accepted_rows:
            accepted_paths = allocated.take(pa.array(accepted_rows, type=pa.int64()))
            accepted_paths = accepted_paths.set_column(
                accepted_paths.column_names.index("flow"),
                "flow",
                pa.array(accepted_flows, type=pa.float64()),
            )
            path_tables.append(accepted_paths.select(list(PATH_COLUMNS)))

        if accepted_by_edge.sum() <= LEGACY_CAPACITY_EPSILON:
            break

        # Recompute costs and routes next round using these accepted loads.
        cumulative_flows += accepted_by_edge

    # Any demand left after the iteration limit or capacity allocation is unassigned.
    unassigned_pairs = [
        (pair, flow)
        for pair, flow in remaining_by_pair.items()
        if flow > LEGACY_CAPACITY_EPSILON
    ]
    unassigned = pa.table(
        {
            "origin_id": pa.array(
                [pair[0] for pair, _ in unassigned_pairs],
                type=od["origin_id"].type,
            ),
            "destination_id": pa.array(
                [pair[1] for pair, _ in unassigned_pairs],
                type=od["destination_id"].type,
            ),
            "value": pa.array(
                [flow for _, flow in unassigned_pairs], type=pa.float64()
            ),
        }
    )
    unassigned = as_float64(unassigned, columns=("value",))

    skim_pairs = list(skim_totals)
    skims = pa.table(
        {
            "origin_id": pa.array(
                [pair[0] for pair in skim_pairs], type=od["origin_id"].type
            ),
            "destination_id": pa.array(
                [pair[1] for pair in skim_pairs],
                type=od["destination_id"].type,
            ),
            "cost": pa.array(
                [skim_totals[pair][1] / skim_totals[pair][0] for pair in skim_pairs],
                type=pa.float64(),
            ),
        }
    )
    skims = as_float64(skims, columns=("cost",))

    if path_tables:
        paths = as_float64(pa.concat_tables(path_tables))
    else:
        paths = pa.table(
            {
                "origin_id": pa.array([], type=od["origin_id"].type),
                "destination_id": pa.array([], type=od["destination_id"].type),
                "flow": pa.array([], type=pa.float64()),
                "edge_path": pa.array([], type=pa.list_(links["edge_id"].type)),
                "cost": pa.array([], type=pa.float64()),
            }
        )

    final_network_flows = pa.table(
        {
            "edge_id": links["edge_id"],
            "flow": pa.array(cumulative_flows, type=pa.float64()),
        }
    )
    return {
        "link_flows": link_flows_table(links, final_network_flows),
        "skims": skims,
        "unassigned": unassigned,
        "paths": paths if include_paths else None,
        "iterations": iterations_run,
        "relative_gap": None,
    }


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


class _MSAContext:
    """Inputs of an MSA run, parsed once and reused by every iteration.

    Holds the link table, a :class:`~transport_flow_model.core.PreparedNetwork`
    built from it, the OD table in the column layout ``core.allocate``
    wants, and the cost function. :meth:`aon` is one all-or-nothing load at
    a given set of link costs.
    """

    __slots__ = ("cost_function", "directed", "links", "od", "prepared", "unassigned")

    def __init__(
        self,
        network: Network,
        demand: Demand,
        *,
        cost_function: CostFunction | None = None,
        distance_cost: float = 0.0,
        directed: bool = True,
    ):
        self.links = network.to_table()
        self.prepared = core.prepare(self.links)
        self.od = (
            demand.to_table()
            .select(["origin_id", "destination_id", "value"])
            .rename_columns(["origin_id", "destination_id", "flow"])
        )
        self.cost_function = cost_function or BPR.from_network(
            network, distance_cost=distance_cost
        )
        self.directed = directed
        #: Demand that no path can carry; set by the first :meth:`aon` call.
        self.unassigned: pa.Table | None = None

    def aon(self, costs: np.ndarray) -> np.ndarray:
        """All-or-nothing link loads at ``costs``, in network link order.

        Records ``unassigned`` from the first call only: reachability
        depends on the topology, not on the costs, so it never changes.
        """
        self.prepared.set_costs(costs)
        result = self.prepared.allocate(
            self.od, capacity_constrained=False, directed=self.directed
        )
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
    cost_function: CostFunction | None = None,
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
            cost_function=cost_function,
            distance_cost=distance_cost,
            directed=directed,
        )
    start = time.perf_counter()
    travel_time = context.cost_function.travel_time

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
    cost_function: CostFunction | None = None,
    distance_cost: float = 0.0,
    directed: bool = True,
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
    cost_function : CostFunction, optional
        Volume-delay function; defaults to
        :meth:`~transport_flow_model.BPR.from_network`.
    distance_cost : float
        Generalized-cost weight on the ``length`` attribute, passed to that
        default and unused when ``cost_function`` is given.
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

    ``paths`` is always ``None``. An equilibrium is an average of many
    all-or-nothing solutions and has no single path per OD pair, so
    ``include_paths=True`` raises :class:`NotImplementedError` rather than
    returning the last pass's paths, which would be a different (and much
    worse) solution than the flows beside them.
    """
    if include_paths:
        raise NotImplementedError(
            "msa does not produce per-OD paths; an equilibrium has no single "
            "path per OD pair (issues/m0-13)"
        )
    context = _MSAContext(
        network,
        demand,
        cost_function=cost_function,
        distance_cost=distance_cost,
        directed=directed,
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

    flows = iterate.flows
    assert context.unassigned is not None  # set by the first all-or-nothing pass
    return {
        "link_flows": link_flows_table(
            context.links,
            pa.table(
                {
                    "edge_id": context.links["edge_id"],
                    "flow": pa.array(flows, type=pa.float64()),
                }
            ),
        ),
        "skims": context.skims(context.cost_function.travel_time(flows)),
        "unassigned": context.unassigned,
        "paths": None,
        "gap_history": tuple(gap_history),
        "iterations": iterate.k,
        "relative_gap": iterate.gap,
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
        "provenance.relative_gap and gap_history record what was reached."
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


def _skims_from_paths(paths: pa.Table) -> pa.Table:
    """Flow-weighted mean path cost per OD pair."""
    if paths.num_rows == 0:
        return _empty_skims(paths)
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


def _empty_skims(like: pa.Table | None = None) -> pa.Table:
    id_type = like["origin_id"].type if like is not None else pa.int64()
    return pa.table(
        {
            "origin_id": pa.array([], type=id_type),
            "destination_id": pa.array([], type=id_type),
            "cost": pa.array([], type=pa.float64()),
        }
    )


def _empty_unassigned() -> pa.Table:
    return pa.table(
        {
            "origin_id": pa.array([], type=pa.int64()),
            "destination_id": pa.array([], type=pa.int64()),
            "value": pa.array([], type=pa.float64()),
            "reason": pa.array([], type=pa.string()),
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
        options=dict(options),
        iterations=iterations,
        relative_gap=relative_gap,
        wall_time_s=wall_time_s,
        seed=seed,
        package_version=_package_version(),
        core_version=core.version(),
    )


def _package_version() -> str:
    from transport_flow_model import __version__

    return __version__
