"""The ``"congestion"`` method: loading in rounds with congested link costs
recomputed between them."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from transport_flow_model import core
from transport_flow_model.assignment.results import (
    FLOW_EPSILON,
    LoadingReport,
    _skims_from_paths,
    as_float64,
    link_flows_table,
    reprice_paths,
    with_congested_costs,
)
from transport_flow_model.assignment.sequential import _log_round, _rounds_table
from transport_flow_model.cost_models import (
    PROHIBITIVE_COST,
    Li2026GB,
    LinkCostModel,
    as_cost_model,
)
from transport_flow_model.costs import CostFunction
from transport_flow_model.demand import Demand
from transport_flow_model.network import Network
from transport_flow_model.paths import (
    INDEX_PATH,
    merge_paths,
)
from transport_flow_model.schemas import (
    UNASSIGNED_COLUMNS,
    empty,
)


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
