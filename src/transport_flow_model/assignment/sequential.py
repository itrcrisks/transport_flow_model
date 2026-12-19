"""The ``"sequential"`` method: all-or-nothing loading, optionally in
rounds against residual capacity."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pyarrow as pa

from transport_flow_model import core
from transport_flow_model.assignment.results import (
    LoadingReport,
    _skims_from_paths,
    as_float64,
    link_flows_table,
)
from transport_flow_model.demand import Demand
from transport_flow_model.network import Network
from transport_flow_model.paths import (
    path_columns,
)

logger = logging.getLogger(__name__)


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
