"""Disruption by reassignment: re-running a congested baseline's method for
the trips a scenario affects, with everyone else's flow as background.

With ``disrupt(..., reroute="reassign")``, the trips whose baseline paths
use a removed link are assigned again by the baseline's own method
(``"congestion"`` or ``"msa"``) and options, on the network without the
removed links, on top of the unaffected flow. Detours therefore congest the
links they move onto, and the unaffected trips pay for that: their extra
cost is the *spillover* loss.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from transport_flow_model import core
from transport_flow_model.cost_models import Li2026GB, LinkCostModel, as_cost_model
from transport_flow_model.costs import BPR, CostFunction
from transport_flow_model.demand import Demand
from transport_flow_model.network import Network
from transport_flow_model.paths import (
    INDEX_PATH,
    LinkPathIndex,
    path_column,
    sum_link_attributes,
)

#: Cost of a removed link while reassigning: no route takes it while another
#: exists, and pairs with no other route are isolated beforehand.
REMOVED_LINK_COST = 1.0e18

#: Methods ``reroute="reassign"`` can re-run.
REASSIGN_METHODS = ("congestion", "msa")

#: Columns of the per-pair spillover table.
SPILLOVER_COLUMNS = (
    "origin_id",
    "destination_id",
    "flow",
    "initial_cost",
    "disrupted_cost",
    "spillover_loss",
)


@dataclass(frozen=True)
class _WithoutLinks:
    """A cost model, and cost function, with some links priced out."""

    model: LinkCostModel
    function: CostFunction | None
    removed: np.ndarray

    def cost(self, x: Any) -> np.ndarray:
        return np.where(self.removed, REMOVED_LINK_COST, self.model.cost(x))

    def time(self, x: Any) -> np.ndarray:
        return self.model.time(x)

    def travel_time(self, x: Any) -> np.ndarray:
        return self.cost(x)

    def integral(self, x: Any) -> np.ndarray:
        if self.function is None:
            raise NotImplementedError("this cost model has no integral")
        x = np.asarray(x, dtype="float64")
        return np.where(self.removed, REMOVED_LINK_COST * x, self.function.integral(x))

    def derivative(self, x: Any) -> np.ndarray:
        if self.function is None:
            raise NotImplementedError("this cost model has no derivative")
        return np.where(self.removed, 0.0, self.function.derivative(x))


@dataclass
class Reassigner:
    """What a run of reassigned scenarios shares: the baseline, its method
    and options, and the index of which paths use each link."""

    network: Network
    links: pa.Table
    base_paths: pa.Table
    method: str
    options: Mapping[str, Any]
    directed: bool

    def __post_init__(self) -> None:
        if self.method not in REASSIGN_METHODS:
            raise ValueError(
                'reroute="reassign" re-runs the baseline\'s method, which must be one '
                f"of {', '.join(REASSIGN_METHODS)}, not {self.method!r}"
            )
        self.index = LinkPathIndex(self.base_paths, self.links)
        self.edge_ids = self.links["edge_id"].combine_chunks()
        self.base_flow = np.asarray(
            pc.fill_null(pc.cast(self.links["flow"], pa.float64()), 0.0).to_numpy(
                zero_copy_only=False
            ),
            dtype="float64",
        )
        self.model, self.function, self.options = _method_cost_model(
            self.network, self.method, self.options
        )
        self.positions = self._path_positions(self.base_paths)

    def _path_positions(self, paths: pa.Table) -> tuple[np.ndarray, np.ndarray]:
        """Link position and path row of every link of every path."""
        column = path_column(paths)
        lists = paths[column].combine_chunks()
        flat = pc.list_flatten(lists)
        if column == INDEX_PATH:
            positions = np.asarray(flat, dtype=np.int64)
        else:
            positions = np.asarray(
                pc.index_in(flat, value_set=self.edge_ids), dtype=np.int64
            )
        rows = np.asarray(pc.list_parent_indices(lists), dtype=np.int64)
        return positions, rows

    def evaluate(self, removed: Sequence[Any]) -> dict[str, Any]:
        """Reassign the trips that used ``removed`` links; return the
        scenario's tables as :class:`ScenarioResult` fields."""
        removed_mask = (
            np.asarray(
                pc.is_in(
                    self.edge_ids, value_set=pa.array(list(removed), self.edge_ids.type)
                ),
                dtype=bool,
            )
            if removed
            else np.zeros(self.links.num_rows, dtype=bool)
        )
        rows = self.index.rows([link for link in removed])
        affected_mask = np.zeros(self.base_paths.num_rows, dtype=bool)
        affected_mask[rows] = True
        affected = self.base_paths.filter(pa.array(affected_mask))
        unaffected = self.base_paths.filter(pa.array(~affected_mask))

        # Background: the baseline flow less the affected trips' flow.
        positions, path_rows = self.positions
        path_flows = np.asarray(
            pc.cast(self.base_paths["flow"], pa.float64()), dtype="float64"
        )
        on_affected = affected_mask[path_rows]
        affected_link_flow = np.bincount(
            positions[on_affected],
            weights=path_flows[path_rows[on_affected]],
            minlength=self.links.num_rows,
        )
        background = np.maximum(self.base_flow - affected_link_flow, 0.0)

        demand = _pair_flows(affected)
        reachable, unreachable = self._split_reachable(demand, removed_mask)
        isolated = [
            unreachable.append_column(
                "reason", pa.array(["no_path"] * unreachable.num_rows, pa.string())
            )
        ]

        table = self.network.to_table()
        table = table.drop_columns(
            [name for name in ("flow", "background_flow") if name in table.column_names]
        ).append_column("background_flow", pa.array(background, pa.float64()))
        if "capacity" in table.column_names:
            # A capacity-constrained loader must not use removed links either.
            capacity = pc.cast(table["capacity"], pa.float64())
            table = table.set_column(
                table.column_names.index("capacity"),
                "capacity",
                pc.if_else(pa.array(removed_mask), 0.0, capacity),
            )
        model = _WithoutLinks(self.model, self.function, removed_mask)
        options = dict(self.options)
        options["cost_model" if self.method == "congestion" else "cost_function"] = (
            model
        )
        if path_column(self.base_paths) == INDEX_PATH:
            options["path_ids"] = "index"

        from transport_flow_model.assignment import assign

        if reachable.num_rows:
            result = assign(
                Network(table),
                Demand(
                    reachable.rename_columns(["origin_id", "destination_id", "value"])
                ),
                self.method,
                include_paths=True,
                **options,
            )
            rerouted = result.paths
            link_flows = result.link_flows
            if result.unassigned.num_rows:
                isolated.append(
                    result.unassigned.rename_columns(
                        ["origin_id", "destination_id", "flow", "reason"]
                    )
                )
        else:
            rerouted = self.base_paths.slice(0, 0)
            link_flows = _background_only(table, background, model)

        losses = _losses(rerouted, self.base_paths)
        spillover = _spillover(unaffected, link_flows)
        isolated_table = pa.concat_tables(
            [t.cast(isolated[0].schema) for t in isolated if t.num_rows]
            or [isolated[0]]
        ).rename_columns(["origin_id", "destination_id", "value", "reason"])
        return {
            "rerouted": rerouted,
            "isolated": isolated_table,
            "link_flows": link_flows,
            "losses": losses,
            "spillover": spillover,
        }

    def _split_reachable(
        self, demand: pa.Table, removed: np.ndarray
    ) -> tuple[pa.Table, pa.Table]:
        """Affected pairs that can still reach their destination, and the
        others (with their flow)."""
        if demand.num_rows == 0:
            return demand, demand
        remaining = self.links.drop_columns(
            [
                name
                for name in ("flow", "background_flow")
                if name in self.links.column_names
            ]
        ).filter(pa.array(~removed))
        costs = core.skim(
            remaining,
            demand.select(["origin_id", "destination_id"]),
            directed=self.directed,
        )
        reachable = pc.is_valid(costs["cost"])
        return demand.filter(reachable), demand.filter(pc.invert(reachable))


def _method_cost_model(
    network: Network, method: str, options: Mapping[str, Any]
) -> tuple[LinkCostModel, CostFunction | None, dict[str, Any]]:
    """The baseline method's cost model, and its options with the defaults
    the method would have applied made explicit (as a cost model is about
    to be passed in their place)."""
    options = {
        key: value
        for key, value in options.items()
        if key not in ("capacity_constrained",) or method == "congestion"
    }
    if method == "msa":
        function = options.pop("cost_function", None) or BPR.from_network(
            network, distance_cost=options.get("distance_cost", 0.0)
        )
        return as_cost_model(function), function, options
    model = options.pop("cost_model", None)
    if model is None:
        # The Li et al. (2026) model, with the defaults it applies when it
        # builds its own cost model.
        model = Li2026GB.from_network(
            network, vehicle_type=options.pop("vehicle_type", "car")
        )
        rounds = options.pop("max_rounds", None) or options.pop("max_iterations", None)
        options["max_rounds"] = rounds or 5
        options.setdefault("saturation_share", 0.01)
        options.setdefault("saturation_flow", 1.0)
    function = model if isinstance(model, CostFunction) else None
    return as_cost_model(model), function, options


def _pair_flows(paths: pa.Table) -> pa.Table:
    """Flow per OD pair."""
    grouped = paths.group_by(
        ["origin_id", "destination_id"], use_threads=False
    ).aggregate([("flow", "sum")])
    return pa.table(
        {
            "origin_id": grouped["origin_id"],
            "destination_id": grouped["destination_id"],
            "flow": pc.cast(grouped["flow_sum"], pa.float64()),
        }
    )


def _mean_by_pair(paths: pa.Table, value: pa.Array | pa.ChunkedArray) -> pa.Table:
    """Flow and flow-weighted mean of ``value`` per OD pair."""
    flow = pc.cast(paths["flow"], pa.float64())
    grouped = (
        pa.table(
            {
                "origin_id": paths["origin_id"],
                "destination_id": paths["destination_id"],
                "flow": flow,
                "weighted": pc.multiply(flow, pc.cast(value, pa.float64())),
            }
        )
        .group_by(["origin_id", "destination_id"], use_threads=False)
        .aggregate([("flow", "sum"), ("weighted", "sum")])
    )
    return pa.table(
        {
            "origin_id": grouped["origin_id"],
            "destination_id": grouped["destination_id"],
            "flow": grouped["flow_sum"],
            "mean": pc.divide(grouped["weighted_sum"], grouped["flow_sum"]),
        }
    )


def _losses(rerouted: pa.Table, base_paths: pa.Table) -> pa.Table:
    """Per rerouted pair: its flow, mean baseline cost over all its baseline
    paths, mean cost of its new paths, and flow times the difference."""
    new = _mean_by_pair(rerouted, rerouted["cost"]).rename_columns(
        ["origin_id", "destination_id", "flow", "disrupted_cost"]
    )
    base = (
        _mean_by_pair(base_paths, base_paths["cost"])
        .select(["origin_id", "destination_id", "mean"])
        .rename_columns(["origin_id", "destination_id", "initial_cost"])
    )
    joined = new.join(base, ["origin_id", "destination_id"]).sort_by(
        [("origin_id", "ascending"), ("destination_id", "ascending")]
    )
    loss = pc.multiply(
        joined["flow"], pc.subtract(joined["disrupted_cost"], joined["initial_cost"])
    )
    return pa.table(
        {
            "origin_id": joined["origin_id"],
            "destination_id": joined["destination_id"],
            "flow": joined["flow"],
            "initial_cost": joined["initial_cost"],
            "disrupted_cost": joined["disrupted_cost"],
            "rerouting_loss": loss,
        }
    )


def _spillover(unaffected: pa.Table, link_flows: pa.Table) -> pa.Table:
    """Per unaffected pair whose cost changed: its flow, mean baseline and
    scenario cost of its (unchanged) paths, and its extra cost in total."""
    if unaffected.num_rows == 0:
        return _empty_spillover(unaffected)
    priced = sum_link_attributes(
        unaffected.drop_columns(["cost"]).append_column("_old", unaffected["cost"]),
        link_flows.select(["edge_id", "congested_cost"]),
        ["congested_cost"],
    )
    old = _mean_by_pair(priced, priced["_old"])
    new = _mean_by_pair(priced, priced["congested_cost"])
    joined = old.join(
        new.select(["origin_id", "destination_id", "mean"]).rename_columns(
            ["origin_id", "destination_id", "new"]
        ),
        ["origin_id", "destination_id"],
    )
    change = pc.subtract(joined["new"], joined["mean"])
    keep = pc.greater(pc.abs(change), 1e-12)
    joined = joined.filter(keep).sort_by(
        [("origin_id", "ascending"), ("destination_id", "ascending")]
    )
    return pa.table(
        {
            "origin_id": joined["origin_id"],
            "destination_id": joined["destination_id"],
            "flow": joined["flow"],
            "initial_cost": joined["mean"],
            "disrupted_cost": joined["new"],
            "spillover_loss": pc.multiply(
                joined["flow"], pc.subtract(joined["new"], joined["mean"])
            ),
        }
    )


def _empty_spillover(like: pa.Table) -> pa.Table:
    return pa.table(
        {
            "origin_id": pa.array([], like.schema.field("origin_id").type),
            "destination_id": pa.array([], like.schema.field("destination_id").type),
            **{name: pa.array([], pa.float64()) for name in SPILLOVER_COLUMNS[2:]},
        }
    )


def _background_only(
    table: pa.Table, background: np.ndarray, model: _WithoutLinks
) -> pa.Table:
    """Link flows when nothing could be reassigned: the background alone."""
    cost = model.model.cost(background)
    return (
        table.drop_columns(["background_flow"])
        .append_column("flow", pa.array(background, pa.float64()))
        .append_column(
            "congested_cost", pa.array(np.asarray(cost, dtype="float64"), pa.float64())
        )
    )
