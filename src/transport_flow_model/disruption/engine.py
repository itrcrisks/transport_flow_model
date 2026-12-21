"""Shared machinery of :func:`disrupt` and :func:`sweep`: preparing the
baseline, running the Rust disruption engine, and shaping its tables."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from transport_flow_model import core
from transport_flow_model.assignment import (
    AssignmentResult,
    as_float64,
    link_flows_table,
)
from transport_flow_model.classes import class_shares, split_by_class
from transport_flow_model.disruption.results import (
    ScenarioResult,
)
from transport_flow_model.disruption.scenarios import Scenario
from transport_flow_model.network import Network
from transport_flow_model.paths import (
    INDEX_PATH,
    merge_paths,
    path_column,
    path_columns,
    paths_to_ids,
    paths_to_index,
    sum_link_attributes,
)
from transport_flow_model.schemas import LOSS_COLUMNS, UNASSIGNED_COLUMNS


@dataclass
class _EngineRun:
    """One run of the Rust disruption engine over a list of scenarios."""

    links: pa.Table
    core_scenarios: list[dict[str, Any]]
    summary: Mapping[str, Any]
    details: list[ScenarioResult] | None


@dataclass
class _Engine:
    """The Rust disruption engine prepared for one baseline: the links,
    baseline paths, measures and settings are parsed once, and :meth:`run`
    evaluates any list of scenarios against them (in parallel)."""

    links: pa.Table
    prepared: core.PreparedDisruption
    measures: Sequence[str]
    measure_values: list[np.ndarray]
    settings: dict[str, Any]
    detail: str | None
    base_flow: np.ndarray

    def run(self, scenarios: Sequence[Scenario]) -> _EngineRun:
        core_scenarios = [
            _sweep_scenario(scenario, self.links, self.measures, self.measure_values)
            for scenario in scenarios
        ]
        result = self.prepared.sweep(
            core_scenarios,
            measures=self.measure_values,
            detail=self.detail is not None,
            detail_paths=self.detail == "full",
            **self.settings,
        )
        details = None
        if self.detail is not None:
            link_ids = self.links["link_id"]
            details = [
                _result_from_tables(
                    scenario,
                    core_scenario,
                    tables,
                    self.links,
                    link_ids,
                    self.base_flow,
                    measures=self.measures,
                    paths=self.detail == "full",
                )
                for scenario, core_scenario, tables in zip(
                    scenarios, core_scenarios, result["details"]
                )
            ]
        return _EngineRun(self.links, core_scenarios, result["summary"], details)


def _prepare_engine(
    links: pa.Table,
    base_paths: pa.Table,
    *,
    measures: Sequence[str],
    capacity_constrained: bool,
    directed: bool,
    reroute_changed: bool,
    skip_unaffected: bool,
    detail: str | None,
    threads: int | None,
    tie_seed: int | None = None,
    affected_baseline: bool = False,
) -> _Engine:
    """The Rust engine for ``base_paths`` on ``links``: the one place
    fixed-cost rerouting is computed (for :func:`disrupt`, :func:`sweep`
    and :func:`sweep_iter`)."""
    if "cost" in measures:
        raise ValueError(
            "cost is not a measure: its loss is already reported as rerouting_loss"
        )
    missing = [name for name in measures if name not in links.column_names]
    if missing:
        raise ValueError(f"measures not in the network's link attributes: {missing}")
    measure_values = [
        np.asarray(
            pc.fill_null(pc.cast(links[name], pa.float64()), 0.0).to_numpy(
                zero_copy_only=False
            ),
            dtype=float,
        )
        for name in measures
    ]
    return _Engine(
        links=links,
        prepared=core.prepare_disruption(links, base_paths),
        measures=tuple(measures),
        measure_values=measure_values,
        settings={
            "capacity_constrained": capacity_constrained,
            "directed": directed,
            "reroute_changed": reroute_changed,
            "skip_unaffected": skip_unaffected,
            "threads": threads,
            "tie_seed": tie_seed,
            "affected_baseline": affected_baseline,
        },
        detail=detail,
        base_flow=_base_flows(links),
    )


def _run_engine(
    links: pa.Table,
    base_paths: pa.Table,
    scenarios: Sequence[Scenario],
    **options: Any,
) -> _EngineRun:
    """Evaluate ``scenarios`` in one run of the engine (see
    :func:`_prepare_engine` for ``options``)."""
    return _prepare_engine(links, base_paths, **options).run(scenarios)


def _result_from_tables(
    scenario: Scenario,
    core_scenario: Mapping[str, Any],
    tables: Mapping[str, Any],
    links: pa.Table,
    link_ids: Any,
    base_flow: np.ndarray,
    *,
    measures: Sequence[str] = (),
    paths: bool = True,
) -> ScenarioResult:
    """A scenario's tables from the engine, in the package's result schemas.
    Without ``paths``, only the per-pair tables."""
    loss_columns = ("flow", "initial_cost", "disrupted_cost", "rerouting_loss")
    losses = as_float64(
        tables["losses"].select(list(LOSS_COLUMNS)), columns=loss_columns
    )
    flow = losses["flow"].to_numpy()
    # A scenario that was not evaluated has no rows, and no measure lists.
    initials = tables["measure_initial"] or [[]] * len(measures)
    disrupteds = tables["measure_disrupted"] or [[]] * len(measures)
    for name, initial, disrupted in zip(measures, initials, disrupteds):
        initial = np.asarray(initial, dtype="float64")
        disrupted = np.asarray(disrupted, dtype="float64")
        losses = losses.append_column(f"{name}_initial", pa.array(initial))
        losses = losses.append_column(f"{name}_disrupted", pa.array(disrupted))
        losses = losses.append_column(
            f"{name}_loss", pa.array(flow * (disrupted - initial))
        )
    isolated = as_float64(tables["isolated_od"].select(list(UNASSIGNED_COLUMNS)))
    if not paths:
        return ScenarioResult(
            scenario=scenario,
            rerouted=None,
            isolated=isolated,
            losses=losses,
            link_flow_changes=None,
        )
    positions = pa.array(tables["link_positions"], pa.int64())
    changes = pa.table(
        {
            "link_id": link_ids.take(positions),
            "link_index": positions,
            "flow_change": pa.array(tables["link_flow_changes"], pa.float64()),
        }
    )
    repriced = as_float64(tables["repriced"].select(path_columns(tables["repriced"])))
    repriced = repriced.append_column(
        "base_row", pa.array(tables["repriced_rows"], pa.int64())
    )
    return ScenarioResult(
        scenario=scenario,
        rerouted=as_float64(
            tables["rerouted_flows"].select(path_columns(tables["rerouted_flows"]))
        ),
        isolated=isolated,
        losses=losses,
        repriced=repriced,
        link_flow_changes=changes,
        _link_flows=lambda: _scenario_link_flows(links, core_scenario, changes),
        _base_flow=base_flow,
    )


def _scenario_link_flows(
    links: pa.Table, core_scenario: Mapping[str, Any], changes: pa.Table
) -> pa.Table:
    """The scenario's link table: changed costs, and the baseline flow plus
    the flow changes."""
    link_ids = links["link_id"].combine_chunks()
    table = links
    if core_scenario["cost_links"]:
        positions = pc.index_in(
            pa.array(core_scenario["cost_links"], link_ids.type), value_set=link_ids
        ).to_pylist()
        costs = _base_costs(links).copy()
        for position, value in zip(positions, core_scenario["cost_values"]):
            costs[position] = value
        column = pa.array(costs, pa.float64())
        if "cost" in table.column_names:
            table = table.set_column(table.column_names.index("cost"), "cost", column)
        else:
            table = table.append_column("cost", column)
    flows = np.asarray(
        pc.fill_null(pc.cast(links["flow"], pa.float64()), 0.0).to_numpy(
            zero_copy_only=False
        ),
        dtype="float64",
    ).copy()
    if changes.num_rows:
        positions = np.asarray(pc.index_in(changes["link_id"], value_set=link_ids))
        flows[positions] += changes["flow_change"].to_numpy()
    return table.set_column(
        table.column_names.index("flow"),
        "flow",
        pa.array(np.maximum(flows, 0.0), pa.float64()),
    )


def _attribute_overrides(
    core_scenario: Mapping[str, Any], measures: Sequence[str]
) -> dict[str, dict[Any, float]]:
    """A sweep scenario's measure changes, as link id to value per measure."""
    return {
        name: dict(zip(links, values))
        for name, links, values in zip(
            measures, core_scenario["measure_links"], core_scenario["measure_values"]
        )
        if links
    }


def _sweep_scenario(
    scenario: Scenario,
    links: pa.Table,
    measures: Sequence[str],
    measure_values: Sequence[np.ndarray],
) -> dict[str, Any]:
    """A scenario in the form ``core.PreparedDisruption.sweep`` takes."""
    allowed = {"cost", *measures}
    unsupported = [d for d in scenario.deltas if d.attribute not in allowed]
    if unsupported:
        raise NotImplementedError(
            f"Scenario {scenario.id!r} changes {unsupported[0].attribute!r}; "
            "scenarios can remove links and change their cost, or a measure "
            "named in sweep(measures=...)"
        )
    cost_only = dataclasses.replace(
        scenario, deltas=tuple(d for d in scenario.deltas if d.attribute == "cost")
    )
    removed, new_costs = _resolve_changes(cost_only, links)
    link_ids = links["link_id"]
    measure_links, measure_new = [], []
    for name, base_values in zip(measures, measure_values):
        deltas = [d for d in scenario.deltas if d.attribute == name]
        ids, values = [], []
        if deltas:
            try:
                delta_ids = pa.array([d.link_id for d in deltas], type=link_ids.type)
            except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Scenario {scenario.id!r}: link ids must match the network "
                    f"link_id type ({link_ids.type})"
                ) from error
            positions = pc.index_in(delta_ids, link_ids).to_pylist()
            for delta, position in zip(deltas, positions):
                if position is None:
                    continue
                ids.append(delta.link_id)
                values.append(
                    float(delta.value)
                    if delta.value is not None
                    else float(base_values[position]) * float(delta.scale)
                )
        measure_links.append(ids)
        measure_new.append(values)
    return {
        "failed": removed,
        "cost_links": _link_ids_at(links, new_costs),
        "cost_values": [new_costs[position] for position in sorted(new_costs)],
        "measure_links": measure_links,
        "measure_values": measure_new,
    }


def _pair_level_paths(
    base: AssignmentResult, links: pa.Table
) -> tuple[pa.Table, pa.Table | None, bool]:
    """The baseline paths as link positions, with one row per OD pair and
    path; for a baseline split into demand classes, each pair's class
    shares; and whether the baseline named links by id (so results are
    converted back)."""
    by_id = path_column(base.paths) != INDEX_PATH
    paths = paths_to_index(base.paths, links)
    if not base.classes:
        return paths, None, by_id
    shares = class_shares(paths, base.classes, value="flow")
    return merge_paths(paths, drop=base.classes), shares, by_id


def _paths_by_id(path_ids: str | None, baseline_by_id: bool) -> bool:
    """Whether results name links by id: as ``path_ids`` asks, or as the
    baseline did."""
    if path_ids is None:
        return baseline_by_id
    if path_ids not in ("id", "index"):
        raise ValueError(f'path_ids must be "id" or "index", got {path_ids!r}')
    return path_ids == "id"


def _with_path_ids(result: ScenarioResult, links: pa.Table) -> ScenarioResult:
    """``result`` with its paths naming links by id, as the baseline did."""
    if result.rerouted is None:
        return result
    return dataclasses.replace(
        result,
        rerouted=paths_to_ids(result.rerouted, links),
        repriced=(
            paths_to_ids(result.repriced, links)
            if result.repriced is not None
            else None
        ),
    )


def _base_flows(links: pa.Table) -> np.ndarray:
    """The baseline flow on each link, in link order (``float64``)."""
    return np.asarray(
        pc.fill_null(pc.cast(links["flow"], pa.float64()), 0.0).to_numpy(
            zero_copy_only=False
        ),
        dtype="float64",
    )


def _split_result(
    result: ScenarioResult, shares: pa.Table, classes: Sequence[str]
) -> ScenarioResult:
    """A scenario's rerouted, repriced, isolated and loss tables split by
    demand class, in proportion to each pair's baseline class shares."""
    additive = [
        name
        for name in result.losses.column_names
        if name == "flow" or name.endswith("_loss")
    ]
    changes = {
        "isolated": split_by_class(result.isolated, shares, classes, ["flow"]),
        "losses": split_by_class(result.losses, shares, classes, additive),
    }
    if result.rerouted is not None:
        changes["rerouted"] = split_by_class(result.rerouted, shares, classes, ["flow"])
    if result.repriced is not None:
        # Rows of the pair-level paths are not rows of the class-split ones.
        repriced = result.repriced.drop_columns(
            [name for name in ("base_row",) if name in result.repriced.column_names]
        )
        changes["repriced"] = split_by_class(repriced, shares, classes, ["flow"])
    if result.spillover is not None:
        changes["spillover"] = split_by_class(
            result.spillover, shares, classes, ["flow", "spillover_loss"]
        )
    return dataclasses.replace(result, **changes)


def _with_path_attributes(
    result: ScenarioResult,
    links: pa.Table,
    attributes: Sequence[str],
    overrides: Mapping[str, Mapping[Any, float]] | None = None,
) -> ScenarioResult:
    """``result`` with ``attributes`` summed along its rerouted and repriced
    paths, from the baseline links with a scenario's ``overrides``."""
    repriced = result.repriced
    return dataclasses.replace(
        result,
        rerouted=sum_link_attributes(
            result.rerouted, links, attributes, overrides=overrides
        ),
        repriced=(
            sum_link_attributes(repriced, links, attributes, overrides=overrides)
            if repriced is not None
            else None
        ),
    )


def _resolve_changes(
    scenario: Scenario, links: pa.Table
) -> tuple[list[Any], dict[int, float]]:
    """Removed link ids and new costs by link position in ``links``.

    Cost changes on link ids that are not in ``links`` are ignored, as are
    unknown removed links (by the core).
    """
    unsupported = [delta for delta in scenario.deltas if delta.attribute != "cost"]
    if unsupported:
        raise NotImplementedError(
            f"Scenario {scenario.id!r} has non-removal link deltas on "
            f"attributes other than cost (e.g. {unsupported[0]!r}); the v0 "
            "engine only supports link removal and cost changes (workplan ws4-01)"
        )
    removed = list(scenario.removed_links)
    deltas = [delta for delta in scenario.deltas if delta.is_cost_change]
    if not deltas:
        return removed, {}
    link_ids = links["link_id"]
    try:
        ids = pa.array([delta.link_id for delta in deltas], type=link_ids.type)
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError) as error:
        raise ValueError(
            f"Scenario {scenario.id!r}: link ids must match the network "
            f"link_id type ({link_ids.type})"
        ) from error
    positions = pc.index_in(ids, link_ids).to_pylist()
    base_costs = _base_costs(links)
    new_costs: dict[int, float] = {}
    for delta, position in zip(deltas, positions):
        if position is None:
            continue
        if delta.value is not None:
            new_costs[position] = float(delta.value)
        else:
            new_costs[position] = float(base_costs[position]) * float(delta.scale)
    return removed, new_costs


def _base_costs(links: pa.Table) -> np.ndarray:
    """Baseline link costs (the core's default of 1 if there is no column)."""
    if "cost" not in links.column_names:
        return np.ones(links.num_rows)
    return np.asarray(
        pc.cast(links["cost"], pa.float64()).to_numpy(zero_copy_only=False),
        dtype=float,
    )


def _with_costs(links: pa.Table, new_costs: Mapping[int, float]) -> pa.Table:
    """``links`` with the cost of the links at the given positions replaced."""
    if not new_costs:
        return links
    costs = _base_costs(links).copy()
    for position, cost in new_costs.items():
        costs[position] = cost
    column = pa.array(costs, type=pa.float64())
    if "cost" in links.column_names:
        return links.set_column(links.column_names.index("cost"), "cost", column)
    return links.append_column("cost", column)


def _link_ids_at(links: pa.Table, positions: Iterable[int]) -> list[Any]:
    return links["link_id"].take(pa.array(sorted(positions), pa.int64())).to_pylist()


def _links_with_base_flow(network: Network, base: AssignmentResult) -> pa.Table:
    """Network link table with the baseline's total ``flow`` attached
    (replacing any ``flow`` column of the network, which may hold only the
    background flow; ``background_flow`` is dropped, being part of it)."""
    links = network.to_table()
    if "background_flow" in links.column_names:
        links = links.drop_columns(["background_flow"])
    links = link_flows_table(links, base.link_flows.select(["link_id", "flow"]))
    if "congested_cost" in base.link_flows.column_names:
        # A congested baseline was priced at its congested link costs:
        # reroute at those, held fixed.
        positions = pc.index_in(
            links["link_id"], base.link_flows["link_id"].combine_chunks()
        )
        congested = pc.take(base.link_flows["congested_cost"], positions)
        base_cost = (
            pc.cast(links["cost"], pa.float64())
            if "cost" in links.column_names
            else pa.array(np.ones(links.num_rows))
        )
        cost = pc.coalesce(pc.cast(congested, pa.float64()), base_cost)
        if "cost" in links.column_names:
            links = links.set_column(links.column_names.index("cost"), "cost", cost)
        else:
            links = links.append_column("cost", cost)
    return links


def _hard_capacity(base: AssignmentResult, requested: bool | None) -> bool:
    """Whether rerouting treats link capacity as a hard limit: as asked, or
    as the baseline read it (``base.capacity``), a hard limit if unknown."""
    if requested is not None:
        return bool(requested)
    return base.capacity in ("hard", None)


def _directed(base: AssignmentResult, requested: bool | None) -> bool:
    """Whether rerouting treats links as one-way: as asked, or as the
    baseline was assigned, one-way if unknown."""
    if requested is not None:
        return bool(requested)
    return bool(base.method_options.get("directed", True))


def _affected_baseline(loss_baseline: str) -> bool:
    """Whether losses compare against only the affected baseline paths."""
    if loss_baseline not in ("pair", "affected"):
        raise ValueError(
            f'loss_baseline must be "pair" or "affected", got {loss_baseline!r}'
        )
    return loss_baseline == "affected"


def _tie_seed(base: AssignmentResult, requested: int | None) -> int | None:
    """The seed that breaks ties between equal-cost detours: as asked, or
    the baseline's."""
    if requested is not None:
        return requested
    return base.method_options.get("tie_seed")


def _reroute_changed(on_cost_change: str) -> bool:
    if on_cost_change not in ("keep", "reroute"):
        raise ValueError(
            f'on_cost_change must be "keep" or "reroute", got {on_cost_change!r}'
        )
    return on_cost_change == "reroute"


def _affects_flow(link_ids: pa.Array, flows: Any, removed: list[Any]) -> bool:
    """Whether any removed link carries baseline flow.

    Takes the link columns rather than the table so a scenario loop does not
    re-extract them for every scenario.
    """
    if not removed:
        return False
    mask = pc.is_in(link_ids, value_set=pa.array(removed, type=link_ids.type))
    affected = pc.sum(pc.filter(flows, mask)).as_py()
    return bool(affected and affected > 0)
