"""Disruption scenarios: ``disrupt(network, scenarios, ...)``.

A :class:`Scenario` is a sparse set of link attribute deltas on fixed
topology (see workplan ws4-01). The v0 engine supports link removal
(``cost`` set to infinity) and finite link cost changes (an absolute
``value`` or a ``scale`` factor on ``cost``), alone or combined. Deltas on
other attributes (e.g. ``capacity``) are reserved for later engines and
raise :class:`NotImplementedError`.

How a scenario is evaluated against the baseline paths:

- flows whose baseline path uses a removed link are rerouted on the network
  without the removed links, using the scenario's (changed) link costs;
  demand that cannot be rerouted is isolated;
- flows whose path uses a link whose cost changed (and no removed link) keep
  their path by default and are reported in ``ScenarioResult.repriced``
  with their new path cost; with ``disrupt(..., reroute_changed=True)``
  they are rerouted as well;
- all other flows keep their baseline paths, even if a link elsewhere
  became cheaper.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from transport_flow_model import core
from transport_flow_model.assignment import (
    AssignmentResult,
    as_float64,
    assign,
    link_flows_table,
)
from transport_flow_model.classes import class_shares, collapse_classes, split_by_class
from transport_flow_model.demand import Demand
from transport_flow_model.network import Network
from transport_flow_model.paths import (
    INDEX_PATH,
    path_column,
    path_columns,
    sum_link_attributes,
)
from transport_flow_model.reassign import Reassigner

#: Columns of per-OD loss tables (``ScenarioResult.losses``).
LOSS_COLUMNS = (
    "origin_id",
    "destination_id",
    "flow",
    "initial_cost",
    "disrupted_cost",
    "rerouting_loss",
)


@dataclass(frozen=True)
class LinkDelta:
    """A change to one link attribute: an absolute ``value`` or a ``scale``
    factor (exactly one of the two).

    For ``attribute="cost"``, ``value=math.inf`` removes the link; any other
    ``value`` must be finite and non-negative and replaces the link cost; a
    ``scale`` must be finite and non-negative and multiplies the baseline
    link cost.
    """

    link_id: Any
    attribute: str = "cost"
    value: float | None = None
    scale: float | None = None

    def __post_init__(self):
        if (self.value is None) == (self.scale is None):
            raise ValueError("LinkDelta requires exactly one of value or scale")
        if self.attribute != "cost":
            return
        if self.value is not None:
            value = float(self.value)
            if math.isnan(value) or value < 0:
                raise ValueError(
                    f"LinkDelta cost value for link {self.link_id!r} must be "
                    f"non-negative (or math.inf to remove the link), got {self.value!r}"
                )
        else:
            scale = float(self.scale)
            if not math.isfinite(scale) or scale < 0:
                raise ValueError(
                    f"LinkDelta cost scale for link {self.link_id!r} must be "
                    f"finite and non-negative, got {self.scale!r}"
                )

    @property
    def is_removal(self) -> bool:
        """True if this delta removes the link (infinite cost)."""
        return (
            self.attribute == "cost"
            and self.value is not None
            and math.isinf(self.value)
        )

    @property
    def is_cost_change(self) -> bool:
        """True if this delta changes the link cost to a finite value."""
        return self.attribute == "cost" and not self.is_removal


@dataclass(frozen=True)
class Scenario:
    """A disruption scenario: sparse link attribute deltas plus metadata
    (e.g. hazard id, return period, probability)."""

    id: str
    deltas: tuple[LinkDelta, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        removed = set(self.removed_links)
        changed = set()
        for delta in self.deltas:
            if not delta.is_cost_change:
                continue
            if delta.link_id in removed:
                raise ValueError(
                    f"Scenario {self.id!r} both removes link {delta.link_id!r} "
                    "and changes its cost"
                )
            if delta.link_id in changed:
                raise ValueError(
                    f"Scenario {self.id!r} has more than one cost change for "
                    f"link {delta.link_id!r}"
                )
            changed.add(delta.link_id)

    @classmethod
    def remove_links(
        cls, id: str, link_ids: Iterable[Any], **metadata: Any
    ) -> Scenario:
        """A scenario that removes the given links from the network."""
        return cls(
            id=id,
            deltas=tuple(
                LinkDelta(link_id, "cost", value=math.inf) for link_id in link_ids
            ),
            metadata=metadata,
        )

    @classmethod
    def from_changes(
        cls,
        id: str,
        *,
        remove: Iterable[Any] = (),
        cost: Mapping[Any, float] | None = None,
        cost_scale: Mapping[Any, float] | None = None,
        **metadata: Any,
    ) -> Scenario:
        """A scenario that removes links and changes the cost of others.

        ``remove`` lists links to remove, ``cost`` maps link ids to a new
        (absolute) cost and ``cost_scale`` maps link ids to a factor on the
        baseline cost. A link may appear in only one of the three. Further
        keyword arguments are kept as scenario metadata.
        """
        deltas = [LinkDelta(link_id, "cost", value=math.inf) for link_id in remove]
        deltas += [
            LinkDelta(link_id, "cost", value=float(value))
            for link_id, value in (cost or {}).items()
        ]
        deltas += [
            LinkDelta(link_id, "cost", scale=float(scale))
            for link_id, scale in (cost_scale or {}).items()
        ]
        return cls(id=id, deltas=tuple(deltas), metadata=metadata)

    @property
    def removed_links(self) -> tuple[Any, ...]:
        """Links removed by this scenario."""
        return tuple(delta.link_id for delta in self.deltas if delta.is_removal)

    @property
    def changed_links(self) -> tuple[Any, ...]:
        """Links whose cost this scenario changes (but does not remove)."""
        return tuple(delta.link_id for delta in self.deltas if delta.is_cost_change)


@dataclass(frozen=True)
class ScenarioResult:
    """Result of one scenario (all tables are :class:`pyarrow.Table`).

    - ``rerouted``: new paths (``origin_id``, ``destination_id``, ``flow``,
      ``edge_path``, ``cost``) for flows whose baseline path used a removed
      link (and, with ``reroute_changed=True``, a link whose cost changed).
      ``cost`` uses the scenario's link costs.
    - ``isolated``: demand that could not be rerouted (``origin_id``,
      ``destination_id``, ``value``).
    - ``link_flows``: the scenario link table (with changed costs) and the
      resulting ``flow``: kept and repriced baseline flows plus rerouted
      flows.
    - ``losses``: per OD pair with rerouted or repriced flow: that ``flow``,
      ``initial_cost`` (the pair's mean baseline cost per trip, weighted by
      flow over all its baseline paths), ``disrupted_cost`` (the flow-weighted
      mean cost per trip of its rerouted and repriced paths) and
      ``rerouting_loss``, ``flow * (disrupted_cost - initial_cost)``: the
      extra cost summed over those trips.
    - ``repriced``: baseline paths kept although they use a link whose cost
      changed (columns as ``rerouted``), with ``cost`` the baseline path cost
      plus the cost changes of the changed links on the path. Empty when
      ``reroute_changed=True`` or the scenario only removes links.
    - ``spillover``: with ``disrupt(..., reroute="reassign")``, the OD pairs
      whose trips were not rerouted but whose paths now cost more (or less)
      because rerouted trips congest them: ``flow``, ``initial_cost`` and
      ``disrupted_cost`` (flow-weighted means per trip) and
      ``spillover_loss``, the extra cost summed over those trips. ``None``
      with fixed-cost rerouting, where rerouted trips change no costs.
    """

    scenario: Scenario
    rerouted: pa.Table
    isolated: pa.Table
    link_flows: pa.Table
    losses: pa.Table
    repriced: pa.Table | None = None
    spillover: pa.Table | None = None


@dataclass(frozen=True)
class DisruptionResults:
    """Results across scenarios.

    ``results`` holds one :class:`ScenarioResult` per evaluated scenario;
    ``skipped`` names scenarios that were not evaluated because no baseline
    flow used their disrupted links.
    """

    base: AssignmentResult
    results: tuple[ScenarioResult, ...]
    skipped: tuple[Scenario, ...] = ()
    wall_time_s: float | None = None

    def __iter__(self):
        return iter(self.results)

    def summary(self) -> pa.Table:
        """Per-scenario aggregate: rerouted and isolated flow, total
        rerouting loss (from per-OD initial vs disrupted cost, including
        repriced flows) and repriced flow (kept on paths whose cost
        changed)."""
        rows = {
            "scenario_id": [],
            "rerouted_flow": [],
            "isolated_flow": [],
            "rerouting_loss": [],
            "repriced_flow": [],
        }
        for result in self.results:
            rows["scenario_id"].append(result.scenario.id)
            rows["rerouted_flow"].append(_total(result.rerouted, "flow"))
            rows["isolated_flow"].append(_total(result.isolated, "value"))
            rows["rerouting_loss"].append(_total(result.losses, "rerouting_loss"))
            rows["repriced_flow"].append(_total(result.repriced, "flow"))
        if any(result.spillover is not None for result in self.results):
            # Reassigned scenarios: the extra cost to trips that kept their
            # paths but share links with rerouted ones.
            rows["spillover_loss"] = [
                _total(result.spillover, "spillover_loss") for result in self.results
            ]
        return pa.table(rows)


def disrupt(
    network: Network,
    scenarios: Sequence[Scenario],
    demand: Demand | None = None,
    *,
    base: AssignmentResult | None = None,
    method: str = "sequential",
    skip_unaffected: bool = True,
    reroute_changed: bool = False,
    path_attributes: Sequence[str] = (),
    reroute: str = "fixed",
    **options: Any,
) -> DisruptionResults:
    """Evaluate disruption scenarios against a baseline assignment.

    The baseline is either given (``base``, which must include ``paths``)
    or computed by running ``assign(network, demand, method,
    include_paths=True, **options)``. For each scenario, flows whose
    baseline paths use a removed link are rerouted on the disrupted
    network, with the scenario's changed link costs; demand that cannot be
    rerouted is isolated.

    Flows whose baseline path uses a link whose cost changed (and no
    removed link) keep their path and are reported in
    ``ScenarioResult.repriced`` and ``losses`` with the new path cost. With
    ``reroute_changed=True`` they are rerouted instead, together with the
    flows on removed links (links with changed costs stay available).
    Initial costs in ``losses`` are always the baseline path costs.

    A baseline from a congestion-responsive method (``"congestion"``,
    ``"msa"``) carries ``congested_cost`` in its link flows: the link costs
    at its final flows. Rerouting then uses those costs, held fixed, and
    scenario cost changes apply on top of them. ``capacity_constrained``
    defaults to how the baseline read ``capacity``: as its own
    ``capacity_constrained`` option if it was assigned with one; never a
    hard limit for ``"msa"``, where capacity is a cost-function parameter
    that flows may exceed; otherwise a hard limit.

    Link ids in a scenario that are not in the network are ignored.

    With ``skip_unaffected`` (default), scenarios whose removed or changed
    links carry no baseline flow are skipped and listed in
    ``DisruptionResults.skipped``.

    ``reroute`` chooses how affected trips are rerouted:

    - ``"fixed"`` (default): on least-cost paths at the baseline's link
      costs (its congested costs, if it has them), held fixed.
    - ``"reassign"``: by the baseline's own method and options
      (``"congestion"`` or ``"msa"``), with the unaffected trips' flow as
      background, so detours congest the links they take. Each result then
      also has ``spillover``, the cost the detours add to unaffected trips,
      and ``summary()`` a ``spillover_loss`` column. Only removals are
      supported; scenarios that change link costs raise
      :class:`NotImplementedError`, as the cost model sets the costs.
      Slower: one assignment per scenario.

    ``path_attributes`` names link columns to sum along the rerouted and
    repriced paths (and the baseline paths, when ``disrupt`` assigns them),
    as for :func:`~transport_flow_model.assign`.
    """
    start = time.perf_counter()
    if base is None:
        if demand is None:
            raise ValueError("disrupt requires either a base result or demand")
        base = assign(
            network,
            demand,
            method,
            include_paths=True,
            path_attributes=path_attributes,
            **options,
        )
    if base.paths is None:
        raise ValueError("base assignment must include paths (include_paths=True)")

    links = _links_with_base_flow(network, base)
    options = {
        **options,
        "capacity_constrained": _hard_capacity(
            base, options.get("capacity_constrained")
        ),
    }
    base_paths, shares = _pair_level_paths(base)
    if reroute not in ("fixed", "reassign"):
        raise ValueError(f'reroute must be "fixed" or "reassign", got {reroute!r}')
    reassigner = None
    if reroute == "reassign":
        reassigner = Reassigner(
            network=network,
            links=links,
            base_paths=base_paths,
            method=base.provenance.method,
            options={
                **base.provenance.options,
                **{k: v for k, v in options.items() if k != "capacity_constrained"},
                **(
                    {"capacity_constrained": options["capacity_constrained"]}
                    if base.provenance.method == "congestion"
                    else {}
                ),
            },
            directed=bool(base.provenance.options.get("directed", True)),
        )
    # Resolve every scenario first so that invalid scenarios fail early.
    changes = [(scenario, _resolve_changes(scenario, links)) for scenario in scenarios]
    # Parse the network and the baseline paths once: neither depends on which
    # links a scenario removes or reprices, and the path table is usually much
    # the larger of the two, so re-reading it per scenario dominates a long run.
    prepared = core.prepare_disruption(links, base_paths)
    edge_ids = links["edge_id"].combine_chunks()
    flows = links["flow"]

    results = []
    skipped = []
    for scenario, (removed, new_costs) in changes:
        touched = removed + _edge_ids_at(links, new_costs)
        if skip_unaffected and not _affects_flow(edge_ids, flows, touched):
            skipped.append(scenario)
            continue
        if reassigner is not None:
            if new_costs:
                raise NotImplementedError(
                    f'Scenario {scenario.id!r} changes link costs; reroute="reassign" '
                    "only supports removals, since the cost model sets link costs"
                )
            result = ScenarioResult(
                scenario=scenario, **reassigner.evaluate(removed), repriced=None
            )
        else:
            result = _evaluate(
                prepared,
                links,
                base_paths,
                scenario,
                removed,
                new_costs,
                reroute_changed,
                options,
            )
        if path_attributes:
            result = _with_path_attributes(result, path_attributes)
        if shares is not None:
            result = _split_result(result, shares, base.classes)
        results.append(result)
    return DisruptionResults(
        base=base,
        results=tuple(results),
        skipped=tuple(skipped),
        wall_time_s=time.perf_counter() - start,
    )


@dataclass(frozen=True)
class ScenarioDetail:
    """The tables behind one row of a :class:`SweepResult` summary.

    ``rerouted``, ``isolated``, ``losses`` and ``repriced`` are as in
    :class:`ScenarioResult`; ``link_flow_changes`` has ``edge_id`` and
    ``flow_change`` for every link whose flow changed, instead of the whole
    link table.
    """

    rerouted: pa.Table
    isolated: pa.Table
    losses: pa.Table
    repriced: pa.Table
    link_flow_changes: pa.Table


@dataclass(frozen=True)
class SweepResult:
    """Output of :func:`sweep`.

    ``summary`` has one row per scenario, in input order: ``scenario_id``,
    ``evaluated`` (false where ``skip_unaffected`` skipped it),
    ``affected_flow`` (baseline flow on paths through a removed or changed
    link), ``rerouted_flow``, ``isolated_flow``, ``repriced_flow``,
    ``rerouting_loss`` and ``<measure>_loss`` for each measure. ``details``,
    keyed by scenario id, is set when ``sweep(..., detail=True)``.
    """

    summary: pa.Table
    details: Mapping[str, ScenarioDetail] | None
    wall_time_s: float


def sweep(
    network: Network,
    scenarios: Sequence[Scenario],
    base: AssignmentResult,
    *,
    measures: Sequence[str] = (),
    capacity_constrained: bool | None = None,
    directed: bool = True,
    reroute_changed: bool = False,
    skip_unaffected: bool = True,
    detail: bool = False,
    path_attributes: Sequence[str] = (),
    threads: int | None = None,
) -> SweepResult:
    """Evaluate many disruption scenarios in parallel, as summaries.

    The same evaluation as :func:`disrupt`, for runs of thousands of
    scenarios such as a criticality analysis that fails each asset in turn:
    the baseline paths are parsed once, scenarios run in parallel (``threads``,
    default one per core), and each returns one summary row rather than
    full tables. Its ``rerouted_flow``, ``isolated_flow``,
    ``rerouting_loss`` and ``repriced_flow`` equal those of
    :meth:`DisruptionResults.summary`.

    ``measures`` names further link attributes (columns of the network,
    such as travel time or distance) to report a loss in, computed as the
    cost loss is: the extra amount over the rerouted and repriced trips,
    against each OD pair's flow-weighted mean over its baseline paths.
    Rerouting still follows ``cost``. A scenario can change a measure on a
    link with a :class:`LinkDelta` on that attribute (``value`` or
    ``scale``); with ``reroute_changed=False``, paths through such a link
    keep their route and are repriced.

    Rerouting uses a congested baseline's ``congested_cost`` and, by
    default, its method's reading of ``capacity``, as :func:`disrupt` does.

    ``base`` must include paths. With ``detail=True`` each scenario's tables
    are returned too (see :class:`ScenarioDetail`), and ``path_attributes``
    names link columns to sum along their rerouted and repriced paths, with
    the scenario's changes to those columns applied.
    """
    if path_attributes and not detail:
        raise ValueError("path_attributes needs detail=True")
    start = time.perf_counter()
    if base.paths is None:
        raise ValueError("base assignment must include paths (include_paths=True)")
    links = _links_with_base_flow(network, base)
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
    edge_ids = links["edge_id"]
    core_scenarios = [
        _sweep_scenario(scenario, links, measures, measure_values)
        for scenario in scenarios
    ]
    base_paths, shares = _pair_level_paths(base)
    prepared = core.prepare_disruption(links, base_paths)
    result = prepared.sweep(
        core_scenarios,
        measures=measure_values,
        capacity_constrained=_hard_capacity(base, capacity_constrained),
        directed=directed,
        reroute_changed=reroute_changed,
        skip_unaffected=skip_unaffected,
        detail=detail,
        threads=threads,
    )
    columns = result["summary"]
    summary = pa.table(
        {
            "scenario_id": [scenario.id for scenario in scenarios],
            "evaluated": pa.array(columns["evaluated"], pa.bool_()),
            **{
                name: pa.array(columns[name], pa.float64())
                for name in (
                    "affected_flow",
                    "rerouted_flow",
                    "isolated_flow",
                    "repriced_flow",
                    "rerouting_loss",
                )
            },
            **{
                f"{name}_loss": pa.array(values, pa.float64())
                for name, values in zip(measures, columns["measure_losses"])
            },
        }
    )
    details = None
    if detail:
        details = {
            scenario.id: ScenarioDetail(
                rerouted=as_float64(
                    tables["rerouted_flows"].select(
                        path_columns(tables["rerouted_flows"])
                    )
                ),
                isolated=as_float64(
                    tables["isolated_od"].select(
                        ["origin_id", "destination_id", "flow", "reason"]
                    )
                ).rename_columns(["origin_id", "destination_id", "value", "reason"]),
                losses=as_float64(
                    tables["losses"].select(list(LOSS_COLUMNS)),
                    columns=(
                        "flow",
                        "initial_cost",
                        "disrupted_cost",
                        "rerouting_loss",
                    ),
                ),
                repriced=as_float64(
                    tables["repriced"].select(path_columns(tables["repriced"]))
                ),
                link_flow_changes=pa.table(
                    {
                        "edge_id": edge_ids.take(
                            pa.array(tables["link_positions"], pa.int64())
                        ),
                        "flow_change": pa.array(
                            tables["link_flow_changes"], pa.float64()
                        ),
                    }
                ),
            )
            for scenario, tables in zip(scenarios, result["details"])
        }
        if path_attributes:
            details = {
                scenario.id: _detail_with_path_attributes(
                    details[scenario.id],
                    links,
                    path_attributes,
                    _attribute_overrides(core_scenario, measures),
                )
                for scenario, core_scenario in zip(scenarios, core_scenarios)
            }
        if shares is not None:
            details = {
                scenario_id: _split_result(detail, shares, base.classes)
                for scenario_id, detail in details.items()
            }
    return SweepResult(
        summary=summary, details=details, wall_time_s=time.perf_counter() - start
    )


def _attribute_overrides(
    core_scenario: Mapping[str, Any], measures: Sequence[str]
) -> dict[str, dict[Any, float]]:
    """A sweep scenario's measure changes, as link id to value per measure."""
    return {
        name: dict(zip(edges, values))
        for name, edges, values in zip(
            measures, core_scenario["measure_edges"], core_scenario["measure_values"]
        )
        if edges
    }


def _detail_with_path_attributes(
    detail: ScenarioDetail,
    links: pa.Table,
    attributes: Sequence[str],
    overrides: Mapping[str, Mapping[Any, float]],
) -> ScenarioDetail:
    return dataclasses.replace(
        detail,
        rerouted=sum_link_attributes(
            detail.rerouted, links, attributes, overrides=overrides
        ),
        repriced=sum_link_attributes(
            detail.repriced, links, attributes, overrides=overrides
        ),
    )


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
            f"Scenario {scenario.id!r} changes {unsupported[0].attribute!r}, which "
            "is neither cost nor one of the sweep's measures"
        )
    cost_only = dataclasses.replace(
        scenario, deltas=tuple(d for d in scenario.deltas if d.attribute == "cost")
    )
    removed, new_costs = _resolve_changes(cost_only, links)
    edge_ids = links["edge_id"]
    measure_edges, measure_new = [], []
    for name, base_values in zip(measures, measure_values):
        deltas = [d for d in scenario.deltas if d.attribute == name]
        ids, values = [], []
        if deltas:
            try:
                delta_ids = pa.array([d.link_id for d in deltas], type=edge_ids.type)
            except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Scenario {scenario.id!r}: link ids must match the network "
                    f"edge_id type ({edge_ids.type})"
                ) from error
            positions = pc.index_in(delta_ids, edge_ids).to_pylist()
            for delta, position in zip(deltas, positions):
                if position is None:
                    continue
                ids.append(delta.link_id)
                values.append(
                    float(delta.value)
                    if delta.value is not None
                    else float(base_values[position]) * float(delta.scale)
                )
        measure_edges.append(ids)
        measure_new.append(values)
    return {
        "failed": removed,
        "cost_edges": _edge_ids_at(links, new_costs),
        "cost_values": [new_costs[position] for position in sorted(new_costs)],
        "measure_edges": measure_edges,
        "measure_values": measure_new,
    }


def _pair_level_paths(base: AssignmentResult) -> tuple[pa.Table, pa.Table | None]:
    """The baseline paths with one row per OD pair and path, and, for a
    baseline split into demand classes, each pair's class shares."""
    if not base.classes:
        return base.paths, None
    shares = class_shares(base.paths, base.classes, value="flow")
    paths = collapse_classes(base.paths, base.classes, path_column(base.paths))
    return paths, shares


def _split_result(result: Any, shares: pa.Table, classes: Sequence[str]) -> Any:
    """A scenario's rerouted, repriced, isolated and loss tables split by
    demand class, in proportion to each pair's baseline class shares."""
    changes = {
        "rerouted": split_by_class(result.rerouted, shares, classes, ["flow"]),
        "isolated": split_by_class(result.isolated, shares, classes, ["value"]),
        "losses": split_by_class(
            result.losses, shares, classes, ["flow", "rerouting_loss"]
        ),
    }
    if result.repriced is not None:
        changes["repriced"] = split_by_class(result.repriced, shares, classes, ["flow"])
    if getattr(result, "spillover", None) is not None:
        changes["spillover"] = split_by_class(
            result.spillover, shares, classes, ["flow", "spillover_loss"]
        )
    return dataclasses.replace(result, **changes)


def _with_path_attributes(
    result: ScenarioResult, attributes: Sequence[str]
) -> ScenarioResult:
    """``result`` with ``attributes`` summed along its rerouted and repriced
    paths, from the scenario's link table."""
    links = result.link_flows
    repriced = result.repriced
    return dataclasses.replace(
        result,
        rerouted=sum_link_attributes(result.rerouted, links, attributes),
        repriced=(
            sum_link_attributes(repriced, links, attributes)
            if repriced is not None
            else None
        ),
    )


def _evaluate(
    prepared: core.PreparedDisruption,
    links: pa.Table,
    paths: pa.Table,
    scenario: Scenario,
    removed: list[Any],
    new_costs: Mapping[int, float],
    reroute_changed: bool,
    options: Mapping[str, Any],
) -> ScenarioResult:
    scenario_links = _with_costs(links, new_costs)
    changed = _edge_ids_at(links, new_costs)
    result = prepared.scenario(
        removed,
        capacity_constrained=bool(options["capacity_constrained"]),
        directed=bool(options.get("directed", True)),
        reroute_edges=changed if reroute_changed and changed else None,
        costs=_base_costs(scenario_links).tolist() if new_costs else None,
    )
    rerouted = as_float64(
        result["rerouted_flows"].select(path_columns(result["rerouted_flows"]))
    )
    isolated = as_float64(
        result["isolated_od"].select(["origin_id", "destination_id", "flow", "reason"])
    ).rename_columns(["origin_id", "destination_id", "value", "reason"])
    losses = result["losses"].select(list(LOSS_COLUMNS))
    if new_costs and not reroute_changed:
        repriced, _ = _repriced_paths(links, paths, removed, new_costs)
    else:
        repriced, _ = paths.select(path_columns(paths)).slice(0, 0), None
    if repriced.num_rows:
        losses = _add_repriced_losses(losses, repriced, paths)
    losses = as_float64(
        losses,
        columns=("flow", "initial_cost", "disrupted_cost", "rerouting_loss"),
    )
    return ScenarioResult(
        scenario=scenario,
        rerouted=rerouted,
        isolated=isolated,
        link_flows=link_flows_table(scenario_links, result["network_flows"]),
        losses=losses,
        repriced=as_float64(repriced),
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
    edge_ids = links["edge_id"]
    try:
        ids = pa.array([delta.link_id for delta in deltas], type=edge_ids.type)
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError) as error:
        raise ValueError(
            f"Scenario {scenario.id!r}: link ids must match the network "
            f"edge_id type ({edge_ids.type})"
        ) from error
    positions = pc.index_in(ids, edge_ids).to_pylist()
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


def _edge_ids_at(links: pa.Table, positions: Iterable[int]) -> list[Any]:
    return links["edge_id"].take(pa.array(sorted(positions), pa.int64())).to_pylist()


def _repriced_paths(
    links: pa.Table,
    paths: pa.Table,
    removed: list[Any],
    new_costs: Mapping[int, float],
) -> tuple[pa.Table, np.ndarray]:
    """Baseline paths that use a changed link but no removed link, with
    ``cost`` the baseline cost plus the cost changes along the path; also
    returns their baseline costs."""
    n_paths = paths.num_rows
    if n_paths == 0:
        return paths.select(path_columns(paths)), np.zeros(0)
    column = path_column(paths)
    edge_paths = paths[column].combine_chunks()
    path_links = pc.list_flatten(edge_paths)
    parents = np.asarray(pc.list_parent_indices(edge_paths).to_numpy(), dtype=np.int64)
    if column == INDEX_PATH:
        positions = pc.cast(path_links, pa.int64())
    else:
        positions = pc.index_in(path_links, links["edge_id"])
    positions = np.asarray(
        pc.fill_null(positions, -1).to_numpy(zero_copy_only=False), dtype=np.int64
    )
    known = positions >= 0
    parents, positions = parents[known], positions[known]

    base_costs = _base_costs(links)
    cost_change = np.zeros(links.num_rows)
    is_changed = np.zeros(links.num_rows)
    for position, cost in new_costs.items():
        cost_change[position] = cost - base_costs[position]
        is_changed[position] = 1.0
    is_removed = np.zeros(links.num_rows)
    if removed:
        try:
            removed_ids = pa.array(removed, type=links["edge_id"].type)
        except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError):
            removed_ids = None  # the core has already rejected mismatched ids
        if removed_ids is not None:
            mask = pc.is_in(links["edge_id"], value_set=removed_ids)
            is_removed = np.asarray(mask.to_numpy(zero_copy_only=False), dtype=float)

    def per_path(weights: np.ndarray) -> np.ndarray:
        return np.bincount(parents, weights=weights[positions], minlength=n_paths)

    keep = (per_path(is_changed) > 0) & ~(per_path(is_removed) > 0)
    delta = per_path(cost_change)[keep]
    kept = paths.filter(pa.array(keep)).select(path_columns(paths))
    initial_cost = np.asarray(
        pc.cast(kept["cost"], pa.float64()).to_numpy(zero_copy_only=False), dtype=float
    )
    kept = kept.set_column(
        kept.column_names.index("cost"),
        "cost",
        pa.array(initial_cost + delta, type=pa.float64()),
    )
    return kept, initial_cost


def _add_repriced_losses(
    losses: pa.Table, repriced: pa.Table, base_paths: pa.Table
) -> pa.Table:
    """Add repriced paths to per-OD losses.

    As for rerouted flows, a pair's ``initial_cost`` is its flow-weighted mean
    baseline cost over all its baseline paths, its ``disrupted_cost`` the
    flow-weighted mean over its rerouted and repriced paths, and its
    ``rerouting_loss`` ``flow * (disrupted_cost - initial_cost)``. OD pairs
    keep the order of ``losses``, then of ``repriced``.
    """
    n_losses = losses.num_rows
    origin_type = losses.schema.field("origin_id").type
    destination_type = losses.schema.field("destination_id").type
    pair_means = _mean_cost_by_od(base_paths, origin_type, destination_type)
    repriced_pairs = pa.table(
        {
            "origin_id": repriced["origin_id"].combine_chunks().cast(origin_type),
            "destination_id": repriced["destination_id"]
            .combine_chunks()
            .cast(destination_type),
            "order": pa.array(np.arange(repriced.num_rows)),
        }
    )
    repriced_initial = (
        repriced_pairs.join(pair_means, ["origin_id", "destination_id"])
        .sort_by("order")["mean_cost"]
        .combine_chunks()
    )
    flows = _float_concat(losses["flow"], repriced["flow"])
    disrupted = _float_concat(losses["disrupted_cost"], repriced["cost"])
    rows = pa.table(
        {
            "origin_id": pa.concat_arrays(
                [
                    losses["origin_id"].combine_chunks().cast(origin_type),
                    repriced_pairs["origin_id"].combine_chunks(),
                ]
            ),
            "destination_id": pa.concat_arrays(
                [
                    losses["destination_id"].combine_chunks().cast(destination_type),
                    repriced_pairs["destination_id"].combine_chunks(),
                ]
            ),
            "flow": flows,
            "initial_cost": _float_concat(losses["initial_cost"], repriced_initial),
            "flow_cost": pc.multiply(flows, disrupted),
            "order": pa.array(np.arange(n_losses + repriced.num_rows)),
        }
    )
    grouped = (
        rows.group_by(["origin_id", "destination_id"], use_threads=False)
        .aggregate(
            [
                ("flow", "sum"),
                # Every row of a pair carries the pair's mean baseline cost.
                ("initial_cost", "max"),
                ("flow_cost", "sum"),
                ("order", "min"),
            ]
        )
        .sort_by("order_min")
    )
    flow = grouped["flow_sum"]
    initial = grouped["initial_cost_max"]
    disrupted = pc.divide(grouped["flow_cost_sum"], flow)
    return pa.table(
        {
            "origin_id": grouped["origin_id"],
            "destination_id": grouped["destination_id"],
            "flow": flow,
            "initial_cost": initial,
            "disrupted_cost": disrupted,
            "rerouting_loss": pc.multiply(flow, pc.subtract(disrupted, initial)),
        }
    )


def _mean_cost_by_od(
    paths: pa.Table, origin_type: pa.DataType, destination_type: pa.DataType
) -> pa.Table:
    """Each OD pair's flow-weighted mean path cost (``mean_cost``)."""
    flow = pc.cast(paths["flow"], pa.float64())
    cost = pc.cast(paths["cost"], pa.float64())
    grouped = (
        pa.table(
            {
                "origin_id": paths["origin_id"].cast(origin_type),
                "destination_id": paths["destination_id"].cast(destination_type),
                "flow": flow,
                "flow_cost": pc.multiply(flow, cost),
            }
        )
        .group_by(["origin_id", "destination_id"], use_threads=False)
        .aggregate([("flow", "sum"), ("flow_cost", "sum")])
    )
    return pa.table(
        {
            "origin_id": grouped["origin_id"],
            "destination_id": grouped["destination_id"],
            "mean_cost": pc.divide(grouped["flow_cost_sum"], grouped["flow_sum"]),
        }
    )


def _float_concat(*columns: pa.Array | pa.ChunkedArray) -> pa.Array:
    arrays = []
    for column in columns:
        if isinstance(column, pa.ChunkedArray):
            column = column.combine_chunks()
        arrays.append(pc.cast(column, pa.float64()))
    return pa.concat_arrays(arrays)


def _links_with_base_flow(network: Network, base: AssignmentResult) -> pa.Table:
    """Network link table with the baseline's total ``flow`` attached
    (replacing any ``flow`` column of the network, which may hold only the
    background flow; ``background_flow`` is dropped, being part of it)."""
    links = network.to_table()
    if "background_flow" in links.column_names:
        links = links.drop_columns(["background_flow"])
    links = link_flows_table(links, base.link_flows.select(["edge_id", "flow"]))
    if "congested_cost" in base.link_flows.column_names:
        # A congested baseline was priced at its congested link costs:
        # reroute at those, held fixed.
        positions = pc.index_in(
            links["edge_id"], base.link_flows["edge_id"].combine_chunks()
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
    """Whether rerouting treats link capacity as a hard limit.

    As asked, or else as the baseline was assigned: ``"msa"`` reads
    ``capacity`` as a cost-function parameter (flows may exceed it), so
    rerouting from it does not cap flows; a baseline assigned with an
    explicit ``capacity_constrained`` option follows that option; any other
    baseline (including one reloaded from tables) is capped.
    """
    if requested is not None:
        return bool(requested)
    if base.provenance.method == "msa":
        return False
    assigned_with = base.provenance.options.get("capacity_constrained")
    if assigned_with is not None:
        return bool(assigned_with)
    return True


def _affects_flow(edge_ids: pa.Array, flows: Any, removed: list[Any]) -> bool:
    """Whether any removed link carries baseline flow.

    Takes the link columns rather than the table so a scenario loop does not
    re-extract them for every scenario.
    """
    if not removed:
        return False
    mask = pc.is_in(edge_ids, value_set=pa.array(removed, type=edge_ids.type))
    affected = pc.sum(pc.filter(flows, mask)).as_py()
    return bool(affected and affected > 0)


def _total(table: pa.Table | None, column: str) -> float:
    if table is None or table.num_rows == 0:
        return 0.0
    return float(pc.sum(pc.cast(table[column], pa.float64())).as_py() or 0.0)
