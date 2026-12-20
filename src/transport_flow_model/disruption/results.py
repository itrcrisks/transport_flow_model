"""What disruption returns: one :class:`ScenarioResult` per scenario,
collected in :class:`DisruptionResults` or :class:`SweepResult`."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from transport_flow_model.assignment import (
    AssignmentResult,
)
from transport_flow_model.disruption.scenarios import Scenario


@dataclass(frozen=True)
class ScenarioResult:
    """Result of one scenario (all tables are :class:`pyarrow.Table`).

    - ``rerouted``: new paths (``origin_id``, ``destination_id``, ``flow``,
      ``link_path``, ``cost``) for flows whose baseline path used a removed
      link (and, with ``on_cost_change="reroute"``, a link whose cost changed).
      ``cost`` uses the scenario's link costs.
    - ``isolated``: demand that could not be rerouted (``origin_id``,
      ``destination_id``, ``flow``, ``reason``).
    - ``losses``: per OD pair with rerouted or repriced flow: that ``flow``,
      ``initial_cost`` (the pair's mean baseline cost per trip, weighted by
      flow over all its baseline paths, or with ``loss_baseline="affected"``
      over only those rerouted or repriced), ``disrupted_cost`` (the flow-weighted
      mean cost per trip of its rerouted and repriced paths) and
      ``rerouting_loss``, ``flow * (disrupted_cost - initial_cost)``: the
      extra cost summed over those trips.
    - ``link_flow_changes``: ``link_id``, ``link_index`` (the link's row
      in the link table given to ``Network``) and ``flow_change`` for every link
      whose flow changed against the baseline. :meth:`flow_array` applies
      them to the baseline flows.
    - ``repriced``: baseline paths kept although they use a link whose cost
      changed (columns as ``rerouted``), with ``cost`` the baseline path cost
      plus the cost changes of the changed links on the path, and
      ``base_row``, the row of ``base.paths`` the path is (not set for a
      baseline assigned with ``classes``, whose paths are split by class).
      Empty when ``on_cost_change="reroute"`` or the scenario only removes
      links.
    - ``spillover``: with ``disrupt(..., reroute="reassign")``, the OD pairs
      whose trips were not rerouted but whose paths now cost more (or less)
      because rerouted trips congest them: ``flow``, ``initial_cost`` and
      ``disrupted_cost`` (flow-weighted means per trip) and
      ``spillover_loss``, the extra cost summed over those trips. ``None``
      with fixed-cost rerouting, where rerouted trips change no costs.

    :attr:`link_flows` gives the whole scenario link table, built when first
    read. From ``sweep(..., detail="pairs")`` a result holds the per-pair
    tables only: ``rerouted``, ``repriced`` and ``link_flow_changes`` are
    ``None``, and ``losses`` has the measures' columns (see :func:`sweep`).
    """

    scenario: Scenario
    rerouted: pa.Table | None
    isolated: pa.Table
    losses: pa.Table
    link_flow_changes: pa.Table | None
    repriced: pa.Table | None = None
    spillover: pa.Table | None = None
    _link_flows: Callable[[], pa.Table] | None = field(
        default=None, repr=False, compare=False
    )
    _base_flow: np.ndarray | None = field(default=None, repr=False, compare=False)

    def isolated_by_pair(self) -> pa.Table:
        """``isolated`` summed over reasons: one row per OD pair (and class,
        for a baseline assigned with ``classes``) with its isolated
        ``flow``, as :meth:`AssignmentResult.unassigned_by_pair` does."""
        keys = [
            name
            for name in self.isolated.column_names
            if name not in ("flow", "reason")
        ]
        totals = self.isolated.group_by(keys, use_threads=False).aggregate(
            [("flow", "sum")]
        )
        return totals.select([*keys, "flow_sum"]).rename_columns([*keys, "flow"])

    def flow_array(self) -> np.ndarray:
        """The scenario's flow on every link (``float64``), in the row order
        of the link table given to :class:`~transport_flow_model.Network`:
        the baseline flow plus ``link_flow_changes``. Cheaper than
        :attr:`link_flows` when only the flows are needed."""
        if self._base_flow is None or self.link_flow_changes is None:
            raise ValueError("this ScenarioResult was built without its link flows")
        flows = self._base_flow.copy()
        changes = self.link_flow_changes
        if changes.num_rows:
            flows[changes["link_index"].to_numpy()] += changes["flow_change"].to_numpy()
        return np.maximum(flows, 0.0)

    @functools.cached_property
    def link_flows(self) -> pa.Table:
        """The scenario link table (with changed costs) and its ``flow``:
        the baseline flow plus ``link_flow_changes``. With
        ``reroute="reassign"`` it is the reassignment's link table, with
        ``background_flow`` (the unaffected trips) and congested costs."""
        if self._link_flows is None:
            raise ValueError("this ScenarioResult was built without its link table")
        return self._link_flows()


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
            rows["isolated_flow"].append(_total(result.isolated, "flow"))
            rows["rerouting_loss"].append(_total(result.losses, "rerouting_loss"))
            rows["repriced_flow"].append(_total(result.repriced, "flow"))
        if any(result.spillover is not None for result in self.results):
            # Reassigned scenarios: the extra cost to trips that kept their
            # paths but share links with rerouted ones.
            rows["spillover_loss"] = [
                _total(result.spillover, "spillover_loss") for result in self.results
            ]
        return pa.table(rows)


@dataclass(frozen=True)
class SweepResult:
    """Output of :func:`sweep`.

    ``summary`` has one row per scenario, in input order: ``scenario_id``,
    ``evaluated`` (false where ``skip_unaffected`` skipped it),
    ``affected_flow`` (baseline flow on paths through a removed or changed
    link), ``rerouted_flow``, ``isolated_flow``, ``repriced_flow``,
    ``rerouting_loss`` and ``<measure>_loss`` for each measure. ``details``,
    keyed by scenario id, holds each scenario's :class:`ScenarioResult` when
    ``sweep(..., detail=True)`` (empty tables for a scenario that was not
    evaluated).
    """

    summary: pa.Table
    details: Mapping[str, ScenarioResult] | None
    wall_time_s: float


def _total(table: pa.Table | None, column: str) -> float:
    if table is None or table.num_rows == 0:
        return 0.0
    return float(pc.sum(pc.cast(table[column], pa.float64())).as_py() or 0.0)
