"""Disruption scenarios: ``disrupt(network, scenarios, base)`` and
``sweep(network, scenarios, base)``.

Scenarios are in :mod:`.scenarios`, results in :mod:`.results`, the two
entry points in :mod:`.disrupt` and :mod:`.sweep` (on the shared
:mod:`.engine`), and congested rerouting in :mod:`.reassign`; everything
public is importable from here.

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
  with their new path cost; with ``disrupt(..., on_cost_change="reroute")``
  they are rerouted as well;
- all other flows keep their baseline paths, even if a link elsewhere
  became cheaper.
"""

from transport_flow_model.disruption.disrupt import disrupt
from transport_flow_model.disruption.results import (
    DisruptionResults,
    ScenarioResult,
    SweepResult,
)
from transport_flow_model.disruption.scenarios import LinkDelta, Scenario
from transport_flow_model.disruption.sweep import sweep, sweep_iter

__all__ = [
    "DisruptionResults",
    "LinkDelta",
    "Scenario",
    "ScenarioResult",
    "SweepResult",
    "disrupt",
    "sweep",
    "sweep_iter",
]
