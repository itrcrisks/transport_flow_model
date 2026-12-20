"""``sweep``: summaries of many scenarios, in parallel."""

from __future__ import annotations

import time
from collections.abc import Sequence

import pyarrow as pa

from transport_flow_model.assignment import (
    AssignmentResult,
)
from transport_flow_model.disruption.engine import (
    _attribute_overrides,
    _directed,
    _hard_capacity,
    _links_with_base_flow,
    _pair_level_paths,
    _paths_by_id,
    _reroute_changed,
    _run_engine,
    _split_result,
    _with_path_attributes,
    _with_path_ids,
)
from transport_flow_model.disruption.results import (
    SweepResult,
)
from transport_flow_model.disruption.scenarios import Scenario
from transport_flow_model.network import Network


def sweep(
    network: Network,
    scenarios: Sequence[Scenario],
    base: AssignmentResult,
    *,
    measures: Sequence[str] = (),
    on_cost_change: str = "keep",
    capacity_constrained: bool | None = None,
    directed: bool | None = None,
    skip_unaffected: bool = True,
    detail: bool | str = False,
    path_attributes: Sequence[str] = (),
    path_ids: str | None = None,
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
    ``scale``); with ``on_cost_change="keep"``, paths through such a link
    keep their route and are repriced.

    ``on_cost_change``, ``capacity_constrained`` and ``directed`` are as for
    :func:`disrupt`, as is rerouting at a congested baseline's
    ``congested_cost``.

    ``base`` must include paths. ``detail`` also returns each scenario's
    :class:`ScenarioResult`, in ``SweepResult.details``:

    - ``detail="pairs"``: per-pair tables only, ``losses`` and ``isolated``.
      ``losses`` has, for each measure, ``<measure>_initial`` and
      ``<measure>_disrupted`` (the pair's mean per trip over its baseline
      paths, and over its rerouted and repriced ones) and ``<measure>_loss``
      (``flow`` times their difference). ``rerouted``, ``repriced`` and
      ``link_flow_changes`` are ``None``. Small and quick: what a
      per-pair impact analysis needs.
    - ``detail=True`` (or ``"full"``): those and the rerouted and repriced
      paths and link flow changes.

    With full detail, ``path_attributes``
    names link columns to sum along their rerouted and repriced paths, with
    the scenario's changes to those columns applied. ``path_ids`` sets how the
    rerouted and repriced paths name links: ``"id"`` (``link_path``) or
    ``"index"`` (``link_index_path``, link positions); by default, as the
    baseline's paths do.
    """
    level = _detail_level(detail)
    if path_attributes and level != "full":
        raise ValueError("path_attributes needs detail=True")
    start = time.perf_counter()
    if base.paths is None:
        raise ValueError("base assignment must include paths (include_paths=True)")
    links = _links_with_base_flow(network, base)
    base_paths, shares, by_id = _pair_level_paths(base, links)
    by_id = _paths_by_id(path_ids, by_id)
    run = _run_engine(
        links,
        base_paths,
        scenarios,
        measures=measures,
        capacity_constrained=_hard_capacity(base, capacity_constrained),
        directed=_directed(base, directed),
        reroute_changed=_reroute_changed(on_cost_change),
        skip_unaffected=skip_unaffected,
        detail=level,
        threads=threads,
    )
    columns = run.summary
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
    if run.details is not None:
        details = {}
        for core_scenario, result in zip(run.core_scenarios, run.details):
            if path_attributes:
                result = _with_path_attributes(
                    result,
                    links,
                    path_attributes,
                    _attribute_overrides(core_scenario, measures),
                )
            if shares is not None:
                result = _split_result(result, shares, base.classes)
            if by_id:
                result = _with_path_ids(result, links)
            details[result.scenario.id] = result
    return SweepResult(
        summary=summary, details=details, wall_time_s=time.perf_counter() - start
    )


def _detail_level(detail: bool | str) -> str | None:
    """``"full"``, ``"pairs"`` or ``None`` (summaries only)."""
    if detail is False or detail is None:
        return None
    if detail is True or detail == "full":
        return "full"
    if detail == "pairs":
        return "pairs"
    raise ValueError(f'detail must be True, False, "full" or "pairs", got {detail!r}')
