"""``disrupt``: full tables for a few scenarios."""

from __future__ import annotations

import time
from collections.abc import Sequence

from transport_flow_model.assignment import (
    AssignmentResult,
)
from transport_flow_model.disruption.engine import (
    _affected_baseline,
    _affects_flow,
    _directed,
    _hard_capacity,
    _links_with_base_flow,
    _pair_level_paths,
    _paths_by_id,
    _reroute_changed,
    _resolve_changes,
    _run_engine,
    _split_result,
    _tie_seed,
    _with_path_attributes,
    _with_path_ids,
)
from transport_flow_model.disruption.reassign import Reassigner
from transport_flow_model.disruption.results import (
    DisruptionResults,
    ScenarioResult,
)
from transport_flow_model.disruption.scenarios import Scenario
from transport_flow_model.network import Network


def disrupt(
    network: Network,
    scenarios: Sequence[Scenario],
    base: AssignmentResult,
    *,
    reroute: str = "fixed",
    on_cost_change: str = "keep",
    capacity_constrained: bool | None = None,
    directed: bool | None = None,
    skip_unaffected: bool = True,
    path_attributes: Sequence[str] = (),
    path_ids: str | None = None,
    tie_seed: int | None = None,
    loss_baseline: str = "pair",
) -> DisruptionResults:
    """Evaluate disruption scenarios against a baseline assignment.

    ``base`` is the baseline, assigned with ``include_paths=True``. For each
    scenario, flows whose baseline paths use a removed link are rerouted on
    the disrupted network, at the scenario's link costs; demand that cannot
    be rerouted is isolated. Link ids in a scenario that are not in the
    network are ignored.

    ``disrupt`` returns every scenario's full tables, which is most of its
    cost: it runs about as fast as ``sweep(..., detail=True)`` and several
    times slower than :func:`sweep` with summaries only. For more than a
    handful of scenarios, use :func:`sweep`.

    ``on_cost_change`` decides what happens to flows whose baseline path
    uses a link whose cost changed (and no removed link): ``"keep"``
    (default) keeps them on their path at its new cost, reported in
    ``ScenarioResult.repriced`` and in ``losses``; ``"reroute"`` reroutes
    them with the flows on removed links (links with changed costs stay
    available).

    ``reroute`` chooses how affected trips are rerouted:

    - ``"fixed"`` (default): on least-cost paths at the baseline's link
      costs (its ``congested_cost`` if it has one, from ``"congestion"`` or
      ``"msa"``), held fixed, with scenario cost changes on top.
    - ``"reassign"``: by the baseline's own method and options
      (``"congestion"`` or ``"msa"``), with the unaffected trips' flow as
      background, so detours congest the links they take. Each result then
      also has ``spillover``, the cost the detours add to unaffected trips,
      and ``summary()`` a ``spillover_loss`` column. Only removals are
      supported; scenarios that change link costs raise
      :class:`NotImplementedError`, as the cost model sets the costs.
      Slower: one assignment per scenario.

    ``capacity_constrained``, ``directed`` and ``tie_seed`` (see
    :func:`~transport_flow_model.assign`) default to how the baseline was
    assigned (``base.capacity`` and ``base.method_options``; a baseline
    rebuilt with :meth:`~transport_flow_model.AssignmentResult.from_tables` has them only if
    passed there) (``base.capacity`` and ``base.method_options``): capacity
    is a hard limit unless the baseline read it otherwise (never for
    ``"msa"``, where it only shapes the cost curve).

    ``loss_baseline`` sets what a pair's loss is measured against:
    ``"pair"`` (default), its mean cost per trip over all its baseline
    paths; ``"affected"``, the mean over only the paths whose trips were
    rerouted or repriced. They differ where the baseline split a pair over
    paths of different cost, as capacity-constrained loading does: a trip
    moved off the pair's cheapest path loses more than the pair mean says.

    With ``skip_unaffected`` (default), scenarios whose removed or changed
    links carry no baseline flow are skipped and listed in
    ``DisruptionResults.skipped``. ``path_attributes`` names link columns to
    sum along the rerouted and repriced paths, as for
    :func:`~transport_flow_model.assign`. ``path_ids`` sets how the
    rerouted and repriced paths name links: ``"id"`` (``link_path``) or
    ``"index"`` (``link_index_path``, link positions); by default, as the
    baseline's paths do.
    """
    start = time.perf_counter()
    if base.paths is None:
        raise ValueError("base assignment must include paths (include_paths=True)")
    if reroute not in ("fixed", "reassign"):
        raise ValueError(f'reroute must be "fixed" or "reassign", got {reroute!r}')
    reroute_changed = _reroute_changed(on_cost_change)
    hard_capacity = _hard_capacity(base, capacity_constrained)
    directed = _directed(base, directed)
    tie_seed = _tie_seed(base, tie_seed)
    affected_baseline = _affected_baseline(loss_baseline)
    links = _links_with_base_flow(network, base)
    base_paths, shares, by_id = _pair_level_paths(base, links)
    by_id = _paths_by_id(path_ids, by_id)
    reassigner = None
    if reroute == "reassign":
        options = {**base.method_options, "directed": directed, "tie_seed": tie_seed}
        if base.provenance.method == "congestion":
            options["capacity_constrained"] = hard_capacity
        reassigner = Reassigner(
            network=network,
            links=links,
            base_paths=base_paths,
            method=base.provenance.method,
            options=options,
            directed=directed,
            affected_baseline=affected_baseline,
        )
    results = []
    skipped = []
    if reassigner is not None:
        changes = [
            (scenario, _resolve_changes(scenario, links)) for scenario in scenarios
        ]
        link_ids = links["link_id"].combine_chunks()
        for scenario, (removed, new_costs) in changes:
            if new_costs:
                raise NotImplementedError(
                    f'Scenario {scenario.id!r} changes link costs; reroute="reassign" '
                    "only supports removals, since the cost model sets link costs"
                )
            if skip_unaffected and not _affects_flow(link_ids, links["flow"], removed):
                skipped.append(scenario)
                continue
            tables = reassigner.evaluate(removed)
            full = tables.pop("link_flows")
            results.append(
                ScenarioResult(
                    scenario=scenario,
                    **tables,
                    _link_flows=lambda full=full: full,
                    _base_flow=reassigner.base_flow,
                )
            )
    else:
        run = _run_engine(
            links,
            base_paths,
            scenarios,
            measures=(),
            capacity_constrained=hard_capacity,
            directed=directed,
            reroute_changed=reroute_changed,
            skip_unaffected=skip_unaffected,
            detail="full",
            threads=None,
            tie_seed=tie_seed,
            affected_baseline=affected_baseline,
        )
        for evaluated, tables in zip(run.summary["evaluated"], run.details):
            if not evaluated:
                skipped.append(tables.scenario)
                continue
            results.append(tables)
    if path_attributes:
        results = [_with_path_attributes(r, links, path_attributes) for r in results]
    if shares is not None:
        results = [_split_result(r, shares, base.classes) for r in results]
    if by_id:
        results = [_with_path_ids(r, links) for r in results]
    return DisruptionResults(
        base=base,
        results=tuple(results),
        skipped=tuple(skipped),
        wall_time_s=time.perf_counter() - start,
    )
