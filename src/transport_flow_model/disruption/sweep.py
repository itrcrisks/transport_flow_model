"""``sweep``: summaries of many scenarios, in parallel."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pyarrow as pa

from transport_flow_model.assignment import (
    AssignmentResult,
)
from transport_flow_model.disruption.engine import (
    _affected_baseline,
    _attribute_overrides,
    _directed,
    _hard_capacity,
    _links_with_base_flow,
    _pair_level_paths,
    _paths_by_id,
    _prepare_engine,
    _reroute_changed,
    _split_result,
    _tie_seed,
    _with_path_attributes,
    _with_path_ids,
)
from transport_flow_model.disruption.results import (
    ScenarioResult,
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
    tie_seed: int | None = None,
    loss_baseline: str = "pair",
) -> SweepResult:
    """Evaluate many disruption scenarios in parallel, as summaries.

    The same evaluation as :func:`disrupt`, for runs of thousands of
    scenarios such as a criticality analysis that fails each asset in turn:
    the baseline paths are parsed once, scenarios run in parallel (``threads``,
    default one per core), and each returns one summary row rather than
    full tables. When several sweeps run at once (as parallel workflow
    jobs), set ``threads`` so that together they do not ask for more
    threads than there are cores. Its ``rerouted_flow``, ``isolated_flow``,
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

    ``on_cost_change``, ``capacity_constrained``, ``directed``,
    ``tie_seed`` and ``loss_baseline`` are as for :func:`disrupt`, as is rerouting at a congested baseline's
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
    run = _Sweep(
        network,
        base,
        measures=measures,
        on_cost_change=on_cost_change,
        capacity_constrained=capacity_constrained,
        directed=directed,
        skip_unaffected=skip_unaffected,
        detail=detail,
        path_attributes=path_attributes,
        path_ids=path_ids,
        threads=threads,
        tie_seed=tie_seed,
        loss_baseline=loss_baseline,
    )
    start = time.perf_counter()
    rows, results = run.evaluate(scenarios)
    summary = pa.Table.from_pylist(rows, schema=run.summary_schema)
    details = None
    if results is not None:
        details = {result.scenario.id: result for result in results}
    return SweepResult(
        summary=summary, details=details, wall_time_s=time.perf_counter() - start
    )


def sweep_iter(
    network: Network,
    scenarios: Sequence[Scenario],
    base: AssignmentResult,
    *,
    measures: Sequence[str] = (),
    on_cost_change: str = "keep",
    capacity_constrained: bool | None = None,
    directed: bool | None = None,
    skip_unaffected: bool = True,
    detail: bool | str = True,
    path_attributes: Sequence[str] = (),
    path_ids: str | None = None,
    chunk_size: int | None = None,
    threads: int | None = None,
    tie_seed: int | None = None,
    loss_baseline: str = "pair",
) -> Iterator[tuple[dict[str, Any], ScenarioResult]]:
    """:func:`sweep`, one scenario at a time: yields each scenario's summary
    row (a dict of the ``SweepResult.summary`` columns) and its
    :class:`ScenarioResult`, in input order.

    Scenarios run in parallel (``threads``, default one per core; set it
    when several sweeps run at once) in chunks of ``chunk_size`` (default
    four per thread), so only one chunk's results are held at once: process each
    result and let it go, and a detailed run over thousands of scenarios
    needs the memory of one chunk rather than of the whole run. The baseline
    is prepared once, when ``sweep_iter`` is called, as are the checks on
    the arguments. ``detail`` is ``True`` (or ``"full"``) or ``"pairs"``;
    the other arguments are as for :func:`sweep`.

    >>> import pandas as pd
    >>> import transport_flow_model as tfm
    >>> network = tfm.Network(
    ...     pd.DataFrame(
    ...         {
    ...             "from_node": ["A", "B", "A"],
    ...             "to_node": ["B", "C", "C"],
    ...             "link_id": ["AB", "BC", "AC"],
    ...             "cost": [1.0, 1.0, 5.0],
    ...         }
    ...     )
    ... )
    >>> demand = tfm.Demand(
    ...     pd.DataFrame({"origin_id": ["A"], "destination_id": ["C"], "flow": [10.0]})
    ... )
    >>> base = tfm.assign(network, demand, include_paths=True)
    >>> scenarios = [tfm.Scenario.remove_links(i, [i]) for i in ("AB", "AC")]
    >>> for row, result in tfm.sweep_iter(network, scenarios, base, detail="pairs"):
    ...     print(row["scenario_id"], row["evaluated"], result.losses["rerouting_loss"].to_pylist())
    AB True [30.0]
    AC False []
    """
    run = _Sweep(
        network,
        base,
        measures=measures,
        on_cost_change=on_cost_change,
        capacity_constrained=capacity_constrained,
        directed=directed,
        skip_unaffected=skip_unaffected,
        detail=detail,
        path_attributes=path_attributes,
        path_ids=path_ids,
        threads=threads,
        tie_seed=tie_seed,
        loss_baseline=loss_baseline,
    )
    if run.level is None:
        raise ValueError(
            'sweep_iter needs detail=True or "pairs"; use sweep for summaries'
        )
    if chunk_size is None:
        chunk_size = 4 * (threads or os.cpu_count() or 1)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")
    scenarios = list(scenarios)

    def results() -> Iterator[tuple[dict[str, Any], ScenarioResult]]:
        for start in range(0, len(scenarios), chunk_size):
            rows, chunk = run.evaluate(scenarios[start : start + chunk_size])
            yield from zip(rows, chunk)

    return results()


class _Sweep:
    """A sweep's baseline, prepared once, and how to shape its results."""

    def __init__(
        self,
        network: Network,
        base: AssignmentResult,
        *,
        measures: Sequence[str],
        on_cost_change: str,
        capacity_constrained: bool | None,
        directed: bool | None,
        skip_unaffected: bool,
        detail: bool | str,
        path_attributes: Sequence[str],
        path_ids: str | None,
        threads: int | None,
        tie_seed: int | None,
        loss_baseline: str,
    ):
        self.level = _detail_level(detail)
        if path_attributes and self.level != "full":
            raise ValueError("path_attributes needs detail=True")
        if base.paths is None:
            raise ValueError("base assignment must include paths (include_paths=True)")
        self.links = _links_with_base_flow(network, base)
        base_paths, self.shares, by_id = _pair_level_paths(base, self.links)
        self.by_id = _paths_by_id(path_ids, by_id)
        self.classes = base.classes
        self.measures = tuple(measures)
        self.path_attributes = tuple(path_attributes)
        self.engine = _prepare_engine(
            self.links,
            base_paths,
            measures=measures,
            capacity_constrained=_hard_capacity(base, capacity_constrained),
            directed=_directed(base, directed),
            reroute_changed=_reroute_changed(on_cost_change),
            skip_unaffected=skip_unaffected,
            detail=self.level,
            threads=threads,
            tie_seed=_tie_seed(base, tie_seed),
            affected_baseline=_affected_baseline(loss_baseline),
        )
        self.summary_schema = pa.schema(
            [
                ("scenario_id", pa.string()),
                ("evaluated", pa.bool_()),
                *[(name, pa.float64()) for name in SUMMARY_TOTALS],
                *[(f"{name}_loss", pa.float64()) for name in self.measures],
            ]
        )

    def evaluate(
        self, scenarios: Sequence[Scenario]
    ) -> tuple[list[dict[str, Any]], list[ScenarioResult] | None]:
        """Summary rows and (with detail) results for ``scenarios``."""
        run = self.engine.run(scenarios)
        columns = run.summary
        rows = []
        for index, scenario in enumerate(scenarios):
            row = {
                "scenario_id": scenario.id,
                "evaluated": bool(columns["evaluated"][index]),
            }
            for name in SUMMARY_TOTALS:
                row[name] = float(columns[name][index])
            for name, values in zip(self.measures, columns["measure_losses"]):
                row[f"{name}_loss"] = float(values[index])
            rows.append(row)
        if run.details is None:
            return rows, None
        return rows, [
            self._finish(result, core_scenario)
            for core_scenario, result in zip(run.core_scenarios, run.details)
        ]

    def _finish(
        self, result: ScenarioResult, core_scenario: Mapping[str, Any]
    ) -> ScenarioResult:
        if self.path_attributes:
            result = _with_path_attributes(
                result,
                self.links,
                self.path_attributes,
                _attribute_overrides(core_scenario, self.measures),
            )
        if self.shares is not None:
            result = _split_result(result, self.shares, self.classes)
        if self.by_id:
            result = _with_path_ids(result, self.links)
        return result


#: Totals in each summary row, after ``scenario_id`` and ``evaluated``.
SUMMARY_TOTALS = (
    "affected_flow",
    "rerouted_flow",
    "isolated_flow",
    "repriced_flow",
    "rerouting_loss",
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
