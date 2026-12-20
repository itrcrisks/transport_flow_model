"""What an assignment returns: :class:`AssignmentResult`, its reports and
provenance, and the helpers that build its tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from transport_flow_model import core
from transport_flow_model.cost_models import (
    LinkCostModel,
)
from transport_flow_model.paths import (
    sum_link_attributes,
)
from transport_flow_model.schemas import (
    SKIM_COLUMNS,
    UNASSIGNED_COLUMNS,
    empty,
)

#: Below this, a round's loaded flow counts as zero in ``"congestion"``.
FLOW_EPSILON = 1.0e-9


@dataclass(frozen=True)
class Provenance:
    """How an assignment result was produced."""

    method: str
    options: Mapping[str, Any] = field(default_factory=dict)
    iterations: int = 0
    relative_gap: float | None = None
    wall_time_s: float | None = None
    seed: int | None = None
    package_version: str = ""
    core_version: str = ""


@dataclass(frozen=True)
class LoadingReport:
    """How a loading that respects link capacity ended (``"sequential"`` and
    ``"congestion"``).

    ``flow_below_tolerance`` is the flow left unassigned by
    ``residual_tolerance`` or ``min_residual_flow``; ``flow_at_max_rounds``
    the flow still pending when ``max_rounds`` ran out; ``stopped`` whether
    a progress callback stopped the run. Each also appears, per OD pair, in
    ``AssignmentResult.unassigned``.
    """

    flow_below_tolerance: float = 0.0
    flow_at_max_rounds: float = 0.0
    stopped: bool = False


@dataclass(frozen=True)
class MSAReport:
    """How an ``"msa"`` run ended.

    ``stop`` is why it stopped: ``"converged"`` (``target_gap`` reached),
    ``"max_iterations"`` or ``"time_limit"``. ``gap_history`` is the
    relative gap measured on each pass after the first, its last value
    ``provenance.relative_gap``. With ``min_path_share``,
    ``paths_dropped`` counts the paths it dropped and ``path_flow_moved``
    the flow it moved to their pairs' other paths.
    """

    stop: str
    gap_history: tuple[float, ...] = ()
    paths_dropped: int = 0
    path_flow_moved: float = 0.0


@dataclass(frozen=True)
class AssignmentResult:
    """Result of assigning demand to a network.

    All tables are :class:`pyarrow.Table`:

    - ``link_flows``: the network link table plus a ``flow`` column, in
      network link order.
    - ``skims``: per OD pair, the flow-weighted mean ``cost`` over its
      assigned paths.
    - ``unassigned``: OD demand (``origin_id``, ``destination_id``,
      ``flow``) that could not be assigned, with a ``reason`` per row:
      ``no_path`` (unreachable even ignoring capacity), ``capacity`` (every
      path has a full link), ``tolerance`` (a remainder dropped by
      ``residual_tolerance`` or ``min_residual_flow``), ``max_rounds`` or
      ``stopped``. A pair can have one row per reason, so sum by pair
      before joining it to per-pair tables, or use
      :meth:`unassigned_by_pair`.
    - ``paths``: per-path detail (``origin_id``, ``destination_id``,
      ``flow``, ``link_path``, ``cost``), one row per OD pair and path;
      only populated when ``assign(..., include_paths=True)``.
    - ``rounds``: for capacity-constrained ``"sequential"`` assignment, one
      row per loading round (``round``, ``origins_searched``,
      ``pairs_routed``, ``pairs_pending``, ``flow_pending``, ``flow_loaded``,
      ``links_saturated``, ``seconds``); ``None`` for other methods.

    ``report`` says how the method ended: a :class:`LoadingReport` for
    ``"sequential"`` and ``"congestion"``, an :class:`MSAReport` (with the
    gap history) for ``"msa"``, and ``None`` for tables reloaded with
    :meth:`from_tables`.

    ``capacity`` says how the method read link ``capacity``: ``"hard"`` (a
    limit no flow exceeds), ``"soft"`` (a cost-curve parameter, as in
    ``"msa"``) or ``"none"`` (ignored); ``None`` when unknown (tables
    reloaded without saying). ``method_options`` holds the options the
    method ran with, defaults included and live objects (a cost model, say)
    as given: what :func:`~transport_flow_model.disrupt` uses to reroute the
    way the baseline was assigned. ``provenance`` records the run in plain,
    serialisable values.
    """

    link_flows: pa.Table
    skims: pa.Table
    unassigned: pa.Table
    provenance: Provenance
    paths: pa.Table | None = None
    classes: tuple[str, ...] = ()
    rounds: pa.Table | None = None
    report: LoadingReport | MSAReport | None = None
    capacity: str | None = None
    method_options: Mapping[str, Any] = field(default_factory=dict)

    def unassigned_by_pair(self) -> pa.Table:
        """``unassigned`` summed over reasons: one row per OD pair (and
        class, if assigned with ``classes``) with its total unassigned
        ``flow``.

        >>> import pyarrow as pa
        >>> result = AssignmentResult.from_tables(
        ...     pa.table({"link_id": ["AB"], "flow": [0.0]}),
        ...     unassigned=pa.table(
        ...         {
        ...             "origin_id": ["A", "A"],
        ...             "destination_id": ["B", "B"],
        ...             "flow": [2.0, 1.0],
        ...             "reason": ["capacity", "max_rounds"],
        ...         }
        ...     ),
        ... )
        >>> result.unassigned_by_pair().to_pylist()
        [{'origin_id': 'A', 'destination_id': 'B', 'flow': 3.0}]
        """
        keys = ["origin_id", "destination_id", *self.classes]
        totals = self.unassigned.group_by(keys, use_threads=False).aggregate(
            [("flow", "sum")]
        )
        return totals.select([*keys, "flow_sum"]).rename_columns([*keys, "flow"])

    @classmethod
    def from_tables(
        cls,
        link_flows: pa.Table,
        *,
        paths: pa.Table | None = None,
        skims: pa.Table | None = None,
        unassigned: pa.Table | None = None,
        provenance: Provenance | None = None,
        classes: Sequence[str] = (),
        capacity: str | None = None,
        method_options: Mapping[str, Any] | None = None,
    ) -> AssignmentResult:
        """Wrap previously saved tables (e.g. reloaded from CSV/Parquet).

        ``classes`` names the class columns of ``paths`` if it was assigned
        with ``classes``, so that disruption results are split the same way.
        ``capacity`` and ``method_options`` say how it was assigned (see
        the class docs), for disruption to follow.
        """
        if capacity not in (None, "hard", "soft", "none"):
            raise ValueError(
                f'capacity must be "hard", "soft" or "none", got {capacity!r}'
            )
        if skims is None and paths is not None:
            skims = _skims_from_paths(paths)
        return cls(
            link_flows=link_flows,
            skims=skims if skims is not None else empty(SKIM_COLUMNS),
            unassigned=(
                unassigned if unassigned is not None else empty(UNASSIGNED_COLUMNS)
            ),
            provenance=provenance or _provenance("loaded", {}, 0, None, None, None),
            paths=paths,
            classes=tuple(classes),
            capacity=capacity,
            method_options=dict(method_options or {}),
        )


def link_flows_table(links: pa.Table, network_flows: pa.Table) -> pa.Table:
    """Attach per-link ``flow`` (``float64``) to a link table, preserving
    link order.

    Parameters
    ----------
    links : pyarrow.Table
        Link table to attach flows to; any existing ``flow`` column is
        replaced.
    network_flows : pyarrow.Table
        Per-link flows keyed by ``link_id``; links not present get zero.
    """
    positions = pc.index_in(links["link_id"], network_flows["link_id"].combine_chunks())
    flows = pc.fill_null(pc.take(network_flows["flow"], positions), 0)
    if "flow" in links.column_names:
        links = links.drop_columns(["flow"])
    table = links.append_column("flow", flows)
    return as_float64(table, ("flow",))


def as_float64(
    table: pa.Table, columns: tuple[str, ...] = ("flow", "cost")
) -> pa.Table:
    """Cast the named numeric columns of ``table`` to ``float64``.

    Result tables always carry flows, costs and demand values as
    ``float64``, whatever the values happen to be, so that their types do
    not depend on the data (whole-number flows used to come back as
    ``int64``).
    """
    for name in columns:
        if name not in table.column_names:
            continue
        column = table[name]
        if column.type != pa.float64() and (
            pa.types.is_integer(column.type) or pa.types.is_floating(column.type)
        ):
            table = table.set_column(
                table.column_names.index(name), name, pc.cast(column, pa.float64())
            )
    return table


#: Link columns of a congested result: the cost model at the final flows.
CONGESTED_COLUMNS = ("congested_cost", "congested_time")


def with_congested_costs(
    link_flows: pa.Table, model: LinkCostModel, flows: Any
) -> pa.Table:
    """``link_flows`` with ``congested_cost`` and ``congested_time``: the
    cost model's link cost and travel time at ``flows``.

    A result that carries them is priced at congested costs, and
    :func:`~transport_flow_model.disrupt` reroutes from it at those costs.
    """
    flows = np.asarray(flows, dtype="float64")
    for name, values in (
        ("congested_cost", model.cost(flows)),
        ("congested_time", model.time(flows)),
    ):
        column = pa.array(np.asarray(values, dtype="float64"), type=pa.float64())
        if name in link_flows.column_names:
            link_flows = link_flows.set_column(
                link_flows.column_names.index(name), name, column
            )
        else:
            link_flows = link_flows.append_column(name, column)
    return link_flows


def reprice_paths(paths: pa.Table, link_flows: pa.Table) -> pa.Table:
    """``paths`` with ``cost`` the sum of ``congested_cost`` along each path."""
    if paths.num_rows == 0:
        return paths
    priced = sum_link_attributes(
        paths.drop_columns(["cost"]),
        link_flows.select(["link_id", "congested_cost"]),
        ["congested_cost"],
    )
    cost = priced["congested_cost"]
    priced = priced.drop_columns(["congested_cost"])
    return priced.add_column(paths.column_names.index("cost"), "cost", cost)


def _skims_from_paths(paths: pa.Table) -> pa.Table:
    """Flow-weighted mean path cost per OD pair."""
    if paths.num_rows == 0:
        return empty(SKIM_COLUMNS, paths["origin_id"].type)
    weighted = paths.append_column(
        "_flow_cost",
        pc.multiply(
            pc.cast(paths["flow"], pa.float64()),
            pc.cast(paths["cost"], pa.float64()),
        ),
    )
    grouped = weighted.group_by(
        ["origin_id", "destination_id"], use_threads=False
    ).aggregate([("flow", "sum"), ("_flow_cost", "sum")])
    cost = pc.divide(
        grouped["_flow_cost_sum"], pc.cast(grouped["flow_sum"], pa.float64())
    )
    return pa.table(
        {
            "origin_id": grouped["origin_id"],
            "destination_id": grouped["destination_id"],
            "cost": cost,
        }
    )


def _provenance(
    method: str,
    options: Mapping[str, Any],
    iterations: int,
    relative_gap: float | None,
    wall_time_s: float | None,
    seed: int | None,
) -> Provenance:
    return Provenance(
        method=method,
        options={name: _describe(value) for name, value in options.items()},
        iterations=iterations,
        relative_gap=relative_gap,
        wall_time_s=wall_time_s,
        seed=seed,
        package_version=_package_version(),
        core_version=core.version(),
    )


def _describe(value: Any) -> Any:
    """``value`` as a plain, serialisable description: numbers, strings,
    and lists of them as they are; anything else by its class name."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)) and all(
        item is None or isinstance(item, (bool, int, float, str)) for item in value
    ):
        return list(value)
    return type(value).__name__


def _package_version() -> str:
    from transport_flow_model import __version__

    return __version__
