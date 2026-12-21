"""Flow assignment: ``assign(network, demand, method=...)``.

The methods live in their own modules (:mod:`.sequential`,
:mod:`.congestion`, :mod:`.msa`) and what they return in :mod:`.results`;
everything public is importable from here.

Backends are registered by name so that new assignment methods (MSA,
Frank-Wolfe, STAQ, ...) can be added without changing the calling code.
Results are :class:`pyarrow.Table` values throughout, and every
:class:`AssignmentResult` carries :class:`Provenance` metadata so runs are
comparable and reproducible.

Implemented methods
-------------------

``"sequential"``
    All-or-nothing sequential loading, optionally capacity-constrained
    (``capacity_constrained``, ``directed``). One pass, no equilibrium.

``"congestion"``
    Loading in rounds with congested link costs recomputed between them,
    from a :class:`~transport_flow_model.LinkCostModel` (``cost_model``),
    optionally capacity-constrained and optionally in fixed demand slices
    (incremental assignment). Each round is a ``"sequential"`` loading
    round, with the same options and outputs. Without a cost model it is
    the Li et al. (2026) Great Britain road model. Options:
    ``cost_model``, ``capacity_constrained``, ``directed``, ``max_rounds``,
    ``slices``, ``saturation_share``, ``saturation_flow``,
    ``residual_tolerance``, ``min_residual_flow``, ``threads``,
    ``progress``, ``tie_seed``, ``vehicle_type`` and ``max_iterations`` (for the Li et al.
    model).

``"msa"``
    Method of successive averages: a user-equilibrium method that averages
    repeated all-or-nothing loads at congested costs with step ``1/k``.
    Options: ``max_iterations``, ``target_gap``, ``time_limit_s``,
    ``cost_model``, ``distance_cost``, ``directed``, ``min_path_share``. It reports a gap trajectory, gets each gap free from
    the next all-or-nothing pass, and with ``include_paths`` returns the
    exact path split of its averaged flows, so it can be a disruption
    baseline. Stopping short of ``target_gap`` warns with
    :class:`~transport_flow_model.ConvergenceWarning` rather than failing.

``"fw"``, ``"bfw"``, ``"staq"``
    Reserved names, registered to stubs that raise
    :class:`NotImplementedError` naming the workplan issue. They are filled
    in, never renamed; see ``docs/adr/0001-assignment-methods-are-registered-backends.md``.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from transport_flow_model.assignment.congestion import _assign_congestion
from transport_flow_model.assignment.msa import _assign_msa
from transport_flow_model.assignment.results import (
    CONGESTED_COLUMNS,
    FLOW_EPSILON,
    AssignmentResult,
    LoadingReport,
    MSAReport,
    Provenance,
    _provenance,
    as_float64,
    link_flows_table,
    reprice_paths,
    with_congested_costs,
)
from transport_flow_model.assignment.sequential import ROUND_COLUMNS, _assign_sequential
from transport_flow_model.classes import (
    check_classes,
    class_shares,
    pair_totals,
    split_by_class,
)
from transport_flow_model.demand import Demand
from transport_flow_model.network import Network
from transport_flow_model.paths import (
    paths_to_ids,
    paths_to_index,
    sum_link_attributes,
)

__all__ = [
    "CONGESTED_COLUMNS",
    "FLOW_EPSILON",
    "METHODS",
    "ROUND_COLUMNS",
    "AssignmentBackend",
    "AssignmentResult",
    "LoadingReport",
    "MSAReport",
    "Provenance",
    "as_float64",
    "assign",
    "link_flows_table",
    "register_method",
    "reprice_paths",
    "with_congested_costs",
]


#: A backend takes the network, the demand and ``include_paths``, plus its
#: own options, and returns a dict of outputs. Its paths may name links by
#: position (``link_index_path``, as the built-in backends do) or by id;
#: :func:`assign` converts them to what the caller asked for.
AssignmentBackend = Callable[..., dict]

#: Registered assignment backends, keyed by method name.
METHODS: dict[str, AssignmentBackend] = {}


def register_method(name: str) -> Callable[[AssignmentBackend], AssignmentBackend]:
    """Register an assignment backend under ``name`` for :func:`assign`."""

    def decorator(backend: AssignmentBackend) -> AssignmentBackend:
        METHODS[name] = backend
        return backend

    return decorator


def assign(
    network: Network,
    demand: Demand,
    method: str = "sequential",
    *,
    include_paths: bool = False,
    path_ids: str = "id",
    path_attributes: Sequence[str] = (),
    background: AssignmentResult | None = None,
    classes: Sequence[str] = (),
    seed: int | None = None,
    **options: Any,
) -> AssignmentResult:
    """Assign OD demand to least-cost network paths.

    Parameters
    ----------
    network : Network
        Immutable network; must carry a ``cost`` link attribute (and
        ``capacity`` for capacity-constrained methods).
    demand : Demand
        OD demand; ids must be network node ids.
    method : str
        Assignment method name; see :data:`METHODS` for what is available.
        ``"sequential"`` and ``"msa"`` are implemented.
    include_paths : bool
        Also return per-path detail (costs memory on large problems). For
        ``"msa"`` this is the exact split of its averaged flows over the
        paths its passes used.
    path_ids : {"id", "index"}
        How ``paths`` names links: ``"id"`` (default) as ``link_path``,
        lists of link ids; ``"index"`` as ``link_index_path``, lists of link
        positions in network link order: about a quarter the size, and cheap
        to split into one row per link (see
        :class:`~transport_flow_model.LinkPathIndex`).
    path_attributes : sequence of str
        Link columns (such as ``"time_min"`` or ``"length_km"``) to sum
        along each path, as extra ``paths`` columns of the same name; see
        :func:`~transport_flow_model.sum_link_attributes`. Needs
        ``include_paths``.
    background : AssignmentResult, optional
        A previous result whose link flows are already on the network (for
        example trips of another kind assigned first). They take up
        capacity, and are returned separately from the flow assigned now;
        see below. ``"sequential"``, ``"congestion"`` and ``"msa"``.
    classes : sequence of str
        Demand columns that classify trips, such as ``"purpose"`` or
        ``"mode"``, without changing how they are routed. Each OD pair is
        routed on its total over its classes, and ``paths`` and
        ``unassigned`` come back split by class (with those columns), in
        proportion to the pair's demand in each class. The split is exact:
        a pair's paths and remainder are all scaled alike.
    seed : int, optional
        Random seed, recorded in provenance; deterministic methods ignore it.
    **options
        Method-specific options, declared by the backend:

        - ``"sequential"``: ``capacity_constrained``, ``directed``,
          ``max_rounds``, ``residual_tolerance``, ``min_residual_flow``,
          ``threads``, ``progress``, ``tie_seed``.
        - ``"msa"``: ``max_iterations``, ``target_gap``, ``time_limit_s``,
          ``cost_model``, ``distance_cost``, ``directed``, ``tie_seed``.

        Of two paths that cost the same (to within ``1e-9``), the one whose
        links come earlier in the network table wins. ``tie_seed`` (all
        methods) breaks such ties by a random order of the links drawn from
        that seed instead: assign with a few seeds to see how much flows on
        parallel links, such as parallel bus routes, depend on which path
        wins.

        An option the chosen method does not declare raises
        :class:`TypeError`.

    Flow already on the links before this assignment, given as a
    ``background_flow`` link column (or, as before, a ``flow`` column) or
    as ``background``, counts as capacity taken: capacity-constrained
    assignment only loads what fits in the rest. ``link_flows`` then holds
    ``background_flow``, ``assigned_flow`` (this assignment's) and ``flow``
    (their sum); without background flow it holds ``flow`` only. For
    ``"msa"`` background flow enters the congested costs; capacity is not a
    hard limit there.
    """
    try:
        backend = METHODS[method]
    except KeyError:
        raise ValueError(
            f"Unknown assignment method {method!r}; "
            f"available: {', '.join(sorted(METHODS))}"
        ) from None
    if path_attributes and not include_paths:
        raise ValueError("path_attributes needs include_paths=True")
    if path_ids not in ("id", "index"):
        raise ValueError(f'path_ids must be "id" or "index", got {path_ids!r}')
    if classes:
        check_classes(demand.to_table().column_names, classes)
        shares = class_shares(demand.to_table(), classes)
        demand = Demand(pair_totals(demand.to_table(), classes))
    background_flow = _background_flow(network, background)
    run_network = network
    if background_flow is not None:
        if method not in ("sequential", "congestion", "msa"):
            raise NotImplementedError(
                "background flow is only supported by the sequential, congestion "
                f"and msa methods, not {method!r}"
            )
        table = network.to_table()
        table = table.drop_columns(
            [name for name in ("flow", "background_flow") if name in table.column_names]
        )
        # The core counts a link "flow" column as capacity already taken.
        run_network = Network(table.append_column("flow", background_flow))
    start = time.perf_counter()
    output = backend(run_network, demand, include_paths=include_paths, **options)
    if background_flow is not None:
        output["link_flows"] = _split_background(output["link_flows"], background_flow)
    if path_attributes and output.get("paths") is not None:
        output["paths"] = sum_link_attributes(
            output["paths"], network.to_table(), path_attributes
        )
    if classes:
        if output.get("paths") is not None:
            output["paths"] = split_by_class(output["paths"], shares, classes, ["flow"])
        output["unassigned"] = split_by_class(
            output["unassigned"], shares, classes, ["flow"]
        )
    if output.get("paths") is not None:
        # Backends write link positions; ids are converted once, here.
        convert = paths_to_ids if path_ids == "id" else paths_to_index
        output["paths"] = convert(output["paths"], network.to_table())
    wall_time_s = time.perf_counter() - start
    return AssignmentResult(
        link_flows=output["link_flows"],
        skims=output["skims"],
        unassigned=output["unassigned"],
        paths=output.get("paths"),
        classes=tuple(classes),
        rounds=output.get("rounds"),
        report=output.get("report"),
        capacity=output["capacity"],
        method_options=_method_options(backend, options, output),
        provenance=_provenance(
            method,
            options,
            output.get("iterations", 0),
            output.get("relative_gap"),
            wall_time_s,
            seed,
        ),
    )


def _method_options(
    backend: AssignmentBackend, options: Mapping[str, Any], output: Mapping[str, Any]
) -> dict[str, Any]:
    """The options a backend ran with: its parameter defaults, the options
    given, and what it resolved itself (``directed``)."""
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(backend).parameters.items()
        if parameter.default is not inspect.Parameter.empty and name not in _NOT_OPTIONS
    }
    return {**defaults, **options, "directed": output["directed"]}


#: Backend parameters that are not method options.
_NOT_OPTIONS = frozenset({"network", "demand", "include_paths"})


def _background_flow(
    network: Network, background: AssignmentResult | None
) -> pa.Array | None:
    """Flow already on each link (``float64``, network link order), or None."""
    table = network.to_table()
    columns = [
        name for name in ("background_flow", "flow") if name in table.column_names
    ]
    if len(columns) == 2:
        raise ValueError(
            "the network has both background_flow and flow columns; keep one"
        )
    if background is not None:
        if columns:
            raise ValueError(
                f"the network already has a {columns[0]} column; pass background flow "
                "either as a column or as background=, not both"
            )
        previous = background.link_flows
        positions = pc.index_in(table["link_id"], previous["link_id"].combine_chunks())
        flows = pc.take(pc.cast(previous["flow"], pa.float64()), positions)
        return pc.fill_null(flows, 0.0).combine_chunks()
    if not columns:
        return None
    return pc.fill_null(pc.cast(table[columns[0]], pa.float64()), 0.0).combine_chunks()


def _split_background(link_flows: pa.Table, background_flow: pa.Array) -> pa.Table:
    """Link flows with ``background_flow`` and ``assigned_flow`` columns
    before ``flow``, their sum."""
    total = pc.cast(link_flows["flow"], pa.float64())
    index = link_flows.column_names.index("flow")
    link_flows = link_flows.add_column(index, "background_flow", background_flow)
    return link_flows.add_column(
        index + 1, "assigned_flow", pc.subtract(total, background_flow)
    )


def _not_implemented(name: str, issue: str) -> AssignmentBackend:
    def backend(*args: Any, **kwargs: Any) -> dict:
        raise NotImplementedError(
            f"Assignment method {name!r} is planned but not implemented yet "
            f"(workplan {issue})"
        )

    return backend


METHODS["sequential"] = _assign_sequential
METHODS["congestion"] = _assign_congestion
METHODS["msa"] = _assign_msa
METHODS["fw"] = _not_implemented("fw", "ws2-03")
METHODS["bfw"] = _not_implemented("bfw", "ws2-03")
METHODS["staq"] = _not_implemented("staq", "ws2-06")
