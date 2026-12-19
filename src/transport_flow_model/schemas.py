"""Column layouts of the package's result tables, and their empty forms.

Every result table is a :class:`pyarrow.Table`; these are the columns each
kind has, in order. Flows, costs and demand values are ``float64``; OD ids
take the type of the network's node ids.
"""

from __future__ import annotations

import pyarrow as pa

#: Per-path table (``AssignmentResult.paths``, ``ScenarioResult.rerouted``,
#: ``repriced``). With ``path_ids="index"`` the path column is
#: ``edge_index_path`` instead of ``edge_path``.
PATH_COLUMNS = ("origin_id", "destination_id", "flow", "edge_path", "cost")
#: Demand that could not be assigned or rerouted, with why.
UNASSIGNED_COLUMNS = ("origin_id", "destination_id", "value", "reason")
#: Per-OD least cost (``AssignmentResult.skims``).
SKIM_COLUMNS = ("origin_id", "destination_id", "cost")
#: Per-OD rerouting losses (``ScenarioResult.losses``).
LOSS_COLUMNS = (
    "origin_id",
    "destination_id",
    "flow",
    "initial_cost",
    "disrupted_cost",
    "rerouting_loss",
)
#: Per-OD spillover losses (``ScenarioResult.spillover``).
SPILLOVER_COLUMNS = (
    "origin_id",
    "destination_id",
    "flow",
    "initial_cost",
    "disrupted_cost",
    "spillover_loss",
)


def empty(
    columns: tuple[str, ...], id_type: pa.DataType | None = None, **types: pa.DataType
) -> pa.Table:
    """An empty table with ``columns``: OD ids of ``id_type``, ``reason`` a
    string, paths as given in ``types``, everything else ``float64``."""

    def type_of(name: str) -> pa.DataType:
        if name in types:
            return types[name]
        if name in ("origin_id", "destination_id"):
            return id_type or pa.int64()
        if name == "reason":
            return pa.string()
        return pa.float64()

    return pa.table({name: pa.array([], type=type_of(name)) for name in columns})
