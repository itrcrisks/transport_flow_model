"""Working with path tables: link attributes summed along each path."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

#: Path table columns that attribute sums may not replace.
RESERVED_COLUMNS = ("origin_id", "destination_id", "flow", "edge_path", "cost")


def sum_link_attributes(
    paths: pa.Table,
    links: pa.Table,
    attributes: Sequence[str],
    *,
    overrides: Mapping[str, Mapping[Any, float]] | None = None,
) -> pa.Table:
    """Add one column per link attribute: its sum over each path's links.

    Parameters
    ----------
    paths : pyarrow.Table
        A path table with an ``edge_path`` column of link ids, as
        ``AssignmentResult.paths`` or ``ScenarioResult.rerouted``.
    links : pyarrow.Table
        The link table (``Network.to_table()``) holding ``edge_id`` and the
        attributes.
    attributes : sequence of str
        Link columns to sum, such as ``"time_min"`` or ``"length_km"``. Each
        becomes a ``float64`` column of the same name; a missing value on a
        link counts as zero.
    overrides : mapping, optional
        Per attribute, link id to value, replacing the link table's values
        (as a scenario that changes an attribute does).

    Raises :class:`ValueError` for an attribute that is not a link column,
    or that would replace one of the path table's own columns, and for a
    path through a link that is not in ``links``.
    """
    reserved = [name for name in attributes if name in RESERVED_COLUMNS]
    if reserved:
        raise ValueError(f"path attributes cannot replace path columns: {reserved}")
    missing = [name for name in attributes if name not in links.column_names]
    if missing:
        raise ValueError(f"path attributes not in the link table: {missing}")
    if not attributes:
        return paths

    edge_ids = links["edge_id"]
    edge_paths = paths["edge_path"].combine_chunks()
    flat = pc.list_flatten(edge_paths)
    parents = np.asarray(pc.list_parent_indices(edge_paths), dtype=np.int64)
    positions = pc.index_in(flat, value_set=edge_ids.combine_chunks())
    if positions.null_count:
        unknown = pc.filter(flat, pc.is_null(positions))[0].as_py()
        raise ValueError(
            f"a path uses link {unknown!r}, which is not in the link table"
        )
    positions = np.asarray(positions, dtype=np.int64)

    for name in attributes:
        values = np.asarray(
            pc.fill_null(pc.cast(links[name], pa.float64()), 0.0).to_numpy(
                zero_copy_only=False
            ),
            dtype=float,
        )
        changes = (overrides or {}).get(name)
        if changes:
            changed = pc.index_in(
                pa.array(list(changes), type=edge_ids.type),
                value_set=edge_ids.combine_chunks(),
            ).to_pylist()
            values = values.copy()
            for position, value in zip(changed, changes.values()):
                if position is not None:
                    values[position] = float(value)
        sums = np.bincount(parents, weights=values[positions], minlength=paths.num_rows)
        column = pa.array(sums, type=pa.float64())
        if name in paths.column_names:
            paths = paths.set_column(paths.column_names.index(name), name, column)
        else:
            paths = paths.append_column(name, column)
    return paths
