"""Working with path tables: link attributes summed along each path."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

#: Column of link positions (``list<int32>``, in network link order) that
#: replaces ``edge_path`` (link ids) in path tables assigned with
#: ``path_ids="index"``. About a quarter the size of string ids, and cheap to
#: split into one row per link (``pyarrow.compute.list_flatten``).
INDEX_PATH = "edge_index_path"

#: Path table columns that attribute sums may not replace.
RESERVED_COLUMNS = (
    "origin_id",
    "destination_id",
    "flow",
    "edge_path",
    INDEX_PATH,
    "cost",
)


def path_column(paths: pa.Table) -> str:
    """The path column of ``paths``: ``edge_path`` (link ids) or
    ``edge_index_path`` (link positions)."""
    if INDEX_PATH in paths.column_names:
        return INDEX_PATH
    if "edge_path" in paths.column_names:
        return "edge_path"
    raise ValueError(f"path table has neither edge_path nor {INDEX_PATH}")


def path_columns(paths: pa.Table) -> list[str]:
    """The core path table columns of ``paths``, in order."""
    return ["origin_id", "destination_id", "flow", path_column(paths), "cost"]


def paths_to_index(paths: pa.Table, links: pa.Table) -> pa.Table:
    """``paths`` with ``edge_path`` (link ids) replaced by
    ``edge_index_path`` (positions of the links in ``links``)."""
    if path_column(paths) == INDEX_PATH:
        return paths
    edge_paths = paths["edge_path"].combine_chunks()
    positions = pc.index_in(
        pc.list_flatten(edge_paths), value_set=links["edge_id"].combine_chunks()
    )
    if positions.null_count:
        raise ValueError("a path uses a link that is not in the link table")
    index = pa.ListArray.from_arrays(
        _offsets(edge_paths), pc.cast(positions, pa.int32())
    )
    column = paths.column_names.index("edge_path")
    return paths.set_column(column, INDEX_PATH, index)


def paths_to_ids(paths: pa.Table, links: pa.Table) -> pa.Table:
    """``paths`` with ``edge_index_path`` (link positions) replaced by
    ``edge_path`` (the ids of those links in ``links``)."""
    if path_column(paths) == "edge_path":
        return paths
    index = paths[INDEX_PATH].combine_chunks()
    ids = links["edge_id"].combine_chunks().take(pc.list_flatten(index))
    column = paths.column_names.index(INDEX_PATH)
    return paths.set_column(
        column, "edge_path", pa.ListArray.from_arrays(_offsets(index), ids)
    )


def _offsets(lists: pa.ListArray | pa.LargeListArray) -> pa.Array:
    """``int32`` offsets of ``lists`` from zero, for rebuilding a list array
    over its flattened values."""
    lengths = np.asarray(pc.fill_null(pc.list_value_length(lists), 0), dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    return pa.array(offsets, type=pa.int32())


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
        A path table with an ``edge_path`` column of link ids, or an
        ``edge_index_path`` column of link positions, as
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
    column = path_column(paths)
    edge_paths = paths[column].combine_chunks()
    flat = pc.list_flatten(edge_paths)
    parents = np.asarray(pc.list_parent_indices(edge_paths), dtype=np.int64)
    if column == INDEX_PATH:
        positions = pc.cast(flat, pa.int64())
        if pc.any(pc.greater_equal(positions, links.num_rows)).as_py():
            raise ValueError(f"{INDEX_PATH} holds a position past the last link")
    else:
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
