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


class LinkPathIndex:
    """Which rows of a path table use each link.

    Built once from a path table (link ids or positions) and the link table;
    each lookup then costs time in proportion to the rows it returns, not to
    the size of the path table. Useful for finding the baseline paths a
    failure affects, as :func:`~transport_flow_model.disrupt` does inside.

    >>> import pyarrow as pa
    >>> links = pa.table({"edge_id": ["AB", "BC", "CD"]})
    >>> paths = pa.table({"edge_path": [["AB", "BC"], ["BC", "CD"], ["CD"]]})
    >>> index = LinkPathIndex(paths, links)
    >>> index.rows(["BC"]).tolist()
    [0, 1]
    >>> index.rows(["AB", "CD"]).tolist()
    [0, 1, 2]
    """

    def __init__(self, paths: pa.Table, links: pa.Table):
        self._edge_ids = links["edge_id"].combine_chunks()
        column = path_column(paths)
        edge_paths = paths[column].combine_chunks()
        flat = pc.list_flatten(edge_paths)
        if column == INDEX_PATH:
            positions = np.asarray(flat, dtype=np.int64)
        else:
            found = pc.index_in(flat, value_set=self._edge_ids)
            if found.null_count:
                raise ValueError("a path uses a link that is not in the link table")
            positions = np.asarray(found, dtype=np.int64)
        parents = np.asarray(pc.list_parent_indices(edge_paths), dtype=np.int64)
        order = np.argsort(positions, kind="stable")
        self._rows = parents[order]
        counts = np.bincount(positions, minlength=links.num_rows)
        self._starts = np.concatenate([[0], np.cumsum(counts)])

    def rows(self, link_ids: Sequence[Any]) -> np.ndarray:
        """Sorted, distinct path rows that use any of ``link_ids``; ids not
        in the link table are ignored."""
        if len(link_ids) == 0:
            return np.zeros(0, dtype=np.int64)
        positions = pc.index_in(
            pa.array(list(link_ids), type=self._edge_ids.type), value_set=self._edge_ids
        )
        found = [p for p in positions.to_pylist() if p is not None]
        if not found:
            return np.zeros(0, dtype=np.int64)
        parts = [self._rows[self._starts[p] : self._starts[p + 1]] for p in found]
        return np.unique(np.concatenate(parts))

    def rows_by_link(self, link_ids: Sequence[Any]) -> dict[Any, np.ndarray]:
        """For each of ``link_ids``, the path rows that use it (empty for an
        id not in the link table)."""
        positions = pc.index_in(
            pa.array(list(link_ids), type=self._edge_ids.type), value_set=self._edge_ids
        ).to_pylist()
        return {
            link: (
                np.unique(self._rows[self._starts[p] : self._starts[p + 1]])
                if p is not None
                else np.zeros(0, dtype=np.int64)
            )
            for link, p in zip(link_ids, positions)
        }
