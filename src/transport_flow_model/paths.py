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


def path_link_positions(
    paths: pa.Table, links: pa.Table
) -> tuple[np.ndarray, np.ndarray]:
    """Every link of every path: its position in ``links`` and its path row.

    Takes either path column. Raises :class:`ValueError` for a link id not
    in ``links`` or a position past the last link.
    """
    column = path_column(paths)
    lists = paths[column].combine_chunks()
    flat = pc.list_flatten(lists)
    if column == INDEX_PATH:
        positions = np.asarray(pc.cast(flat, pa.int64()), dtype=np.int64)
        if positions.size and positions.max() >= links.num_rows:
            raise ValueError(f"{INDEX_PATH} holds a position past the last link")
    else:
        found = pc.index_in(flat, value_set=links["edge_id"].combine_chunks())
        if found.null_count:
            unknown = pc.filter(flat, pc.is_null(found))[0].as_py()
            raise ValueError(
                f"a path uses link {unknown!r}, which is not in the link table"
            )
        positions = np.asarray(found, dtype=np.int64)
    rows = np.asarray(pc.list_parent_indices(lists), dtype=np.int64)
    return positions, rows


def merge_paths(paths: pa.Table, drop: Sequence[str] = ()) -> pa.Table:
    """One row per OD pair and path, with flows summed and the first row's
    other values, in order of first appearance; ``drop`` names columns to
    leave out (class columns, say)."""
    column = path_column(paths)
    lists = paths[column].combine_chunks()
    key = pc.binary_join(
        pa.ListArray.from_arrays(lists.offsets, pc.cast(lists.flatten(), pa.string())),
        "\x1f",
    )
    keyed = pa.table(
        {
            "origin_id": paths["origin_id"],
            "destination_id": paths["destination_id"],
            "_key": key,
            "flow": pc.cast(paths["flow"], pa.float64()),
            "_row": pa.array(np.arange(paths.num_rows)),
        }
    )
    grouped = (
        keyed.group_by(["origin_id", "destination_id", "_key"], use_threads=False)
        .aggregate([("flow", "sum"), ("_row", "min")])
        .sort_by("_row_min")
    )
    out = paths.drop_columns(list(drop)).take(grouped["_row_min"])
    return out.set_column(out.column_names.index("flow"), "flow", grouped["flow_sum"])


def pair_means(
    paths: pa.Table, value: pa.Array | pa.ChunkedArray | None = None
) -> pa.Table:
    """Per OD pair: total ``flow`` and the flow-weighted ``mean`` of
    ``value`` (one per row; the ``cost`` column by default)."""
    flow = pc.cast(paths["flow"], pa.float64())
    value = paths["cost"] if value is None else value
    grouped = (
        pa.table(
            {
                "origin_id": paths["origin_id"],
                "destination_id": paths["destination_id"],
                "flow": flow,
                "weighted": pc.multiply(flow, pc.cast(value, pa.float64())),
            }
        )
        .group_by(["origin_id", "destination_id"], use_threads=False)
        .aggregate([("flow", "sum"), ("weighted", "sum")])
    )
    return pa.table(
        {
            "origin_id": grouped["origin_id"],
            "destination_id": grouped["destination_id"],
            "flow": grouped["flow_sum"],
            "mean": pc.divide(grouped["weighted_sum"], grouped["flow_sum"]),
        }
    )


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
    positions, parents = path_link_positions(paths, links)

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
        positions, parents = path_link_positions(paths, links)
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
