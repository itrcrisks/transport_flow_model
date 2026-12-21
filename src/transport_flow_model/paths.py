"""Working with path tables: link attributes summed along each path."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

#: Column of link positions (``list<int32>``, in network link order) that
#: replaces ``link_path`` (link ids) in path tables assigned with
#: ``path_ids="index"``. About a quarter the size of string ids, and cheap to
#: split into one row per link (``pyarrow.compute.list_flatten``).
INDEX_PATH = "link_index_path"

#: Path table columns that attribute sums may not replace.
RESERVED_COLUMNS = (
    "origin_id",
    "destination_id",
    "flow",
    "link_path",
    INDEX_PATH,
    "cost",
)


def path_column(paths: pa.Table) -> str:
    """The path column of ``paths``: ``link_path`` (link ids) or
    ``link_index_path`` (link positions)."""
    if INDEX_PATH in paths.column_names:
        return INDEX_PATH
    if "link_path" in paths.column_names:
        return "link_path"
    raise ValueError(f"path table has neither link_path nor {INDEX_PATH}")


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
        found = pc.index_in(flat, value_set=links["link_id"].combine_chunks())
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
    """``paths`` with ``link_path`` (link ids) replaced by
    ``link_index_path`` (positions of the links in ``links``)."""
    if path_column(paths) == INDEX_PATH:
        return paths
    link_paths = paths["link_path"].combine_chunks()
    positions = pc.index_in(
        pc.list_flatten(link_paths), value_set=links["link_id"].combine_chunks()
    )
    if positions.null_count:
        raise ValueError("a path uses a link that is not in the link table")
    index = pa.ListArray.from_arrays(
        _offsets(link_paths), pc.cast(positions, pa.int32())
    )
    column = paths.column_names.index("link_path")
    return paths.set_column(column, INDEX_PATH, index)


def paths_to_ids(paths: pa.Table, links: pa.Table) -> pa.Table:
    """``paths`` with ``link_index_path`` (link positions) replaced by
    ``link_path`` (the ids of those links in ``links``)."""
    if path_column(paths) == "link_path":
        return paths
    index = paths[INDEX_PATH].combine_chunks()
    ids = links["link_id"].combine_chunks().take(pc.list_flatten(index))
    column = paths.column_names.index(INDEX_PATH)
    return paths.set_column(
        column, "link_path", pa.ListArray.from_arrays(_offsets(index), ids)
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
        A path table with an ``link_path`` column of link ids, or an
        ``link_index_path`` column of link positions, as
        ``AssignmentResult.paths`` or ``ScenarioResult.rerouted``.
    links : pyarrow.Table
        The link table (``Network.to_table()``) holding ``link_id`` and the
        attributes.
    attributes : sequence of str
        Link columns to sum, such as ``"time_min"`` or ``"length_km"``. Each
        becomes a ``float64`` column of the same name; a missing value on a
        link counts as zero.
    overrides : mapping, optional
        Per attribute, link id to value, replacing the link table's values
        (as a scenario that changes an attribute does).

    Raises :class:`ValueError` for an attribute that is not a link column,
    for one named as a path column (``origin_id``, ``destination_id``,
    ``flow``, ``link_path``, ``link_index_path`` or ``cost``, whether or not
    ``paths`` has it), and for a path through a link that is not in
    ``links``.
    """
    reserved = [name for name in attributes if name in RESERVED_COLUMNS]
    if reserved:
        raise ValueError(f"path attributes cannot replace path columns: {reserved}")
    missing = [name for name in attributes if name not in links.column_names]
    if missing:
        raise ValueError(f"path attributes not in the link table: {missing}")
    if not attributes:
        return paths

    link_ids = links["link_id"]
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
                pa.array(list(changes), type=link_ids.type),
                value_set=link_ids.combine_chunks(),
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


def path_runs(
    paths: pa.Table,
    links: pa.Table,
    key: str,
    *,
    first: Sequence[str] = (),
    last: Sequence[str] = (),
    sums: Sequence[str] = (),
    skip_nulls: bool = False,
) -> pa.Table:
    """Split each path into runs of consecutive links that share a ``key``.

    A run is a stretch of a path over links with the same non-null value of
    the link column ``key``, such as a ride on one bus route between
    boarding and alighting (``key="route_id"``). A link whose ``key`` is
    null (a walk, a boarding link) ends a run and is in none. This is what
    pricing fares that are not additive over links needs: a stage fare
    depends on where a ride starts and ends, not on its links one by one.

    Parameters
    ----------
    paths : pyarrow.Table
        A path table with ``link_path`` (link ids) or ``link_index_path``
        (link positions), as ``AssignmentResult.paths``.
    links : pyarrow.Table
        The link table, with ``link_id``, ``key`` and the attribute columns.
    key : str
        The link column that defines runs.
    first, last : sequence of str
        Link columns to report at the first and at the last link of each
        run, as ``first_<name>`` and ``last_<name>``; any type. By default
        the value is that of the literal first or last link, null if that
        link's value is null.
    sums : sequence of str
        Numeric link columns to sum over each run's links (nulls count as
        zero), under their own names.
    skip_nulls : bool
        Report the first and last non-null value in each run instead (null
        only if every link of the run has none): for attributes only some
        links carry, such as fare stages set only at fare-stage stops. A
        floating-point NaN is a value, not a null: build the link table with
        ``pa.Table.from_pandas`` or ``pa.array(..., from_pandas=True)`` to
        read NaN as null.

    Returns one row per run, in path order and then run order:
    ``path_row`` (the row of ``paths``), ``run`` (its order within the
    path, from 0), ``key``'s value, ``links`` (how many), then the
    ``first_``, ``last_`` and summed columns. Join it to ``paths`` on
    ``path_row`` for the OD pair and flow.

    >>> import pyarrow as pa
    >>> links = pa.table(
    ...     {
    ...         "link_id": ["walk", "b1", "b2", "b3", "x"],
    ...         "route_id": [None, "42", "42", "77", None],
    ...         "stage_from": [None, 1, 2, 5, None],
    ...         "stage_to": [None, 2, 3, 6, None],
    ...         "minutes": [5.0, 3.0, 4.0, 6.0, 1.0],
    ...     }
    ... )
    >>> paths = pa.table({"link_path": [["walk", "b1", "b2", "x", "b3"]]})
    >>> runs = path_runs(
    ...     paths, links, "route_id",
    ...     first=["stage_from"], last=["stage_to"], sums=["minutes"],
    ... )
    >>> runs.to_pylist()  # doctest: +NORMALIZE_WHITESPACE
    [{'path_row': 0, 'run': 0, 'route_id': '42', 'links': 2,
      'first_stage_from': 1, 'last_stage_to': 3, 'minutes': 7.0},
     {'path_row': 0, 'run': 1, 'route_id': '77', 'links': 1,
      'first_stage_from': 5, 'last_stage_to': 6, 'minutes': 6.0}]
    """
    names = [key, *first, *last, *sums]
    missing = [name for name in names if name not in links.column_names]
    if missing:
        raise ValueError(f"columns not in the link table: {missing}")
    positions, rows = path_link_positions(paths, links)
    codes = pc.dictionary_encode(links[key].combine_chunks()).indices
    code = np.asarray(pc.fill_null(codes, -1), dtype=np.int64)[positions]
    # Links on a run, and where each run starts: a keyed link whose path or
    # key differs from the link before it.
    keyed = code >= 0
    previous_differs = np.ones(positions.size, dtype=bool)
    if positions.size:
        previous_differs[1:] = (rows[1:] != rows[:-1]) | (code[1:] != code[:-1])
    starts = np.flatnonzero(keyed & previous_differs)
    # Each run's links, as the keyed links from its start up to the next start.
    on_run = np.flatnonzero(keyed)
    run_of = np.searchsorted(starts, on_run, side="right") - 1
    counts = np.bincount(run_of, minlength=starts.size)
    ends = starts + counts - 1  # runs are contiguous: keyed, same path and key
    path_row = rows[starts]
    # Order within each path: count from each path's first run.
    index = np.arange(starts.size)
    new_path = np.ones(starts.size, dtype=bool)
    new_path[1:] = path_row[1:] != path_row[:-1]
    run = index - np.maximum.accumulate(np.where(new_path, index, 0))
    columns = {
        "path_row": pa.array(path_row, pa.int64()),
        "run": pa.array(run, pa.int64()),
        key: links[key].take(pa.array(positions[starts], pa.int64())),
        "links": pa.array(counts, pa.int64()),
    }
    for name in first:
        rows_taken = (
            _non_null_ends(links[name], positions, on_run, run_of, starts.size)[0]
            if skip_nulls
            else pa.array(positions[starts], pa.int64())
        )
        columns[f"first_{name}"] = links[name].take(rows_taken)
    for name in last:
        rows_taken = (
            _non_null_ends(links[name], positions, on_run, run_of, starts.size)[1]
            if skip_nulls
            else pa.array(positions[ends], pa.int64())
        )
        columns[f"last_{name}"] = links[name].take(rows_taken)
    for name in sums:
        values = np.asarray(
            pc.fill_null(pc.cast(links[name], pa.float64()), 0.0).to_numpy(
                zero_copy_only=False
            ),
            dtype=float,
        )
        columns[name] = pa.array(
            np.bincount(
                run_of, weights=values[positions[on_run]], minlength=starts.size
            ),
            pa.float64(),
        )
    return pa.table(columns)


def _non_null_ends(
    column: pa.ChunkedArray,
    positions: np.ndarray,
    on_run: np.ndarray,
    run_of: np.ndarray,
    n_runs: int,
) -> tuple[pa.Array, pa.Array]:
    """Per run, the link rows of its first and last link with a non-null
    value in ``column``: null where the run has none."""
    valid = np.asarray(column.is_valid(), dtype=bool)[positions[on_run]]
    runs = run_of[valid]
    rows = positions[on_run][valid]
    # runs is sorted, so a run's first and last valid links are where its
    # value first appears, in order and in reverse.
    present, first_at = np.unique(runs, return_index=True)
    last_at = runs.size - 1 - np.unique(runs[::-1], return_index=True)[1]
    first = np.zeros(n_runs, dtype=np.int64)
    last = np.zeros(n_runs, dtype=np.int64)
    first[present] = rows[first_at]
    last[present] = rows[last_at]
    missing = np.ones(n_runs, dtype=bool)
    missing[present] = False
    return (
        pa.array(first, pa.int64(), mask=missing),
        pa.array(last, pa.int64(), mask=missing),
    )


class LinkPathIndex:
    """Which rows of a path table use each link.

    Built once from a path table (link ids or positions) and the link table;
    each lookup then costs time in proportion to the rows it returns, not to
    the size of the path table. Useful for finding the baseline paths a
    failure affects, as :func:`~transport_flow_model.disrupt` does inside.

    >>> import pyarrow as pa
    >>> links = pa.table({"link_id": ["AB", "BC", "CD"]})
    >>> paths = pa.table({"link_path": [["AB", "BC"], ["BC", "CD"], ["CD"]]})
    >>> index = LinkPathIndex(paths, links)
    >>> index.rows(["BC"]).tolist()
    [0, 1]
    >>> index.rows(["AB", "CD"]).tolist()
    [0, 1, 2]
    """

    def __init__(self, paths: pa.Table, links: pa.Table):
        # A hash index of the link ids, built once: looking ids up against
        # the Arrow array would rebuild one on every call.
        self._positions = pd.Index(links["link_id"].to_pandas())
        positions, parents = path_link_positions(paths, links)
        order = np.argsort(positions, kind="stable")
        self._rows = parents[order]
        counts = np.bincount(positions, minlength=links.num_rows)
        self._starts = np.concatenate([[0], np.cumsum(counts)])

    def rows(self, link_ids: Sequence[Any]) -> np.ndarray:
        """Sorted, distinct path rows that use any of ``link_ids``; ids not
        in the link table are ignored."""
        found = self._find(link_ids)
        found = found[found >= 0]
        if found.size == 0:
            return np.zeros(0, dtype=np.int64)
        parts = [self._rows[self._starts[p] : self._starts[p + 1]] for p in found]
        return np.unique(np.concatenate(parts))

    def rows_by_link(self, link_ids: Sequence[Any]) -> dict[Any, np.ndarray]:
        """For each of ``link_ids``, the path rows that use it (empty for an
        id not in the link table)."""
        return {
            link: (
                np.unique(self._rows[self._starts[p] : self._starts[p + 1]])
                if p >= 0
                else np.zeros(0, dtype=np.int64)
            )
            for link, p in zip(link_ids, self._find(link_ids))
        }

    def _find(self, link_ids: Sequence[Any]) -> np.ndarray:
        """Positions of ``link_ids`` in the link table, -1 where absent."""
        if len(link_ids) == 0:
            return np.zeros(0, dtype=np.int64)
        return self._positions.get_indexer(list(link_ids))
