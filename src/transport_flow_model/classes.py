"""Demand classes: extra demand columns that do not change routing.

Demand split into classes, such as trip purpose or mode, is routed on each
OD pair's total. Every path and every remainder of a pair is scaled
uniformly, so splitting a result back by each pair's class shares is exact.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

KEYS = ["origin_id", "destination_id"]
SHARE = "share"


def check_classes(columns: Sequence[str], classes: Sequence[str]) -> None:
    """Raise :class:`ValueError` unless every class column is present and
    none is a core demand column."""
    reserved = {"origin_id", "destination_id", "value", "flow", SHARE}
    clash = [name for name in classes if name in reserved]
    if clash:
        raise ValueError(f"class columns cannot be core columns: {clash}")
    missing = [name for name in classes if name not in columns]
    if missing:
        raise ValueError(f"class columns not in the demand: {missing}")


def class_shares(
    table: pa.Table, classes: Sequence[str], value: str = "value"
) -> pa.Table:
    """Each OD pair's share of ``value`` in each class.

    Returns ``origin_id``, ``destination_id``, the class columns and
    ``share`` (summing to 1 per pair; equal shares where a pair's total is
    zero). Classes keep their order of first appearance.
    """
    frame = table.select([*KEYS, *classes, value]).to_pandas()
    grouped = frame.groupby([*KEYS, *classes], sort=False, dropna=False)[value].sum()
    grouped = grouped.reset_index()
    totals = grouped.groupby(KEYS, sort=False)[value].transform("sum")
    counts = grouped.groupby(KEYS, sort=False)[value].transform("size")
    grouped[SHARE] = np.where(
        totals > 0, grouped[value] / totals.where(totals > 0, 1), 1 / counts
    )
    return pa.Table.from_pandas(grouped[[*KEYS, *classes, SHARE]], preserve_index=False)


def pair_totals(table: pa.Table, classes: Sequence[str]) -> pa.Table:
    """Demand summed over classes: one row per OD pair, in order of first
    appearance, with any columns other than the classes dropped."""
    frame = table.select([*KEYS, "value"]).to_pandas()
    totals = frame.groupby(KEYS, sort=False)["value"].sum().reset_index()
    return pa.Table.from_pandas(
        totals, schema=table.select([*KEYS, "value"]).schema, preserve_index=False
    )


def split_by_class(
    table: pa.Table,
    shares: pa.Table,
    classes: Sequence[str],
    scale: Sequence[str],
) -> pa.Table:
    """One row per row of ``table`` and class of its OD pair, with the class
    columns appended and the ``scale`` columns multiplied by the share.

    Rows of a pair with no shares are kept whole, with null classes. Rows
    keep the order of ``table``; a row's classes follow the order of
    ``shares``.
    """
    if table.num_rows == 0:
        empty = {name: pa.array([], shares.schema.field(name).type) for name in classes}
        for name, column in empty.items():
            table = table.append_column(name, column)
        return table
    left = table.select(KEYS).to_pandas()
    left["_row"] = np.arange(table.num_rows)
    right = shares.to_pandas()
    right["_class_order"] = np.arange(len(right))
    merged = left.merge(right, on=KEYS, how="left", sort=False)
    merged = merged.sort_values(
        ["_row", "_class_order"], kind="stable", na_position="last"
    )
    rows = pa.array(merged["_row"].to_numpy(), pa.int64())
    share = merged[SHARE].fillna(1.0).to_numpy(dtype=float)
    out = table.take(rows)
    for name in scale:
        if name in out.column_names:
            scaled = pc.multiply(pc.cast(out[name], pa.float64()), pa.array(share))
            out = out.set_column(out.column_names.index(name), name, scaled)
    for name in classes:
        values = pa.Array.from_pandas(
            merged[name].reset_index(drop=True), type=shares.schema.field(name).type
        )
        out = out.append_column(name, values)
    return out
