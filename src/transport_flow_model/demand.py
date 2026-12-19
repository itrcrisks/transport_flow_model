"""Origin-destination demand for the v0 assignment API.

:class:`Demand` stores demand in COO form — parallel ``origin_id``,
``destination_id`` and ``flow`` columns — as a :class:`pyarrow.Table`.
Identifiers refer to network nodes; where demand is defined between zones
that differ from network nodes (e.g. split TNTP centroids), optional
``origin_zone`` / ``destination_zone`` columns carry the zone identifiers
alongside the node-level ids.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from transport_flow_model.network import _renamed_hint

#: Canonical demand table columns; ``origin_zone`` and ``destination_zone``
#: are optional extras for zone<->node bookkeeping.
DEMAND_COLUMNS = ("origin_id", "destination_id", "flow")


class Demand:
    """Immutable origin-destination demand in COO form."""

    def __init__(
        self,
        od: pa.Table | pd.DataFrame,
        columns: Mapping[str, str] | None = None,
    ):
        table = _as_table(od)
        if columns:
            table = table.rename_columns(
                [columns.get(name, name) for name in table.column_names]
            )
        missing = [c for c in DEMAND_COLUMNS if c not in table.column_names]
        if missing:
            raise ValueError(
                f"Missing required demand columns: {missing}"
                + _renamed_hint(table.column_names, {"value": "flow"})
            )
        if not pa.types.is_floating(table["flow"].type):
            table = table.set_column(
                table.column_names.index("flow"),
                "flow",
                pc.cast(table["flow"], pa.float64()),
            )
        self._table = table.combine_chunks()

    @classmethod
    def from_dataframe(
        cls,
        od: pd.DataFrame,
        columns: Mapping[str, str] | None = None,
    ) -> Demand:
        """Build from a pandas dataframe of origin/destination/flow rows."""
        return cls(od, columns=columns)

    @classmethod
    def from_tntp(cls, instance: Any) -> Demand:
        """Build from a parsed ``TNTPInstance`` (requires its trip matrix).

        Node-level ids reflect any centroid splitting done by the TNTP
        reader; the original zone ids are kept in ``origin_zone`` and
        ``destination_zone`` columns.
        """
        from transport_flow_model import io

        if not isinstance(instance, io.TNTPInstance):
            raise TypeError(
                "from_tntp expects a TNTPInstance; parse files with io.read_tntp"
            )
        if instance.od is None:
            raise ValueError("TNTPInstance has no trip matrix")
        data = instance.od.copy()
        data["origin_zone"] = instance.zone_ids(data["origin_id"])
        data["destination_zone"] = instance.zone_ids(data["destination_id"])
        return cls(data)

    def to_table(self) -> pa.Table:
        """The canonical demand table."""
        return self._table

    def to_dataframe(self) -> pd.DataFrame:
        """The demand table as a pandas DataFrame (a fresh copy)."""
        return self._table.to_pandas()

    @property
    def n_pairs(self) -> int:
        return self._table.num_rows

    @property
    def total(self) -> float:
        """Total demand across all OD pairs."""
        return pc.sum(self._table["flow"]).as_py() or 0.0

    def prune(
        self, min_flow: float, *, redistribute: bool = True
    ) -> tuple[Demand, PruneReport]:
        """Drop OD pairs whose demand is below ``min_flow``.

        Fine zoning gives many pairs with tiny demand, which cost as much to
        route as large ones. Pairs are judged on their total over all their
        rows (so a pair split into classes is kept or dropped whole). With
        ``redistribute`` (the default), the flow of each origin's dropped
        pairs is spread over its remaining rows in proportion to their
        demand, keeping every origin's total; an origin with no remaining
        pair loses its flow. Without it, all dropped flow is lost.

        Returns the pruned demand and a :class:`PruneReport` of what moved.

        >>> demand = Demand(
        ...     pd.DataFrame(
        ...         {
        ...             "origin_id": ["A", "A", "A", "B"],
        ...             "destination_id": ["X", "Y", "Z", "X"],
        ...             "flow": [6.0, 3.0, 1.0, 0.5],
        ...         }
        ...     )
        ... )
        >>> pruned, report = demand.prune(2.0)
        >>> pruned.to_table().to_pydict()["flow"]
        [6.666666666666667, 3.3333333333333335]
        >>> report
        PruneReport(pairs_dropped=2, flow_dropped=1.5, flow_moved=1.0, flow_lost=0.5)
        """
        if not (min_flow >= 0):
            raise ValueError(f"min_flow must be at least 0, got {min_flow}")
        frame = self._table.to_pandas()
        keys = ["origin_id", "destination_id"]
        pair_total = frame.groupby(keys, sort=False)["flow"].transform("sum")
        small = (pair_total < min_flow).to_numpy()
        dropped = frame.loc[small]
        kept = frame.loc[~small].copy()
        flow_dropped = float(dropped["flow"].sum())
        flow_moved = 0.0
        if redistribute and len(dropped) and len(kept):
            dropped_by_origin = dropped.groupby("origin_id")["flow"].sum()
            kept_by_origin = kept.groupby("origin_id")["flow"].sum()
            movable = dropped_by_origin[
                dropped_by_origin.index.isin(kept_by_origin.index)
                & (kept_by_origin.reindex(dropped_by_origin.index) > 0)
            ]
            factor = 1.0 + movable / kept_by_origin.reindex(movable.index)
            kept["flow"] = kept["flow"] * kept["origin_id"].map(factor).fillna(1.0)
            flow_moved = float(movable.sum())
        n_dropped = int(dropped[keys].drop_duplicates().shape[0])
        table = pa.Table.from_pandas(
            kept.reset_index(drop=True), schema=self._table.schema, preserve_index=False
        )
        report = PruneReport(
            pairs_dropped=n_dropped,
            flow_dropped=flow_dropped,
            flow_moved=flow_moved,
            flow_lost=flow_dropped - flow_moved,
        )
        return Demand(table), report

    def __repr__(self) -> str:
        return f"Demand(n_pairs={self.n_pairs}, total={self.total})"


@dataclass(frozen=True)
class PruneReport:
    """What :meth:`Demand.prune` did: the OD pairs it dropped, their
    flow, how much of it moved to the same origins' other pairs, and how
    much was lost (origins with no pair left, or ``redistribute=False``)."""

    pairs_dropped: int
    flow_dropped: float
    flow_moved: float
    flow_lost: float


def _as_table(od: pa.Table | pd.DataFrame) -> pa.Table:
    if isinstance(od, pa.Table):
        return od
    if isinstance(od, pa.RecordBatch):
        return pa.Table.from_batches([od])
    if isinstance(od, pd.DataFrame):
        return pa.Table.from_pandas(od, preserve_index=False)
    raise TypeError("od must be a pyarrow Table or RecordBatch, or a pandas DataFrame")
