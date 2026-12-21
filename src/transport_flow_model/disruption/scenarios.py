"""Disruption scenarios: sparse changes to link attributes."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LinkDelta:
    """A change to one link attribute: an absolute ``value`` or a ``scale``
    factor (exactly one of the two).

    For ``attribute="cost"``, ``value=math.inf`` removes the link; any other
    ``value`` must be finite and non-negative and replaces the link cost; a
    ``scale`` must be finite and non-negative and multiplies the baseline
    link cost.

    A delta on another attribute, such as ``"minutes"``, changes a measure:
    it needs that attribute named in ``sweep(..., measures=[...])``, and
    :func:`~transport_flow_model.disrupt` (which takes no measures) refuses
    it.
    """

    link_id: Any
    attribute: str = "cost"
    value: float | None = None
    scale: float | None = None

    def __post_init__(self):
        if (self.value is None) == (self.scale is None):
            raise ValueError("LinkDelta requires exactly one of value or scale")
        if self.attribute != "cost":
            return
        if self.value is not None:
            value = float(self.value)
            if math.isnan(value) or value < 0:
                raise ValueError(
                    f"LinkDelta cost value for link {self.link_id!r} must be "
                    f"non-negative (or math.inf to remove the link), got {self.value!r}"
                )
        else:
            scale = float(self.scale)
            if not math.isfinite(scale) or scale < 0:
                raise ValueError(
                    f"LinkDelta cost scale for link {self.link_id!r} must be "
                    f"finite and non-negative, got {self.scale!r}"
                )

    @property
    def is_removal(self) -> bool:
        """True if this delta removes the link (infinite cost)."""
        return (
            self.attribute == "cost"
            and self.value is not None
            and math.isinf(self.value)
        )

    @property
    def is_cost_change(self) -> bool:
        """True if this delta changes the link cost to a finite value."""
        return self.attribute == "cost" and not self.is_removal


@dataclass(frozen=True)
class Scenario:
    """A disruption scenario: sparse link attribute deltas plus metadata
    (e.g. hazard id, return period, probability)."""

    id: str
    deltas: tuple[LinkDelta, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        removed = set(self.removed_links)
        changed = set()
        for delta in self.deltas:
            if not delta.is_cost_change:
                continue
            if delta.link_id in removed:
                raise ValueError(
                    f"Scenario {self.id!r} both removes link {delta.link_id!r} "
                    "and changes its cost"
                )
            if delta.link_id in changed:
                raise ValueError(
                    f"Scenario {self.id!r} has more than one cost change for "
                    f"link {delta.link_id!r}"
                )
            changed.add(delta.link_id)

    @classmethod
    def remove_links(
        cls, id: str, link_ids: Iterable[Any], **metadata: Any
    ) -> Scenario:
        """A scenario that removes the given links from the network."""
        return cls(
            id=id,
            deltas=tuple(
                LinkDelta(link_id, "cost", value=math.inf) for link_id in link_ids
            ),
            metadata=metadata,
        )

    @classmethod
    def from_changes(
        cls,
        id: str,
        *,
        remove: Iterable[Any] = (),
        cost: Mapping[Any, float] | None = None,
        cost_scale: Mapping[Any, float] | None = None,
        **metadata: Any,
    ) -> Scenario:
        """A scenario that removes links and changes the cost of others.

        ``remove`` lists links to remove, ``cost`` maps link ids to a new
        (absolute) cost and ``cost_scale`` maps link ids to a factor on the
        baseline cost. A link may appear in only one of the three. Further
        keyword arguments are kept as scenario metadata.
        """
        deltas = [LinkDelta(link_id, "cost", value=math.inf) for link_id in remove]
        deltas += [
            LinkDelta(link_id, "cost", value=float(value))
            for link_id, value in (cost or {}).items()
        ]
        deltas += [
            LinkDelta(link_id, "cost", scale=float(scale))
            for link_id, scale in (cost_scale or {}).items()
        ]
        return cls(id=id, deltas=tuple(deltas), metadata=metadata)

    @property
    def removed_links(self) -> tuple[Any, ...]:
        """Links removed by this scenario."""
        return tuple(delta.link_id for delta in self.deltas if delta.is_removal)

    @property
    def changed_links(self) -> tuple[Any, ...]:
        """Links whose cost this scenario changes (but does not remove)."""
        return tuple(delta.link_id for delta in self.deltas if delta.is_cost_change)
