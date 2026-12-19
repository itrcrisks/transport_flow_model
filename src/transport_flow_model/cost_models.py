"""Link cost models: what a link costs to use, given the flow on it.

Assignment methods that respond to congestion (``"congestion"``, ``"msa"``)
recompute link costs from link flows as they load demand. A *link cost
model* is what they call:

- ``cost(x)``: the generalised cost of using each link at flows ``x``, in
  whatever unit routes are chosen on (money, or perceived minutes);
- ``time(x)``: the travel time on each link at flows ``x``, for reporting.

Both are vectorised over links in network link order. Any
:class:`~transport_flow_model.CostFunction` (``BPR``, ``Conical``,
``SpeedFlow``) works as a cost model whose cost is its travel time; wrap one
with :func:`as_cost_model`.

:class:`GeneralisedCost` is the general model: a travel-time function on the
links that congest, priced by a value of time, plus a cost per unit length
and a fixed charge per link; links that do not congest keep a fixed cost. It
is itself a ``CostFunction``, so ``"msa"`` takes it unchanged.

:class:`Li2026GB` reproduces the costs of Li et al. (2026), the Great
Britain road model: speeds by road class falling with flow above a
breakpoint, priced with GB values of time and fuel and vehicle operating
costs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from transport_flow_model.costs import CostFunction, _as_float_array
from transport_flow_model.network import Network

#: A link cost no route takes while another exists: what nearly full links
#: cost in ``"congestion"`` (``saturation_share``) and what removed links cost
#: while reassigning a disruption.
PROHIBITIVE_COST = 1.0e18


@runtime_checkable
class LinkCostModel(Protocol):
    """Link costs and travel times as functions of link flows.

    Each method takes link flows ``x`` in network link order (a float64
    array of length ``n_links``, or a scalar broadcast to that length) and
    returns a float64 array of the same length.
    """

    def cost(self, x: Any) -> np.ndarray:
        """Generalised cost of each link at flows ``x``: what routes minimise."""
        ...

    def time(self, x: Any) -> np.ndarray:
        """Travel time on each link at flows ``x``."""
        ...


@dataclass(frozen=True)
class _CostFunctionModel:
    """A :class:`CostFunction` used as a cost model: cost is travel time."""

    function: CostFunction

    def cost(self, x: Any) -> np.ndarray:
        return self.function.travel_time(x)

    def time(self, x: Any) -> np.ndarray:
        return self.function.travel_time(x)


def as_cost_model(model: LinkCostModel | CostFunction) -> LinkCostModel:
    """``model`` as a :class:`LinkCostModel`.

    A cost model is returned as is; a :class:`CostFunction` is wrapped so
    that its travel time is both the cost and the time.
    """
    if isinstance(model, LinkCostModel):
        return model
    if isinstance(model, CostFunction):
        return _CostFunctionModel(model)
    raise TypeError(
        "expected a LinkCostModel (cost and time methods) or a CostFunction "
        f"(travel_time, integral and derivative), got {type(model).__name__}"
    )


@dataclass(frozen=True)
class GeneralisedCost:
    """Generalised cost: priced travel time on congested links, fixed cost
    on the others.

    For a link that congests,

    .. math::

        c_a(x_a) = v \\, t_a(x_a / p) + k \\, \\ell_a + m_a

    where :math:`t_a` is the travel-time function (``BPR``, ``Conical`` or
    ``SpeedFlow``) evaluated at the flow per hour (assignment flows are per
    modelled period of :math:`p` hours), :math:`v` is the value of time,
    :math:`k` the cost per unit length, :math:`\\ell_a` the link length and
    :math:`m_a` a fixed charge such as a toll. A link that does not congest
    costs ``fixed_cost`` whatever its flow, as public transport links whose
    cost already holds fares and weighted waiting times do.

    It is a :class:`~transport_flow_model.CostFunction` too, with
    ``travel_time`` the generalised cost, so it serves ``"msa"`` and
    :func:`~transport_flow_model.relative_gap` directly.

    Attributes
    ----------
    time_function : CostFunction
        Travel time per link against flow per hour. Its values are used on
        congested links only.
    congested : numpy.ndarray
        Boolean per link: whether the link congests.
    fixed_cost : numpy.ndarray
        Cost of each link that does not congest.
    value_of_time : float
        Money (or perceived cost) per unit of the time function's time.
    distance_cost : numpy.ndarray
        :math:`k \\, \\ell_a` per link: cost per unit length times length.
    charge : numpy.ndarray
        Fixed charge per congested link.
    period_hours : float
        Length of the modelled period: flows are divided by this before the
        time function sees them.
    """

    time_function: CostFunction
    congested: np.ndarray
    fixed_cost: np.ndarray
    value_of_time: float = 1.0
    distance_cost: np.ndarray | None = None
    charge: np.ndarray | None = None
    period_hours: float = 1.0

    def __post_init__(self) -> None:
        n = len(self.fixed_cost)
        if self.congested.shape != (n,):
            raise ValueError(f"congested must have shape ({n},)")
        if not self.period_hours > 0:
            raise ValueError("period_hours must be positive")
        if not np.isfinite(self.value_of_time) or self.value_of_time < 0:
            raise ValueError("value_of_time must be finite and non-negative")

    @classmethod
    def from_network(
        cls,
        network: Network,
        time_function: CostFunction,
        *,
        value_of_time: float = 1.0,
        per_km: float = 0.0,
        length_column: str = "length",
        charge_column: str | None = None,
        fixed_cost_column: str = "cost",
        congested_column: str | None = None,
        period_hours: float = 1.0,
    ) -> GeneralisedCost:
        """Build from a network's link attributes.

        ``congested_column`` names a boolean link attribute saying which
        links congest; without it, every link does. Links that do not
        congest cost their ``fixed_cost_column`` value. ``per_km`` times
        ``length_column`` and the ``charge_column`` values are added on
        congested links. Missing values count as zero (and as not congested).
        """
        n = network.n_links
        table = network.to_table()

        def column(name: str) -> np.ndarray:
            return _as_float_array(
                pc.fill_null(pc.cast(table[name], pa.float64()), 0.0), n, name
            )

        if congested_column is None:
            congested = np.ones(n, dtype=bool)
        else:
            congested = np.asarray(
                pc.fill_null(table[congested_column], False).to_numpy(
                    zero_copy_only=False
                ),
                dtype=bool,
            )
        fixed_cost = (
            column(fixed_cost_column)
            if fixed_cost_column in table.column_names
            else np.zeros(n)
        )
        distance = per_km * column(length_column) if per_km else None
        charge = column(charge_column) if charge_column else None
        return cls(
            time_function=time_function,
            congested=congested,
            fixed_cost=fixed_cost,
            value_of_time=value_of_time,
            distance_cost=distance,
            charge=charge,
            period_hours=period_hours,
        )

    @property
    def n_links(self) -> int:
        return len(self.fixed_cost)

    def _flat(self) -> np.ndarray:
        """The flow-independent part of a congested link's cost."""
        flat = np.zeros(self.n_links)
        if self.distance_cost is not None:
            flat = flat + self.distance_cost
        if self.charge is not None:
            flat = flat + self.charge
        return flat

    def time(self, x: Any) -> np.ndarray:
        """Travel time on congested links; zero on the others."""
        x = self._flows(x)
        hourly = x / self.period_hours
        return np.where(self.congested, self.time_function.travel_time(hourly), 0.0)

    def cost(self, x: Any) -> np.ndarray:
        x = self._flows(x)
        hourly = x / self.period_hours
        congested_cost = (
            self.value_of_time * self.time_function.travel_time(hourly) + self._flat()
        )
        return np.where(self.congested, congested_cost, self.fixed_cost)

    # CostFunction protocol: ``travel_time`` is the generalised cost.

    def travel_time(self, x: Any) -> np.ndarray:
        """The generalised cost (the ``CostFunction`` name for what routes
        minimise)."""
        return self.cost(x)

    def integral(self, x: Any) -> np.ndarray:
        """``∫_0^x c_a(w) dw`` per link, for the Beckmann objective."""
        x = self._flows(x)
        p = self.period_hours
        congested_integral = (
            self.value_of_time * p * self.time_function.integral(x / p)
            + self._flat() * x
        )
        return np.where(self.congested, congested_integral, self.fixed_cost * x)

    def derivative(self, x: Any) -> np.ndarray:
        """``dc_a/dx_a`` per link (zero on links that do not congest)."""
        x = self._flows(x)
        p = self.period_hours
        congested_derivative = (
            self.value_of_time / p * self.time_function.derivative(x / p)
        )
        return np.where(self.congested, congested_derivative, 0.0)

    def _flows(self, x: Any) -> np.ndarray:
        if np.isscalar(x) or (isinstance(x, np.ndarray) and x.ndim == 0):
            return np.full(self.n_links, float(x), dtype="float64")
        return _as_float_array(x, self.n_links, "flows")


#: Value of time, GBP per vehicle-hour, by vehicle type (Li et al. 2026).
LEGACY_VALUE_OF_TIME: Mapping[str, float] = {
    "car": 21.41,
    "lgv": 16.87,
    "ogv": 20.35,
    "psv": 13.15,
    "rail": 38.28,
}
#: Fuel use, litres per km, as ``a / v + b + c v + d v^2`` for speed ``v``
#: in km/h.
LEGACY_FUEL_LITRE_PER_KM: Mapping[str, tuple[float, float, float, float]] = {
    "car": (0.46693, 0.08257, -0.00088, 0.000006),
    "lgv": (0.40392, 0.15318, -0.00467, 0.000033),
    "ogv": (4.18094, 0.21864, -0.00298, 0.000023),
    "psv": (3.36019, 0.29525, -0.00321, 0.000024),
}
#: Non-fuel operating cost, pence per km, as ``a + b / v``.
LEGACY_NON_FUEL_PENCE_PER_KM: Mapping[str, tuple[float, float]] = {
    "car": (6.885, 188.486),
    "lgv": (10.001, 65.321),
    "ogv": (13.709, 535.418),
    "psv": (42.233, 962.974),
}
#: Speed lost, mph per vehicle/hour above the breakpoint flow, by road class.
LEGACY_SPEED_REDUCTION: Mapping[str, float] = {
    "M": 0.033,
    "A_dual": 0.033,
    "A_single": 0.05,
    "B": 0.05,
    "B_dual": 0.05,
    "B_single": 0.05,
}
LEGACY_MILE_TO_KM = 1.60934
LEGACY_FUEL_PRICE_GBP_PER_LITRE = 1.4
LEGACY_COST_EPSILON = 1.0e-6
#: Columns :class:`Li2026GB` reads from the link table.
LEGACY_COLUMNS = (
    "length_mile",
    "initial_flow_speeds",
    "min_flow_speeds",
    "breakpoint_flows",
    "combined_label",
)


@dataclass(frozen=True)
class Li2026GB:
    """The road link costs of Li et al. (2026), Great Britain.

    Speed in mph falls linearly, by a rate set by road class
    (``combined_label``), with hourly flow above ``breakpoint_flows``, down
    to ``min_flow_speeds``. Flows are daily: hourly flow is flow / 24. Cost
    is GBP: the vehicle type's value of time (times an occupancy of 1.06 for
    cars) over the travel time, plus fuel and non-fuel operating costs for
    road vehicles (from speed-dependent per-km curves, fuel at 1.40 GBP per
    litre), plus ``average_toll_cost`` where present.

    Li, Y., Pant, R., Russell, T., Thomas, F., Hall, J. W., Oldham, P., et
    al. (2026). Stress-testing road network resilience using counterfactual
    flood events (1953-2024) in Great Britain. Transportation Research Part
    D, 155, 105292.
    """

    #: Settings of the ``"congestion"`` method that go with these costs in
    #: the published model: at most 5 rounds, links counted as full below 1%
    #: or one vehicle of remaining capacity, and two-way links.
    METHOD_DEFAULTS: ClassVar[Mapping[str, Any]] = {
        "max_rounds": 5,
        "saturation_share": 0.01,
        "saturation_flow": 1.0,
        "directed": False,
    }

    length_mile: np.ndarray
    initial_speed: np.ndarray
    min_speed: np.ndarray
    breakpoint_flow: np.ndarray
    speed_reduction: np.ndarray
    toll: np.ndarray
    vehicle_type: str = "car"

    def __post_init__(self) -> None:
        if self.vehicle_type not in LEGACY_VALUE_OF_TIME:
            supported = ", ".join(LEGACY_VALUE_OF_TIME)
            raise ValueError(f"vehicle_type must be one of: {supported}")

    @classmethod
    def from_network(cls, network: Network, *, vehicle_type: str = "car") -> Li2026GB:
        """Read the legacy road attributes from a network's links."""
        if vehicle_type not in LEGACY_VALUE_OF_TIME:
            supported = ", ".join(LEGACY_VALUE_OF_TIME)
            raise ValueError(f"vehicle_type must be one of: {supported}")
        return cls.from_table(network.to_table(), vehicle_type=vehicle_type)

    @classmethod
    def from_table(cls, links: pa.Table, *, vehicle_type: str = "car") -> Li2026GB:
        """Read the legacy road attributes from a link table."""
        missing = sorted(set(LEGACY_COLUMNS) - set(links.column_names))
        if missing:
            raise ValueError(
                "Legacy congestion assignment requires link columns: "
                + ", ".join(missing)
            )

        def column(name: str) -> np.ndarray:
            return pc.cast(links[name], pa.float64()).to_numpy(zero_copy_only=False)

        labels = links["combined_label"].to_pylist()
        reduction = np.fromiter(
            (LEGACY_SPEED_REDUCTION.get(label, 0.0) for label in labels),
            dtype="float64",
            count=links.num_rows,
        )
        toll = (
            column("average_toll_cost")
            if "average_toll_cost" in links.column_names
            else np.zeros(links.num_rows)
        )
        return cls(
            length_mile=column("length_mile"),
            initial_speed=column("initial_flow_speeds"),
            min_speed=column("min_flow_speeds"),
            breakpoint_flow=column("breakpoint_flows"),
            speed_reduction=reduction,
            toll=toll,
            vehicle_type=vehicle_type,
        )

    def _speed_mph(self, x: Any) -> np.ndarray:
        flow_per_hour = np.asarray(x, dtype="float64") / 24.0
        excess = np.maximum(flow_per_hour - self.breakpoint_flow, 0.0)
        return np.maximum(
            self.initial_speed - self.speed_reduction * excess, self.min_speed
        )

    def time(self, x: Any) -> np.ndarray:
        """Travel time in hours at daily flows ``x``."""
        return self.length_mile / np.maximum(self._speed_mph(x), LEGACY_COST_EPSILON)

    def cost(self, x: Any) -> np.ndarray:
        """Generalised cost in GBP per vehicle at daily flows ``x``."""
        vehicle_type = self.vehicle_type
        distance_km = self.length_mile * LEGACY_MILE_TO_KM
        time_hours = self.time(x)
        speed_kmph = distance_km / np.maximum(time_hours, LEGACY_COST_EPSILON)

        occupancy = 1.06 if vehicle_type == "car" else 1.0
        time_cost = time_hours * LEGACY_VALUE_OF_TIME[vehicle_type] * occupancy
        operating_cost = np.zeros(len(self.length_mile), dtype="float64")
        if vehicle_type in ("car", "lgv", "ogv"):
            a, b, c, d = LEGACY_FUEL_LITRE_PER_KM[vehicle_type]
            fuel_litres_per_km = (
                a / np.maximum(speed_kmph, LEGACY_COST_EPSILON)
                + b
                + c * speed_kmph
                + d * speed_kmph**2
            )
            fuel_cost_per_km = fuel_litres_per_km * LEGACY_FUEL_PRICE_GBP_PER_LITRE
            non_fuel_a, non_fuel_b = LEGACY_NON_FUEL_PENCE_PER_KM[vehicle_type]
            non_fuel_cost_per_km = (
                non_fuel_a + non_fuel_b / np.maximum(speed_kmph, LEGACY_COST_EPSILON)
            ) / 100.0
            operating_cost = (fuel_cost_per_km + non_fuel_cost_per_km) * distance_km
        return time_cost + operating_cost + self.toll


#: Names :func:`build_cost_model` accepts besides the cost functions in
#: :data:`~transport_flow_model.costs.COST_FUNCTIONS`.
COST_MODELS = ("generalised", "li2026_gb")


def build_cost_model(
    spec: Mapping[str, Any], network: Network
) -> LinkCostModel | CostFunction:
    """Build a link cost model, or a cost function, from a ``{"name": ...,
    **params}`` spec, as a config file gives one.

    - ``"bpr"``, ``"conical"``, ``"speed_flow"``: the cost function, via
      :func:`~transport_flow_model.costs.build_cost_function` (for
      ``"speed_flow"``, ``curves`` may be a path to a CSV curve table).
    - ``"li2026_gb"``: :class:`Li2026GB`, with an optional ``vehicle_type``.
    - ``"generalised"``: :class:`GeneralisedCost` around the travel-time
      function given as a nested spec in ``time_function``, with the other
      params passed to :meth:`GeneralisedCost.from_network`.

    An unknown name raises :class:`ValueError`; unknown params raise
    :class:`TypeError` from the builder they reach.
    """
    from transport_flow_model.costs import COST_FUNCTIONS, build_cost_function

    params = dict(spec)
    try:
        name = params.pop("name")
    except KeyError:
        raise ValueError("a cost model spec needs a 'name'") from None
    if name in COST_FUNCTIONS:
        curves = params.get("curves")
        if isinstance(curves, (str, bytes)) or hasattr(curves, "__fspath__"):
            import pandas as pd

            params["curves"] = pd.read_csv(curves)
        return build_cost_function(name, network, **params)
    if name == "li2026_gb":
        return Li2026GB.from_network(network, **params)
    if name == "generalised":
        try:
            time_spec = params.pop("time_function")
        except KeyError:
            raise ValueError(
                "a 'generalised' cost model needs a 'time_function' spec"
            ) from None
        time_function = build_cost_model(time_spec, network)
        if not isinstance(time_function, CostFunction):
            raise ValueError("a 'generalised' time_function must be a cost function")
        return GeneralisedCost.from_network(network, time_function, **params)
    raise ValueError(
        f"Unknown cost model {name!r}; available: "
        f"{', '.join(sorted([*COST_FUNCTIONS, *COST_MODELS]))}"
    )
