"""Link cost models: GeneralisedCost, LegacyGB and CostFunction adapters."""

import numpy as np
import pandas as pd
import pytest

from transport_flow_model import (
    BPR,
    Demand,
    GeneralisedCost,
    LegacyGB,
    LinkCostModel,
    Network,
    SpeedFlow,
    as_cost_model,
    assign,
    datasets,
    relative_gap,
)


@pytest.fixture
def network():
    return Network(
        pd.DataFrame(
            {
                "edge_from": ["A", "A", "B", "C"],
                "edge_to": ["B", "C", "D", "D"],
                "edge_id": ["road1", "road2", "bus", "road3"],
                "cost": [10.0, 12.0, 30.0, 6.0],
                "capacity": [100.0, 200.0, 50.0, 100.0],
                "alpha": [0.15, 0.15, 0.0, 0.15],
                "beta": [4.0, 4.0, 0.0, 4.0],
                "length": [5.0, 8.0, 3.0, 4.0],
                "toll": [0.0, 2.0, 0.0, 0.0],
                "is_road": [True, True, False, True],
                "link_type": ["urban", "rural", None, "urban"],
                "lanes": [2.0, 1.0, None, 2.0],
            }
        )
    )


def test_cost_functions_adapt_to_cost_models(network):
    bpr = BPR.from_network(network)
    model = as_cost_model(bpr)
    assert isinstance(model, LinkCostModel)
    x = np.array([50.0, 150.0, 10.0, 120.0])
    np.testing.assert_array_equal(model.cost(x), bpr.travel_time(x))
    np.testing.assert_array_equal(model.time(x), bpr.travel_time(x))
    with pytest.raises(TypeError):
        as_cost_model(object())


def test_generalised_cost_matches_bpr_when_plain(network):
    bpr = BPR.from_network(network)
    plain = GeneralisedCost.from_network(network, bpr)
    x = np.array([50.0, 150.0, 10.0, 120.0])
    np.testing.assert_allclose(plain.cost(x), bpr.travel_time(x))
    np.testing.assert_allclose(plain.integral(x), bpr.integral(x))


def test_generalised_cost_prices_time_distance_and_charges(network):
    bpr = BPR.from_network(network)
    model = GeneralisedCost.from_network(
        network,
        bpr,
        value_of_time=2.0,
        per_km=0.5,
        charge_column="toll",
        congested_column="is_road",
        period_hours=2.0,
    )
    x = np.array([200.0, 300.0, 40.0, 100.0])
    hourly = x / 2.0
    expected = (
        2.0 * bpr.travel_time(hourly) + 0.5 * np.array([5, 8, 3, 4]) + [0, 2, 0, 0]
    )
    expected[2] = 30.0  # the bus link does not congest: its fixed cost
    np.testing.assert_allclose(model.cost(x), expected)
    assert model.time(x)[2] == 0.0
    np.testing.assert_allclose(
        model.time(x)[[0, 1, 3]], bpr.travel_time(hourly)[[0, 1, 3]]
    )


def test_generalised_cost_integral_and_derivative(network):
    bpr = BPR.from_network(network)
    model = GeneralisedCost.from_network(
        network,
        bpr,
        value_of_time=1.5,
        per_km=0.2,
        congested_column="is_road",
        period_hours=3.0,
    )
    x = np.array([200.0, 450.0, 40.0, 330.0])
    for link in range(4):
        # Composite Simpson's rule, fine enough for a smooth cost curve.
        grid = np.linspace(0.0, x[link], 2001)
        values = np.array([model.cost(np.full(4, w))[link] for w in grid])
        step = grid[1] - grid[0]
        numeric = (
            step
            / 3
            * (
                values[0]
                + values[-1]
                + 4 * values[1:-1:2].sum()
                + 2 * values[2:-1:2].sum()
            )
        )
        assert model.integral(x)[link] == pytest.approx(numeric, rel=1e-8)
        h = 1e-4
        up, down = x.copy(), x.copy()
        up[link] += h
        down[link] -= h
        slope = (model.cost(up)[link] - model.cost(down)[link]) / (2 * h)
        assert model.derivative(x)[link] == pytest.approx(slope, rel=1e-5, abs=1e-12)


def test_speed_flow_curves_only_where_given(network):
    curves = pd.DataFrame(
        {
            "curve_id": ["urban", "urban", "rural", "rural"],
            "flow_per_lane": [0.0, 1800.0, 0.0, 1600.0],
            "speed": [50.0, 20.0, 80.0, 40.0],
        }
    )
    with pytest.raises(ValueError, match="no curve"):
        SpeedFlow.from_table(curves, network)
    speed_flow = SpeedFlow.from_table(curves, network, missing_curves="flat")
    model = GeneralisedCost.from_network(
        network, speed_flow, value_of_time=60.0, congested_column="is_road"
    )
    costs = model.cost(np.zeros(4))
    # 5 km at 50 km/h is 0.1 h, times 60 per hour; the bus keeps its cost.
    assert costs[0] == pytest.approx(6.0)
    assert costs[2] == 30.0


def test_legacy_gb_reproduces_the_published_formula():
    links = pd.DataFrame(
        {
            "edge_from": ["A"],
            "edge_to": ["B"],
            "edge_id": ["AB"],
            "length_mile": [10.0],
            "initial_flow_speeds": [60.0],
            "min_flow_speeds": [20.0],
            "breakpoint_flows": [1000.0],
            "combined_label": ["A_single"],
        }
    )
    model = LegacyGB.from_network(Network(links))
    daily = np.array([24 * 1400.0])  # 400 vehicles/hour above the breakpoint
    speed_mph = 60.0 - 0.05 * 400.0
    hours = 10.0 / speed_mph
    kmph = 10.0 * 1.60934 / hours
    fuel = (0.46693 / kmph + 0.08257 - 0.00088 * kmph + 0.000006 * kmph**2) * 1.4
    non_fuel = (6.885 + 188.486 / kmph) / 100.0
    expected = hours * 21.41 * 1.06 + (fuel + non_fuel) * 10.0 * 1.60934
    assert model.time(daily)[0] == pytest.approx(hours)
    assert model.cost(daily)[0] == pytest.approx(expected)
    with pytest.raises(ValueError, match="vehicle_type"):
        LegacyGB.from_network(Network(links), vehicle_type="tram")


def test_methods_take_a_generalised_cost():
    instance = datasets.load_tntp("siouxfalls")
    network, demand = Network.from_tntp(instance), Demand.from_tntp(instance)
    model = GeneralisedCost.from_network(network, BPR.from_network(network))
    msa = assign(
        network, demand, "msa", cost_function=model, max_iterations=40, target_gap=0.05
    )
    plain = assign(network, demand, "msa", max_iterations=40, target_gap=0.05)
    np.testing.assert_allclose(
        msa.link_flows["flow"].to_numpy(), plain.link_flows["flow"].to_numpy()
    )
    assert relative_gap(network, demand, msa, cost_function=model) < 0.05

    congested = assign(
        network,
        demand,
        "congestion",
        cost_model=model,
        capacity_constrained=False,
        max_iterations=3,
    )
    assert congested.link_flows["flow"].to_numpy().sum() > 0
