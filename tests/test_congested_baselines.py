"""Congested results carry their link costs; disruption reroutes at them."""

import numpy as np
import pandas as pd
import pytest

from transport_flow_model import (
    BPR,
    AssignmentResult,
    Demand,
    GeneralisedCost,
    Network,
    Scenario,
    assign,
    datasets,
    disrupt,
    sweep,
)
from transport_flow_model.disruption.engine import _hard_capacity


@pytest.fixture
def network():
    # Three parallel links A -> B. AB1 is cheapest when empty but congests;
    # AB2 and AB3 have fixed costs. E reaches B directly (EB) or via A.
    return Network(
        pd.DataFrame(
            {
                "edge_from": ["A", "A", "A", "E", "E"],
                "edge_to": ["B", "B", "B", "B", "A"],
                "edge_id": ["AB1", "AB2", "AB3", "EB", "EA"],
                "cost": [1.0, 2.5, 4.0, 1.0, 0.1],
                "capacity": [10.0, 1e9, 1e9, 1e9, 1e9],
                "alpha": [1.0, 0.0, 0.0, 0.0, 0.0],
                "beta": [1.0, 1.0, 1.0, 1.0, 1.0],
            }
        )
    )


@pytest.fixture
def demand():
    return Demand(
        pd.DataFrame(
            {
                "origin_id": ["A", "E"],
                "destination_id": ["B", "B"],
                "value": [20.0, 1.0],
            }
        )
    )


def _congested(network, demand, cost_model):
    if cost_model is None:
        cost_model = GeneralisedCost.from_network(network, BPR.from_network(network))
    return assign(
        network,
        demand,
        "congestion",
        include_paths=True,
        cost_model=cost_model,
        capacity_constrained=False,
        max_iterations=1,
    )


def test_congested_results_carry_link_costs(network, demand):
    model = GeneralisedCost.from_network(network, BPR.from_network(network))
    result = _congested(network, demand, model)
    flows = result.link_flows.to_pandas().set_index("edge_id")
    # All 20 trips A -> B took AB1 (cost 1 when empty): 1 * (1 + 20 / 10).
    assert flows.loc["AB1", "congested_cost"] == pytest.approx(3.0)
    assert flows.loc["AB2", "congested_cost"] == pytest.approx(2.5)
    # Paths are priced at the congested costs.
    paths = result.paths.to_pandas().set_index("origin_id")
    assert paths.loc["A", "cost"] == pytest.approx(3.0)

    msa = assign(
        network, demand, "msa", cost_model=model, max_iterations=20, target_gap=1.0
    )
    assert "congested_cost" in msa.link_flows.column_names


def test_rerouting_uses_congested_costs(network, demand):
    model = GeneralisedCost.from_network(network, BPR.from_network(network))
    congested = _congested(network, demand, model)
    plain = assign(network, demand, include_paths=True)
    lose_eb = [Scenario.remove_links("EB", ["EB"])]

    # AB1's capacity is a cost-curve parameter here, not a hard limit.
    (static,) = disrupt(
        network, lose_eb, base=plain, capacity_constrained=False
    ).results
    (busy,) = disrupt(
        network, lose_eb, base=congested, capacity_constrained=False
    ).results
    # At empty-network costs E -> B detours via the cheap AB1 (0.1 + 1);
    # at congested costs AB1 costs 3, so it takes AB2 (0.1 + 2.5).
    assert static.rerouted["edge_path"].to_pylist() == [["EA", "AB1"]]
    assert busy.rerouted["edge_path"].to_pylist() == [["EA", "AB2"]]
    assert busy.losses["initial_cost"].to_pylist() == pytest.approx([1.0])
    assert busy.losses["disrupted_cost"].to_pylist() == pytest.approx([2.6])

    swept = sweep(
        network, lose_eb, congested, capacity_constrained=False
    ).summary.to_pylist()[0]
    assert swept["rerouting_loss"] == pytest.approx(1.6)


def test_flat_costs_match_the_sequential_baseline(network, demand):
    flat = GeneralisedCost.from_network(
        network,
        BPR.from_network(Network(network.to_table().drop_columns(["alpha", "beta"]))),
    )
    congested = _congested(network, demand, flat)
    plain = assign(network, demand, include_paths=True)
    scenarios = [
        Scenario.remove_links("EB", ["EB"]),
        Scenario.remove_links("AB1", ["AB1"]),
    ]
    a = disrupt(network, scenarios, base=congested, capacity_constrained=False)
    b = disrupt(network, scenarios, base=plain, capacity_constrained=False)
    assert a.summary().equals(b.summary())
    for x, y in zip(a.results, b.results):
        assert x.rerouted.to_pylist() == y.rerouted.to_pylist()


def test_rerouting_reads_capacity_as_the_baseline_did(network, demand):
    plain = assign(network, demand, include_paths=True)
    capped = assign(network, demand, include_paths=True, capacity_constrained=True)
    assert plain.capacity == "none"
    assert capped.capacity == "hard"
    assert _hard_capacity(plain, None) is False
    assert _hard_capacity(capped, None) is True
    assert _hard_capacity(plain, True) is True
    assert _congested(network, demand, None).capacity == "none"
    msa = assign(
        network, demand, "msa", include_paths=True, max_iterations=5, target_gap=1.0
    )
    assert msa.capacity == "soft"
    assert _hard_capacity(msa, None) is False
    # Reloaded tables without a capacity reading are capped, as before.
    loaded = AssignmentResult.from_tables(plain.link_flows, paths=plain.paths)
    assert loaded.capacity is None
    assert _hard_capacity(loaded, None) is True
    assert (
        _hard_capacity(
            AssignmentResult.from_tables(
                plain.link_flows, paths=plain.paths, capacity="soft"
            ),
            None,
        )
        is False
    )


def test_siouxfalls_congestion_baseline_runs_through_sweep():
    instance = datasets.load_tntp("siouxfalls")
    network, demand = Network.from_tntp(instance), Demand.from_tntp(instance)
    model = GeneralisedCost.from_network(network, BPR.from_network(network))
    base = assign(
        network,
        demand,
        "congestion",
        include_paths=True,
        cost_model=model,
        capacity_constrained=False,
        max_iterations=3,
    )
    edges = network.to_table()["edge_id"].to_pylist()[:10]
    scenarios = [Scenario.remove_links(f"s{edge}", [edge]) for edge in edges]
    swept = sweep(network, scenarios, base).summary
    summary = disrupt(network, scenarios, base=base).summary()
    np.testing.assert_allclose(
        swept.filter(swept["evaluated"])["rerouting_loss"].to_numpy(),
        summary["rerouting_loss"].to_numpy(),
        rtol=1e-9,
    )
