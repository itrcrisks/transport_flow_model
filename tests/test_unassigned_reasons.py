"""Why demand was left unassigned: the reason column."""

import pandas as pd
import pytest

from transport_flow_model import Demand, Network, Scenario, assign, disrupt


@pytest.fixture
def network():
    # A -> B has one link of capacity 5; Z is not connected to anything.
    return Network(
        pd.DataFrame(
            {
                "edge_from": ["A", "B", "Z"],
                "edge_to": ["B", "C", "Y"],
                "edge_id": ["AB", "BC", "ZY"],
                "cost": [1.0, 1.0, 1.0],
                "capacity": [5.0, 100.0, 100.0],
            }
        )
    )


def _reasons(table):
    return sorted(
        zip(
            table["origin_id"].to_pylist(),
            table["destination_id"].to_pylist(),
            table["value"].to_pylist(),
            table["reason"].to_pylist(),
        )
    )


def test_no_path_and_capacity_are_told_apart(network):
    demand = Demand(
        pd.DataFrame(
            {"origin_id": ["A", "A"], "destination_id": ["B", "Y"], "value": [8.0, 2.0]}
        )
    )
    result = assign(network, demand, capacity_constrained=True)
    assert _reasons(result.unassigned) == [
        ("A", "B", 3.0, "capacity"),
        ("A", "Y", 2.0, "no_path"),
    ]


def test_unconstrained_unassigned_is_no_path(network):
    demand = Demand(
        pd.DataFrame({"origin_id": ["A"], "destination_id": ["Y"], "value": [2.0]})
    )
    assert _reasons(assign(network, demand).unassigned) == [("A", "Y", 2.0, "no_path")]


def test_tolerance_and_rounds(network):
    two_routes = Network(
        pd.DataFrame(
            {
                "edge_from": ["A", "A", "A"],
                "edge_to": ["B", "B", "B"],
                "edge_id": ["one", "two", "three"],
                "cost": [1.0, 2.0, 3.0],
                "capacity": [5.0, 2.0, 100.0],
            }
        )
    )
    demand = Demand(
        pd.DataFrame({"origin_id": ["A"], "destination_id": ["B"], "value": [10.0]})
    )
    capped = assign(two_routes, demand, capacity_constrained=True, max_rounds=1)
    assert _reasons(capped.unassigned) == [("A", "B", 5.0, "max_rounds")]
    tolerant = assign(
        two_routes, demand, capacity_constrained=True, residual_tolerance=0.6
    )
    assert _reasons(tolerant.unassigned) == [("A", "B", 5.0, "tolerance")]


def test_isolated_flow_has_reasons(network):
    demand = Demand(
        pd.DataFrame({"origin_id": ["A"], "destination_id": ["C"], "value": [4.0]})
    )
    base = assign(network, demand, capacity_constrained=True, include_paths=True)
    (result,) = disrupt(
        network, [Scenario.remove_links("cut", ["BC"])], base=base
    ).results
    assert _reasons(result.isolated) == [("A", "C", 4.0, "no_path")]
