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
                "from_node": ["A", "B", "Z"],
                "to_node": ["B", "C", "Y"],
                "link_id": ["AB", "BC", "ZY"],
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
            table["flow"].to_pylist(),
            table["reason"].to_pylist(),
        )
    )


def test_no_path_and_capacity_are_told_apart(network):
    demand = Demand(
        pd.DataFrame(
            {"origin_id": ["A", "A"], "destination_id": ["B", "Y"], "flow": [8.0, 2.0]}
        )
    )
    result = assign(network, demand, capacity_constrained=True)
    assert _reasons(result.unassigned) == [
        ("A", "B", 3.0, "capacity"),
        ("A", "Y", 2.0, "no_path"),
    ]


def test_unconstrained_unassigned_is_no_path(network):
    demand = Demand(
        pd.DataFrame({"origin_id": ["A"], "destination_id": ["Y"], "flow": [2.0]})
    )
    assert _reasons(assign(network, demand).unassigned) == [("A", "Y", 2.0, "no_path")]


def test_tolerance_and_rounds(network):
    two_routes = Network(
        pd.DataFrame(
            {
                "from_node": ["A", "A", "A"],
                "to_node": ["B", "B", "B"],
                "link_id": ["one", "two", "three"],
                "cost": [1.0, 2.0, 3.0],
                "capacity": [5.0, 2.0, 100.0],
            }
        )
    )
    demand = Demand(
        pd.DataFrame({"origin_id": ["A"], "destination_id": ["B"], "flow": [10.0]})
    )
    capped = assign(two_routes, demand, capacity_constrained=True, max_rounds=1)
    assert _reasons(capped.unassigned) == [("A", "B", 5.0, "max_rounds")]
    tolerant = assign(
        two_routes, demand, capacity_constrained=True, residual_tolerance=0.6
    )
    assert _reasons(tolerant.unassigned) == [("A", "B", 5.0, "tolerance")]


def test_isolated_flow_has_reasons(network):
    demand = Demand(
        pd.DataFrame({"origin_id": ["A"], "destination_id": ["C"], "flow": [4.0]})
    )
    base = assign(network, demand, capacity_constrained=True, include_paths=True)
    (result,) = disrupt(
        network, [Scenario.remove_links("cut", ["BC"])], base=base
    ).results
    assert _reasons(result.isolated) == [("A", "C", 4.0, "no_path")]


def test_unassigned_by_pair_sums_reasons():
    import pyarrow as pa

    from transport_flow_model import AssignmentResult

    result = AssignmentResult.from_tables(
        pa.table({"link_id": ["AB"], "flow": [0.0]}),
        unassigned=pa.table(
            {
                "origin_id": ["A", "A", "C"],
                "destination_id": ["B", "B", "B"],
                "flow": [2.0, 1.0, 4.0],
                "reason": ["capacity", "max_rounds", "no_path"],
            }
        ),
    )
    totals = {
        (row["origin_id"], row["destination_id"]): row["flow"]
        for row in result.unassigned_by_pair().to_pylist()
    }
    assert totals == {("A", "B"): 3.0, ("C", "B"): 4.0}
