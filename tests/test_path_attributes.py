"""Link attributes summed along paths: assign, disrupt and sweep."""

import pandas as pd
import pyarrow as pa
import pytest

from transport_flow_model import (
    Demand,
    LinkDelta,
    Network,
    Scenario,
    assign,
    disrupt,
    sum_link_attributes,
    sweep,
)


@pytest.fixture
def network():
    return Network(
        pd.DataFrame(
            {
                "edge_from": ["A", "B", "A", "C", "A"],
                "edge_to": ["B", "D", "C", "D", "D"],
                "edge_id": ["AB", "BD", "AC", "CD", "AD"],
                "cost": [1.0, 1.0, 2.0, 2.0, 5.0],
                "minutes": [3.0, 4.0, 5.0, 6.0, 20.0],
                "km": [1.0, 2.0, 1.5, 2.5, None],
                "capacity": [100, 100, 100, 100, 100],
            }
        )
    )


@pytest.fixture
def demand():
    return Demand(
        pd.DataFrame(
            {
                "origin_id": ["A", "C"],
                "destination_id": ["D", "D"],
                "value": [10.0, 3.0],
            }
        )
    )


def _by_origin(table, column):
    return dict(zip(table["origin_id"].to_pylist(), table[column].to_pylist()))


def test_assign_adds_path_sums(network, demand):
    result = assign(
        network, demand, include_paths=True, path_attributes=["minutes", "km"]
    )
    assert _by_origin(result.paths, "minutes") == {"A": 7.0, "C": 6.0}
    assert _by_origin(result.paths, "km") == {"A": 3.0, "C": 2.5}
    assert result.paths["minutes"].type == pa.float64()


def test_assign_checks_attributes(network, demand):
    with pytest.raises(ValueError, match="include_paths"):
        assign(network, demand, path_attributes=["minutes"])
    with pytest.raises(ValueError, match="not in the link table"):
        assign(network, demand, include_paths=True, path_attributes=["hours"])
    with pytest.raises(ValueError, match="cannot replace"):
        assign(network, demand, include_paths=True, path_attributes=["cost"])


def test_missing_values_count_as_zero(network):
    paths = pa.table(
        {
            "origin_id": ["A"],
            "destination_id": ["D"],
            "flow": [1.0],
            "edge_path": [["AD"]],
            "cost": [5.0],
        }
    )
    out = sum_link_attributes(paths, network.to_table(), ["km"])
    assert out["km"].to_pylist() == [0.0]


def test_unknown_link_is_an_error(network):
    paths = pa.table(
        {
            "origin_id": ["A"],
            "destination_id": ["D"],
            "flow": [1.0],
            "edge_path": [["XX"]],
            "cost": [5.0],
        }
    )
    with pytest.raises(ValueError, match="XX"):
        sum_link_attributes(paths, network.to_table(), ["km"])


def test_disrupt_adds_sums_to_rerouted_and_repriced(network, demand):
    base = assign(network, demand, include_paths=True)
    (result,) = disrupt(
        network,
        [Scenario.from_changes("s", remove=["BD"], cost={"CD": 10})],
        base=base,
        path_attributes=["minutes"],
    ).results
    # A -> D moves to AD (CD now costs 10); C -> D keeps CD, repriced.
    assert _by_origin(result.rerouted, "minutes") == {"A": 20.0}
    assert _by_origin(result.repriced, "minutes") == {"C": 6.0}


def test_sweep_detail_applies_attribute_changes(network, demand):
    base = assign(network, demand, include_paths=True, capacity_constrained=True)
    slower = Scenario(
        "slower",
        deltas=(
            LinkDelta("CD", "minutes", value=9.0),
            LinkDelta("CD", "cost", value=3.0),
        ),
    )
    swept = sweep(
        network,
        [slower],
        base,
        measures=["minutes"],
        detail=True,
        path_attributes=["minutes", "km"],
    )
    repriced = swept.details["slower"].repriced
    assert _by_origin(repriced, "minutes") == {"C": 9.0}
    assert _by_origin(repriced, "km") == {"C": 2.5}
    with pytest.raises(ValueError, match="detail"):
        sweep(network, [slower], base, path_attributes=["minutes"])
