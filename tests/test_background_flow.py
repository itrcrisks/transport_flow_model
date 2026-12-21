"""Loads already on the network: background_flow, flow and background=."""

import pandas as pd
import pytest

from transport_flow_model import Demand, Network, Scenario, assign, disrupt


def _links(**extra):
    return pd.DataFrame(
        {
            "edge_from": ["A", "A"],
            "edge_to": ["B", "B"],
            "edge_id": ["short", "long"],
            "cost": [1.0, 3.0],
            "capacity": [10.0, 100.0],
            **extra,
        }
    )


@pytest.fixture
def demand():
    return Demand(
        pd.DataFrame({"origin_id": ["A"], "destination_id": ["B"], "value": [8.0]})
    )


def _flows(result):
    return (
        result.link_flows.to_pandas()
        .set_index("edge_id")[["background_flow", "assigned_flow", "flow"]]
        .to_dict("index")
    )


@pytest.mark.parametrize("column", ["background_flow", "flow"])
def test_background_column_takes_capacity(demand, column):
    network = Network(_links(**{column: [6.0, 0.0]}))
    result = assign(network, demand, capacity_constrained=True)
    # 4 fits on the short link beside the 6 already there; 4 goes long.
    assert _flows(result) == {
        "short": {"background_flow": 6.0, "assigned_flow": 4.0, "flow": 10.0},
        "long": {"background_flow": 0.0, "assigned_flow": 4.0, "flow": 4.0},
    }


def test_background_from_a_previous_result(demand):
    network = Network(_links())
    first = assign(
        network,
        Demand(
            pd.DataFrame({"origin_id": ["A"], "destination_id": ["B"], "value": [6.0]})
        ),
        capacity_constrained=True,
    )
    second = assign(network, demand, capacity_constrained=True, background=first)
    assert _flows(second)["short"] == {
        "background_flow": 6.0,
        "assigned_flow": 4.0,
        "flow": 10.0,
    }


def test_no_background_keeps_one_flow_column(demand):
    result = assign(Network(_links()), demand, capacity_constrained=True)
    assert "background_flow" not in result.link_flows.column_names


def test_background_is_checked(demand):
    first = assign(Network(_links()), demand)
    with pytest.raises(ValueError, match="both"):
        assign(Network(_links(flow=[1.0, 0.0], background_flow=[1.0, 0.0])), demand)
    with pytest.raises(ValueError, match="not both"):
        assign(Network(_links(background_flow=[1.0, 0.0])), demand, background=first)
    with pytest.raises(NotImplementedError, match="sequential"):
        assign(Network(_links()), demand, "msa", background=first)


def test_disruption_keeps_background_in_place(demand):
    network = Network(_links(background_flow=[6.0, 0.0]))
    base = assign(network, demand, capacity_constrained=True, include_paths=True)
    (result,) = disrupt(
        network, [Scenario.remove_links("cut", ["long"])], base=base
    ).results
    # The 4 trips on the long link cannot move to the full short link.
    assert result.isolated["value"].to_pylist() == [4.0]
    flows = result.link_flows.to_pandas().set_index("edge_id")["flow"].to_dict()
    assert flows == {"short": 10.0, "long": 0.0}
