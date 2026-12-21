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
        assign(Network(_links()), demand, "fw", background=first)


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


def test_msa_background_enters_the_costs():
    # One link from A to B congests (BPR); a parallel one has a fixed cost 3.
    # With 6 trips already on the congested link, new trips see it at
    # 1 * (1 + 6 / 4) = 2.5 before they load anything.
    links = pd.DataFrame(
        {
            "edge_from": ["A", "A"],
            "edge_to": ["B", "B"],
            "edge_id": ["busy", "fixed"],
            "cost": [1.0, 3.0],
            "capacity": [4.0, 1e9],
            "alpha": [1.0, 0.0],
            "beta": [1.0, 1.0],
        }
    )
    demand = Demand(
        pd.DataFrame({"origin_id": ["A"], "destination_id": ["B"], "value": [4.0]})
    )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        free = assign(Network(links), demand, "msa", max_iterations=400)
        loaded = assign(
            Network(links.assign(background_flow=[6.0, 0.0])),
            demand,
            "msa",
            max_iterations=400,
        )
    on_busy = lambda r: r.link_flows.to_pandas().set_index("edge_id")[
        "assigned_flow" if "assigned_flow" in r.link_flows.column_names else "flow"
    ]["busy"]
    # Alone, all 4 fit on the busy link (cost 2 at 4 trips < 3).
    assert on_busy(free) == pytest.approx(4.0, abs=0.05)
    # Behind 6 background trips, the busy link only takes trips while its
    # cost stays below 3: 1 + (6 + x) / 4 = 3 at x = 2.
    assert on_busy(loaded) == pytest.approx(2.0, abs=0.05)
    flows = loaded.link_flows.to_pandas().set_index("edge_id")
    assert flows.loc["busy", "background_flow"] == 6.0
    assert flows.loc["busy", "congested_cost"] == pytest.approx(3.0, abs=0.02)
