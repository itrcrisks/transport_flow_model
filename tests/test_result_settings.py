"""What results record about how they were assigned, and what reads it."""

import json

import pandas as pd
import pytest

from transport_flow_model import (
    BPR,
    Demand,
    GeneralisedCost,
    Li2026GB,
    Network,
    Scenario,
    assign,
    datasets,
    disrupt,
    sweep,
)
from transport_flow_model.config import AssignmentConfig
from transport_flow_model.cost_models import build_cost_model
from transport_flow_model.costs import Conical


@pytest.fixture(scope="module")
def siouxfalls():
    instance = datasets.load_tntp("siouxfalls")
    return Network.from_tntp(instance), Demand.from_tntp(instance)


def test_method_options_hold_live_settings_and_provenance_plain_ones(siouxfalls):
    network, demand = siouxfalls
    model = GeneralisedCost.from_network(network, BPR.from_network(network))
    result = assign(network, demand, "congestion", cost_model=model, slices=[0.5, 0.5])
    assert result.method_options["cost_model"] is model
    assert result.method_options["slices"] == [0.5, 0.5]
    assert result.method_options["directed"] is True  # resolved default
    assert result.method_options["capacity_constrained"] is True  # default
    assert result.capacity == "hard"
    # Provenance describes the run in serialisable values.
    assert result.provenance.options["cost_model"] == "GeneralisedCost"
    json.dumps(result.provenance.options)


def test_li2026_preset_resolves_two_way_links():
    links = pd.DataFrame(
        {
            "edge_from": ["A"],
            "edge_to": ["B"],
            "edge_id": ["AB"],
            "length_mile": [1.0],
            "initial_flow_speeds": [60.0],
            "min_flow_speeds": [20.0],
            "breakpoint_flows": [1000.0],
            "combined_label": ["M"],
        }
    )
    demand = Demand(
        pd.DataFrame({"origin_id": ["B"], "destination_id": ["A"], "value": [1.0]})
    )
    result = assign(Network(links), demand, "congestion", include_paths=True)
    assert result.method_options["directed"] is False
    # Two-way: B reaches A over the A -> B link.
    assert result.unassigned.num_rows == 0
    one_way = assign(
        Network(links),
        demand,
        "congestion",
        cost_model=Li2026GB.from_network(Network(links)),
    )
    assert one_way.unassigned["reason"].to_pylist() == ["no_path"]


def test_disruption_follows_the_baselines_direction():
    # A <-> B only as one link A -> B, plus a long way round A -> C -> B.
    links = pd.DataFrame(
        {
            "edge_from": ["A", "A", "C"],
            "edge_to": ["B", "C", "B"],
            "edge_id": ["AB", "AC", "CB"],
            "cost": [1.0, 2.0, 2.0],
        }
    )
    demand = Demand(
        pd.DataFrame({"origin_id": ["B"], "destination_id": ["A"], "value": [5.0]})
    )
    two_way = assign(Network(links), demand, include_paths=True, directed=False)
    assert two_way.method_options["directed"] is False
    lose_ab = [Scenario.remove_links("AB", ["AB"])]
    (result,) = disrupt(Network(links), lose_ab, two_way).results
    # Rerouted two-way, as assigned: B -> C -> A over CB and AC.
    assert result.rerouted["edge_path"].to_pylist() == [["CB", "AC"]]
    (one_way,) = disrupt(Network(links), lose_ab, two_way, directed=True).results
    assert one_way.isolated["value"].to_pylist() == [5.0]
    assert sweep(Network(links), lose_ab, two_way).summary[
        "rerouted_flow"
    ].to_pylist() == [5.0]


def test_on_cost_change_is_checked(siouxfalls):
    network, demand = siouxfalls
    base = assign(network, demand, include_paths=True)
    with pytest.raises(ValueError, match="on_cost_change"):
        disrupt(network, [Scenario.remove_links("x", [1])], base, on_cost_change="move")


def test_build_cost_model_by_name(siouxfalls):
    network, _ = siouxfalls
    assert isinstance(
        build_cost_model({"name": "conical", "alpha": 4.0}, network), Conical
    )
    generalised = build_cost_model(
        {
            "name": "generalised",
            "time_function": {"name": "bpr"},
            "value_of_time": 2.0,
            "period_hours": 3.0,
        },
        network,
    )
    assert isinstance(generalised, GeneralisedCost)
    assert generalised.value_of_time == 2.0
    assert generalised.period_hours == 3.0
    with pytest.raises(ValueError, match="Unknown cost model"):
        build_cost_model({"name": "warp"}, network)
    with pytest.raises(ValueError, match="time_function"):
        build_cost_model({"name": "generalised"}, network)


def test_config_sets_up_congestion(siouxfalls):
    network, demand = siouxfalls
    config = AssignmentConfig(
        method="congestion",
        cost_model={"name": "generalised", "time_function": {"name": "bpr"}},
        method_options={"slices": [0.5, 0.5]},
    )
    options = config.options(network)
    assert isinstance(options["cost_model"], GeneralisedCost)
    result = assign(network, demand, "congestion", **options)
    assert result.rounds.num_rows >= 2
