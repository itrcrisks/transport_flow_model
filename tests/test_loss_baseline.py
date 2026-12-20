"""loss_baseline: losses against all of a pair's baseline paths, or only
the affected ones."""

import warnings

import pandas as pd
import pytest

from transport_flow_model import (
    BPR,
    Demand,
    Network,
    Scenario,
    assign,
    disrupt,
    sweep,
    sweep_iter,
)


@pytest.fixture
def split():
    # AB has room for 5 of the 10 trips A -> D: capacity loading puts 5 on
    # A-B-D (cost 2) and 5 on A-C-D (cost 4). Losing AB moves the cheap 5
    # onto A-C-D.
    network = Network(
        pd.DataFrame(
            {
                "from_node": ["A", "B", "A", "C"],
                "to_node": ["B", "D", "C", "D"],
                "link_id": ["AB", "BD", "AC", "CD"],
                "cost": [1.0, 1.0, 2.0, 2.0],
                "minutes": [10.0, 10.0, 20.0, 20.0],
                "capacity": [5.0, 100.0, 100.0, 100.0],
            }
        )
    )
    demand = Demand(
        pd.DataFrame({"origin_id": ["A"], "destination_id": ["D"], "flow": [10.0]})
    )
    base = assign(network, demand, include_paths=True, capacity_constrained=True)
    assert sorted(base.paths["cost"].to_pylist()) == [2.0, 4.0]
    return network, base


SCENARIO = [Scenario.remove_links("AB", ["AB"])]


def _loss(table):
    (row,) = table.to_pylist()
    return row


def test_affected_paths_set_the_initial_cost(split):
    network, base = split
    pair = _loss(disrupt(network, SCENARIO, base).results[0].losses)
    affected = _loss(
        disrupt(network, SCENARIO, base, loss_baseline="affected").results[0].losses
    )
    # Against the pair's mean of 3, the 5 trips lose 1 each; against the
    # cheap path they were on, 2 each.
    assert (pair["initial_cost"], pair["rerouting_loss"]) == (3.0, 5.0)
    assert (affected["initial_cost"], affected["rerouting_loss"]) == (2.0, 10.0)


def test_sweep_and_measures_follow_the_option(split):
    network, base = split
    swept = sweep(
        network,
        SCENARIO,
        base,
        measures=["minutes"],
        detail="pairs",
        loss_baseline="affected",
    )
    assert swept.summary["rerouting_loss"].to_pylist() == [10.0]
    # 5 trips from 20 minutes to 40.
    assert swept.summary["minutes_loss"].to_pylist() == [100.0]
    losses = _loss(swept.details["AB"].losses)
    assert (losses["minutes_initial"], losses["minutes_disrupted"]) == (20.0, 40.0)
    ((row, _),) = list(
        sweep_iter(network, SCENARIO, base, detail="pairs", loss_baseline="affected")
    )
    assert row["rerouting_loss"] == 10.0
    with pytest.raises(ValueError, match="loss_baseline"):
        sweep(network, SCENARIO, base, loss_baseline="path")


def test_reassignment_follows_the_option(split):
    network, _ = split
    demand = Demand(
        pd.DataFrame({"origin_id": ["A"], "destination_id": ["D"], "flow": [10.0]})
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = assign(
            network,
            demand,
            "congestion",
            include_paths=True,
            capacity_constrained=True,
            cost_model=BPR.from_network(network),
        )
        pair = _loss(
            disrupt(network, SCENARIO, base, reroute="reassign").results[0].losses
        )
        affected = _loss(
            disrupt(
                network, SCENARIO, base, reroute="reassign", loss_baseline="affected"
            )
            .results[0]
            .losses
        )
    assert affected["initial_cost"] < pair["initial_cost"]
    assert affected["rerouting_loss"] > pair["rerouting_loss"]


def test_isolated_by_pair_sums_reasons():
    import pyarrow as pa

    from transport_flow_model import ScenarioResult

    isolated = pa.table(
        {
            "origin_id": ["A", "A", "C"],
            "destination_id": ["B", "B", "B"],
            "flow": [2.0, 1.0, 4.0],
            "reason": ["capacity", "no_path", "no_path"],
        }
    )
    result = ScenarioResult(
        scenario=SCENARIO[0],
        rerouted=None,
        isolated=isolated,
        losses=pa.table({"flow": pa.array([], pa.float64())}),
        link_flow_changes=None,
    )
    totals = {
        (r["origin_id"], r["destination_id"]): r["flow"]
        for r in result.isolated_by_pair().to_pylist()
    }
    assert totals == {("A", "B"): 3.0, ("C", "B"): 4.0}
