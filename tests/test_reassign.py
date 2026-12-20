"""disrupt(..., reroute="reassign"): re-running the baseline's method for
affected trips, with unaffected flow as background, and spillover losses."""

import warnings

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pytest

from transport_flow_model import (
    BPR,
    Demand,
    GeneralisedCost,
    LinkPathIndex,
    Network,
    Scenario,
    assign,
    datasets,
    disrupt,
)
from transport_flow_model.disruption.reassign import _method_cost_model


@pytest.fixture
def network():
    # A -> B: "fast" congests (1 + x / 10), "slow" costs 3. C reaches B by
    # "cut" (0.5), or by "ca" (0.1) to A and on from there.
    return Network(
        pd.DataFrame(
            {
                "from_node": ["A", "A", "C", "C"],
                "to_node": ["B", "B", "B", "A"],
                "link_id": ["fast", "slow", "cut", "ca"],
                "cost": [1.0, 3.0, 0.5, 0.1],
                "capacity": [10.0, 1e9, 1e9, 1e9],
                "alpha": [1.0, 0.0, 0.0, 0.0],
                "beta": [1.0, 1.0, 1.0, 1.0],
            }
        )
    )


@pytest.fixture
def demand():
    return Demand(
        pd.DataFrame(
            {
                "origin_id": ["A", "C"],
                "destination_id": ["B", "B"],
                "flow": [10.0, 6.0],
            }
        )
    )


def _msa(network, demand):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return assign(network, demand, "msa", include_paths=True, max_iterations=50)


def _by_pair(table, column):
    return {
        (o, d): v
        for o, d, v in zip(
            table["origin_id"].to_pylist(),
            table["destination_id"].to_pylist(),
            table[column].to_pylist(),
        )
    }


def test_reassigned_detours_congest_and_spill_over(network, demand):
    base = _msa(network, demand)
    # Baseline: A -> B all on fast (1 + 10 / 10 = 2 < 3), C -> B on cut.
    lose_cut = [Scenario.remove_links("cut", ["cut"])]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (fixed,) = disrupt(network, lose_cut, base=base).results
        (reassigned,) = disrupt(
            network, lose_cut, base=base, reroute="reassign"
        ).results

    # Fixed: the 6 trips detour via ca and fast at its baseline cost of 2.
    assert _by_pair(fixed.losses, "disrupted_cost")[("C", "B")] == pytest.approx(2.1)
    assert fixed.spillover is None
    # Reassigned: they congest fast to 1 + 16 / 10 = 2.6, still under slow.
    assert _by_pair(reassigned.losses, "disrupted_cost")[("C", "B")] == pytest.approx(
        2.7
    )
    assert _by_pair(reassigned.losses, "rerouting_loss")[("C", "B")] == pytest.approx(
        6 * (2.7 - 0.5)
    )
    # The 10 trips A -> B kept their path and now pay 2.6 instead of 2.
    assert _by_pair(reassigned.spillover, "spillover_loss") == {
        ("A", "B"): pytest.approx(10 * 0.6)
    }
    flows = reassigned.link_flows.to_pandas().set_index("link_id")
    assert flows.loc["fast", "flow"] == pytest.approx(16.0)
    assert flows.loc["cut", "flow"] == 0.0
    # The changes against the baseline: 6 more on fast and ca, 6 fewer on cut.
    changes = dict(
        zip(
            reassigned.link_flow_changes["link_id"].to_pylist(),
            reassigned.link_flow_changes["flow_change"].to_pylist(),
        )
    )
    assert changes == pytest.approx({"fast": 6.0, "ca": 6.0, "cut": -6.0}, abs=1e-6)
    np.testing.assert_allclose(
        reassigned.flow_array(), reassigned.link_flows["flow"].to_numpy(), atol=1e-9
    )

    summary = disrupt(network, lose_cut, base=base, reroute="reassign").summary()
    assert summary["spillover_loss"].to_pylist() == pytest.approx([6.0])
    assert (
        "spillover_loss"
        not in disrupt(network, lose_cut, base=base).summary().column_names
    )


def test_unreachable_pairs_are_isolated(network, demand):
    base = _msa(network, demand)
    both = [Scenario.remove_links("both", ["cut", "ca"])]
    (result,) = disrupt(network, both, base=base, reroute="reassign").results
    assert _by_pair(result.isolated, "flow") == {("C", "B"): 6.0}
    assert result.isolated["reason"].to_pylist() == ["no_path"]
    assert result.rerouted.num_rows == 0
    assert result.spillover.num_rows == 0


def test_congestion_baseline_respects_capacity():
    instance = datasets.load_tntp("siouxfalls")
    network, demand = Network.from_tntp(instance), Demand.from_tntp(instance)
    table = network.to_table()
    model = GeneralisedCost.from_network(network, BPR.from_network(network))
    tight = Network(
        table.set_column(
            table.column_names.index("capacity"),
            "capacity",
            # Loose enough that some affected trips find room on one-way links.
            pc.multiply(pc.cast(table["capacity"], "float64"), 2.0),
        )
    )
    base = assign(tight, demand, "congestion", include_paths=True, cost_model=model)
    links = tight.to_table()
    busiest = links["link_id"][
        int(np.argmax(base.link_flows["flow"].to_numpy()))
    ].as_py()
    (result,) = disrupt(
        tight,
        [Scenario.remove_links("busiest", [busiest])],
        base=base,
        reroute="reassign",
    ).results
    affected = pc.sum(
        base.paths["flow"].take(LinkPathIndex(base.paths, links).rows([busiest]))
    ).as_py()
    moved = (pc.sum(result.rerouted["flow"]).as_py() or 0.0) + (
        pc.sum(result.isolated["flow"]).as_py() or 0.0
    )
    assert moved == pytest.approx(affected)
    assert (pc.sum(result.rerouted["flow"]).as_py() or 0.0) > 0
    flows = result.link_flows.to_pandas().set_index("link_id")
    assert flows.loc[busiest, "flow"] == pytest.approx(0.0, abs=1e-6)
    assert (flows["flow"] <= flows["capacity"] + 1e-6).all()
    # Spillover goes both ways: links the detours take get dearer, while
    # links the affected trips left (on either side of the failed one) get
    # cheaper for the trips still on them.
    spillover = result.spillover["spillover_loss"].to_numpy()
    assert (spillover > 0).any() and (spillover < 0).any()


def test_reassign_checks(network, demand):
    base = _msa(network, demand)
    with pytest.raises(ValueError, match="reroute"):
        disrupt(
            network, [Scenario.remove_links("x", ["cut"])], base=base, reroute="other"
        )
    with pytest.raises(NotImplementedError, match="removals"):
        disrupt(
            network,
            [Scenario.from_changes("dear", cost={"fast": 5.0})],
            base=base,
            reroute="reassign",
        )
    plain = assign(network, demand, include_paths=True)
    with pytest.raises(ValueError, match="congestion, msa"):
        disrupt(
            network,
            [Scenario.remove_links("x", ["cut"])],
            base=plain,
            reroute="reassign",
        )


def test_li2026_defaults_are_kept():
    links = pd.DataFrame(
        {
            "from_node": ["A"],
            "to_node": ["B"],
            "link_id": ["AB"],
            "length_mile": [1.0],
            "initial_flow_speeds": [60.0],
            "min_flow_speeds": [20.0],
            "breakpoint_flows": [1000.0],
            "combined_label": ["M"],
        }
    )
    _, _, options = _method_cost_model(
        Network(links), "congestion", {"vehicle_type": "lgv"}
    )
    assert options["max_rounds"] == 5
    assert options["saturation_share"] == 0.01
    assert options["saturation_flow"] == 1.0
    _, _, options = _method_cost_model(
        Network(links), "congestion", {"max_iterations": 3}
    )
    assert options == {
        "max_rounds": 3,
        "saturation_share": 0.01,
        "saturation_flow": 1.0,
    }


def test_classes_split_reassigned_results(network):
    classed = Demand(
        pd.DataFrame(
            {
                "origin_id": ["A", "A", "C"],
                "destination_id": ["B", "B", "B"],
                "flow": [6.0, 4.0, 6.0],
                "purpose": ["work", "school", "work"],
            }
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = assign(
            network,
            classed,
            "msa",
            include_paths=True,
            classes=["purpose"],
            max_iterations=50,
        )
    (result,) = disrupt(
        network, [Scenario.remove_links("cut", ["cut"])], base=base, reroute="reassign"
    ).results
    spill = result.spillover.to_pandas().set_index("purpose")["spillover_loss"]
    assert spill["work"] == pytest.approx(6 * 0.6)
    assert spill["school"] == pytest.approx(4 * 0.6)
