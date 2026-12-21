"""Demand classes: routed on pair totals, results split back by class."""

import pandas as pd
import pyarrow.compute as pc
import pytest

from transport_flow_model import (
    AssignmentResult,
    Demand,
    Network,
    Scenario,
    assign,
    disrupt,
    sweep,
)


@pytest.fixture
def network():
    return Network(
        pd.DataFrame(
            {
                "from_node": ["A", "B", "A", "C", "A"],
                "to_node": ["B", "D", "C", "D", "D"],
                "link_id": ["AB", "BD", "AC", "CD", "AD"],
                "cost": [1.0, 1.0, 2.0, 2.0, 5.0],
                "capacity": [6.0, 100.0, 100.0, 3.0, 4.0],
            }
        )
    )


@pytest.fixture
def classed():
    return Demand(
        pd.DataFrame(
            {
                "origin_id": ["A", "A", "C", "C"],
                "destination_id": ["D", "D", "D", "D"],
                "flow": [9.0, 3.0, 2.0, 2.0],
                "purpose": ["work", "school", "work", "school"],
            }
        )
    )


def _totals(classed):
    frame = classed.to_dataframe()
    return Demand(
        frame.groupby(["origin_id", "destination_id"], as_index=False)["flow"].sum()
    )


def _sum(table, column):
    return pc.sum(table[column]).as_py() or 0.0


def test_routes_totals_and_splits_results(network, classed):
    split = assign(
        network,
        classed,
        include_paths=True,
        capacity_constrained=True,
        classes=["purpose"],
    )
    whole = assign(
        network, _totals(classed), include_paths=True, capacity_constrained=True
    )
    assert split.classes == ("purpose",)
    assert split.link_flows.equals(whole.link_flows)
    assert _sum(split.paths, "flow") == pytest.approx(_sum(whole.paths, "flow"))
    assert _sum(split.unassigned, "flow") == pytest.approx(
        _sum(whole.unassigned, "flow")
    )
    assert split.paths.num_rows == 2 * whole.paths.num_rows
    # A -> D is 3/4 work: its paths and its remainder split 3:1.
    paths = split.paths.to_pandas()
    a = paths[paths.origin_id == "A"].groupby("purpose")["flow"].sum()
    assert a["work"] == pytest.approx(3 * a["school"])
    unassigned = split.unassigned.to_pandas().set_index(["origin_id", "purpose"])[
        "flow"
    ]
    assert unassigned[("A", "work")] == pytest.approx(3 * unassigned[("A", "school")])


def test_disruption_results_split_the_same_way(network, classed):
    split = assign(
        network,
        classed,
        include_paths=True,
        capacity_constrained=True,
        classes=["purpose"],
    )
    whole = assign(
        network, _totals(classed), include_paths=True, capacity_constrained=True
    )
    scenarios = [
        Scenario.remove_links("BD", ["BD"]),
        Scenario.from_changes("dearer", cost={"CD": 4}),
    ]
    by_class = disrupt(network, scenarios, base=split, capacity_constrained=True)
    plain = disrupt(network, scenarios, base=whole, capacity_constrained=True)
    assert by_class.summary().equals(plain.summary())
    for a, b in zip(by_class.results, plain.results):
        for name, column in (
            ("rerouted", "flow"),
            ("isolated", "flow"),
            ("repriced", "flow"),
            ("losses", "rerouting_loss"),
        ):
            assert "purpose" in getattr(a, name).column_names, name
            assert _sum(getattr(a, name), column) == pytest.approx(
                _sum(getattr(b, name), column)
            ), name
        # Rows of the pair-level paths are not rows of the class-split ones.
        assert "base_row" not in a.repriced.column_names
        assert "base_row" in b.repriced.column_names

    swept = sweep(network, scenarios, split, detail=True)
    assert swept.summary.equals(sweep(network, scenarios, whole).summary)
    assert "purpose" in swept.details["BD"].losses.column_names
    # Per-pair measure losses split by class too, and still add up.
    by_class_pairs = sweep(
        network, scenarios, split, measures=["capacity"], detail="pairs"
    ).details["BD"]
    plain_pairs = sweep(
        network, scenarios, whole, measures=["capacity"], detail="pairs"
    ).details["BD"]
    assert "purpose" in by_class_pairs.losses.column_names
    assert _sum(by_class_pairs.losses, "capacity_loss") == pytest.approx(
        _sum(plain_pairs.losses, "capacity_loss")
    )


def test_reloaded_baseline_names_its_classes(network, classed):
    split = assign(network, classed, include_paths=True, classes=["purpose"])
    reloaded = AssignmentResult.from_tables(
        split.link_flows, paths=split.paths, classes=["purpose"]
    )
    (result,) = disrupt(
        network, [Scenario.remove_links("BD", ["BD"])], base=reloaded
    ).results
    assert set(result.losses["purpose"].to_pylist()) == {"work", "school"}


def test_class_columns_are_checked(network, classed):
    with pytest.raises(ValueError, match="not in the demand"):
        assign(network, classed, classes=["mode"])
    with pytest.raises(ValueError, match="core columns"):
        assign(network, classed, classes=["flow"])
