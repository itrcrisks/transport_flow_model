"""Demand.prune: drop thin OD pairs, keep origin totals."""

import pandas as pd
import pytest

from transport_flow_model import Demand


@pytest.fixture
def demand():
    return Demand(
        pd.DataFrame(
            {
                "origin_id": ["A", "A", "A", "B", "C", "C"],
                "destination_id": ["X", "Y", "Z", "X", "X", "Y"],
                "value": [6.0, 3.0, 1.0, 0.5, 4.0, 0.2],
            }
        )
    )


def _by_pair(demand):
    frame = demand.to_dataframe()
    return {
        (o, d): v for o, d, v in zip(frame.origin_id, frame.destination_id, frame.value)
    }


def test_keeps_origin_totals_and_reports(demand):
    pruned, report = demand.prune(2.0)
    values = _by_pair(pruned)
    assert set(values) == {("A", "X"), ("A", "Y"), ("C", "X")}
    assert values[("A", "X")] + values[("A", "Y")] == pytest.approx(10.0)
    assert values[("A", "X")] / values[("A", "Y")] == pytest.approx(2.0)
    assert values[("C", "X")] == pytest.approx(4.2)
    assert report.pairs_dropped == 3
    assert report.flow_dropped == pytest.approx(1.7)
    assert report.flow_moved == pytest.approx(1.2)
    assert report.flow_lost == pytest.approx(0.5)  # B has no pair left
    assert pruned.total == pytest.approx(demand.total - 0.5)


def test_without_redistribution_all_dropped_flow_is_lost(demand):
    pruned, report = demand.prune(2.0, redistribute=False)
    assert report.flow_moved == 0
    assert report.flow_lost == pytest.approx(1.7)
    assert _by_pair(pruned)[("A", "X")] == 6.0


def test_pairs_split_into_classes_are_judged_whole():
    demand = Demand(
        pd.DataFrame(
            {
                "origin_id": ["A", "A", "A"],
                "destination_id": ["X", "X", "Y"],
                "value": [1.5, 1.0, 10.0],
                "purpose": ["work", "school", "work"],
            }
        )
    )
    pruned, report = demand.prune(2.0)
    assert report.pairs_dropped == 0
    assert pruned.to_table().column_names == demand.to_table().column_names


def test_zero_threshold_changes_nothing(demand):
    pruned, report = demand.prune(0.0)
    assert pruned.to_table().equals(demand.to_table())
    assert report.pairs_dropped == 0
    with pytest.raises(ValueError):
        demand.prune(-1.0)
