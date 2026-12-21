"""Paths as link positions (path_ids="index") instead of link ids."""

import warnings

import pandas as pd
import pyarrow as pa
import pytest

from transport_flow_model import (
    BPR,
    ConvergenceWarning,
    Demand,
    Network,
    Scenario,
    assign,
    core,
    disrupt,
    paths_to_ids,
    paths_to_index,
    sum_link_attributes,
    sweep,
)
from transport_flow_model.assignment import METHODS


@pytest.fixture
def network():
    return Network(
        pd.DataFrame(
            {
                "from_node": ["A", "B", "A", "C", "A"],
                "to_node": ["B", "D", "C", "D", "D"],
                "link_id": ["AB", "BD", "AC", "CD", "AD"],
                "cost": [1.0, 1.0, 2.0, 2.0, 5.0],
                "minutes": [3.0, 4.0, 5.0, 6.0, 20.0],
                "capacity": [100, 100, 100, 100, 6],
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
                "flow": [10.0, 3.0],
            }
        )
    )


SCENARIOS = [
    Scenario.remove_links("BD", ["BD"]),
    Scenario.from_changes("diversion", remove=["BD"], cost={"CD": 10}),
]


def _records(table):
    frame = table.to_pandas()
    frame["link_path"] = frame["link_path"].map(list)
    return frame.sort_values(list(frame.columns[:3])).to_dict("records")


def test_assign_writes_link_positions(network, demand):
    by_id = assign(network, demand, include_paths=True, capacity_constrained=True)
    by_index = assign(
        network,
        demand,
        include_paths=True,
        capacity_constrained=True,
        path_ids="index",
    )
    paths = by_index.paths
    assert "link_path" not in paths.column_names
    assert paths.schema.field("link_index_path").type == pa.list_(pa.int32())
    links = network.to_table()
    assert _records(paths_to_ids(paths, links)) == _records(by_id.paths)
    assert paths_to_index(by_id.paths, links).to_pylist() == paths.to_pylist()
    assert by_index.link_flows.equals(by_id.link_flows)


def test_disrupt_and_sweep_follow_the_baseline_form(network, demand):
    links = network.to_table()
    by_id = assign(network, demand, include_paths=True, capacity_constrained=True)
    by_index = assign(
        network,
        demand,
        include_paths=True,
        capacity_constrained=True,
        path_ids="index",
    )
    ids = disrupt(network, SCENARIOS, base=by_id, capacity_constrained=True)
    index = disrupt(network, SCENARIOS, base=by_index, capacity_constrained=True)
    assert index.summary().equals(ids.summary())
    for a, b in zip(ids.results, index.results):
        assert "link_index_path" in b.rerouted.column_names
        assert _records(paths_to_ids(b.rerouted, links)) == _records(a.rerouted)
        assert _records(paths_to_ids(b.repriced, links)) == _records(a.repriced)

    swept = sweep(network, SCENARIOS, by_index, detail=True)
    assert swept.summary.equals(sweep(network, SCENARIOS, by_id).summary)
    rerouted = swept.details["BD"].rerouted
    assert _records(paths_to_ids(rerouted, links)) == _records(ids.results[0].rerouted)


def test_attribute_sums_work_on_positions(network, demand):
    links = network.to_table()
    by_index = assign(
        network,
        demand,
        include_paths=True,
        path_ids="index",
        path_attributes=["minutes"],
    )
    by_id = assign(network, demand, include_paths=True, path_attributes=["minutes"])
    assert by_index.paths["minutes"].equals(by_id.paths["minutes"])
    bad = by_index.paths.set_column(
        by_index.paths.column_names.index("link_index_path"),
        "link_index_path",
        pa.array([[99], [0]], pa.list_(pa.int32())),
    )
    with pytest.raises(ValueError, match="past the last link"):
        sum_link_attributes(bad, links, ["minutes"])
    with pytest.raises(ValueError, match="not a link"):
        core.prepare_disruption(links, bad)


def test_rejects_unknown_path_ids(network, demand):
    with pytest.raises(ValueError, match="path_ids"):
        assign(network, demand, path_ids="name")


@pytest.mark.parametrize("method", ["sequential", "congestion", "msa"])
def test_every_method_names_links_as_asked(network, demand, method):
    options = (
        {"cost_model": BPR.from_network(network)} if method != "sequential" else {}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        by_id = assign(network, demand, method, include_paths=True, **options)
        by_index = assign(
            network, demand, method, include_paths=True, path_ids="index", **options
        )
    assert "link_path" in by_id.paths.column_names
    assert "link_index_path" in by_index.paths.column_names
    assert _records(paths_to_ids(by_index.paths, network.to_table())) == _records(
        by_id.paths
    )


def test_a_backend_writing_ids_is_converted(network, demand):
    def by_ids(network, demand, *, include_paths=False):
        paths = pa.table(
            {
                "origin_id": ["A"],
                "destination_id": ["D"],
                "flow": [10.0],
                "link_path": [["AB", "BD"]],
                "cost": [2.0],
            }
        )
        return {
            "link_flows": network.to_table(),
            "skims": paths.select(["origin_id", "destination_id", "cost"]),
            "unassigned": paths.slice(0, 0).select(["origin_id", "destination_id"]),
            "paths": paths,
            "capacity": "none",
            "directed": True,
        }

    METHODS["ids-only"] = by_ids
    try:
        result = assign(
            network, demand, "ids-only", include_paths=True, path_ids="index"
        )
    finally:
        del METHODS["ids-only"]
    assert result.paths["link_index_path"].to_pylist() == [[0, 1]]


def test_disruption_results_name_links_as_asked(network, demand):
    base = assign(network, demand, include_paths=True)
    links = network.to_table()
    by_index = sweep(network, SCENARIOS, base, detail=True, path_ids="index")
    by_id = sweep(network, SCENARIOS, base, detail=True)
    for scenario in SCENARIOS:
        indexed = by_index.details[scenario.id].rerouted
        assert "link_index_path" in indexed.column_names
        assert _records(paths_to_ids(indexed, links)) == _records(
            by_id.details[scenario.id].rerouted
        )
    (result, *_) = disrupt(network, SCENARIOS, base, path_ids="index").results
    assert "link_index_path" in result.rerouted.column_names
    with pytest.raises(ValueError, match="path_ids"):
        sweep(network, SCENARIOS, base, path_ids="name")
