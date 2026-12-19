"""The "congestion" method: rounds on the Rust allocator, slices, options."""

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pytest

from transport_flow_model import (
    BPR,
    Demand,
    GeneralisedCost,
    LoadingReport,
    Network,
    assign,
    datasets,
    relative_gap,
)


@pytest.fixture(scope="module")
def siouxfalls():
    instance = datasets.load_tntp("siouxfalls")
    network, demand = Network.from_tntp(instance), Demand.from_tntp(instance)
    return (
        network,
        demand,
        GeneralisedCost.from_network(network, BPR.from_network(network)),
    )


def _total(table, column):
    return pc.sum(table[column]).as_py() or 0.0


def test_finer_slices_approach_equilibrium(siouxfalls):
    network, demand, model = siouxfalls
    gaps = []
    for n in (1, 4, 16):
        result = assign(
            network,
            demand,
            "congestion",
            cost_model=model,
            capacity_constrained=False,
            slices=[1 / n] * n,
        )
        assert result.rounds.num_rows == n
        assert set(result.rounds["slice"].to_pylist()) == set(range(1, n + 1))
        gaps.append(relative_gap(network, demand, result, cost_model=model))
    assert gaps[0] > gaps[1] > gaps[2]


def test_capacity_limits_and_reasons(siouxfalls):
    network, demand, model = siouxfalls
    table = network.to_table()
    tight = Network(
        table.set_column(
            table.column_names.index("capacity"),
            "capacity",
            pc.multiply(pc.cast(table["capacity"], "float64"), 0.05),
        )
    )
    result = assign(tight, demand, "congestion", cost_model=model, include_paths=True)
    flows = result.link_flows.to_pandas()
    assert (flows["flow"] <= flows["capacity"] + 1e-6).all()
    assigned = _total(result.paths, "flow")
    unassigned = _total(result.unassigned, "value")
    assert assigned + unassigned == pytest.approx(demand.total)
    assert set(result.unassigned["reason"].to_pylist()) <= {"capacity", "no_path"}
    # Runs to completion: no default round limit with a cost model.
    assert result.rounds.num_rows > 5

    capped = assign(tight, demand, "congestion", cost_model=model, max_rounds=2)
    assert capped.rounds.num_rows == 2
    assert "max_rounds" in capped.unassigned["reason"].to_pylist()
    # The report totals what each reason left out.
    assert isinstance(capped.report, LoadingReport)
    at_max = capped.unassigned.filter(
        pc.equal(capped.unassigned["reason"], "max_rounds")
    )
    assert capped.report.flow_at_max_rounds == pytest.approx(_total(at_max, "value"))
    assert not capped.report.stopped


def test_one_row_per_pair_and_path_and_index_paths(siouxfalls):
    network, demand, model = siouxfalls
    kwargs = {"cost_model": model, "capacity_constrained": False, "slices": [0.5, 0.5]}
    by_id = assign(network, demand, "congestion", include_paths=True, **kwargs)
    keys = list(
        zip(
            by_id.paths["origin_id"].to_pylist(),
            by_id.paths["destination_id"].to_pylist(),
            map(tuple, by_id.paths["edge_path"].to_pylist()),
        )
    )
    assert len(keys) == len(set(keys))
    by_index = assign(
        network, demand, "congestion", include_paths=True, path_ids="index", **kwargs
    )
    assert "edge_index_path" in by_index.paths.column_names
    assert by_index.link_flows.equals(by_id.link_flows)


def test_threads_do_not_change_results(siouxfalls):
    network, demand, model = siouxfalls
    kwargs = {"cost_model": model, "include_paths": True, "slices": [0.3, 0.7]}
    one = assign(network, demand, "congestion", threads=1, **kwargs)
    four = assign(network, demand, "congestion", threads=4, **kwargs)
    assert one.link_flows.equals(four.link_flows)
    assert one.paths.equals(four.paths)


def test_background_and_progress(siouxfalls):
    network, demand, model = siouxfalls
    first = assign(
        network, demand, "congestion", cost_model=model, capacity_constrained=False
    )
    seen = []
    second = assign(
        network,
        demand,
        "congestion",
        cost_model=model,
        capacity_constrained=False,
        background=first,
        progress=seen.append,
    )
    flows = second.link_flows.to_pandas()
    np.testing.assert_allclose(
        flows["background_flow"], first.link_flows["flow"].to_numpy()
    )
    np.testing.assert_allclose(
        flows["flow"], flows["background_flow"] + flows["assigned_flow"]
    )
    assert [stats["round"] for stats in seen] == [1]
    assert seen[0]["slice"] == 1


def test_option_checks(siouxfalls):
    network, demand, model = siouxfalls
    with pytest.raises(ValueError, match="add up to 1"):
        assign(network, demand, "congestion", cost_model=model, slices=[0.5, 0.4])
    with pytest.raises(ValueError, match="positive"):
        assign(network, demand, "congestion", cost_model=model, slices=[1.5, -0.5])
    with pytest.raises(TypeError, match="not both"):
        assign(
            network,
            demand,
            "congestion",
            cost_model=model,
            max_rounds=2,
            max_iterations=2,
        )
    with pytest.raises(ValueError, match="max_rounds"):
        assign(network, demand, "congestion", cost_model=model, max_rounds=0)


def test_saturation_penalty_steers_away_from_nearly_full_links():
    # Two routes A -> B; the cheap one has 10 capacity. With a 50% saturation
    # share it counts as full once 5 is loaded, so later rounds avoid it.
    network = Network(
        pd.DataFrame(
            {
                "edge_from": ["A", "A"],
                "edge_to": ["B", "B"],
                "edge_id": ["cheap", "dear"],
                "cost": [1.0, 2.0],
                "capacity": [10.0, 100.0],
            }
        )
    )
    demand = Demand(
        pd.DataFrame({"origin_id": ["A"], "destination_id": ["B"], "value": [12.0]})
    )
    model = BPR.from_network(network)
    plain = assign(network, demand, "congestion", cost_model=model, slices=[0.5, 0.5])
    steered = assign(
        network,
        demand,
        "congestion",
        cost_model=model,
        slices=[0.5, 0.5],
        saturation_share=0.5,
    )
    by_link = lambda r: r.link_flows.to_pandas().set_index("edge_id")["flow"].to_dict()
    assert by_link(plain) == {"cheap": 10.0, "dear": 2.0}
    assert by_link(steered) == {"cheap": 6.0, "dear": 6.0}
