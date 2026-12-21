"""msa path flows: an exact split of the averaged link flows, usable as a
disruption baseline."""

import warnings

import numpy as np
import pyarrow.compute as pc
import pytest

from transport_flow_model import (
    Demand,
    LinkPathIndex,
    Network,
    Scenario,
    assign,
    datasets,
    disrupt,
    paths_to_ids,
    sweep,
)


@pytest.fixture(scope="module")
def siouxfalls():
    instance = datasets.load_tntp("siouxfalls")
    return Network.from_tntp(instance), Demand.from_tntp(instance)


def _msa(network, demand, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return assign(network, demand, "msa", include_paths=True, **options)


def _path_link_sums(result, links):
    positions = {edge: i for i, edge in enumerate(links["edge_id"].to_pylist())}
    sums = np.zeros(links.num_rows)
    for path, flow in zip(
        result.paths["edge_path"].to_pylist(), result.paths["flow"].to_pylist()
    ):
        for edge in path:
            sums[positions[edge]] += flow
    return sums


@pytest.mark.parametrize("passes", [1, 2, 7, 60])
def test_path_flows_reproduce_link_flows(siouxfalls, passes):
    network, demand = siouxfalls
    result = _msa(network, demand, max_iterations=passes, target_gap=0.0)
    np.testing.assert_allclose(
        _path_link_sums(result, network.to_table()),
        result.link_flows["flow"].to_numpy(),
        rtol=1e-12,
        atol=1e-8,
    )
    per_pair = result.paths.group_by(["origin_id", "destination_id"]).aggregate(
        [("flow", "sum")]
    )
    demand_pairs = (
        demand.to_table()
        .group_by(["origin_id", "destination_id"])
        .aggregate([("value", "sum")])
    )
    assert pc.sum(per_pair["flow_sum"]).as_py() == pytest.approx(
        pc.sum(demand_pairs["value_sum"]).as_py()
    )
    keys = list(
        zip(
            result.paths["origin_id"].to_pylist(),
            result.paths["destination_id"].to_pylist(),
            map(tuple, result.paths["edge_path"].to_pylist()),
        )
    )
    assert len(keys) == len(set(keys))


def test_paths_are_priced_at_congested_costs(siouxfalls):
    network, demand = siouxfalls
    result = _msa(network, demand, max_iterations=30)
    costs = dict(
        zip(
            result.link_flows["edge_id"].to_pylist(),
            result.link_flows["congested_cost"].to_pylist(),
        )
    )
    for path, cost in zip(
        result.paths["edge_path"].to_pylist()[:50],
        result.paths["cost"].to_pylist()[:50],
    ):
        assert cost == pytest.approx(sum(costs[edge] for edge in path))


def test_index_paths_and_pruning(siouxfalls):
    network, demand = siouxfalls
    by_id = _msa(network, demand, max_iterations=40)
    by_index = _msa(network, demand, max_iterations=40, path_ids="index")
    assert (
        paths_to_ids(by_index.paths, network.to_table()).to_pylist()
        == by_id.paths.to_pylist()
    )

    pruned = _msa(network, demand, max_iterations=40, min_path_share=0.2)
    assert pruned.paths.num_rows < by_id.paths.num_rows
    assert (
        pruned.report["paths_dropped"] == by_id.paths.num_rows - pruned.paths.num_rows
    )
    assert pruned.report["path_flow_moved"] > 0
    assert pc.sum(pruned.paths["flow"]).as_py() == pytest.approx(
        pc.sum(by_id.paths["flow"]).as_py()
    )
    with pytest.raises(ValueError, match="include_paths"):
        assign(network, demand, "msa", min_path_share=0.1)


def test_msa_baseline_runs_disruption(siouxfalls):
    network, demand = siouxfalls
    base = _msa(network, demand, max_iterations=40)
    links = network.to_table()
    index = LinkPathIndex(base.paths, links)
    busiest = links["edge_id"][
        int(np.argmax(base.link_flows["flow"].to_numpy()))
    ].as_py()
    scenarios = [Scenario.remove_links("busiest", [busiest])]
    (result,) = disrupt(network, scenarios, base=base).results
    affected = pc.sum(base.paths["flow"].take(index.rows([busiest]))).as_py()
    rerouted = pc.sum(result.rerouted["flow"]).as_py() or 0.0
    isolated = pc.sum(result.isolated["value"]).as_py() or 0.0
    # Capacity is soft for msa: every affected trip that has another path takes it.
    assert isolated == 0
    assert rerouted == pytest.approx(affected)

    # Short of equilibrium, a pair's paths differ in cost, so a detour can
    # undercut the pair's mean baseline cost: small negative losses, which
    # shrink as the baseline converges.
    def negative_share(passes):
        base = _msa(network, demand, max_iterations=passes, target_gap=0.0)
        (result,) = disrupt(network, scenarios, base=base).results
        loss = result.losses["rerouting_loss"].to_numpy()
        return -loss[loss < 0].sum() / loss[loss > 0].sum()

    assert negative_share(300) < negative_share(40) < 0.05
    swept = sweep(network, scenarios, base).summary.to_pylist()[0]
    assert swept["rerouting_loss"] == pytest.approx(
        pc.sum(result.losses["rerouting_loss"]).as_py()
    )
