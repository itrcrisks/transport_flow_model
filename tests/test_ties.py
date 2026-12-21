"""Ties between equal-cost paths: decided by link position, or by a seed."""

import warnings

import pandas as pd
import pytest

from transport_flow_model import (
    BPR,
    ConvergenceWarning,
    Demand,
    Network,
    Scenario,
    assign,
    sweep,
)


def _network(order=("42", "77")):
    # Two parallel routes A -> B at equal cost (as two bus routes serving
    # the same stops), plus a detour A -> C -> B.
    routes = {
        "42": ("A", "B", 1.0),
        "77": ("A", "B", 1.0),
        "AC": ("A", "C", 1.0),
        "CB": ("C", "B", 1.0),
    }
    ids = [*order, "AC", "CB"]
    return Network(
        pd.DataFrame(
            {
                "from_node": [routes[i][0] for i in ids],
                "to_node": [routes[i][1] for i in ids],
                "link_id": ids,
                "cost": [routes[i][2] for i in ids],
                "capacity": [100.0] * 4,
            }
        )
    )


DEMAND = Demand(
    pd.DataFrame({"origin_id": ["A"], "destination_id": ["B"], "flow": [10.0]})
)


def _route(result):
    flows = result.link_flows.to_pandas().set_index("link_id")["flow"]
    return [link for link in ("42", "77") if flows[link] > 0]


def test_ties_go_to_the_earlier_link():
    assert _route(assign(_network(("42", "77")), DEMAND)) == ["42"]
    assert _route(assign(_network(("77", "42")), DEMAND)) == ["77"]


@pytest.mark.parametrize("method", ["sequential", "congestion", "msa"])
def test_tie_seed_is_reproducible_and_varies(method):
    network = _network()
    options = (
        {} if method == "sequential" else {"cost_model": BPR.from_network(network)}
    )
    if method == "msa":
        options["max_iterations"] = 1

    def route(seed):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return _route(assign(network, DEMAND, method, tie_seed=seed, **options))

    routes = [route(seed) for seed in range(16)]
    assert {tuple(r) for r in routes} == {("42",), ("77",)}
    assert route(3) == route(3)


def test_rerouting_breaks_ties_with_the_baselines_seed():
    # Three parallel routes A -> B at equal cost.
    network = Network(
        pd.DataFrame(
            {
                "from_node": ["A"] * 3,
                "to_node": ["B"] * 3,
                "link_id": ["42", "77", "6"],
                "cost": [1.0] * 3,
            }
        )
    )
    for seed in range(8):
        base = assign(network, DEMAND, include_paths=True, tie_seed=seed)
        assert base.method_options["tie_seed"] == seed
        (used,) = base.paths["link_path"].to_pylist()[0]
        scenario = Scenario.remove_links("x", [used])
        # Rerouting picks between the two routes left as the seed orders them.
        default = sweep(network, [scenario], base, detail=True)
        explicit = sweep(network, [scenario], base, detail=True, tie_seed=seed)
        detour = default.details["x"].rerouted["link_path"].to_pylist()
        assert detour == explicit.details["x"].rerouted["link_path"].to_pylist()
        assert detour[0][0] != used
