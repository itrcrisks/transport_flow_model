"""Capacity-constrained allocation in rounds: options, report and threads."""

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from transport_flow_model import Demand, Network, assign, core, datasets

#: Shrinks SiouxFalls capacities so that many links fill up and allocation
#: takes many rounds.
CAPACITY_SCALE = 0.05


@pytest.fixture(scope="module")
def tight():
    """SiouxFalls with capacities tight enough to bind on many links."""
    instance = datasets.load_tntp("siouxfalls")
    links = Network.from_tntp(instance).to_table()
    capacity = pc.multiply(pc.cast(links["capacity"], pa.float64()), CAPACITY_SCALE)
    links = links.set_column(links.column_names.index("capacity"), "capacity", capacity)
    demand = Demand.from_tntp(instance).to_table()
    od = demand.select(["origin_id", "destination_id", "value"]).rename_columns(
        ["origin_id", "destination_id", "flow"]
    )
    return links, od


def _total(table, column):
    return pc.sum(table[column]).as_py() or 0.0


def _allocate(tight, **options):
    links, od = tight
    return core.allocate(links, od, capacity_constrained=True, **options)


def test_takes_many_rounds_and_reports_them(tight):
    result = _allocate(tight)
    rounds = result["report"]["rounds"]
    assert len(rounds) > 5
    assert [stats["round"] for stats in rounds] == list(range(1, len(rounds) + 1))
    # Every round but the last loads flow and saturates at least one link.
    assert all(stats["flow_loaded"] > 0 for stats in rounds[:-1])
    assert all(stats["links_saturated"] >= 1 for stats in rounds[:-1])
    # Pending flow only falls.
    pending = [stats["flow_pending"] for stats in rounds]
    assert pending == sorted(pending, reverse=True)


def test_flow_is_conserved(tight):
    _, od = tight
    result = _allocate(tight)
    assigned = _total(result["od_flows"], "flow")
    unassigned = _total(result["unassigned_od"], "flow")
    assert assigned + unassigned == pytest.approx(_total(od, "flow"), rel=1e-9)
    loaded = sum(stats["flow_loaded"] for stats in result["report"]["rounds"])
    assert loaded == pytest.approx(assigned, rel=1e-9)


def test_results_do_not_depend_on_threads(tight):
    one = _allocate(tight, threads=1)
    four = _allocate(tight, threads=4)
    for name in ("od_flows", "network_flows", "unassigned_od"):
        assert one[name].equals(four[name]), name


def test_one_row_per_pair_and_path(tight):
    paths = _allocate(tight)["od_flows"]
    keys = list(
        zip(
            paths["origin_id"].to_pylist(),
            paths["destination_id"].to_pylist(),
            map(tuple, paths["edge_path"].to_pylist()),
        )
    )
    assert len(keys) == len(set(keys))
    # Some pairs still split across several paths.
    pairs = list(
        zip(paths["origin_id"].to_pylist(), paths["destination_id"].to_pylist())
    )
    assert len(set(pairs)) < len(pairs)


def test_max_rounds_reports_what_is_left(tight):
    _, od = tight
    full = _allocate(tight)
    result = _allocate(tight, max_rounds=2)
    report = result["report"]
    assert len(report["rounds"]) == 2
    assert report["flow_at_max_rounds"] > 0
    assert not report["stopped"]
    assigned = _total(result["od_flows"], "flow")
    unassigned = _total(result["unassigned_od"], "flow")
    assert assigned + unassigned == pytest.approx(_total(od, "flow"), rel=1e-9)
    assert unassigned > _total(full["unassigned_od"], "flow")


def test_tolerances_cut_rounds_and_report_the_flow_left(tight):
    full = _allocate(tight)
    loose = _allocate(tight, residual_tolerance=0.5)
    assert len(loose["report"]["rounds"]) < len(full["report"]["rounds"])
    assert loose["report"]["flow_below_tolerance"] > 0
    assert full["report"]["flow_below_tolerance"] == 0

    absolute = _allocate(tight, min_residual_flow=100.0)
    assert absolute["report"]["flow_below_tolerance"] > 0


def test_progress_sees_every_round(tight):
    seen = []
    result = _allocate(tight, progress=seen.append)
    assert [stats["round"] for stats in seen] == [
        stats["round"] for stats in result["report"]["rounds"]
    ]


def test_progress_exception_stops_and_is_raised(tight):
    calls = []

    def stop(stats):
        calls.append(stats["round"])
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _allocate(tight, progress=stop)
    assert calls == [1]


@pytest.mark.parametrize(
    "options",
    [
        {"residual_tolerance": -0.1},
        {"residual_tolerance": 1.0},
        {"min_residual_flow": float("nan")},
        {"min_residual_flow": -1.0},
        {"threads": 0},
    ],
)
def test_rejects_bad_options(tight, options):
    with pytest.raises(ValueError):
        _allocate(tight, **options)


def test_assign_returns_rounds_and_logs(tight, caplog):
    links, od = tight
    network = Network(links)
    demand = Demand(od.rename_columns(["origin_id", "destination_id", "value"]))
    with caplog.at_level("INFO", logger="transport_flow_model.assignment"):
        result = assign(network, demand, capacity_constrained=True, max_rounds=3)
    assert result.rounds.num_rows == 3
    assert result.report["flow_at_max_rounds"] > 0
    assert sum("round 1:" in message for message in caplog.messages) == 1

    unconstrained = assign(network, demand)
    assert unconstrained.rounds.num_rows == 0


def test_sliver_of_capacity_fills_rather_than_stalling():
    """A link with a sliver of capacity left must fill, not stall loading.

    Twenty pairs share link ``direct``, which has 5e-9 of capacity: each
    pair's share is below the 1e-9 loading threshold. Loading those shares
    anyway fills the link, so the next round routes every pair round it.
    Skipping them left the link open forever and the demand unassigned.
    """
    origins = [f"o{i}" for i in range(20)]
    links = pa.table(
        {
            "edge_from": [*origins, "A", "A", "C"],
            "edge_to": ["A"] * 20 + ["B", "C", "B"],
            "edge_id": [f"in{i}" for i in range(20)] + ["direct", "AC", "CB"],
            "cost": [1.0] * 20 + [1.0, 2.0, 2.0],
            "capacity": [1e6] * 20 + [5e-9, 1e6, 1e6],
        }
    )
    od = pa.table(
        {"origin_id": origins, "destination_id": ["B"] * 20, "flow": [10.0] * 20}
    )
    result = core.allocate(links, od, capacity_constrained=True)
    assert _total(result["unassigned_od"], "flow") == pytest.approx(0.0, abs=1e-6)
    assert _total(result["od_flows"], "flow") == pytest.approx(200.0)
    assert len(result["report"]["rounds"]) == 2


def test_without_paths_keeps_flows_and_skims(tight):
    links, od = tight
    network = Network(links)
    demand = Demand(od.rename_columns(["origin_id", "destination_id", "value"]))
    with_paths = assign(network, demand, capacity_constrained=True, include_paths=True)
    without = assign(network, demand, capacity_constrained=True)
    assert without.paths is None
    assert with_paths.link_flows.equals(without.link_flows)
    assert with_paths.skims.equals(without.skims)

    result = _allocate(tight, include_paths=False)
    assert pc.max(pc.list_value_length(result["od_flows"]["edge_path"])).as_py() == 0
    assert result["network_flows"].equals(_allocate(tight)["network_flows"])
