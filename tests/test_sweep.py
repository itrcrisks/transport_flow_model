"""sweep(): many scenarios in parallel, as summaries, matching disrupt()."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from transport_flow_model import (
    Demand,
    LinkDelta,
    Network,
    Scenario,
    ScenarioResult,
    assign,
    datasets,
    disrupt,
    sweep,
    sweep_iter,
)

SUMMARY_COLUMNS = ("rerouted_flow", "isolated_flow", "rerouting_loss", "repriced_flow")


@pytest.fixture
def small():
    # A -> D uses AB, BD (cost 2); detours A-C-D (cost 4) and AD (cost 5).
    # C -> D uses CD (cost 2). "minutes" doubles cost, to check measures.
    links = pd.DataFrame(
        {
            "from_node": ["A", "B", "A", "C", "A"],
            "to_node": ["B", "D", "C", "D", "D"],
            "link_id": ["AB", "BD", "AC", "CD", "AD"],
            "cost": [1.0, 1.0, 2.0, 2.0, 5.0],
            "minutes": [2.0, 2.0, 4.0, 4.0, 10.0],
            "capacity": [100, 100, 100, 100, 6],
        }
    )
    od = pd.DataFrame(
        {"origin_id": ["A", "C"], "destination_id": ["D", "D"], "flow": [10.0, 3.0]}
    )
    network = Network(links)
    base = assign(network, Demand(od), include_paths=True, capacity_constrained=True)
    return network, base


SCENARIOS = [
    Scenario.remove_links("AB", ["AB"]),
    Scenario.remove_links("CD", ["CD"]),
    Scenario.remove_links("AB+CD", ["AB", "CD"]),
    Scenario.remove_links("no-flow", ["AD"]),
    Scenario.from_changes("diversion", remove=["BD"], cost={"CD": 10}),
    Scenario.from_changes("dearer", cost={"BD": 4}),
    Scenario.from_changes("cheaper", cost_scale={"CD": 0.5}),
    Scenario.remove_links("unknown", ["XX"]),
]


def _summary(table):
    return table.to_pandas().set_index("scenario_id")


@pytest.mark.parametrize("on_cost_change", ["keep", "reroute"])
@pytest.mark.parametrize("skip_unaffected", [True, False])
def test_summary_matches_disrupt(small, on_cost_change, skip_unaffected):
    network, base = small
    options = {
        "capacity_constrained": True,
        "on_cost_change": on_cost_change,
        "skip_unaffected": skip_unaffected,
    }
    expected = _summary(disrupt(network, SCENARIOS, base=base, **options).summary())
    swept = sweep(network, SCENARIOS, base, **options)
    got = _summary(swept.summary)
    assert list(got.index) == [scenario.id for scenario in SCENARIOS]
    assert set(got.index[got.evaluated]) == set(expected.index)
    for scenario_id, row in expected.iterrows():
        for column in SUMMARY_COLUMNS:
            assert got.loc[scenario_id, column] == pytest.approx(row[column]), (
                scenario_id,
                column,
            )
    skipped = got[~got.evaluated]
    assert (skipped[list(SUMMARY_COLUMNS)] == 0).all().all()


def test_details_match_disrupt(small):
    network, base = small
    expected = {
        result.scenario.id: result
        for result in disrupt(
            network, SCENARIOS, base=base, capacity_constrained=True
        ).results
    }
    swept = sweep(network, SCENARIOS, base, detail=True)
    base_flows = base.link_flows.to_pandas().set_index("link_id")["flow"]
    for scenario_id, result in expected.items():
        detail = swept.details[scenario_id]
        for name in ("rerouted", "isolated", "repriced"):
            got = getattr(detail, name).to_pandas()
            want = getattr(result, name)
            want = want.to_pandas() if want is not None else got.iloc[0:0]
            for frame in (got, want):
                if "link_path" in frame:
                    frame["link_path"] = frame["link_path"].map(tuple)
            key = list(got.columns)
            assert got.sort_values(key).to_dict("records") == want[key].sort_values(
                key
            ).to_dict("records"), (scenario_id, name)
        losses = detail.losses.to_pandas().sort_values(["origin_id", "destination_id"])
        want = result.losses.to_pandas().sort_values(["origin_id", "destination_id"])
        pd.testing.assert_frame_equal(
            losses.reset_index(drop=True),
            want.reset_index(drop=True),
            check_dtype=False,
        )
        # Link flow changes are the scenario's link flows less the baseline.
        after = result.link_flows.to_pandas().set_index("link_id")["flow"]
        changes = (after - base_flows).loc[lambda c: c.abs() > 1e-9]
        got_changes = detail.link_flow_changes.to_pandas().set_index("link_id")[
            "flow_change"
        ]
        pd.testing.assert_series_equal(
            got_changes.sort_index(),
            changes.sort_index(),
            check_names=False,
            check_dtype=False,
        )


def test_details_are_scenario_results(small):
    network, base = small
    disrupted = {
        result.scenario.id: result
        for result in disrupt(network, SCENARIOS, base=base).results
    }
    swept = sweep(network, SCENARIOS, base, detail=True)
    # Every scenario has its result, evaluated or not.
    assert list(swept.details) == [scenario.id for scenario in SCENARIOS]
    for scenario in SCENARIOS:
        detail = swept.details[scenario.id]
        assert isinstance(detail, ScenarioResult)
        assert detail.scenario == scenario
        if scenario.id in disrupted:
            # The link table is built on demand, as from disrupt.
            assert detail.link_flows.equals(disrupted[scenario.id].link_flows)
        else:
            assert detail.rerouted.num_rows == 0
            assert detail.link_flow_changes.num_rows == 0


def test_a_result_without_its_link_table_says_so():
    empty = pa.table({"link_id": pa.array([], pa.string())})
    result = ScenarioResult(
        scenario=Scenario.remove_links("x", ["x"]),
        rerouted=empty,
        isolated=empty,
        losses=empty,
        link_flow_changes=empty,
    )
    with pytest.raises(ValueError, match="without its link table"):
        _ = result.link_flows


def test_measure_loss_follows_the_measure(small):
    network, base = small
    removals = [s for s in SCENARIOS if not s.changed_links]
    swept = _summary(sweep(network, removals, base, measures=["minutes"]).summary)
    # Minutes are twice the cost on every link, and removals change neither.
    assert swept["minutes_loss"].to_list() == pytest.approx(
        (2 * swept["rerouting_loss"]).to_list()
    )


def test_scenario_can_change_a_measure(small):
    network, base = small
    slower = Scenario(
        "slower",
        deltas=(
            LinkDelta("CD", "minutes", value=7.0),
            LinkDelta("CD", "cost", value=3.0),
        ),
    )
    swept = _summary(sweep(network, [slower], base, measures=["minutes"]).summary)
    # C -> D keeps its path: 3 trips, 1 more in cost and 3 more in minutes.
    assert swept.loc["slower", "repriced_flow"] == 3
    assert swept.loc["slower", "rerouting_loss"] == pytest.approx(3.0)
    assert swept.loc["slower", "minutes_loss"] == pytest.approx(9.0)


def test_rejects_unknown_attributes(small):
    network, base = small
    odd = Scenario("odd", deltas=(LinkDelta("CD", "lanes", value=1.0),))
    with pytest.raises(NotImplementedError, match="lanes"):
        sweep(network, [odd], base)
    with pytest.raises(ValueError, match="hours"):
        sweep(network, SCENARIOS, base, measures=["hours"])


@pytest.fixture(scope="module")
def siouxfalls():
    """SiouxFalls with tight capacities, so rerouting competes for them."""
    instance = datasets.load_tntp("siouxfalls")
    links = Network.from_tntp(instance).to_table()
    capacity = pc.multiply(pc.cast(links["capacity"], pa.float64()), 0.05)
    links = links.set_column(links.column_names.index("capacity"), "capacity", capacity)
    network = Network(links)
    base = assign(
        network,
        Demand.from_tntp(instance),
        include_paths=True,
        capacity_constrained=True,
    )
    scenarios = [
        Scenario.remove_links(f"lose_{link_id}", [link_id])
        for link_id in links["link_id"].to_pylist()[:40]
    ]
    return network, base, scenarios


def test_single_link_failures_match_disrupt(siouxfalls):
    network, base, scenarios = siouxfalls
    expected = _summary(
        disrupt(network, scenarios, base=base, capacity_constrained=True).summary()
    )
    got = _summary(sweep(network, scenarios, base).summary)
    assert got.evaluated.all()
    for column in SUMMARY_COLUMNS:
        assert got.loc[expected.index, column].to_list() == pytest.approx(
            expected[column].to_list(), rel=1e-9, abs=1e-6
        ), column


def test_sweep_does_not_depend_on_threads(siouxfalls):
    network, base, scenarios = siouxfalls
    one = sweep(network, scenarios, base, threads=1).summary
    four = sweep(network, scenarios, base, threads=4).summary
    assert one.equals(four)


def test_flow_array_link_index_and_base_row(small):
    network, base = small
    swept = sweep(network, SCENARIOS, base, detail=True)
    link_ids = network.to_table()["link_id"].to_pylist()
    base_paths = base.paths.to_pylist()
    repriced_any = False
    for result in swept.details.values():
        # flow_array is link_flows' flow column, without building the table.
        np.testing.assert_allclose(
            result.flow_array(), result.link_flows["flow"].to_numpy()
        )
        changes = result.link_flow_changes.to_pylist()
        assert all(link_ids[row["link_index"]] == row["link_id"] for row in changes)
        # Each kept path is the baseline path at base_row.
        for row in result.repriced.to_pylist():
            repriced_any = True
            baseline = base_paths[row["base_row"]]
            assert row["link_path"] == baseline["link_path"]
            assert (row["origin_id"], row["destination_id"]) == (
                baseline["origin_id"],
                baseline["destination_id"],
            )
    assert repriced_any


def test_pairs_detail_reports_measures_per_pair(small):
    network, base = small
    swept = sweep(network, SCENARIOS, base, measures=["minutes"], detail="pairs")
    full = sweep(network, SCENARIOS, base, measures=["minutes"], detail=True)
    summary = swept.summary.to_pandas().set_index("scenario_id")
    for scenario in SCENARIOS:
        pairs = swept.details[scenario.id]
        assert pairs.rerouted is None and pairs.link_flow_changes is None
        assert pairs.repriced is None
        losses = pairs.losses.to_pandas()
        # The per-pair measure losses add up to the summary's.
        assert losses["minutes_loss"].sum() == pytest.approx(
            summary.loc[scenario.id, "minutes_loss"]
        )
        np.testing.assert_allclose(
            losses["minutes_loss"],
            losses["flow"] * (losses["minutes_disrupted"] - losses["minutes_initial"]),
        )
        # Full detail has the same per-pair tables, and the paths too.
        assert full.details[scenario.id].losses.equals(pairs.losses)
        assert full.details[scenario.id].isolated.equals(pairs.isolated)
        assert full.details[scenario.id].rerouted is not None
    with pytest.raises(ValueError, match="detail"):
        sweep(network, SCENARIOS, base, detail="paths")
    with pytest.raises(ValueError, match="rerouting_loss"):
        sweep(network, SCENARIOS, base, measures=["cost"])
    with pytest.raises(ValueError, match="path_attributes"):
        sweep(network, SCENARIOS, base, detail="pairs", path_attributes=["minutes"])


@pytest.mark.parametrize("chunk_size", [1, 2, 100])
@pytest.mark.parametrize("detail", [True, "pairs"])
def test_sweep_iter_matches_sweep(small, chunk_size, detail):
    network, base = small
    whole = sweep(network, SCENARIOS, base, measures=["minutes"], detail=detail)
    streamed = list(
        sweep_iter(
            network,
            SCENARIOS,
            base,
            measures=["minutes"],
            detail=detail,
            chunk_size=chunk_size,
        )
    )
    assert [row["scenario_id"] for row, _ in streamed] == [s.id for s in SCENARIOS]
    assert pa.Table.from_pylist([row for row, _ in streamed]).equals(whole.summary)
    for row, result in streamed:
        expected = whole.details[row["scenario_id"]]
        assert result.losses.equals(expected.losses)
        assert result.isolated.equals(expected.isolated)
        if detail is True:
            assert result.rerouted.equals(expected.rerouted)
            assert result.link_flow_changes.equals(expected.link_flow_changes)


def test_sweep_iter_checks_arguments_when_called(small):
    network, base = small
    with pytest.raises(ValueError, match="sweep_iter needs detail"):
        sweep_iter(network, SCENARIOS, base, detail=False)
    with pytest.raises(ValueError, match="chunk_size"):
        sweep_iter(network, SCENARIOS, base, chunk_size=0)
    with pytest.raises(ValueError, match="measures"):
        sweep_iter(network, SCENARIOS, base, measures=["missing"])
