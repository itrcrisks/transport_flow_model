"""path_runs: paths split into runs of links sharing a key (bus rides)."""

import numpy as np
import pyarrow as pa
import pytest

from transport_flow_model import path_runs, paths_to_index

LINKS = pa.table(
    {
        "link_id": ["walk", "b1", "b2", "b3", "x", "m1"],
        "route_id": [None, "42", "42", "77", None, "42"],
        "stage": [None, 1, 2, 5, None, 9],
        "minutes": [5.0, 3.0, 4.0, 6.0, 1.0, None],
    }
)


def _runs(paths, **kwargs):
    return path_runs(paths, LINKS, "route_id", **kwargs).to_pylist()


def test_runs_restart_per_path_and_break_on_unkeyed_links():
    paths = pa.table(
        {
            "link_path": [
                ["walk", "b1", "b2", "b3"],  # 42 then 77, no break between
                ["b1", "x", "m1"],  # 42, a walk, 42 again: two rides
                ["walk", "x"],  # no rides
            ]
        }
    )
    runs = _runs(paths, first=["stage"], last=["stage"], sums=["minutes"])
    assert [(r["path_row"], r["run"], r["route_id"], r["links"]) for r in runs] == [
        (0, 0, "42", 2),
        (0, 1, "77", 1),
        (1, 0, "42", 1),
        (1, 1, "42", 1),
    ]
    assert [(r["first_stage"], r["last_stage"]) for r in runs] == [
        (1, 2),
        (5, 5),
        (1, 1),
        (9, 9),
    ]
    # A null is summed as zero.
    assert [r["minutes"] for r in runs] == [7.0, 6.0, 3.0, 0.0]


def test_link_positions_give_the_same_runs():
    paths = pa.table({"link_path": [["walk", "b1", "b2", "b3"], ["b1", "x", "m1"]]})
    assert _runs(paths_to_index(paths, LINKS), sums=["minutes"]) == _runs(
        paths, sums=["minutes"]
    )


def test_no_runs_and_bad_columns():
    empty = pa.table({"link_path": pa.array([], pa.list_(pa.string()))})
    assert _runs(empty) == []
    with pytest.raises(ValueError, match="not in the link table"):
        path_runs(empty, LINKS, "route_id", sums=["fare"])


def test_matches_a_plain_loop_on_random_paths():
    rng = np.random.default_rng(1)
    n_links = 30
    routes = rng.choice(["a", "b", "c", None], size=n_links).tolist()
    links = pa.table(
        {
            "link_id": [f"l{i}" for i in range(n_links)],
            "route_id": routes,
            "value": rng.random(n_links),
        }
    )
    paths = [
        [f"l{i}" for i in rng.integers(0, n_links, rng.integers(0, 12))]
        for _ in range(200)
    ]
    got = path_runs(
        pa.table({"link_path": paths}), links, "route_id", sums=["value"]
    ).to_pylist()

    expected = []
    value = dict(zip(links["link_id"].to_pylist(), links["value"].to_pylist()))
    route = dict(zip(links["link_id"].to_pylist(), routes))
    for row, path in enumerate(paths):
        run, current = -1, None
        for link in path:
            key = route[link]
            if key is None:
                current = None
                continue
            if key != current:
                run += 1
                current = key
                expected.append(
                    {
                        "path_row": row,
                        "run": run,
                        "route_id": key,
                        "links": 0,
                        "value": 0.0,
                    }
                )
            expected[-1]["links"] += 1
            expected[-1]["value"] += value[link]
    assert len(got) == len(expected)
    for g, e in zip(got, expected):
        assert {k: g[k] for k in ("path_row", "run", "route_id", "links")} == {
            k: e[k] for k in ("path_row", "run", "route_id", "links")
        }
        assert g["value"] == pytest.approx(e["value"])
