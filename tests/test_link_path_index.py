"""LinkPathIndex: which baseline paths use a link."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from transport_flow_model import (
    Demand,
    LinkPathIndex,
    Network,
    assign,
    datasets,
    paths_to_index,
)


@pytest.fixture(scope="module")
def siouxfalls():
    instance = datasets.load_tntp("siouxfalls")
    network = Network.from_tntp(instance)
    result = assign(network, Demand.from_tntp(instance), include_paths=True)
    return network.to_table(), result.paths


def _brute_force(paths, link_ids):
    wanted = set(link_ids)
    return [
        row
        for row, path in enumerate(paths["edge_path"].to_pylist())
        if wanted & set(path)
    ]


@pytest.mark.parametrize("form", ["id", "index"])
def test_rows_match_a_scan(siouxfalls, form):
    links, paths = siouxfalls
    table = paths if form == "id" else paths_to_index(paths, links)
    index = LinkPathIndex(table, links)
    ids = links["edge_id"].to_pylist()
    for link_ids in ([ids[0]], [ids[5], ids[17]], ids[:10], []):
        assert index.rows(link_ids).tolist() == _brute_force(paths, link_ids)
    by_link = index.rows_by_link(ids[:3] + [-1])
    for link in ids[:3]:
        assert by_link[link].tolist() == _brute_force(paths, [link])
    assert by_link[-1].size == 0


def test_rows_give_the_affected_flow(siouxfalls):
    links, paths = siouxfalls
    index = LinkPathIndex(paths, links)
    link = links["edge_id"][0]
    rows = index.rows([link.as_py()])
    affected = pc.sum(paths["flow"].take(pa.array(rows))).as_py()
    flows = np.zeros(links.num_rows)
    for path, flow in zip(paths["edge_path"].to_pylist(), paths["flow"].to_pylist()):
        for edge in path:
            flows[links["edge_id"].to_pylist().index(edge)] += flow
    assert affected == pytest.approx(flows[0])
