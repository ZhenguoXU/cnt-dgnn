import pytest

from cnt_dgnn.study import DEFAULTS, bridge, connectivity, prepare


def test_retention_excludes_mismatched_nodes_and_flags_small_samples():
    graph = {0: (1, 2), 1: (2, 1)}
    res = bridge(graph, {0.0: [{0: 0.5, 1: 0.25}], 0.5: [{0: 0.25}, {0: 0.25, 1: 0.125}]})
    assert res["eligible_sources"] == 1
    assert res["mean_retention_area"] == pytest.approx(0.75)
    assert res["rho_degree"] is None


def test_connectivity_never_uses_future_edges():
    data = prepare(None, DEFAULTS, 3)
    initial = connectivity(data)
    data["val"] = data["test"] = []
    assert initial == connectivity(data)
