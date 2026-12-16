from cnt_dgnn.stream import STREAM_DEFAULTS, prepare


def test_grouped_queries_and_split_boundaries():
    data = prepare(None, STREAM_DEFAULTS, 19)
    for a, b in zip(["train", "val"], ["val", "test"]):
        assert data[a][-1][0][0].time < data[b][0][0][0].time
    for group in data["train"] + data["val"] + data["test"]:
        for row, other in group:
            assert other != row.source
            assert all(other != e.target for e, _ in group if e.source == row.source)
    assert data["digest"] == prepare(None, STREAM_DEFAULTS, 19)["digest"]
