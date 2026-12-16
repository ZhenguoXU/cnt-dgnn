import torch

from cnt_dgnn import paper


def test_queries_and_masks_are_paired_and_ties_do_not_cross_blocks():
    d = paper.prepare(None, paper.DEFAULTS, 42)
    blocks = d["train"] + d["val"] + d["test"]
    for a, b in zip(blocks, blocks[1:]):
        assert a[3][-1] < b[3][0]
    for u, v, neg, t in blocks:
        for a, b, c in zip(u, neg, t):
            assert a != b and b not in v[(u == a) & (t == c)]
    mask = torch.cat(paper.visibility(blocks, 0.5, 99, True))
    assert (~mask).sum() == len(mask) // 2
    smaller = torch.cat(paper.visibility(blocks, 0.2, 99))
    larger = torch.cat(paper.visibility(blocks, 0.5, 99))
    assert not (larger & ~smaller).any()
    assert d["query_sha256"] == paper.prepare(None, paper.DEFAULTS, 42)["query_sha256"]


@torch.no_grad()
def test_hidden_writes_leave_no_trace_in_either_model():
    d = paper.prepare(None, paper.DEFAULTS, 42)
    for name in ("cnt", "tgn_memory"):
        m = paper.network(name, d["n"], paper.DEFAULTS).eval()
        h = paper.History(d["n"], paper.DEFAULTS["width"])
        first, second = d["train"][:2]
        before = h.predict(m, second)[0]
        _, updates = h.predict(m, first)
        h.write(m, first, updates, torch.zeros(len(first[0]), dtype=torch.bool))
        torch.testing.assert_close(h.predict(m, second)[0], before)
        assert not h.mem.any() and not h.degree.any() and not h.when.any() and not h.last.any()
