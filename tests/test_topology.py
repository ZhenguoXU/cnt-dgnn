import torch

from cnt_dgnn.study import DEFAULTS, altered, build, prepare, probability, replay, train


def test_rewiring_and_matched_queries():
    cfg = dict(DEFAULTS, epochs=3)
    d = prepare(None, cfg, 7)
    state, history = train(d, cfg, 7)
    assert history["adaptive"][0]["changed"] == 0
    assert history["adaptive"][-1]["changed"] > 0
    assert all(x["changed"] == 0 for x in history["fixed"])
    assert probability(1, cfg) == 0 and probability(3, cfg) == cfg["max_drop"]
    m = build(d, cfg)
    m.load_state_dict(state["adaptive"]["model"])
    assert replay(m, d["train"], d["test"]) == replay(m, altered(d["train"], 7), d["test"])
    assert not torch.equal(
        state["adaptive"]["model"]["sfma.mask1"], state["fixed"]["model"]["sfma.mask1"]
    )


def test_drops_are_nested():
    blocks = prepare(None, DEFAULTS, 3)["train"]
    sets = [{e for b in altered(blocks, 4, p) for e, _ in b} for p in [0, 0.25, 0.5, 0.75]]
    assert sets[3] < sets[2] < sets[1] < sets[0]
