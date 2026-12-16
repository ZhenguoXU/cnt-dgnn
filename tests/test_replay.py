import torch

from cnt_dgnn.events import sample
from cnt_dgnn.experiment import experiment, observe, reset, score
from cnt_dgnn.model import CNT_DGNN


def test_only_real_events_advance_memory():
    model = CNT_DGNN(6, 16, 4, 1).eval()
    first = sample()[0]
    pred, states = score(model, first, 3)
    assert pred.shape == (2,) and not any(model.dynamic_graph.adj_list)
    assert model.memory.memory.count_nonzero() == 0
    observe(model, first, states)
    assert len(model.dynamic_graph.adj_list[0]) == 1
    assert not model.dynamic_graph.adj_list[3]
    assert model.memory.memory[3].count_nonzero() == 0
    reset(model)
    assert not any(model.dynamic_graph.adj_list)
    assert not model.memory.memory.count_nonzero()


def test_same_history_same_ap():
    result = experiment(sample(), epochs=1, missing=0)
    assert result["full_history_ap"] == result["partial_history_ap"]
    assert result["test_events"] == 6


def test_sparse_weights_exclude_gradients():
    model = CNT_DGNN(6, 16, 4, 1)
    out = model.sfma(torch.randn(5, 33))
    out.sum().backward()
    mask = model.sfma.mask1 == 0
    assert mask.any()
    assert not model.sfma.layer1.weight.grad[mask].count_nonzero()
