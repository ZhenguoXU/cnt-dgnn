"""Train on paired complete and perturbed views. Evaluate matched streaming queries."""

import random

import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from .events import prepare
from .model import CNT_DGNN


def reset(model):
    model.memory.reset_state()
    model.dynamic_graph.reset_state()


def score(model, event, negative):
    """Return scores and proposed states without inserting the observed event."""
    u, v, t, _ = event
    src = torch.tensor([u, u])
    dst = torch.tensor([v, negative])
    left, right = model.compute_embeddings(src, dst, torch.full((2,), float(t)), torch.zeros(2, 1))
    return model.link_predictor(left, right).flatten(), (left[:1], right[:1])


@torch.no_grad()
def observe(model, event, states):
    src = torch.tensor([event.source])
    dst = torch.tensor([event.target])
    model.update_memory_banks(src, dst, *states)
    model.dynamic_graph.add_edge(
        src[0], dst[0], torch.tensor(event.time), torch.tensor([event.value])
    )


def train_epoch(model, train, opt, drop):
    reset(model)
    model.train()
    total = 0.0
    for event, negative in train:
        opt.zero_grad()
        model.struct_drop_p = 0.0
        with torch.no_grad():
            full, _ = score(model, event, negative)
        model.struct_drop_p = drop
        logits, states = score(model, event, negative)
        task = F.binary_cross_entropy_with_logits(logits, torch.tensor([1.0, 0.0]))
        loss = task + 0.2 * F.mse_loss(logits.sigmoid(), full.sigmoid())
        loss.backward()
        opt.step()
        observe(model, event, states)
        total += loss.item()
    return total / len(train)


@torch.no_grad()
def evaluate(model, history, queries):
    """Rebuild both memory and adjacency before every counterfactual replay."""
    model.eval()
    reset(model)
    for event, negative in history:
        _, states = score(model, event, negative)
        observe(model, event, states)
    scores = []
    for event, negative in queries:
        pred, states = score(model, event, negative)
        scores.extend(pred.tolist())
        observe(model, event, states)
    return float(average_precision_score([1, 0] * len(queries), scores))


def experiment(events, epochs=3, seed=42, missing=0.5):
    if not 0 <= missing <= 1 or epochs < 1:
        raise ValueError("Require 0 <= missing <= 1 and positive epochs")
    torch.manual_seed(seed)
    num_nodes, history, queries = prepare(events, seed)
    model = CNT_DGNN(num_nodes, memory_dim=16, time_dim=4, edge_feature_dim=1)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    for epoch in range(epochs):
        loss = train_epoch(model, history, opt, 0.2 * (epoch + 1) / epochs)
    removed = set(random.Random(seed + 1).sample(range(len(history)), int(len(history) * missing)))
    kept = [v for i, v in enumerate(history) if i not in removed]
    return {
        "history_events": len(history),
        "removed": len(removed),
        "test_events": len(queries),
        "training_loss": loss,
        "full_history_ap": evaluate(model, history, queries),
        "partial_history_ap": evaluate(model, kept, queries),
    }
