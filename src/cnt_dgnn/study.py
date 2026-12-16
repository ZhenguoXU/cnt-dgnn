"""Paired, time-ordered sparse topology and missing-history experiments."""

import copy
import math
import random
from itertools import groupby

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from .experiment import reset
from .model import CNT_DGNN
from .stream import STREAM_DEFAULTS, add_stream_arguments, split_info
from .stream import prepare as prepare

DEFAULTS = {
    **STREAM_DEFAULTS,
    "max_drop": 0.6,
    "consistency": 0.2,
    "beta": 0.5,
    "gamma": 0.25,
    "warmup": 1,
    "trials": 2,
}


def arguments(p):
    add_stream_arguments(p)
    for opt in ("max-drop", "consistency", "beta", "gamma"):
        p.add_argument("--" + opt, type=float)
    p.add_argument("--warmup", type=int)
    p.add_argument("--trials", type=int)


def build(data, c):
    return CNT_DGNN(data["n"], c["width"], 4, 1)


def probability(epoch, c):
    if epoch <= c["warmup"]:
        return 0.0
    end = max(c["warmup"] + 1, c["epochs"] - round(0.2 * c["epochs"]))
    phase = min(1.0, (epoch - c["warmup"]) / (end - c["warmup"]))
    return c["max_drop"] * 0.5 * (1 - math.cos(math.pi * phase))


def predict(m, group):
    source = torch.tensor([e.source for e, _ in group])
    target = torch.tensor([e.target for e, _ in group])
    other = torch.tensor([v for _, v in group])
    n = len(group)
    times = torch.full((2 * n,), float(group[0][0].time))
    a, b = m.compute_embeddings(
        source.repeat(2), torch.cat((target, other)), times, torch.zeros(2 * n, 1)
    )
    return m.link_predictor(a, b).flatten(), (source, target, a[:n], b[:n])


@torch.no_grad()
def update(m, group, state):
    # Concurrent observations must not overwrite one another or affect same-time scores.
    src, dst, left, right = state
    ids, idx = torch.unique(torch.cat([src, dst]), return_inverse=True)
    pooled = left.new_zeros(len(ids), left.size(1))
    pooled.index_add_(0, idx, torch.cat([left, right]))
    m.memory.set_memory(ids, pooled / torch.bincount(idx)[:, None])
    for event, _ in group:
        m.dynamic_graph.add_edge(
            event.source, event.target, torch.tensor(event.time), torch.tensor([event.value])
        )


def objective(m, group, c, p):
    m.struct_drop_p = 0.0
    with torch.no_grad():
        teacher, _ = predict(m, group)
    m.struct_drop_p = p
    logits, state = predict(m, group)
    adj = m.dynamic_graph.adj_list
    bias = [
        (1 + c["beta"] * math.log1p(len(adj[e.target])))
        / (1 + c["gamma"] * math.log1p(len(adj[e.source])))
        for e, _ in group
    ]
    w = logits.new_tensor(bias + [1.0] * len(group))
    y = logits.new_tensor([1.0] * len(group) + [0.0] * len(group))
    task = F.binary_cross_entropy_with_logits(logits, y, weight=w / w.mean())
    return task + c["consistency"] * F.mse_loss(logits.sigmoid(), teacher.sigmoid()), state


def matrices(m):
    return [(m.sfma.layer1.weight, m.sfma.mask1), (m.sfma.layer2.weight, m.sfma.mask2)]


@torch.no_grad()
def rewire(m, opt):
    before = [v.clone() for _, v in matrices(m)]
    m.sfma.evolve_topology()
    changed = 0
    for old, (w, mask) in zip(before, matrices(m)):
        changed += int((old != mask).sum())
        w.mul_(mask)
        # Adam momentum on pruned edges must not reappear on regrowth.
        for value in opt.state[w].values():
            if value.shape == w.shape:
                value.mul_(old * mask)
    return changed


@torch.no_grad()
def replay(m, history, queries, by_node=False):
    reset(m)
    m.eval()
    actual = []
    scores = []
    seen = []
    groups = {}
    for scored, blocks in ((False, history), (True, queries)):
        for group in blocks:
            logits, state = predict(m, group)
            if scored:
                scores.extend(logits.tolist())
                if by_node:
                    for i, (event, _) in enumerate(group):
                        groups.setdefault(event.source, []).append(
                            [float(logits[i]), float(logits[i + len(group)])]
                        )
                actual.extend([1] * len(group) + [0] * len(group))
                for j in [0, 1]:
                    for event, other in group:
                        v = other if j else event.target
                        seen.append(
                            int(any(n == v for n, _, _ in m.dynamic_graph.adj_list[event.source]))
                        )
            update(m, group, state)
    nodes = {
        u: float(average_precision_score([1, 0] * len(rows), np.ravel(rows)))
        for u, rows in groups.items()
        if len(rows) >= 2
    }
    return dict(
        node_ap=nodes,
        ap=float(average_precision_score(actual, scores)),
        auc=float(roc_auc_score(actual, scores)),
        seen_ap=float(average_precision_score(actual, seen)),
    )


def train(data, c, seed):
    if (
        not 0 <= c["max_drop"] <= 1
        or min(c["beta"], c["gamma"], c["consistency"], c["warmup"]) < 0
        or c["trials"] < 1
    ):
        raise ValueError("Invalid schedule, weights or trial count")
    if c["epochs"] <= c["warmup"]:
        raise ValueError("Provide at least one epoch after warmup")
    runs = {}
    history = {}
    for key in ["adaptive", "fixed"]:
        torch.manual_seed(seed)
        m = build(data, c)
        opt = torch.optim.Adam(m.parameters(), lr=0.003)
        best = -1.0
        history[key] = []
        for epoch in range(1, c["epochs"] + 1):
            torch.manual_seed(seed + epoch)
            reset(m)
            m.train()
            p = probability(epoch, c)
            losses = []
            for group in data["train"]:
                opt.zero_grad()
                loss, state = objective(m, group, c, p)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    for weight, mask in matrices(m):
                        weight.mul_(mask)
                update(m, group, state)
                losses.append(loss.item())
            changes = rewire(m, opt) if key == "adaptive" and epoch > c["warmup"] else 0
            val = replay(m, data["train"], data["val"])["ap"]
            reset(m)
            history[key].append(
                dict(
                    epoch=epoch,
                    drop=p,
                    loss=float(np.mean(losses)),
                    val_ap=val,
                    changed=changes,
                    active=sum(int(mask.sum()) for _, mask in matrices(m)),
                )
            )
            if epoch > c["warmup"] and val > best:
                best = val
                runs[key] = {"epoch": epoch, "model": copy.deepcopy(m.state_dict())}
    return runs, history


def altered(history, seed, drop=0.0, jitter=False):
    flat = [pair for group in history for pair in group]
    rng = random.Random(seed)
    if jitter:
        end = flat[-1][0].time
        scale = 0.5 * end / max(1, len(history) - 1)
        flat = [
            (e._replace(time=min(end, max(0.0, e.time + rng.uniform(-scale, scale)))), v)
            for e, v in flat
        ]
        flat.sort(key=lambda p: p[0].time)
    else:
        order = list(range(len(flat)))
        rng.shuffle(order)
        removed = set(order[: int(len(flat) * drop)])
        flat = [row for j, row in enumerate(flat) if j not in removed]
    return [list(rows) for _, rows in groupby(flat, key=lambda t: t[0].time)]


@torch.no_grad()
def weight_attack(m, targeted, seed):
    generator = torch.Generator().manual_seed(seed)
    for w, mask in matrices(m):
        ids = mask.flatten().nonzero().flatten()
        count = int(0.25 * len(ids))
        order = (
            w.flatten()[ids].abs().argsort(descending=True)
            if targeted
            else torch.randperm(len(ids), generator=generator)
        )
        mask.view(-1)[ids[order[:count]]] = 0


def connectivity(data):
    adj = [set() for _ in range(data["n"])]
    for block in data["train"]:
        for e, _ in block:
            adj[e.source].add(e.target)
            adj[e.target].add(e.source)
    return {i: (len(a), len(set().union(*(adj[j] for j in a)) - {i})) for i, a in enumerate(adj)}


def bridge(structure, curves):
    """Relate area under per-source retention to pre-test connectivity."""
    from scipy.stats import spearmanr

    rates = sorted(curves)
    common = sorted(set.intersection(*(set(s) for r in rates for s in curves[r])))
    output = {"eligible_sources": len(common)}
    areas = []
    for node in common:
        values = [
            np.mean([trial[node] for trial in curves[r]]) / curves[0.0][0][node] for r in rates
        ]
        areas.append(float(np.trapz(values, rates) / max(rates)))
    output["mean_retention_area"] = float(np.mean(areas)) if areas else None
    for j, key in enumerate(("degree", "two_hop")):
        x = [structure[u][j] for u in common]
        output["rho_" + key] = (
            float(spearmanr(x, areas)[0])
            if len(x) >= 5 and len(set(x)) > 1 and len(set(areas)) > 1
            else None
        )
    return output


def evaluate(data, state, c, seed):
    history = data["train"] + data["val"]
    metrics = {}
    curves = {}
    selected = {}
    diagnostics = {}
    structure = connectivity(data)
    for name in ("adaptive", "fixed"):
        m = build(data, c)
        m.load_state_dict(state[name]["model"])
        selected[name] = state[name]["epoch"]

        def evaluate_history(h):
            return replay(m, h, data["test"])["ap"]

        base = replay(m, history, data["test"], True)
        nodes = {0.0: [base["node_ap"]]}
        degrees = torch.cat([v.sum(dim=dim) for _, v in matrices(m) for dim in (0, 1)])
        metrics[name + "_degree_cv"] = float(
            degrees.std(unbiased=False) / degrees.mean().clamp_min(1e-8)
        )
        if name == "adaptive":
            metrics["seen_edge_ap"] = base["seen_ap"]
        trials = range(seed + 501, seed + 501 + c["trials"])
        curves[name] = {"0": [base["ap"]]}
        for drop in [0.25, 0.5, 0.75]:
            rows = [replay(m, altered(history, s, drop), data["test"], True) for s in trials]
            curves[name][str(drop)] = [r["ap"] for r in rows]
            nodes[drop] = [r["node_ap"] for r in rows]
        diagnostics[name] = bridge(structure, nodes)
        metrics[name + "_retention_area"] = float(
            np.trapz([np.mean(v) for v in curves[name].values()], dx=0.25) / (0.75 * base["ap"])
        )
        metrics[name + "_ap"] = base["ap"]
        metrics[name + "_auc"] = base["auc"]
        metrics[name + "_half_ap"] = float(np.mean(curves[name]["0.5"]))
        metrics[name + "_retention"] = metrics[name + "_half_ap"] / base["ap"]
        metrics[name + "_jitter_ap"] = float(
            np.mean([evaluate_history(altered(history, s, jitter=True)) for s in trials])
        )
        for targeted in (True, False):
            aps = []
            for s in trials:
                m.load_state_dict(state[name]["model"])
                weight_attack(m, targeted, s)
                aps.append(evaluate_history(history))
                if targeted:
                    break
            metrics[name + ("_strong_weight_ap" if targeted else "_random_weight_ap")] = float(
                np.mean(aps)
            )
    return dict(
        metrics=metrics,
        history_drop_ap=curves,
        bridge=diagnostics,
        selected_epoch=selected,
        split=split_info(data),
        nodes=data["n"],
        query_sha256=data["digest"],
    )
