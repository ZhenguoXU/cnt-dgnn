"""Compare two missing-history definitions with paired chronological queries."""

import copy
import hashlib
import random
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from . import research, stream, study
from .model import CNT_DGNN, NUM_NEIGHBORS

PROTOCOL = "mail-visibility-v1"
DEFAULTS = {"batch": 1024, "width": 32, "trials": 10, "epochs": 6, "limit": 0}
RATES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def arguments(p):
    for k in ("batch", "width", "trials", "limit"):
        p.add_argument("--" + k, type=int)


def prepare(path, c, seed):
    if min(c["batch"], c["trials"]) < 1 or c["epochs"] < 2:
        raise ValueError("Need a positive batch size, trials and two or more epochs")
    cfg = dict(
        stream.STREAM_DEFAULTS, width=c["width"], format="snap" if path else "csv", limit=c["limit"]
    )
    ids, events = stream.read_stream(path, cfg)
    n = len(ids)
    rng = random.Random(seed)

    def boundary(i):
        while 0 < i < len(events) and events[i - 1].time == events[i].time:
            i += 1
        return i

    a = boundary(int(0.70 * len(events)))
    b = boundary(int(0.85 * len(events)))
    if not 0 < a < b < len(events):
        raise ValueError("Need three nonempty periods")
    splits = {}
    digest = hashlib.sha256()
    for name, start, end in (("train", 0, a), ("val", a, b), ("test", b, len(events))):
        batches = []
        while start < end:
            stop = boundary(min(start + (c["batch"] if path else min(8, c["batch"])), end))
            g = events[start:stop]
            banned = {}
            for e in g:
                banned.setdefault((e.source, e.time), {e.source}).add(e.target)
            negatives = []
            for e in g:
                avoid = banned[e.source, e.time]
                if len(avoid) >= n:
                    raise ValueError("No eligible negative")
                j = rng.randrange(n)
                while j in avoid:
                    j = rng.randrange(n)
                negatives.append(j)
            u = torch.tensor([e.source for e in g])
            v = torch.tensor([e.target for e in g])
            neg = torch.tensor(negatives)
            t = torch.tensor([e.time for e in g], dtype=torch.float64)
            batch = (u, v, neg, t)
            for x in batch:
                digest.update(x.numpy().tobytes())
            batches.append(batch)
            start = stop
        splits[name] = batches
    return dict(**splits, n=n, sizes=[a, b - a, len(events) - b], query_sha256=digest.hexdigest())


class MemoryControl(nn.Module):
    """TGN-style time message, recurrent memory and pair readout. No attention encoder."""

    def __init__(self, width):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(1, width), nn.ReLU(), nn.Linear(width, width))
        self.message = nn.Sequential(nn.Linear(3 * width + 1, width), nn.ReLU())
        self.update = nn.GRUCell(width, width)
        self.score = nn.Sequential(nn.Linear(width * 2, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, mem, x, y):
        return self.score(torch.cat([mem[x], mem[y]], 1)).flatten()


def network(name, n, c):
    return CNT_DGNN(n, c["width"], c["width"], 1) if name == "cnt" else MemoryControl(c["width"])


def replace(mem, ids, updates):
    """Pool simultaneous writes instead of silently retaining the last occurrence."""
    rows, inverse = ids.unique(return_inverse=True)
    total = mem.new_zeros((len(rows), mem.size(1))).index_add_(0, inverse, updates)
    return mem.index_copy(0, rows, total / torch.bincount(inverse)[:, None])


class History:
    def __init__(self, n, width):
        self.mem = torch.zeros(n, width)
        self.neighbor = torch.arange(n)[:, None].repeat(1, NUM_NEIGHBORS)
        self.when = torch.zeros(n, NUM_NEIGHBORS, dtype=torch.float64)
        self.degree = torch.zeros(n)
        self.last = torch.zeros(n, dtype=torch.float64)

    def read(self, m, ids, t, p):
        recent = self.neighbor[ids]
        age = (t[:, None] - self.when[ids]).float().clamp_min(0)
        gate = m._time_gate(age)
        if p:
            gate = gate * (torch.rand_like(gate) > p)
        seen = (torch.arange(NUM_NEIGHBORS)[None, :] < self.degree[ids, None]).float()
        x = self.mem[ids]
        messages = m.aggregator(x, self.mem[recent] * gate, seen[:, :, None] * gate)
        return m.memory_updater(x, m.sfma(messages))

    def predict(self, m, batch, p=0.0):
        u, v, neg, t = batch
        if isinstance(m, MemoryControl):
            return m(self.mem, u.repeat(2), torch.cat([v, neg])), None
        a, b, f = self.read(m, torch.cat([u, v, neg]), t.repeat(3), p).chunk(3)
        return m.link_predictor(a.repeat(2, 1), torch.cat([b, f])).flatten(), (a, b)

    def write(self, m, batch, state, keep):
        u, v, _, t = batch
        u, v, t = u[keep], v[keep], t[keep]
        if not len(u):
            return
        ids = torch.cat([u, v])
        if isinstance(m, MemoryControl):
            # Carry gradients through the preceding observation block, then truncate.
            old = self.mem.detach()
            other = torch.cat([v, u])
            dt = (t.repeat(2) - self.last[ids]).float().clamp_min(0)
            x = torch.cat([old[ids], old[other], torch.ones(len(ids), 1), m.time(dt[:, None])], 1)
            self.mem = replace(old, ids, m.update(m.message(x), old[ids]))
            self.last.scatter_reduce_(0, ids, t.repeat(2), reduce="amax")
            return
        a, b = state
        self.mem = replace(self.mem, ids, torch.cat([a[keep], b[keep]])).detach()
        # Maintain the most recent outgoing records per user, respecting repeated events.
        order = u.argsort(stable=True, descending=False)
        unique, counts = u[order].unique_consecutive(return_counts=True)
        col = torch.arange(NUM_NEIGHBORS)[None, :]
        rank = counts.cumsum(0)[:, None] - 1 - col
        current = order[rank.clamp_min(0)]
        older = (col - counts[:, None]).clamp_min(0)
        for buffer, values in [(self.neighbor, v), (self.when, t)]:
            previous = buffer[unique].gather(1, older)
            buffer[unique] = torch.where(col < counts[:, None], values[current], previous)
        self.degree[unique] += counts.float()


def labels(n):
    return torch.cat([torch.ones(n), torch.zeros(n)])


def visibility(blocks, rate, seed, exact=False):
    size = sum(len(b[0]) for b in blocks)
    rng = np.random.default_rng(seed)
    if exact:
        mask = np.ones(size, dtype=bool)
        mask[rng.permutation(size)[: int(size * rate)]] = False
    else:
        mask = rng.random(size) >= rate
    return torch.from_numpy(mask).split([len(b[0]) for b in blocks])


@torch.no_grad()
def replay(m, d, c, history, queries, seed, online=0.0, past=0.0):
    """Mask only writes. The scored test events, negatives and batch boundaries never move."""
    state = History(d["n"], c["width"])
    m.eval()
    if history:
        for block, keep in zip(history, visibility(history, past, seed, True)):
            _, updates = state.predict(m, block)
            state.write(m, block, updates, keep)
    ys = []
    scores = []
    for block, keep in zip(queries, visibility(queries, online, seed)):
        logits, updates = state.predict(m, block)
        ys.append(labels(len(block[0])))
        scores.append(logits)
        state.write(m, block, updates, keep)
    return float(average_precision_score(torch.cat(ys).numpy(), torch.cat(scores).numpy()))


def train(d, c, seed):
    states = {}
    history = {}
    for name in ("cnt", "tgn_memory"):
        torch.manual_seed(seed)
        m = network(name, d["n"], c)
        opt = torch.optim.Adam(m.parameters(), lr=0.001)
        best = -1
        logs = []
        for epoch in range(1, c["epochs"] + 1):
            state = History(d["n"], c["width"])
            m.train()
            p = study.probability(epoch, {**c, "warmup": 1, "max_drop": 0.6})
            losses = []
            for block in d["train"]:
                opt.zero_grad()
                u, v, _, _ = block
                y = labels(len(u))
                score, updates = state.predict(m, block, p)
                if name == "cnt":
                    with torch.no_grad():
                        teacher, _ = state.predict(m, block)
                    weight = (1 + 0.5 * state.degree[v].log1p()) / (
                        1 + 0.25 * state.degree[u].log1p()
                    )
                    weight = torch.cat([weight, torch.ones(len(u))])
                    loss = F.binary_cross_entropy_with_logits(
                        score, y, weight=weight / weight.mean()
                    ) + 0.2 * F.mse_loss(score.sigmoid(), teacher.sigmoid())
                else:
                    loss = F.binary_cross_entropy_with_logits(score, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                state.write(m, block, updates, torch.ones(len(u), dtype=torch.bool))
                losses.append(loss.item())
            changed = study.rewire(m, opt) if name == "cnt" and epoch > 1 else 0
            ap = replay(m, d, c, d["train"], d["val"], seed)
            logs.append(dict(epoch=epoch, loss=float(np.mean(losses)), val_ap=ap, changed=changed))
            if epoch > 1 and ap > best:
                states[name] = {"weights": copy.deepcopy(m.state_dict()), "epoch": epoch}
                best = ap
        history[name] = logs
    return states, history


@torch.no_grad()
def evaluate(d, state, c, seed):
    metrics = {}
    traces = {}
    for name, weights in state.items():
        m = network(name, d["n"], c)
        m.load_state_dict(weights["weights"])
        rows = {}
        for rate in RATES:
            values = [
                replay(m, d, c, [], d["test"], seed + 8000 + j, online=rate)
                for j in range(c["trials"] if rate else 1)
            ]
            rows[str(rate)] = values
            metrics[f"{name}_online_{int(rate * 100)}_ap"] = float(np.mean(values))
        metrics[name + "_online_retention"] = float(np.mean(rows["0.5"]) / rows["0.0"][0])
        history = d["train"] + d["val"]
        full = replay(m, d, c, history, d["test"], seed)
        missing = [
            replay(m, d, c, history, d["test"], seed + 9000 + j, past=0.5)
            for j in range(c["trials"])
        ]
        metrics[name + "_history_full_ap"] = full
        metrics[name + "_history_half_ap"] = float(np.mean(missing))
        metrics[name + "_history_retention"] = float(np.mean(missing) / full)
        traces[name] = dict(online=rows, history_half=missing, epoch=weights["epoch"])
    for p in ("history", "online"):
        metrics[p + "_retention_gap"] = (
            metrics["cnt_" + p + "_retention"] - metrics["tgn_memory_" + p + "_retention"]
        )
    return dict(
        metrics=metrics,
        paired=traces,
        events=d["sizes"],
        nodes=d["n"],
        query_sha256=d["query_sha256"],
    )


if __name__ == "__main__":
    research.main(protocol=sys.modules[__name__])
