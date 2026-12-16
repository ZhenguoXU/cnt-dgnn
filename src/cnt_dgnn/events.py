"""Read a chronological event stream with a fixed, transductive node vocabulary."""

import csv
import math
import random
from typing import NamedTuple


class Event(NamedTuple):
    source: int
    target: int
    time: float
    value: float


def sample():
    pairs = [
        (0, 1),
        (1, 2),
        (2, 3),
        (4, 5),
        (3, 4),
        (5, 0),
        (1, 3),
        (2, 4),
        (0, 2),
        (3, 5),
        (0, 1),
        (4, 1),
        (1, 2),
        (3, 4),
        (1, 3),
        (5, 0),
        (2, 3),
        (2, 4),
        (4, 5),
        (0, 1),
    ]
    return [Event(u, v, i / 10, 1.0) for i, (u, v) in enumerate(pairs)]


def read_events(path):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                Event(
                    int(row["source"]),
                    int(row["target"]),
                    float(row["time"]),
                    float(row.get("value", 1.0)),
                )
            )
    return rows


def prepare(rows, seed):
    if len(rows) < 5:
        raise ValueError("At least five events required")
    nodes = {v for row in rows for v in row[:2]}
    if len(nodes) < 3 or min(nodes) != 0 or max(nodes) != len(nodes) - 1:
        raise ValueError("Use contiguous zero-based IDs and at least three nodes")
    prev = -1.0
    rng = random.Random(seed)
    paired = []
    for row in rows:
        u, v, t, value = row
        if u == v or t < 0 or not math.isfinite(t) or not math.isfinite(value) or t <= prev:
            raise ValueError(
                "Use finite, strictly increasing nonnegative times and distinct endpoints"
            )
        prev = t
        # One same-time negative, sampled uniformly except for both endpoints.
        k = rng.randrange(len(nodes) - 2)
        for index in sorted([u, v]):
            if k >= index:
                k += 1
        paired.append((row, k))
    split = int(0.7 * len(paired))
    return len(nodes), paired[:split], paired[split:]
