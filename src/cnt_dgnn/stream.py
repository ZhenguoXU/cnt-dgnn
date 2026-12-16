"""Make time-disjoint splits with grouped queries and deterministic alternatives."""

import csv
import gzip
import hashlib
import json
import math
import random
from itertools import groupby

from .events import Event

STREAM_DEFAULTS = {
    "negative": "uniform",
    "format": "csv",
    "limit": 0,
    "seconds_per_unit": 86400.0,
    "width": 16,
}


def add_stream_arguments(p):
    p.add_argument(
        "--negative",
        choices=["uniform", "novel"],
        help="Novel first excludes seen targets, falling back to uniform when saturated",
    )
    p.add_argument("--format", choices=["csv", "snap"])
    p.add_argument(
        "--limit", type=int, help="Chronological event cap, including ties at the boundary"
    )
    p.add_argument("--seconds-per-unit", type=float, help="Rescale integer SNAP timestamps only")
    p.add_argument("--width", type=int)


def fixture():
    rng = random.Random(511)
    t = 0.0
    rows = []
    for i in range(84):
        u = i % 12
        v = (u + (1 if rng.random() < 0.6 else rng.randrange(2, 12))) % 12
        if i % 11 != 1:
            t += rng.choice([0.04, 0.09, 0.12])
        rows.append(Event(u, v, round(t, 4), 1.0))
    return rows


def read_stream(path, cfg):
    if cfg["limit"] < 0 or cfg["seconds_per_unit"] <= 0 or cfg["width"] < 4:
        raise ValueError("Invalid stream configuration")
    if path is None:
        if cfg["format"] != "csv":
            raise ValueError("Supply the SNAP data path")
        rows = fixture()
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
            if cfg["format"] == "snap":
                rows = []
                for line in stream:
                    if not line.strip() or line.lstrip().startswith("#"):
                        continue
                    u, v, t = line.split()
                    if u != v:
                        rows.append(Event(int(u), int(v), float(t), 1.0))
            else:
                rows = [
                    Event(
                        int(r["source"]),
                        int(r["target"]),
                        float(r["time"]),
                        float(r.get("value", 1)),
                    )
                    for r in csv.DictReader(stream)
                ]
    if any(
        not math.isfinite(e.time) or not math.isfinite(e.value) or e.source == e.target
        for e in rows
    ):
        raise ValueError("Finite times and features and distinct endpoints required")
    rows.sort(key=lambda e: e.time)
    if 0 < cfg["limit"] < len(rows):
        stop = rows[cfg["limit"] - 1].time
        rows = [r for r in rows if r.time <= stop]
    nodes = sorted({n for e in rows for n in e[:2]})
    if len(nodes) < 3:
        raise ValueError("At least three nodes required")
    ids = {n: i for i, n in enumerate(nodes)}
    scale = cfg["seconds_per_unit"] if cfg["format"] == "snap" else 1.0
    return nodes, [Event(ids[u], ids[v], (t - rows[0].time) / scale, x) for u, v, t, x in rows]


def prepare(path, cfg, seed):
    ids, rows = read_stream(path, cfg)
    rng = random.Random(seed)
    groups = []
    history = [set() for _ in ids]
    for _, block in groupby(rows, key=lambda e: e.time):
        events = list(block)
        banned = {}
        for e in events:
            banned.setdefault(e.source, {e.source}).add(e.target)
        pairs = []
        for e in events:
            u = e.source
            excluded = banned[u] | history[u] if cfg["negative"] == "novel" else banned[u]
            if len(excluded) == len(ids):
                excluded = banned[u]
            if len(excluded) == len(ids):
                raise ValueError("No feasible negative at this timestamp")
            while True:
                v = rng.randrange(len(ids))
                if v not in excluded:
                    break
            pairs.append((e, v))
        groups.append(pairs)
        for e in events:
            history[e.source].add(e.target)
    if len(groups) < 12:
        raise ValueError("At least 12 distinct event times required")
    a = int(0.65 * len(groups))
    b = int(0.8 * len(groups))
    digest = hashlib.sha256(json.dumps(groups, separators=(",", ":")).encode()).hexdigest()
    return {
        "n": len(ids),
        "ids": ids,
        "train": groups[:a],
        "val": groups[a:b],
        "test": groups[b:],
        "digest": digest,
    }


def split_info(data):
    return {
        s: {
            "events": sum(map(len, data[s])),
            "groups": len(data[s]),
            "begin": data[s][0][0][0].time,
            "end": data[s][-1][0][0].time,
        }
        for s in ("train", "val", "test")
    }
