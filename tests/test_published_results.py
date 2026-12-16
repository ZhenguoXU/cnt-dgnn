import json
import statistics
from pathlib import Path

import pytest


def reference():
    data = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks/paper.json").read_text(encoding="utf8")
    )
    assert [r["seed"] for r in data["runs"]] == data["config"]["seeds"]
    for key, row in data["summary"].items():
        values = [r["metrics"][key] for r in data["runs"]]
        assert row["mean"] == pytest.approx(statistics.mean(values))
        assert row["sd"] == pytest.approx(statistics.pstdev(values))
    return data


def test_retention_is_recoverable_from_raw_trials():
    ref = reference()
    for r, c in zip(ref["runs"], ref["checks"], strict=True):
        for name, traces in c["paired"].items():
            m = r["metrics"]
            assert len(traces["history_half"]) == ref["config"]["trials"]
            assert statistics.mean(traces["history_half"]) / m[
                name + "_history_full_ap"
            ] == pytest.approx(m[name + "_history_retention"])
            assert statistics.mean(traces["online"]["0.5"]) / traces["online"]["0.0"][
                0
            ] == pytest.approx(m[name + "_online_retention"])
