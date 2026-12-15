"""Tests for the Phase 7 pipeline steps (no Modal, no Airflow, no GPU)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from perception.pipeline import steps

ROOT = Path(__file__).resolve().parents[1]


def _splits(train=15_020, val=2_500, test=2_480):
    names = [f"i{k}" for k in range(train + val + test)]
    return pd.DataFrame({"image_name": names,
                         "split": ["train"] * train + ["val"] * val + ["test"] * test})


def test_split_problems_ok():
    counts, problems = steps.split_problems(_splits(), pd.DataFrame({"image_name": [f"h{k}" for k in range(3_157)]}))
    assert problems == [] and counts == {**steps.EXPECTED_SPLITS, "hard_from_test": 0}


def test_hard_cases_from_test_are_allowed():
    hard = pd.DataFrame({"image_name": [f"i{17_520 + k}" for k in range(104)]
                         + [f"h{k}" for k in range(3_053)]})          # 104 test images
    counts, problems = steps.split_problems(_splits(), hard)
    assert problems == [] and counts["hard_from_test"] == 104


def test_split_problems_found():
    hard = pd.DataFrame({"image_name": ["i0", *[f"h{k}" for k in range(3_000)]]})
    _, problems = steps.split_problems(_splits(val=2_499), hard)
    assert any("val: 2499" in p for p in problems)
    assert any("hard cases: 3001" in p for p in problems)
    assert any("are in train/val" in p for p in problems)


def test_depth_delta1_all_boxes():
    b = pd.DataFrame({"large": [10.0, 20.0, 40.0, 50.0], "cand": [10.5, 30.0, 41.0, 49.0],
                      "category": "car", "timeofday": ["daytime", "night"] * 2})
    assert steps.depth_delta1(b, "cand") == pytest.approx(0.75)   # 20 -> 30 is off by 1.5x


def test_platt_on_val_toy():
    gt = pd.DataFrame([("a", "car", 0, 0, 100, 100, False), ("b", "car", 0, 0, 100, 100, False)],
                      columns=["image_name", "category", "x1", "y1", "x2", "y2", "occluded"])
    rng = np.random.default_rng(0)
    rows = [("a", 0.0, 0.0, 100.0, 100.0, 0.9, 1), ("b", 0.0, 0.0, 100.0, 100.0, 0.8, 1)]
    rows += [(n, 300.0 + k, 300.0, 400.0 + k, 400.0, float(s), 1)
             for k, (n, s) in enumerate(zip("ab" * 20, rng.uniform(0.05, 0.6, 40)))]
    preds = pd.DataFrame(rows, columns=["image_name", "x1", "y1", "x2", "y2", "score", "label"])
    p = steps.platt_on_val(gt, preds, ["a", "b"])
    assert p["detections"] == 42 and np.isfinite([p["a"], p["b"]]).all()
    assert p["val_ece_platt"] <= p["val_ece_raw"] + 1e-6


class FakeSession:
    def __init__(self, ms):
        self.ms, self.i = ms, 0

    def step(self, frame):
        self.i += 1
        return ([{"track_id": self.i % 3}], {"ms": {"model": self.ms, "post": 1.0, "track": 0.5}})


class FakeEngine:
    def __init__(self, ms):
        self.ms = ms

    def session(self):
        return FakeSession(self.ms)


def test_server_latency_interleaved():
    out = steps.server_latency({"production": FakeEngine(60.0), "candidate": FakeEngine(40.0)},
                               [b"x"] * 5, rounds=2)
    assert out["production"]["server_p50_ms"] == 61.5 and out["candidate"]["server_p50_ms"] == 41.5
    assert out["candidate"]["frames"] == 10 and out["candidate"]["objects_per_frame"] == 1.0
    assert out["candidate"]["track_ids"] == 3


def test_model_metrics():
    sl = pd.DataFrame({"mAP": [0.36, 0.30], "mAP50": [0.6, 0.5], "mAP75": [0.35, 0.3],
                       "mAP_small": [0.14, 0.1]}, index=["all", "night"])
    m = steps.model_metrics(sl, 0.31, 0.94, {"a": 0.95, "b": -1.47},
                            {"server_p50_ms": 60.1, "server_p95_ms": 80.2})
    assert m["val_mAP"] == 0.36 and m["val_night_mAP"] == 0.3 and m["hard_cases_mAP"] == 0.31
    assert m["platt_b"] == -1.47 and m["server_p50_ms_t4"] == 60.1


def test_dag_files_import_no_modal():
    """DAG files must parse anywhere (Airflow UI): no Modal import, steps by name only."""
    for f in (ROOT / "airflow_dags").glob("*.py"):
        mods = {n.names[0].name.split(".")[0] for n in ast.walk(ast.parse(f.read_text()))
                if isinstance(n, ast.Import)}
        mods |= {n.module.split(".")[0] for n in ast.walk(ast.parse(f.read_text()))
                 if isinstance(n, ast.ImportFrom) and n.module}
        assert "modal" not in mods, f.name
