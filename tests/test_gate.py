"""Tests for the Phase 7 promotion gate: rule checks, registry aliases, evidence."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pandas as pd
import pytest
from mlflow.exceptions import MlflowException

from perception.data.classes import CLASS_TO_ID
from perception.registry.gate import (
    DEFAULT_CONFIG,
    GateConfig,
    apply_decision,
    collect_evidence,
    decide,
    load_config,
    reason,
    rollback,
    write_report,
)

CFG = GateConfig()
SLICES = list(CFG.gated_slices)


def evidence(map_delta=0.001, ci_low=-0.003, ci_high=0.006, slice_delta=None, depth=(0.945, 0.944),
             p50=(63.7, 63.0), golden=True):
    slice_delta = slice_delta or {}
    prod = {s: 0.30 for s in SLICES}
    cand = {s: 0.30 + slice_delta.get(s, 0.0) for s in SLICES}
    return {
        "map": {"production": 0.359, "candidate": 0.359 + map_delta, "delta": map_delta,
                "ci_low": ci_low, "ci_high": ci_high},
        "slices": {"production": prod, "candidate": cand},
        "depth_delta1": {"production": depth[0], "candidate": depth[1]},
        "server_p50_ms": {"production": p50[0], "candidate": p50[1]},
        "golden_pass": {"production": True, "candidate": golden},
    }


# ---------------------------------------------------------------- rule

def test_config_file_matches_defaults():
    assert load_config(DEFAULT_CONFIG) == CFG


def test_pass_when_map_clearly_better():
    d = decide(evidence(map_delta=0.012, ci_low=0.004))
    assert d["decision"] == "promote" and d["failed"] == []
    assert reason(d) == "all checks pass"


def test_pass_when_faster_and_not_worse():
    d = decide(evidence(p50=(63.7, 50.0)))          # 21% faster, mAP within noise
    assert d["decision"] == "promote"


def test_reject_same_recipe_within_noise():
    d = decide(evidence())                          # the expected step 4 outcome
    assert d["decision"] == "reject" and d["failed"] == ["better"]
    assert "0.01): no" in reason(d)


def test_reject_map_worse_even_if_faster():
    d = decide(evidence(map_delta=-0.010, ci_low=-0.018, p50=(63.7, 40.0)))
    assert d["failed"] == ["map_noninferior"]


def test_reject_slice_drop():
    d = decide(evidence(map_delta=0.012, ci_low=0.002, slice_delta={"night": -0.025}))
    assert d["failed"] == ["slice_night"]


def test_seed_luck_is_not_clearly_better():
    # the Phase 7 dry run: D1 s43 vs s42, CI low > 0 but delta below 2 x seed std
    d = decide(evidence(map_delta=0.0072, ci_low=0.0005))
    assert d["failed"] == ["better"] and "delta +0.0072 >= 0.01): no" in reason(d)


def _with_ci(e, s, low, high, n=183):
    e["slice_ci"] = {s: {"images": n, "delta": (low + high) / 2, "ci_low": low, "ci_high": high}}
    return e


def test_noisy_slice_drop_passes():
    # the dry run's rainy slice: -0.044 on 183 images, CI includes 0 -> not a real drop
    e = _with_ci(evidence(map_delta=0.012, ci_low=0.002, slice_delta={"rainy": -0.044}),
                 "rainy", -0.11, 0.02)
    assert decide(e)["decision"] == "promote"


def test_real_slice_drop_fails():
    e = _with_ci(evidence(map_delta=0.012, ci_low=0.002, slice_delta={"rainy": -0.044}),
                 "rainy", -0.07, -0.01)
    d = decide(e)
    assert d["failed"] == ["slice_rainy"] and "CI [-0.0700, -0.0100] on 183 images" in reason(d)


def test_small_slice_drop_with_real_ci_passes():
    # CI excludes 0 but the drop is within the 0.02 limit
    e = _with_ci(evidence(map_delta=0.012, ci_low=0.002, slice_delta={"night": -0.015}),
                 "night", -0.02, -0.005, n=1003)
    assert decide(e)["decision"] == "promote"


def test_slice_drop_at_threshold_passes():
    d = decide(evidence(map_delta=0.012, ci_low=0.002, slice_delta={"night": -0.02 + 1e-9}))
    assert d["decision"] == "promote"


def test_reject_depth_drop():
    d = decide(evidence(map_delta=0.012, ci_low=0.002, depth=(0.945, 0.930)))
    assert d["failed"] == ["depth_delta1"]


def test_reject_golden_fail():
    d = decide(evidence(map_delta=0.012, ci_low=0.002, golden=False))
    assert d["failed"] == ["golden"]


def test_missing_evidence_fails():
    e = evidence(map_delta=0.012, ci_low=0.002)
    del e["slices"]["candidate"]["hard_cases"]
    e["depth_delta1"]["candidate"] = None
    e["golden_pass"]["candidate"] = None
    d = decide(e)
    assert set(d["failed"]) == {"slice_hard_cases", "depth_delta1", "golden"}


def test_missing_latency_needs_map_gain():
    d = decide(evidence(p50=(None, None)))
    assert d["failed"] == ["better"]
    assert decide(evidence(map_delta=0.012, ci_low=0.002, p50=(None, None)))["decision"] == "promote"


def test_write_report(tmp_path):
    e = evidence()
    p = write_report(tmp_path / "gate_v2.json", 2, e, decide(e))
    r = json.loads(p.read_text())
    assert r["decision"] == "reject" and r["candidate_version"] == "2"
    assert r["rule"]["slice_max_drop"] == 0.02 and r["rule"]["map_gain_min"] == 0.010
    assert len(r["checks"]) == len(SLICES) + 4


# ---------------------------------------------------------------- registry

class FakeClient:
    def __init__(self, aliases: dict[str, str]):
        self.aliases = dict(aliases)
        self.tags: dict[tuple[str, str], str] = {}

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise MlflowException(f"no alias {alias}")
        return SimpleNamespace(version=self.aliases[alias])

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = str(version)

    def delete_registered_model_alias(self, name, alias):
        del self.aliases[alias]

    def set_model_version_tag(self, name, version, key, value):
        self.tags[(str(version), key)] = value


def test_promote_moves_production_and_keeps_previous():
    c = FakeClient({"production": "1", "candidate": "2"})
    e = evidence(map_delta=0.012, ci_low=0.002)
    out = apply_decision(c, 2, decide(e), report_uri="reports/gate_v2.json")
    assert c.aliases == {"production": "2", "previous": "1"}
    assert out == {"version": "2", "decision": "promote", "production_before": "1",
                   "production_after": "2"}
    assert c.tags[("2", "gate")] == "pass" and c.tags[("2", "gate_report")].endswith("v2.json")


def test_reject_leaves_production():
    c = FakeClient({"production": "1", "candidate": "2"})
    out = apply_decision(c, "2", decide(evidence()))
    assert c.aliases == {"production": "1", "candidate": "2"}
    assert out["production_after"] == "1"
    assert c.tags[("2", "gate")] == "reject" and "0.01): no" in c.tags[("2", "gate_reason")]


def test_promote_without_production():
    c = FakeClient({"candidate": "1"})
    apply_decision(c, "1", decide(evidence(map_delta=0.012, ci_low=0.002)))
    assert c.aliases == {"production": "1"}


def test_rollback_swaps():
    c = FakeClient({"production": "1", "candidate": "2"})
    apply_decision(c, "2", decide(evidence(map_delta=0.012, ci_low=0.002)))
    out = rollback(c)
    assert c.aliases == {"production": "1", "previous": "2"}
    assert out == {"production_before": "2", "production_after": "1"}
    assert ("2", "gate_rollback") in c.tags


def test_rollback_without_previous_raises():
    with pytest.raises(RuntimeError, match="nothing to roll back"):
        rollback(FakeClient({"production": "1"}))


# ---------------------------------------------------------------- evidence

BOX_COLS = ["image_name", "category", "x1", "y1", "x2", "y2", "occluded"]


def _dets(gt: pd.DataFrame, shift: float = 0.0) -> pd.DataFrame:
    d = gt[["image_name", "x1", "y1", "x2", "y2"]].astype({c: float for c in ("x1", "y1", "x2", "y2")})
    d[["x1", "x2"]] += shift
    d["score"] = 0.9
    d["label"] = gt["category"].map(CLASS_TO_ID).astype("int64")
    return d.reset_index(drop=True)


def test_collect_evidence_toy():
    gt = pd.DataFrame([
        ("a", "car", 100, 100, 300, 250, False), ("b", "car", 400, 200, 600, 350, True),
        ("c", "person", 50, 50, 60, 70, False), ("d", "car", 700, 400, 900, 550, False),
    ], columns=BOX_COLS)
    images = pd.DataFrame({"image_name": list("abcd"),
                           "timeofday": ["daytime", "night", "daytime", "night"],
                           "weather": ["clear", "rainy", "clear", "clear"]})
    prod, cand = _dets(gt, shift=30.0), _dets(gt)       # candidate is perfect
    cfg = GateConfig(bootstrap={"n": 5, "seed": 0, "alpha": 0.05})
    e = collect_evidence(gt, prod, cand, ["a", "b", "c"], ["c", "d"],
                         {"depth_delta1": 0.94, "server_p50_ms": 60.0, "golden_pass": True},
                         {"depth_delta1": 0.94, "server_p50_ms": 60.0, "golden_pass": True},
                         images=images, cfg=cfg, n_jobs=1)
    assert e["map"]["candidate"] == pytest.approx(1.0) and e["map"]["delta"] > 0
    assert e["slices"]["candidate"]["hard_cases"] == pytest.approx(1.0)
    assert e["slices"]["candidate"]["night"] == pytest.approx(1.0)
    assert set(SLICES) <= set(e["slices"]["candidate"])
    assert not math.isnan(e["slices"]["production"]["small"])
    assert e["images"] == {"val": 3, "hard_cases": 2}
    assert set(e["slice_ci"]) >= {"small", "occluded", "hard_cases", "day"}
    assert e["slice_ci"]["hard_cases"]["images"] == 2
    assert decide(e, cfg)["decision"] in {"promote", "reject"}
