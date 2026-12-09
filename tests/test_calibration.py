"""Tests for Phase 2 step 6: ECE, temperature scaling, paired bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from perception.data.classes import CLASS_TO_ID

from perception.eval.calibration import (
    apply_temperature,
    ece,
    fit_temperature,
    reliability_bins,
    reliability_figure,
    split_names,
)
from perception.eval.metrics import paired_bootstrap


def test_ece_perfect_and_overconfident():
    rng = np.random.default_rng(0)
    s = rng.uniform(0, 1, 20000)
    c = rng.uniform(0, 1, 20000) < s                 # calibrated by construction
    assert ece(s, c) < 0.02
    assert ece(np.full(1000, 0.9), np.r_[np.ones(500), np.zeros(500)]) == pytest.approx(0.4)


def test_reliability_bins_edges():
    b = reliability_bins([0.0, 0.05, 0.95, 1.0], [0, 0, 1, 1])
    assert b["count"].tolist() == [2, 0, 0, 0, 0, 0, 0, 0, 0, 2]


def test_temperature_fixes_overconfidence():
    rng = np.random.default_rng(1)
    true_p = rng.uniform(0.05, 0.95, 20000)
    c = rng.uniform(0, 1, 20000) < true_p
    over = apply_temperature(true_p, 0.4)            # sharpen -> overconfident scores
    T = fit_temperature(over, c)
    assert T == pytest.approx(1 / 0.4, rel=0.1)              # undoes the sharpening
    assert ece(apply_temperature(over, T), c) < ece(over, c) / 3
    order = np.argsort(over)                          # monotone: ranking (and mAP) unchanged
    assert (np.diff(apply_temperature(over, T)[order]) >= -1e-12).all()


def test_split_names_is_seeded_partition():
    names = [f"n{i}" for i in range(11)]
    a, b = split_names(names, seed=3)
    assert sorted(a + b) == sorted(names) and not set(a) & set(b)
    assert split_names(names, seed=3) == (a, b)


def test_reliability_figure():
    b = reliability_bins([0.2, 0.8], [0, 1])
    fig = reliability_figure(b, b, "t")
    assert fig.axes


def test_paired_bootstrap():
    gt = pd.DataFrame([(f"i{k}", "car", 10, 10, 100, 100, False) for k in range(6)],
                      columns=["image_name", "category", "x1", "y1", "x2", "y2", "occluded"])
    good = gt[["image_name", "x1", "y1", "x2", "y2"]].astype(
        {c: float for c in ["x1", "y1", "x2", "y2"]})
    good["score"], good["label"] = 0.9, CLASS_TO_ID["car"]
    bad = good.iloc[:3].copy()                                     # misses half the cars
    names = gt["image_name"].tolist()
    t = paired_bootstrap(gt, bad, good, names, keys=["mAP50", "AP50_car"], n=30, seed=0)
    assert t.loc["mAP50", "b"] == pytest.approx(1.0)
    assert t.loc["mAP50", "delta"] > 0
    assert t.loc["mAP50", "delta_ci_low"] <= t.loc["mAP50", "delta"] <= t.loc["mAP50", "delta_ci_high"]
    assert t.loc["mAP50", "b_ci_low"] == pytest.approx(1.0)
