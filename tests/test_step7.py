"""Tests for Phase 2 step 7: parallel bootstrap, Platt scaling, guarded test evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from perception.data.classes import CLASS_TO_ID

from perception.eval.calibration import apply_platt, apply_temperature, ece, fit_platt
from perception.eval.metrics import paired_bootstrap


def _toy():
    rng = np.random.default_rng(0)
    rows = []
    for k in range(12):
        for j in range(3):
            x = 10 + 150 * j
            rows.append((f"i{k}", "car", x, 10, x + 100, 100, False))
    gt = pd.DataFrame(rows, columns=["image_name", "category", "x1", "y1", "x2", "y2", "occluded"])
    good = gt[["image_name", "x1", "y1", "x2", "y2"]].astype(
        {c: float for c in ["x1", "y1", "x2", "y2"]})
    good["score"] = rng.uniform(0.5, 1, len(good))
    good["label"] = CLASS_TO_ID["car"]
    bad = good.sample(frac=0.6, random_state=0)
    return gt, bad, good, gt["image_name"].unique().tolist()


def test_parallel_bootstrap_matches_serial():
    gt, bad, good, names = _toy()
    kw = {"keys": ["mAP50", "AP50_car"], "n": 12, "seed": 3}
    serial = paired_bootstrap(gt, bad, good, names, n_jobs=1, **kw)
    parallel = paired_bootstrap(gt, bad, good, names, n_jobs=2, **kw)
    pd.testing.assert_frame_equal(serial, parallel)
    assert serial.loc["mAP50", "delta_ci_low"] > 0


def test_platt_fixes_shifted_overconfidence():
    rng = np.random.default_rng(1)
    true_p = rng.uniform(0.02, 0.9, 30000)
    c = rng.uniform(0, 1, 30000) < true_p
    # Overconfident with a shift (like B1): temperature alone can't fix this.
    over = 1 / (1 + np.exp(-(np.log(true_p / (1 - true_p)) * 0.8 + 1.5)))
    a, b = fit_platt(over, c)
    assert a > 0
    assert ece(apply_platt(over, a, b), c) < 0.02 < ece(over, c)
    order = np.argsort(over)                     # monotone: ranking (and mAP) unchanged
    assert (np.diff(apply_platt(over, a, b)[order]) >= -1e-12).all()
    assert np.allclose(apply_platt(over, 1.0, 0.0), apply_temperature(over, 1.0))


def test_platt_rejects_no_signal():
    rng = np.random.default_rng(2)
    s = rng.uniform(0, 1, 2000)
    c = s < 0.5                                   # higher score = less likely correct
    with pytest.raises(ValueError):
        fit_platt(s, c)


def test_run_eval_test_needs_explicit_flag(fake_project, tmp_path):
    from hydra import compose, initialize_config_dir
    from perception.train.run import CONFIG_DIR

    from perception.eval.run_eval import evaluate_run

    _, splits, man, img_dir = fake_project
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose("train", overrides=[
            "experiment=b1", f"paths.drive={tmp_path}", f"paths.manifest={man}",
            f"paths.splits={splits}", f"paths.images_dir={img_dir}", "eval_set=test",
            "tracking.enabled=false"])
    with pytest.raises(PermissionError):
        evaluate_run(cfg)
