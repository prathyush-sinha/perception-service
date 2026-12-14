"""Tests for Phase 3 step 1: ablation configs and results bookkeeping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

from perception.eval.ablation import (
    METRIC_KEYS,
    RESULT_COLS,
    ablation_report,
    result_row,
    seed_summary,
    upsert_results,
    verdict,
)

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def _compose(*overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        return compose("train", overrides=list(overrides))


def test_a1_config_changes_only_input_size():
    b1 = _compose("experiment=b1")
    a1 = _compose("experiment=a1_size", "seed=43", "run_name=a1_size_s43")
    assert list(a1.data.input_size) == [1280, 720]
    assert a1.change == "input_1280x720" and b1.change == "none"
    assert a1.seed == 43 and a1.run_name == "a1_size_s43"
    assert a1.train == b1.train  # same budget: 6 epochs, lr steps 4 and 5
    assert a1.train.epochs == 6 and list(a1.train.lr_steps) == [4, 5]
    a1.data.input_size = b1.data.input_size
    a1.change, a1.seed, a1.run_name = b1.change, b1.seed, b1.run_name
    assert a1 == b1  # nothing else differs


def _slices_all(v: float) -> pd.Series:
    return pd.Series({k: v for k in METRIC_KEYS.values()})


def _results(b1_vals, ch_vals, change="x"):
    rows = [result_row(f"b1_s{40 + i}", "none", 40 + i, _slices_all(v), "cpu", None, "d")
            for i, v in enumerate(b1_vals)]
    rows += [result_row(f"{change}_s{42 + i}", change, 42 + i, _slices_all(v), "cpu", None, "d")
             for i, v in enumerate(ch_vals)]
    return pd.DataFrame(rows, columns=RESULT_COLS)


def test_upsert_replaces_same_run_and_keeps_baseline_first():
    old = _results([0.30, 0.31], [0.40])
    new = upsert_results(old, [result_row("x_s42", "x", 42, _slices_all(0.5), "A100", "r", "d"),
                               result_row("a_s42", "a", 42, _slices_all(0.2), "L4", "r", "d")])
    assert len(new) == 4
    assert new.loc[new["run"] == "x_s42", "val_mAP"].item() == 0.5
    assert list(new["change"]) == ["none", "none", "a", "x"]
    # Old file without a column (e.g. val_mAP75) still merges; the gap stays NaN.
    upsert_results(old.drop(columns="val_mAP75"), [result_row("y", "y", 42, _slices_all(0.1),
                                                              "cpu", None, "d")])


def test_seed_summary_uses_sample_std():
    s = seed_summary(_results([0.30, 0.32, 0.34], [0.40, 0.42]), ["val_mAP"])
    assert s.loc[("none", "val_mAP"), "std"] == pytest.approx(0.02)
    assert s.loc[("x", "val_mAP"), "mean"] == pytest.approx(0.41)
    assert s.loc[("x", "val_mAP"), "n"] == 2


@pytest.mark.parametrize("delta,lo,hi,expected", [
    (0.010, 0.002, 0.020, "gain"),
    (0.010, -0.001, 0.020, "no clear effect"),   # CI includes 0
    (0.002, 0.001, 0.004, "no clear effect"),    # below the bar
    (-0.010, -0.020, -0.002, "loss"),
])
def test_verdict(delta, lo, hi, expected):
    assert verdict(delta, 0.003, lo, hi) == expected


def test_ablation_report():
    res = _results([0.338, 0.340, 0.339], [0.350, 0.352])
    keys = [METRIC_KEYS[m] for m in ["val_mAP", "val_mAP_small"]]
    ci = pd.DataFrame({"delta": [0.012, 0.012], "delta_ci_low": [0.005, -0.004],
                       "delta_ci_high": [0.02, 0.03]}, index=keys)
    r = ablation_report(res, "x", ci, ["val_mAP", "val_mAP_small"])
    assert r.loc["val_mAP", "delta_mean"] == pytest.approx(0.012)
    assert r.loc["val_mAP", "bar"] == pytest.approx(2 * np.std([0.338, 0.340, 0.339], ddof=1))
    assert r.loc["val_mAP", "verdict"] == "gain"
    assert r.loc["val_mAP_small", "verdict"] == "no clear effect"
    assert r["delta_mean"].dtype == float
    r.to_string(float_format="{:.4f}".format)  # printing works (Modal summary)
