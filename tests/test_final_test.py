"""Tests for Phase 3 step 5 (B2): perception.eval.final_test on a tiny fake project."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from perception.data.classes import CLASS_TO_ID
from perception.eval.coco import load_eval_boxes
from perception.eval.final_test import HANDOFF, KEYS, final_test_report, headline
from perception.eval.predictions import PRED_COLS, save_predictions


def _preds(gt, names, rng, jitter):
    rows = []
    for _, g in gt[gt["image_name"].isin(names)].iterrows():
        d = rng.normal(0, jitter, 4)
        rows.append((g["image_name"], g["x1"] + d[0], g["y1"] + d[1], g["x2"] + d[2],
                     g["y2"] + d[3], rng.uniform(0.3, 1.0), CLASS_TO_ID[g["category"]]))
        rows.append((g["image_name"], 5.0, 5.0, 25.0, 25.0, rng.uniform(0.05, 0.5), 1))  # false pos
    return pd.DataFrame(rows, columns=PRED_COLS)


@pytest.fixture
def drive(fake_project):
    tmp_path, _, man, _ = fake_project
    names = [f"img{i}" for i in range(10)]
    splits = tmp_path / "splits.parquet"
    pd.DataFrame({"image_name": names, "split": ["val"] * 5 + ["test"] * 5}).to_parquet(splits)
    gt = load_eval_boxes(man, names)
    rng = np.random.default_rng(0)
    for run, jit in [("b1", 3.0), ("a1_size_s42", 1.0)]:
        d = tmp_path / f"runs/{run}"
        d.mkdir(parents=True)
        save_predictions(_preds(gt, names[5:], rng, jit), d / "preds_test.parquet")
        save_predictions(_preds(gt, names[:5], rng, jit), d / "preds_val.parquet")
    pd.DataFrame({"mAP": [0.5]}, index=["all"]).to_csv(tmp_path / "runs/a1_size_s42/slices_val.csv")
    return tmp_path, splits, man


def test_final_test_report_writes_files(drive):
    tmp_path, splits, man = drive
    rep = final_test_report(tmp_path, "a1_size_s42", splits, man, n_boot=5, n_jobs=1,
                            progress=False, extra={"platform": "test"})
    out = tmp_path / "runs/a1_size_s42/test"
    for f in ["ci_vs_b1_test.csv", "ci_slices_vs_b1_test.csv", "reliability_test.png",
              "b2_test_report.json"]:
        assert (out / f).exists(), f
    assert (tmp_path / HANDOFF / "b2_test_report.json").exists()
    assert (tmp_path / HANDOFF / "figures/b2_test_reliability.png").exists()
    assert set(rep["test_overall_ci"]) == set(KEYS)
    assert rep["test_images"] == 5 and rep["platform"] == "test" and rep["val_mAP"] == 0.5
    assert {"platt_a", "platt_b", "test_ece_raw", "test_ece_platt"} <= set(rep["calibration"])
    # tighter boxes -> B2 at least as good as B1 on mAP75
    assert rep["test_overall_ci"]["mAP75"]["b"] >= rep["test_overall_ci"]["mAP75"]["a"]
    assert json.loads((out / "b2_test_report.json").read_text())["run"] == "a1_size_s42"
    assert len(headline(rep)) == 4


def test_final_test_report_is_cached(drive):
    tmp_path, splits, man = drive
    final_test_report(tmp_path, "a1_size_s42", splits, man, n_boot=5, n_jobs=1, progress=False)
    ci_path = tmp_path / "runs/a1_size_s42/test/ci_vs_b1_test.csv"
    marked = pd.read_csv(ci_path, index_col=0)
    marked.loc["mAP", "b"] = 0.123
    marked.to_csv(ci_path)
    rep = final_test_report(tmp_path, "a1_size_s42", splits, man, n_boot=5, n_jobs=1,
                            progress=False)
    assert rep["test_overall_ci"]["mAP"]["b"] == 0.123   # reused, not recomputed


def test_missing_b1_test_preds(drive):
    tmp_path, splits, man = drive
    (tmp_path / "runs/b1/preds_test.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        final_test_report(tmp_path, "a1_size_s42", splits, man, n_boot=5, n_jobs=1)


def test_final_test_report_d1_vs_b2(drive):
    """Phase 4: D1 vs B2 on test, own report name and handoff, no slice bootstraps."""
    tmp_path, splits, man = drive
    d = tmp_path / "runs/d1_depth_s42"
    d.mkdir(parents=True)
    for f in ["preds_test.parquet", "preds_val.parquet", "slices_val.csv"]:
        (d / f).write_bytes((tmp_path / f"runs/a1_size_s42/{f}").read_bytes())
    rep = final_test_report(tmp_path, "d1_depth_s42", splits, man, base_run="a1_size_s42",
                            n_boot=5, n_jobs=1, progress=False, name="d1",
                            handoff="handoff/phase4/d1", slices=False)
    out = d / "test"
    assert (out / "ci_vs_a1_size_s42_test.csv").exists()
    assert not (out / "ci_slices_vs_a1_size_s42_test.csv").exists()
    assert (out / "d1_test_report.json").exists()
    assert (tmp_path / "handoff/phase4/d1/d1_test_report.json").exists()
    assert (tmp_path / "handoff/phase4/d1/figures/d1_test_reliability.png").exists()
    assert rep["test_slices_mAP_ci"] == {} and rep["base_run"] == "a1_size_s42"
    assert rep["test_overall_ci"]["mAP"]["delta"] == pytest.approx(0.0)   # same preds
    assert headline(rep, "B2", "D1")[0].startswith("test mAP: B2 ")


def test_d1_test_local_script(drive):
    """scripts/d1_test_local.py (part B on a local machine) runs end to end on fake data."""
    import subprocess
    import sys
    from pathlib import Path

    tmp_path, splits, man = drive
    d = tmp_path / "runs/d1_depth_s42"
    d.mkdir(parents=True)
    for f in ["preds_test.parquet", "preds_val.parquet", "slices_val.csv"]:
        (d / f).write_bytes((tmp_path / f"runs/a1_size_s42/{f}").read_bytes())
    script = Path(__file__).resolve().parents[1] / "scripts/d1_test_local.py"
    r = subprocess.run([sys.executable, str(script), "--drive", str(tmp_path), "--splits",
                        str(splits), "--manifest", str(man), "--jobs", "2"],
                       check=False, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "test mAP: B2" in r.stdout
    assert (tmp_path / "handoff/phase4/d1/d1_test_report.json").exists()
