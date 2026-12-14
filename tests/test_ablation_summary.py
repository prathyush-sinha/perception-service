"""Tests for the shared ablation summary (notebook 11 sections 6-7 and the Modal launcher)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from perception.data.classes import CLASS_TO_ID
from perception.eval.ablation import METRIC_KEYS, RESULT_COLS
from perception.eval.ablation_summary import (
    missing_runs,
    run_names,
    summarize_ablation,
    verdict_lines,
)
from perception.eval.coco import load_eval_boxes
from perception.eval.predictions import save_predictions


def _preds(gt: pd.DataFrame, jitter: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p = gt[gt["category"].isin(CLASS_TO_ID)][["image_name", "x1", "y1", "x2", "y2"]].astype(
        {c: float for c in ["x1", "y1", "x2", "y2"]})
    p[["x1", "x2"]] += rng.normal(0, jitter, (len(p), 1))
    p["score"] = rng.uniform(0.5, 1, len(p))
    p["label"] = gt.loc[p.index, "category"].map(CLASS_TO_ID).astype("int64")
    return p.reset_index(drop=True)


def _slices(v: float) -> pd.DataFrame:
    return pd.DataFrame({k: [v] for k in METRIC_KEYS.values()}, index=["all"])


@pytest.fixture
def fake_drive(fake_project, tmp_path):
    _, splits, man, _ = fake_project
    drive = tmp_path / "drive"
    val = pd.read_parquet(splits).query("split == 'val'")["image_name"].tolist()
    gt = load_eval_boxes(man, val)
    vals = {"b1": 0.338, "b1_s43": 0.340, "b1_s44": 0.339,
            "a1_size_s42": 0.36, "a1_size_s43": 0.362}
    for run, v in vals.items():
        d = drive / "runs" / run
        d.mkdir(parents=True)
        _slices(v).to_csv(d / "slices_val.csv")
    save_predictions(_preds(gt, 8.0, 0), drive / "runs/b1/preds_val.parquet")
    save_predictions(_preds(gt, 0.5, 1), drive / "runs/a1_size_s42/preds_val.parquet")
    repo_results = tmp_path / "results.csv"
    pd.DataFrame(columns=RESULT_COLS).to_csv(repo_results, index=False)
    return drive, splits, man, repo_results


def test_missing_runs(fake_drive):
    drive = fake_drive[0]
    assert missing_runs(drive, "a1_size", [42, 43]) == []
    assert missing_runs(drive, "a1_size", [42, 44]) == ["a1_size_s44"]
    assert run_names("a1_size", [42]) == {42: "a1_size_s42"}


def test_summarize_ablation_writes_handoff(fake_drive):
    drive, splits, man, repo_results = fake_drive
    report, _summary = summarize_ablation(drive, "a1_size", "input_1280x720", [42, 43], splits, man,
                                         client=None, repo_results=repo_results, n_boot=20,
                                         n_jobs=1, progress=False, extra={"platform": "test"})
    hand = drive / "handoff/phase3/a1_size"
    for f in ["results.csv", "a1_size_report.csv", "a1_size_summary.json"]:
        assert (hand / f).exists(), f
    assert (drive / "experiments/results.csv").exists()
    assert (drive / "runs/a1_size_s42/ci_vs_b1_val.csv").exists()
    res = pd.read_csv(drive / "experiments/results.csv")
    assert list(res["run"]) == ["b1", "b1_s43", "b1_s44", "a1_size_s42", "a1_size_s43"]
    assert report.loc["val_mAP_small", "target"] and report.loc["val_mAP", "target"]
    assert report.loc["val_mAP", "delta_mean"] == pytest.approx(0.361 - 0.339)
    js = json.loads((hand / "a1_size_summary.json").read_text())
    assert js["platform"] == "test" and js["targets"] == ["val_mAP_small"]
    assert js["report"]["val_mAP"]["target"] is True
    assert len(verdict_lines(report, "a1_size")) == 2
    # Re-running reuses the cached CI and gives the same table.
    report2, _ = summarize_ablation(drive, "a1_size", "input_1280x720", [42, 43], splits, man,
                                    repo_results=repo_results, n_boot=20, n_jobs=1, progress=False)
    pd.testing.assert_frame_equal(report, report2)


def test_summarize_refuses_unfinished(fake_drive):
    drive, splits, man, repo_results = fake_drive
    with pytest.raises(RuntimeError, match="a1_size_s44"):
        summarize_ablation(drive, "a1_size", "x", [42, 44], splits, man, repo_results=repo_results)


def test_summarize_vs_b2_baseline(fake_drive):
    """Phase 4: D1 (depth head) is compared to B2 = the three a1_size runs."""
    from perception.eval.ablation_summary import B2
    from perception.eval.coco import load_eval_boxes as _gt

    drive, splits, man, repo_results = fake_drive
    for run, v in {"a1_size_s44": 0.358, "d1_depth_s42": 0.359, "d1_depth_s43": 0.361}.items():
        d = drive / "runs" / run
        d.mkdir(parents=True, exist_ok=True)
        _slices(v).to_csv(d / "slices_val.csv")
    val = pd.read_parquet(splits).query("split == 'val'")["image_name"].tolist()
    save_predictions(_preds(_gt(man, val), 0.6, 2), drive / "runs/d1_depth_s42/preds_val.parquet")
    assert missing_runs(drive, "d1_depth", [42, 43], B2) == []
    report, summary = summarize_ablation(drive, "d1_depth", "depth_head", [42, 43], splits, man,
                                         client=None, repo_results=repo_results, n_boot=20,
                                         n_jobs=1, progress=False, baseline=B2)
    assert (drive / "runs/d1_depth_s42/ci_vs_b2_val.csv").exists()
    assert (drive / "handoff/phase4/d1_depth/d1_depth_report.csv").exists()
    assert "b2_mean" in report.columns and "b1_mean" not in report.columns
    assert report.loc["val_mAP", "b2_mean"] == pytest.approx((0.36 + 0.362 + 0.358) / 3)
    assert report.loc["val_mAP", "delta_mean"] == pytest.approx(0.36 - 0.36)
    assert report.loc["val_mAP", "target"]
    assert summary["baseline"] == "b2" and summary["bootstrap"]["pair"] == "a1_size_s42 vs d1_depth_s42"
    res = pd.read_csv(drive / "experiments/results.csv")
    assert set(res.loc[res["run"].str.startswith("a1_size"), "change"]) == {"input_1280x720"}
