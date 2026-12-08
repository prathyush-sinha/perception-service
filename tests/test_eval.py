"""Tests for the Phase 2 step 2 eval harness: toy cases with known answers."""

from __future__ import annotations

import math

import pandas as pd
import pytest
import torch
from perception.data.classes import CLASS_TO_ID

from perception.eval.metrics import bootstrap_ci, evaluate
from perception.eval.predictions import (
    empty_predictions,
    load_predictions,
    outputs_to_frame,
    save_predictions,
)
from perception.eval.slices import evaluate_slices, image_slices

CAR, RIDER, PERSON = CLASS_TO_ID["car"], CLASS_TO_ID["rider"], CLASS_TO_ID["person"]
BOX_COLS = ["image_name", "category", "x1", "y1", "x2", "y2", "occluded"]


@pytest.fixture
def gt():
    rows = [
        ("a", "car", 100, 100, 300, 250, False),
        ("a", "rider", 600, 300, 660, 420, True),
        ("b", "car", 400, 200, 600, 350, True),
        ("b", "person", 50, 50, 60, 70, False),     # small (10x20)
        ("c", "car", 700, 400, 900, 550, False),
    ]
    return pd.DataFrame(rows, columns=BOX_COLS)


def perfect(gt: pd.DataFrame) -> pd.DataFrame:
    d = gt[["image_name", "x1", "y1", "x2", "y2"]].astype({"x1": float, "y1": float,
                                                           "x2": float, "y2": float})
    d["score"] = 0.9
    d["label"] = gt["category"].map(CLASS_TO_ID).astype("int64")
    return d.reset_index(drop=True)


NAMES = ["a", "b", "c"]


def test_perfect_predictions_score_one(gt):
    m = evaluate(gt, perfect(gt), NAMES)
    assert m["mAP"] == pytest.approx(1.0) and m["mAP50"] == pytest.approx(1.0)
    for c in ["car", "rider", "person"]:
        assert m[f"AP_{c}"] == pytest.approx(1.0)
    assert math.isnan(m["AP_truck"])            # no GT truck -> NaN, not 0
    assert m["mAP_small"] == pytest.approx(1.0)
    assert m["gt_boxes"] == 5 and m["images"] == 3


def test_missed_box_lowers_ap(gt):
    d = perfect(gt).drop(index=4)              # miss the car in image c
    m = evaluate(gt, d, NAMES)
    assert m["AP_car"] == pytest.approx(2 / 3, abs=0.02)
    assert m["AP_rider"] == pytest.approx(1.0)


def test_wrong_class_scores_zero(gt):
    d = perfect(gt)
    d.loc[d["label"] == RIDER, "label"] = PERSON   # rider predicted as person
    m = evaluate(gt, d, NAMES)
    assert m["AP_rider"] == 0.0
    assert m["AP_person"] < 1.0                     # extra false positive for person


def test_shifted_box_counts_at_50_not_at_75(gt):
    d = perfect(gt)
    w = d["x2"] - d["x1"]
    d["x1"] += 0.2 * w
    d["x2"] += 0.2 * w                             # IoU = 0.8/1.2 = 0.667
    m = evaluate(gt, d, NAMES)
    assert m["mAP50"] == pytest.approx(1.0)
    assert m["mAP75"] == pytest.approx(0.0)


def test_false_positive_lowers_precision(gt):
    d = perfect(gt)
    fp = pd.DataFrame([{"image_name": "c", "x1": 10.0, "y1": 600.0, "x2": 200.0, "y2": 700.0,
                        "score": 0.99, "label": CAR}])
    m = evaluate(gt, pd.concat([d, fp], ignore_index=True), NAMES)
    assert 0.5 < m["AP_car"] < 1.0


def test_no_detections(gt):
    m = evaluate(gt, empty_predictions(), NAMES)
    assert m["mAP"] == 0.0 and m["AP_car"] == 0.0 and math.isnan(m["AP_bus"])


def test_ignored_boxes_are_neutral(gt):
    # Only predict the occluded boxes; with non-occluded GT ignored, AP is perfect.
    d = perfect(gt[gt["occluded"]])
    m = evaluate(gt, d, NAMES, ignore=~gt["occluded"])
    assert m["mAP"] == pytest.approx(1.0) and m["gt_boxes"] == 2
    # Detections on ignored boxes are not false positives either.
    m2 = evaluate(gt, perfect(gt), NAMES, ignore=~gt["occluded"])
    assert m2["mAP"] == pytest.approx(1.0)


def test_slices(gt):
    images = pd.DataFrame({"image_name": ["a", "b", "c"],
                           "timeofday": ["daytime", "night", "daytime"],
                           "weather": ["clear", "rainy", "clear"]})
    assert image_slices(images, NAMES)["night"] == ["b"]
    hard = pd.DataFrame({"image_name": ["b", "c"], **{t: [False, False] for t in [
        "night", "rainy", "snowy", "foggy", "tunnel", "rider", "many_small", "heavy_occlusion"]}})
    hard.loc[0, "night"] = True
    d = perfect(gt).drop(index=4)              # miss the daytime car in c
    t = evaluate_slices(gt, d, NAMES, images=images, hard=hard)
    assert t.loc["night", "mAP"] == pytest.approx(1.0)
    assert t.loc["day", "images"] == 2 and t.loc["day", "AP_car"] < 1.0
    assert t.loc["occluded", "gt_boxes"] == 2 and t.loc["occluded", "mAP"] == pytest.approx(1.0)
    assert t.loc["hard_night", "images"] == 1
    assert "snowy" not in t.index and "hard_rider" not in t.index   # empty slices skipped


def test_outputs_to_frame_scales_and_caps(tmp_path):
    out = {"boxes": torch.tensor([[0.0, 0.0, 96.0, 54.0], [10.0, 10.0, 20.0, 20.0]]),
           "scores": torch.tensor([0.2, 0.8]), "labels": torch.tensor([CAR, RIDER])}
    df = outputs_to_frame(["a"], [out], max_dets=1)
    assert len(df) == 1 and df.loc[0, "label"] == RIDER        # highest score kept
    assert df.loc[0, ["x1", "x2"]].tolist() == pytest.approx([10 * 4 / 3, 20 * 4 / 3])
    p = tmp_path / "preds.parquet"
    save_predictions(df, p)
    pd.testing.assert_frame_equal(load_predictions(p), df)


def test_bootstrap_ci_brackets_point(gt):
    d = perfect(gt).drop(index=4)
    ci = bootstrap_ci(gt, d, NAMES, keys=["mAP50"], n=20)
    assert ci.loc["mAP50", "ci_low"] <= ci.loc["mAP50", "value"] <= ci.loc["mAP50", "ci_high"]


def test_duplicate_names_in_resample(gt):
    # "a" twice (2 boxes each) + "c" (1 box) = 5 GT boxes, as in a bootstrap draw.
    m = evaluate(gt, perfect(gt), ["a", "a", "c"])
    assert m["gt_boxes"] == 5 and m["mAP"] == pytest.approx(1.0)
