"""Tests for Phase 2 step 6: error types and the failure gallery."""

from __future__ import annotations

import numpy as np
import pandas as pd
from perception.data.classes import CLASS_TO_ID
from PIL import Image

from perception.eval.errors import classify_detections, error_counts, iou_matrix
from perception.eval.gallery import gallery_figure, missed_figure

CAR, PERSON = CLASS_TO_ID["car"], CLASS_TO_ID["person"]
GT_COLS = ["image_name", "category", "x1", "y1", "x2", "y2"]
DET_COLS = ["image_name", "x1", "y1", "x2", "y2", "score", "label"]


def test_iou_matrix():
    m = iou_matrix(np.array([[0, 0, 10, 10.]]),
                   np.array([[0, 0, 10, 10.], [5, 0, 15, 10.], [20, 20, 30, 30.]]))
    assert m[0].round(3).tolist() == [1.0, 0.333, 0.0]


def _case():
    gt = pd.DataFrame([
        ("a", "car", 0, 0, 100, 100),       # 0: tp + duplicate
        ("a", "person", 200, 0, 250, 100),  # 1: predicted as car -> cls
        ("a", "car", 400, 0, 500, 100),     # 2: poor box -> loc
        ("a", "car", 600, 0, 700, 100),     # 3: never seen -> missed
        ("b", "car", 0, 0, 100, 100),       # 4: person with poor box -> both
    ], columns=GT_COLS)
    dets = pd.DataFrame([
        ("a", 0.0, 0.0, 100.0, 100.0, 0.95, CAR),       # tp
        ("a", 2.0, 2.0, 100.0, 100.0, 0.90, CAR),       # duplicate
        ("a", 200.0, 0.0, 250.0, 100.0, 0.80, CAR),     # cls
        ("a", 400.0, 0.0, 440.0, 100.0, 0.70, CAR),     # loc (IoU 0.4)
        ("a", 900.0, 500.0, 950.0, 550.0, 0.60, CAR),   # bg
        ("b", 0.0, 0.0, 30.0, 100.0, 0.50, PERSON),     # both (IoU 0.3, other class)
        ("b", 500.0, 500.0, 510.0, 510.0, 0.01, CAR),   # below min_score -> dropped
    ], columns=DET_COLS)
    return gt, dets


def test_classify_detections():
    gt, dets = _case()
    d, g = classify_detections(gt, dets, ["a", "b"], min_score=0.05)
    assert d["type"].tolist() == ["tp", "duplicate", "cls", "loc", "bg", "both"]
    assert d.loc[d["type"] == "bg", "gt_index"].item() == -1
    assert d.loc[d["type"] == "cls", "gt_index"].item() == 1
    assert g["matched"].tolist() == [True, False, False, False, False]
    assert g["missed"].tolist() == [False, False, False, True, False]


def test_error_counts():
    gt, dets = _case()
    d, g = classify_detections(gt, dets, ["a", "b"], min_score=0.05)
    t = error_counts(d, g)
    assert t.loc["car", ["tp", "duplicate", "cls", "loc", "bg"]].tolist() == [1, 1, 1, 1, 1]
    assert t.loc["person", "both"] == 1
    assert t.loc["total", "unmatched_gt"] == 4 and t.loc["total", "missed_gt"] == 1


def test_galleries(tmp_path):
    for n in ["a", "b"]:
        Image.new("RGB", (1280, 720), (90, 90, 90)).save(tmp_path / f"{n}.jpg")
    gt, dets = _case()
    d, g = classify_detections(gt, dets, ["a", "b"], min_score=0.05)
    fig = gallery_figure(tmp_path, d[d["type"] != "tp"], g, "errors", n=4, cols=2)
    assert len([a for a in fig.axes if a.images]) == 4
    fig2 = missed_figure(tmp_path, g[g["missed"]], "missed", n=4, cols=2)
    assert len([a for a in fig2.axes if a.images]) == 1
    fig.savefig(tmp_path / "g.png")
    assert (tmp_path / "g.png").stat().st_size > 0
