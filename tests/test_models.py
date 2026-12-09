"""Tests for Phase 2 step 3: detector builders, COCO mapping, inference (CPU, no downloads)."""

from __future__ import annotations

import json
import zipfile

import pandas as pd
import pytest
import torch
from perception.data.classes import CLASS_TO_ID, NUM_CLASSES_WITH_BG
from perception.data.dataset import BDDDetection
from perception.eval.predictions import PRED_COLS
from PIL import Image

from perception.data.image_subset import ensure_local_images, write_index
from perception.eval.inference import predict
from perception.models.coco_map import (
    COCO_ID_TO_OURS_ID,
    remap_coco_outputs,
    rider_as_person_hits,
)
from perception.models.detector import build_coco_detector, build_detector

COCO_PERSON, COCO_BICYCLE, COCO_CAR, COCO_MOTO, COCO_BUS, COCO_TRUCK, COCO_TLIGHT = 1, 2, 3, 4, 6, 8, 10


def test_coco_mapping():
    assert COCO_ID_TO_OURS_ID == {
        COCO_CAR: CLASS_TO_ID["car"], COCO_TRUCK: CLASS_TO_ID["truck"], COCO_BUS: CLASS_TO_ID["bus"],
        COCO_PERSON: CLASS_TO_ID["person"], COCO_BICYCLE: CLASS_TO_ID["bike"],
        COCO_MOTO: CLASS_TO_ID["motor"],
    }
    assert CLASS_TO_ID["rider"] not in COCO_ID_TO_OURS_ID.values()


def test_remap_drops_other_classes_before_top_k():
    out = {"boxes": torch.arange(16, dtype=torch.float32).reshape(4, 4),
           "scores": torch.tensor([0.9, 0.8, 0.7, 0.6]),
           "labels": torch.tensor([COCO_TLIGHT, COCO_TLIGHT, COCO_CAR, COCO_BICYCLE])}
    r = remap_coco_outputs([out], max_dets=2)[0]
    assert r["labels"].tolist() == [CLASS_TO_ID["car"], CLASS_TO_ID["bike"]]
    assert r["scores"].tolist() == pytest.approx([0.7, 0.6])
    assert r["boxes"][0].tolist() == [8, 9, 10, 11]


def test_builders_sizes_and_heads():
    b0 = build_coco_detector(pretrained=False)
    assert b0.transform.min_size == (540,) and b0.transform.max_size == 960
    assert b0.roi_heads.box_predictor.cls_score.out_features == 91
    assert b0.roi_heads.score_thresh == 0.0 and b0.roi_heads.detections_per_img == 300
    b1 = build_detector(pretrained=False)
    assert b1.roi_heads.box_predictor.cls_score.out_features == NUM_CLASSES_WITH_BG


def test_rider_as_person_hits():
    gt = pd.DataFrame([("a", "rider", 100, 100, 150, 200), ("a", "car", 300, 300, 400, 400)],
                      columns=["image_name", "category", "x1", "y1", "x2", "y2"])
    P = CLASS_TO_ID["person"]
    dets = pd.DataFrame([
        ("a", 102.0, 98.0, 151.0, 199.0, 0.9, P),   # on the rider -> hit
        ("a", 102.0, 98.0, 151.0, 199.0, 0.3, P),   # low score -> not counted
        ("a", 500.0, 500.0, 550.0, 600.0, 0.9, P),  # elsewhere
    ], columns=PRED_COLS)
    r = rider_as_person_hits(gt, dets)
    assert r == {"rider_as_person_hits": 1, "confident_person_dets": 2, "gt_riders": 1}


@pytest.fixture
def images_dir(tmp_path):
    d = tmp_path / "images"
    d.mkdir()
    for n in ["a", "b", "c"]:
        Image.new("RGB", (128, 72), (90, 90, 90)).save(d / f"{n}.jpg")
    return d


def test_predict_with_untrained_model(images_dir):
    torch.manual_seed(0)
    boxes = pd.DataFrame([("a", "car", 10, 10, 60, 40, False)],
                         columns=["image_name", "category", "x1", "y1", "x2", "y2", "is_degenerate"])
    ds = BDDDetection(images_dir, ["a", "b", "c"], boxes, size=(96, 54))
    model = build_coco_detector(pretrained=False, input_size=(96, 54))
    preds = predict(model, ds, batch_size=2, num_workers=0, device="cpu",
                    postprocess=remap_coco_outputs, progress=False)
    assert list(preds.columns) == PRED_COLS
    assert set(preds["label"]).issubset(set(COCO_ID_TO_OURS_ID.values()))
    assert (preds.groupby("image_name").size() <= 100).all()
    # Boxes come back in native 1280x720 pixels.
    assert preds[["x2"]].max().item() <= 1280 + 1e-3 and preds[["y2"]].max().item() <= 720 + 1e-3


def test_ensure_local_images(tmp_path):
    src = tmp_path / "drive" / "images_subset.zip"
    src.parent.mkdir()
    img = tmp_path / "x.jpg"
    Image.new("RGB", (8, 8)).save(img)
    with zipfile.ZipFile(src, "w", compression=zipfile.ZIP_STORED) as zf:
        for n in ["a", "b"]:
            zf.write(img, f"images/{n}.jpg")
    idx = tmp_path / "drive" / "images_subset.json"
    write_index(src, ["a", "b"], idx)
    d = ensure_local_images(src, idx, tmp_path / "local")
    assert sorted(p.stem for p in d.glob("*.jpg")) == ["a", "b"]
    (tmp_path / "local" / "images_subset.zip").unlink()
    assert ensure_local_images(src, idx, tmp_path / "local") == d   # second call: no-op
    assert json.loads(idx.read_text())["images"] == 2
