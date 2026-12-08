"""Tests for Phase 2 step 1: classes, image subset zip, detection Dataset (fake data only)."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from perception.data.classes import CLASS_TO_ID, CLASSES, NUM_CLASSES_WITH_BG
from perception.data.dataset import BDDDetection, collate_fn, filter_boxes, load_split_names
from perception.data.image_subset import (
    build_subset_zip, index_source_zip, needed_images, verify_zip, write_index,
)

W0, H0 = 1280, 720


def _jpg_bytes(tmp_path, w=W0, h=H0, color=(120, 60, 30)):
    p = tmp_path / "tmp.jpg"
    Image.new("RGB", (w, h), color).save(p)
    return p.read_bytes()


@pytest.fixture
def images_dir(tmp_path):
    d = tmp_path / "images"
    d.mkdir()
    for name in ["a", "b", "c"]:
        Image.new("RGB", (W0, H0), (10, 20, 30)).save(d / f"{name}.jpg")
    return d


@pytest.fixture
def objects():
    rows = [
        # image, category, x1, y1, x2, y2, degenerate
        ("a", "car", 100, 100, 300, 200, False),
        ("a", "rider", 640, 360, 680, 440, False),
        ("a", "traffic sign", 10, 10, 50, 50, False),     # dropped class
        ("a", "car", 500, 500, 500, 560, True),          # degenerate
        ("b", "traffic light", 10, 10, 20, 30, False),   # only a dropped class -> empty
        ("x", "car", 0, 0, 10, 10, False),               # image not in the dataset
    ]
    return pd.DataFrame(rows, columns=["image_name", "category", "x1", "y1", "x2", "y2", "is_degenerate"])


def test_classes():
    assert CLASSES == ["car", "truck", "bus", "person", "rider", "bike", "motor"]
    assert min(CLASS_TO_ID.values()) == 1 and NUM_CLASSES_WITH_BG == 8


def test_filter_boxes_drops_classes_degenerate_and_other_images(objects):
    out = filter_boxes(objects, ["a", "b"])
    assert sorted(out["category"]) == ["car", "rider"]
    assert set(out["image_name"]) == {"a"}


def test_resize_scales_boxes(images_dir, objects):
    ds = BDDDetection(images_dir, ["a"], objects)
    image, target = ds[0]
    assert image.shape == (3, 540, 960) and image.dtype == torch.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
    s = 960 / 1280
    expected = torch.tensor([[100, 100, 300, 200], [640, 360, 680, 440]], dtype=torch.float32) * s
    assert torch.allclose(target["boxes"], expected)
    assert target["labels"].tolist() == [CLASS_TO_ID["car"], CLASS_TO_ID["rider"]]
    assert target["image_id"].item() == 0


def test_no_resize_keeps_native(images_dir, objects):
    image, target = BDDDetection(images_dir, ["a"], objects, size=None)[0]
    assert image.shape == (3, H0, W0)
    assert target["boxes"][0].tolist() == [100, 100, 300, 200]


def test_image_without_target_boxes_is_empty(images_dir, objects):
    _, target = BDDDetection(images_dir, ["b", "c"], objects)[0]
    assert target["boxes"].shape == (0, 4) and target["labels"].shape == (0,)


def test_hflip(images_dir, objects):
    _, target = BDDDetection(images_dir, ["a"], objects, size=None, hflip_prob=1.0)[0]
    assert target["boxes"][0].tolist() == [W0 - 300, 100, W0 - 100, 200]
    assert (target["boxes"][:, 2] > target["boxes"][:, 0]).all()


def test_boxes_are_clipped(images_dir):
    objs = pd.DataFrame([("a", "car", -5, 700, 50, 730, False)],
                        columns=["image_name", "category", "x1", "y1", "x2", "y2", "is_degenerate"])
    _, target = BDDDetection(images_dir, ["a"], objs, size=None)[0]
    assert target["boxes"][0].tolist() == [0, 700, 50, 720]


def test_collate_and_torchvision_model_accepts_batch(images_dir, objects):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

    ds = BDDDetection(images_dir, ["a", "b"], objects, size=(320, 180))
    images, targets = collate_fn([ds[0], ds[1]])
    assert len(images) == 2 and len(targets) == 2
    model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
                                       num_classes=NUM_CLASSES_WITH_BG, min_size=180, max_size=320)
    model.train()
    losses = model(list(images), list(targets))
    assert all(torch.isfinite(v) for v in losses.values())


def test_load_split_names(tmp_path):
    p = tmp_path / "splits.parquet"
    pd.DataFrame({"image_name": ["b", "a", "c"], "split": ["train", "train", "val"]}).to_parquet(p)
    assert load_split_names(p, "train") == ["a", "b"]
    with pytest.raises(ValueError):
        load_split_names(p, "test")


def test_subset_zip_roundtrip(tmp_path):
    src = tmp_path / "bdd100k_images_100k.zip"
    jpg = _jpg_bytes(tmp_path, 64, 36)
    with zipfile.ZipFile(src, "w") as zf:
        zf.writestr("bdd100k/images/100k/train/", b"")
        for split, name in [("train", "a"), ("train", "b"), ("val", "c"), ("test", "d")]:
            zf.writestr(f"bdd100k/images/100k/{split}/{name}.jpg", jpg)
        zf.writestr("__MACOSX/bdd100k/images/100k/train/._a.jpg", b"junk")
    with zipfile.ZipFile(src) as zf:
        assert set(index_source_zip(zf)) == {"a", "b", "c", "d"}

    sp, hp = tmp_path / "splits.parquet", tmp_path / "hard.parquet"
    pd.DataFrame({"image_name": ["a", "c"], "split": ["train", "test"]}).to_parquet(sp)
    pd.DataFrame({"image_name": ["c", "b"]}).to_parquet(hp)
    names = needed_images(sp, hp)
    assert names == ["a", "b", "c"]

    out, idx = tmp_path / "out" / "images_subset.zip", tmp_path / "out" / "images_subset.json"
    summary = build_subset_zip(src, names, out)
    assert summary["images"] == 3
    with zipfile.ZipFile(out) as zf:
        assert sorted(zf.namelist()) == ["images/a.jpg", "images/b.jpg", "images/c.jpg"]
        assert all(i.compress_type == zipfile.ZIP_STORED for i in zf.infolist())
    index = write_index(out, names, idx)
    assert json.loads(idx.read_text())["sha256"] == index["sha256"]
    verify_zip(out, idx)


def test_subset_zip_missing_image_raises(tmp_path):
    src = tmp_path / "src.zip"
    with zipfile.ZipFile(src, "w") as zf:
        zf.writestr("bdd100k/images/100k/train/a.jpg", b"x")
    with pytest.raises(FileNotFoundError, match="1 images"):
        build_subset_zip(src, ["a", "zz"], tmp_path / "out.zip")


def test_dataset_accepts_already_filtered_boxes(images_dir, objects):
    # The notebook passes load_boxes() output (no is_degenerate column) to the Dataset.
    pre = filter_boxes(objects)
    assert "is_degenerate" not in pre.columns
    _, target = BDDDetection(images_dir, ["a"], pre)[0]
    assert target["labels"].tolist() == [CLASS_TO_ID["car"], CLASS_TO_ID["rider"]]
