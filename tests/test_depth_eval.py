"""Tests for Phase 4 step 5 depth evaluation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from perception.depth.evaluate import (compare_to_reference, d1_predict_fn, per_box_distances,
                                       pipeline_latency, wide_table)
from perception.models.detector import build_detector


def test_per_box_distances():
    maps = {"a": np.full((18, 32), 10.0, np.float32), "b": np.full((18, 32), 40.0, np.float32)}
    boxes = pd.DataFrame({"image_name": ["a", "b", "b"], "x1": [0, 0, 64], "y1": [0, 0, 0],
                          "x2": [64, 64, 128], "y2": [72, 72, 72]})
    out = per_box_distances(maps.get, boxes, img_wh=(128, 72), col="large")
    assert out["large"].tolist() == pytest.approx([10.0, 40.0, 40.0])
    assert list(out.index) == [0, 1, 2]


def test_compare_to_reference_groups():
    df = pd.DataFrame({
        "category": ["car", "car", "person", "person"],
        "timeofday": ["daytime", "night", "daytime", "night"],
        "large": [5.0, 15.0, 30.0, 70.0],
        "d1": [5.0, 15.0, 30.0, 70.0],          # perfect
        "small": [10.0, 15.0, 30.0, 35.0],      # 2 of 4 bad
    })
    cmp = compare_to_reference(df, "large", ["d1", "small"])
    a = cmp.set_index(["model", "group_type", "group"])
    assert a.loc[("d1", "all", "all"), "delta_1.25"] == 1.0
    assert a.loc[("small", "all", "all"), "delta_1.25"] == 0.5
    assert a.loc[("small", "time", "night"), "delta_1.25"] == 0.5
    assert a.loc[("small", "band", "0-10 m"), "abs_rel"] == pytest.approx(1.0)
    assert a.loc[("d1", "class", "person"), "n"] == 2
    w = wide_table(cmp)
    assert {"d1", "small", "n"} <= set(w.columns)
    assert w.loc[(w.group_type == "all"), "small"].item() == 0.5


def test_d1_predict_fn_cpu():
    torch.manual_seed(0)
    m = build_detector(pretrained=False, input_size=(128, 72), depth={"enabled": True}).eval()
    m.depth_out_hw = (18, 32)
    f = d1_predict_fn(m, device="cpu")
    out = f([Image.new("RGB", (128, 72)) for _ in range(2)])
    assert out.shape == (2, 18, 32) and out.dtype == np.float32 and (out > 0).all()


def test_pipeline_latency():
    t = pipeline_latency({"a": lambda: None, "b": lambda: sum(range(1000))}, n=5, warmup=1)
    assert list(t.index) == ["a", "b"] and (t["fps_p50"] > 0).all()


def test_make_maps_resumable(tmp_path):
    from perception.depth.evaluate import make_maps
    from perception.depth.pseudo_labels import LABEL_HW

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    names = [f"n{i}" for i in range(5)]
    for n in names:
        Image.new("RGB", (64, 36)).save(imgs / f"{n}.jpg")
    calls = []

    def loader():
        calls.append(1)
        return (lambda ims: np.full((len(ims), *LABEL_HW), 7.0, np.float32)), (lambda: None)

    s = make_maps(tmp_path / "out", names, imgs, loader, tmp_path / "local/s.npy", "fake",
                  shard_size=2, num_workers=0)
    assert s.get("n4")[0, 0] == 7.0 and len(calls) == 1
    make_maps(tmp_path / "out", names, imgs, loader, tmp_path / "local/s.npy", "fake",
              shard_size=2, num_workers=0)
    assert len(calls) == 1                         # second call: nothing to make
