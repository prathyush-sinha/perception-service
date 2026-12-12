"""Tests for the depth teacher helpers (no download: a fake model stands in)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from perception.depth.teacher import (MAX_DEPTH_M, agreement, box_distances, by_group,
                                      distance_band, latency, predict_depth, run_teacher,
                                      size_check)


class FakeProcessor:
    def __call__(self, images, return_tensors="pt"):
        arr = np.stack([np.asarray(im, dtype=np.float32) / 255 for im in images])
        return {"pixel_values": torch.from_numpy(arr).permute(0, 3, 1, 2)}


class FakeModel(torch.nn.Module):
    """Depth = 10 m on the left half, 30 m on the right half, at 1/2 input size."""

    device = torch.device("cpu")
    dtype = torch.float32

    def forward(self, pixel_values):
        b, _, h, w = pixel_values.shape
        d = torch.full((b, h // 2, w // 2), 10.0)
        d[:, :, w // 4:] = 30.0

        class Out:
            predicted_depth = d
        return Out()


def test_box_distances_median_and_scaling():
    depth = np.full((180, 320), 20.0, dtype=np.float32)
    depth[:, 160:] = 50.0
    boxes = np.array([[0, 0, 600, 720], [700, 100, 1280, 700], [630, 300, 650, 320]])
    d = box_distances(depth, boxes)              # boxes in 1280x720, map at 1/4
    assert d[0] == pytest.approx(20.0)
    assert d[1] == pytest.approx(50.0)
    assert np.isfinite(d[2])                     # tiny box still uses >= 1 pixel


def test_box_distances_shrink_ignores_edges():
    depth = np.full((100, 100), 5.0, dtype=np.float32)
    depth[25:75, 25:75] = 40.0                   # object in the middle, road around it
    d = box_distances(depth, [[0, 0, 100, 100]], img_wh=(100, 100), shrink=0.25)
    assert d[0] == pytest.approx(40.0)


def test_box_distances_out_of_image_box():
    depth = np.ones((10, 10), dtype=np.float32)
    d = box_distances(depth, [[1270, 710, 1300, 740]])
    assert d[0] == 1.0


def test_predict_depth_shape_and_size():
    ims = [Image.new("RGB", (64, 36)) for _ in range(3)]
    out = predict_depth(FakeModel(), FakeProcessor(), ims, out_hw=(18, 32))
    assert out.shape == (3, 18, 32) and out.dtype == np.float32
    assert out[:, :, 0].mean() == pytest.approx(10.0)
    assert out[:, :, -1].mean() == pytest.approx(30.0)


def test_run_teacher_adds_distances_and_keeps_maps():
    ims = {f"im{i}": Image.new("RGB", (128, 72)) for i in range(5)}
    boxes = pd.DataFrame({"image_name": ["im0", "im0", "im3"], "category": ["car"] * 3,
                          "x1": [0, 900, 0], "y1": [0, 0, 0], "x2": [400, 1280, 400],
                          "y2": [720, 720, 720]})
    out, timing, maps = run_teacher(FakeModel(), FakeProcessor(), ims, boxes, batch_size=2,
                                    out_hw=(72, 128), keep_maps=["im1"])
    assert len(out) == 3
    assert out["dist_m"].tolist() == pytest.approx([10.0, 30.0, 10.0])
    assert list(maps) == ["im1"] and maps["im1"].shape == (72, 128)
    assert timing["images"] == 5 and timing["s_per_image"] >= 0


def test_size_check_on_perfect_pinhole_data():
    rng = np.random.default_rng(0)
    box_h = rng.uniform(20, 300, 200)
    f = 1000.0
    df = pd.DataFrame({"category": "car", "y1": 0.0, "y2": box_h, "dist_m": f * 1.5 / box_h})
    df = df[df["dist_m"] < 0.95 * MAX_DEPTH_M]
    r = size_check(df)
    assert r["spearman_dist_vs_inv_h"] == pytest.approx(1.0)
    assert r["implied_focal_px_median"] == pytest.approx(f)
    assert r["implied_focal_iqr_ratio"] == pytest.approx(0.0, abs=1e-9)


def test_size_check_too_few_boxes():
    df = pd.DataFrame({"category": ["car"], "y1": [0.0], "y2": [50.0], "dist_m": [10.0]})
    assert size_check(df) == {"category": "car", "boxes": 1}


def test_agreement():
    r = agreement([10, 20, 40], [10, 22, 80])
    assert r["n"] == 3
    assert r["abs_rel"] == pytest.approx((0 + 0.1 + 1.0) / 3)
    assert r["mae_m"] == pytest.approx((0 + 2 + 40) / 3)
    assert r["delta_1.25"] == pytest.approx(2 / 3)


def test_bands_and_by_group():
    df = pd.DataFrame({"category": ["car", "car", "person"], "dist_m": [5.0, 79.0, 15.0]})
    bands = distance_band(df["dist_m"]).astype(str).tolist()
    assert bands == ["0-10 m", "60+ m", "10-20 m"]
    t = by_group(df, "category")
    assert t.loc["car", "boxes"] == 2 and t.loc["car", "share_at_cap"] == 0.5


def test_latency_reports_percentiles():
    r = latency(lambda: None, n=5, warmup=1)
    assert set(r) == {"p50_ms", "p95_ms", "n"} and r["p95_ms"] >= r["p50_ms"]
