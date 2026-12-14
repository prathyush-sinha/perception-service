"""Depth teacher (Phase 4, step 1): Depth Anything V2, metric outdoor version.

BDD100K has no depth labels. The teacher predicts a depth map in metres for each
image; later steps distil it into our own depth head. This module:

- loads a teacher from Hugging Face (`load_teacher`),
- predicts depth maps at a chosen size (`predict_depth`),
- turns a depth map into one distance per box (`box_distances`),
- checks the distances with no ground truth (`size_check`, `agreement`, `by_group`).

The metric outdoor models were trained on Virtual KITTI 2 with a depth cap of
80 m, so far objects saturate near 80 m.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

TEACHERS = {
    "small": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
}
MAX_DEPTH_M = 80.0
IMG_WH = (1280, 720)          # native BDD100K size; boxes are in these pixels
CAR_HEIGHT_M = 1.5            # typical car height, for the size check
DISTANCE_BANDS = [0, 10, 20, 40, 60, np.inf]


def load_teacher(name: str = "large", device: str = "cuda", fp16: bool = True):
    """Return (model, processor). `name` is a key of TEACHERS or a Hugging Face repo id."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    repo = TEACHERS.get(name, name)
    dtype = torch.float16 if (fp16 and device != "cpu") else torch.float32
    processor = AutoImageProcessor.from_pretrained(repo)
    model = AutoModelForDepthEstimation.from_pretrained(repo, torch_dtype=dtype)
    return model.to(device).eval(), processor


@torch.inference_mode()
def predict_depth(model, processor, images: Sequence, out_hw: tuple[int, int]) -> np.ndarray:
    """Depth in metres, float32 [B, H, W] at `out_hw` = (H, W), for a list of PIL images.

    All BDD100K images are 1280x720, so the processor gives one tensor size per batch.
    """
    inputs = processor(images=list(images), return_tensors="pt")
    pv = inputs["pixel_values"].to(device=model.device, dtype=model.dtype)
    pred = model(pixel_values=pv).predicted_depth            # [B, h, w]
    # antialias when shrinking (e.g. to 320x180 labels) so thin objects are averaged, not skipped
    shrink = out_hw[0] < pred.shape[-2] or out_hw[1] < pred.shape[-1]
    pred = F.interpolate(pred.unsqueeze(1).float(), size=tuple(out_hw), mode="bilinear",
                         align_corners=False, antialias=shrink)[:, 0]
    return pred.clamp_(min=0).cpu().numpy()


def box_distances(depth: np.ndarray, boxes: np.ndarray, img_wh: tuple[int, int] = IMG_WH,
                  shrink: float = 0.25) -> np.ndarray:
    """One distance (m) per box: the median depth in the box's central region.

    `boxes` are xyxy in `img_wh` pixels; `depth` is [H, W] at any size. `shrink` cuts
    this share of the width and height from each side, so road and background pixels
    at the box edges count less. Always uses at least one pixel.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    h, w = depth.shape
    sx, sy = w / img_wh[0], h / img_wh[1]
    out = np.empty(len(boxes), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
        c0 = min(max(int(np.floor((x1 + dx) * sx)), 0), w - 1)
        r0 = min(max(int(np.floor((y1 + dy) * sy)), 0), h - 1)
        c1 = min(max(int(np.ceil((x2 - dx) * sx)), c0 + 1), w)
        r1 = min(max(int(np.ceil((y2 - dy) * sy)), r0 + 1), h)
        out[i] = np.median(depth[r0:r1, c0:c1])
    return out


def run_teacher(model, processor, images: dict, boxes: pd.DataFrame, batch_size: int = 8,
                out_hw: tuple[int, int] = (IMG_WH[1], IMG_WH[0]), keep_maps: Sequence[str] = ()
                ) -> tuple[pd.DataFrame, dict, dict]:
    """Run the teacher over `images` (name -> PIL image, already in memory).

    Returns (boxes with a `dist_m` column, timing, {name: depth map} for `keep_maps`).
    Timing counts the model only (images are pre-loaded): seconds per image at
    `batch_size`.
    """
    names = list(images)
    by_img = {n: g for n, g in boxes.groupby("image_name")}
    parts, maps = [], {}
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    gpu_s = 0.0
    for k in range(0, len(names), batch_size):
        batch = names[k:k + batch_size]
        sync()
        t0 = time.perf_counter()
        depth = predict_depth(model, processor, [images[n] for n in batch], out_hw)
        sync()
        gpu_s += time.perf_counter() - t0
        for n, d in zip(batch, depth):
            if n in keep_maps:
                maps[n] = d
            g = by_img.get(n)
            if g is not None and len(g):
                g = g.copy()
                g["dist_m"] = box_distances(d, g[["x1", "y1", "x2", "y2"]].to_numpy())
                parts.append(g)
    out = pd.concat(parts, ignore_index=True) if parts else boxes.assign(dist_m=np.nan).iloc[:0]
    timing = {"images": len(names), "batch_size": batch_size, "s_per_image": gpu_s / max(len(names), 1)}
    return out, timing, maps


def latency(fn: Callable[[], object], n: int = 30, warmup: int = 5) -> dict:
    """p50 / p95 wall time in ms of `fn()` (e.g. one image at batch 1)."""
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95)), "n": n}


def size_check(df: pd.DataFrame, category: str = "car", height_m: float = CAR_HEIGHT_M,
               min_box_h: float = 20.0) -> dict:
    """Plausibility check with no ground truth, using the pinhole camera rule.

    For objects of similar real height H, distance Z ~ f * H / box_height_px. So the
    teacher's distance should rise as 1 / box height, and the implied focal length
    f = Z * box_height / H should be about the same for every box. We report the rank
    correlation of Z with 1 / box height and the spread of f. Boxes near the 80 m cap
    and very small boxes are left out.
    """
    d = df[(df["category"] == category) & (df["dist_m"] < 0.95 * MAX_DEPTH_M)].copy()
    d["box_h"] = d["y2"] - d["y1"]
    d = d[d["box_h"] >= min_box_h]
    if len(d) < 3:
        return {"category": category, "boxes": len(d)}
    f = d["dist_m"] * d["box_h"] / height_m
    q25, q50, q75 = np.percentile(f, [25, 50, 75])
    return {
        "category": category,
        "boxes": len(d),
        # Spearman = Pearson on ranks (no scipy needed)
        "spearman_dist_vs_inv_h": float(d["dist_m"].rank().corr((1.0 / d["box_h"]).rank())),
        "implied_focal_px_median": float(q50),
        "implied_focal_iqr_ratio": float((q75 - q25) / q50),
    }


def agreement(ref: np.ndarray, other: np.ndarray) -> dict:
    """How close `other` is to `ref` (both in m): AbsRel, MAE and delta < 1.25."""
    ref, other = np.asarray(ref, float), np.asarray(other, float)
    ok = ref > 0
    ref, other = ref[ok], np.maximum(other[ok], 1e-6)
    if not len(ref):
        return {"n": 0}
    ratio = np.maximum(other / ref, ref / other)
    return {
        "n": len(ref),
        "abs_rel": float(np.mean(np.abs(other - ref) / ref)),
        "mae_m": float(np.mean(np.abs(other - ref))),
        "delta_1.25": float(np.mean(ratio < 1.25)),
    }


def distance_band(dist: pd.Series) -> pd.Series:
    labels = [f"{a:g}-{b:g} m" if np.isfinite(b) else f"{a:g}+ m"
              for a, b in itertools.pairwise(DISTANCE_BANDS)]
    return pd.cut(dist, DISTANCE_BANDS, labels=labels, right=False)


def by_group(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Boxes, median and 90th-percentile distance, and share near the 80 m cap, per group."""
    g = df.groupby(key, observed=True)["dist_m"]
    return pd.DataFrame({
        "boxes": g.size(),
        "median_m": g.median(),
        "p90_m": g.quantile(0.9),
        "share_at_cap": g.apply(lambda s: float((s >= 0.95 * MAX_DEPTH_M).mean())),
    })
