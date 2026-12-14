"""Ground truth and predictions in COCO format for pycocotools (Phase 2, step 2).

Everything is in native 1280x720 pixels, so COCO's small/medium/large area
ranges match the manifest's size buckets (DECISIONS.md "Object size buckets").

Image ids are positions in the `names` list, so the same image may appear
twice (needed for bootstrap resampling).

Ignored boxes (object slices such as "occluded") use COCO's crowd mechanism
(`iscrowd=1`): detections that land on them are neither true nor false
positives, and missing them costs nothing. pycocotools reads "ignore" only
from `iscrowd`.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pandas as pd
from pycocotools.coco import COCO

from perception.data.classes import CLASS_TO_ID, CLASSES

IMG_W, IMG_H = 1280, 720
EVAL_BOX_COLS = ["image_name", "category", "x1", "y1", "x2", "y2", "occluded", "is_degenerate"]


def load_eval_boxes(manifest_dir: str | Path, names: list[str] | None = None) -> pd.DataFrame:
    """Target-class, non-degenerate GT boxes with the `occluded` flag, native pixels."""
    objects = pd.read_parquet(Path(manifest_dir) / "objects", columns=EVAL_BOX_COLS)
    keep = objects["category"].astype(str).isin(CLASS_TO_ID) & ~objects["is_degenerate"].astype(bool)
    if names is not None:
        keep &= objects["image_name"].isin(set(names))
    out = objects.loc[keep, EVAL_BOX_COLS[:-1]].reset_index(drop=True)
    out["category"] = out["category"].astype(str)
    out["occluded"] = out["occluded"].astype(bool)
    return out


def _categories() -> list[dict]:
    return [{"id": CLASS_TO_ID[c], "name": c} for c in CLASSES]


def build_coco_gt(boxes: pd.DataFrame, names: list[str], ignore: pd.Series | None = None) -> COCO:
    """COCO ground truth for `names` (ids = positions). `ignore` (bool, aligned to `boxes`)
    marks boxes that should neither count as misses nor make detections false positives."""
    boxes = boxes.assign(is_ignored=False if ignore is None else ignore.astype(bool).to_numpy())
    by_name = {n: g for n, g in boxes.groupby("image_name", sort=False)}
    images, anns = [], []
    for img_id, name in enumerate(names):
        images.append({"id": img_id, "file_name": name, "width": IMG_W, "height": IMG_H})
        g = by_name.get(name)
        if g is None:
            continue
        for r in g.itertuples(index=False):
            w, h = float(r.x2 - r.x1), float(r.y2 - r.y1)
            anns.append({
                "id": len(anns) + 1, "image_id": img_id, "category_id": CLASS_TO_ID[r.category],
                "bbox": [float(r.x1), float(r.y1), w, h], "area": w * h,
                "iscrowd": int(r.is_ignored),
            })
    coco = COCO()
    coco.dataset = {"images": images, "annotations": anns, "categories": _categories()}
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def detections_to_coco(dets: pd.DataFrame, names: list[str]) -> list[dict]:
    """Prediction rows (see predictions.py) -> COCO result dicts for every position of each name."""
    positions: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        positions.setdefault(n, []).append(i)
    dets = dets[dets["image_name"].isin(positions)]
    out = []
    for r in dets.itertuples(index=False):
        bbox = [float(r.x1), float(r.y1), float(r.x2 - r.x1), float(r.y2 - r.y1)]
        for img_id in positions[r.image_name]:
            out.append({"image_id": img_id, "category_id": int(r.label), "bbox": bbox,
                        "score": float(r.score)})
    return out
