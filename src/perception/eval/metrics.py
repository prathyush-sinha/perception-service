"""COCO mAP with pycocotools: overall, per class, by object size (Phase 2, step 2).

Metric keys (native pixels, maxDets=100):
    mAP      mAP@[.5:.95]          mAP50   mAP@.5
    mAP_small / mAP_medium / mAP_large     AR100
    AP_<class>, AP50_<class>               (NaN when the class has no GT boxes)
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
from perception.data.classes import CLASS_TO_ID, CLASSES
from pycocotools.cocoeval import COCOeval

from perception.eval.coco import build_coco_gt, detections_to_coco

SUMMARY_KEYS = ["mAP", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large"]
_STATS_INDEX = {"mAP": 0, "mAP50": 1, "mAP75": 2, "mAP_small": 3, "mAP_medium": 4,
                "mAP_large": 5, "AR100": 8}


def _mean_valid(p: np.ndarray) -> float:
    p = p[p > -1]
    return float(p.mean()) if p.size else float("nan")


def evaluate(
    boxes: pd.DataFrame,
    dets: pd.DataFrame,
    names: list[str],
    ignore: pd.Series | None = None,
) -> dict[str, float]:
    """mAP for the images in `names`. `boxes`: GT rows (image_name, category, x1..y2);
    `dets`: prediction rows (predictions.PRED_COLS); `ignore`: optional bool per GT row."""
    gt = build_coco_gt(boxes, names, ignore)
    results = detections_to_coco(dets, names)
    n_gt = sum(1 for a in gt.dataset["annotations"] if not a["iscrowd"])
    out: dict[str, float] = {"images": len(names), "gt_boxes": n_gt}
    keys = [*_STATS_INDEX] + [f"AP_{c}" for c in CLASSES] + [f"AP50_{c}" for c in CLASSES]
    if not results or n_gt == 0:
        # No detections: every metric is 0 where GT exists, NaN where it doesn't.
        out.update({k: (0.0 if n_gt else float("nan")) for k in keys})
        if n_gt:
            present = {a["category_id"] for a in gt.dataset["annotations"] if not a["iscrowd"]}
            for c in CLASSES:
                if CLASS_TO_ID[c] not in present:
                    out[f"AP_{c}"] = out[f"AP50_{c}"] = float("nan")
        return out

    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(results)
        ev = COCOeval(gt, dt, iouType="bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    for k, i in _STATS_INDEX.items():
        v = float(ev.stats[i])
        out[k] = v if v > -1 else float("nan")

    # precision: [T iou thresholds, R recall points, K classes, A area ranges, M maxDets]
    prec = ev.eval["precision"]
    cat_ids = list(ev.params.catIds)
    for c in CLASSES:
        k = cat_ids.index(CLASS_TO_ID[c])
        out[f"AP_{c}"] = _mean_valid(prec[:, :, k, 0, -1])
        out[f"AP50_{c}"] = _mean_valid(prec[0, :, k, 0, -1])
    return out


def bootstrap_ci(
    boxes: pd.DataFrame,
    dets: pd.DataFrame,
    names: list[str],
    keys: list[str],
    n: int = 100,
    seed: int = 42,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Percentile bootstrap CI over images (resampled with replacement). Slow: one full
    COCO eval per resample, so use it for final reports, not every run."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        sample = list(rng.choice(names, size=len(names), replace=True))
        m = evaluate(boxes, dets, sample)
        draws.append([m[k] for k in keys])
    arr = np.array(draws, dtype=float)
    point = evaluate(boxes, dets, names)
    return pd.DataFrame({
        "value": [point[k] for k in keys],
        "ci_low": np.nanpercentile(arr, 100 * alpha / 2, axis=0),
        "ci_high": np.nanpercentile(arr, 100 * (1 - alpha / 2), axis=0),
    }, index=keys)
