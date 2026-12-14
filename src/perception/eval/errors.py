"""Detection error types, TIDE-style (Phase 2, step 6).

Each detection (score >= min_score) gets one type, in this order, matching
detections per image from the highest score down:

    tp         same class, IoU >= 0.5 with a GT box not matched yet
    duplicate  same class, IoU >= 0.5, but that GT was already matched
    cls        IoU >= 0.5 with a GT box of another class (right place, wrong class)
    loc        same class, 0.1 <= IoU < 0.5 (right class, poor box)
    both       another class, 0.1 <= IoU < 0.5
    bg         IoU < 0.1 with every GT box (nothing there)

GT boxes not matched by any tp are "unmatched"; those with no detection of
IoU >= 0.1 at all are "missed" (never seen). Counts only, not TIDE's dAP.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from perception.data.classes import CLASS_TO_ID, ID_TO_CLASS

FG_IOU, BG_IOU = 0.5, 0.1
ERROR_TYPES = ["cls", "loc", "both", "duplicate", "bg"]
COLS = ["x1", "y1", "x2", "y2"]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a [N,4] and b [M,4] (xyxy)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def classify_detections(
    gt: pd.DataFrame, dets: pd.DataFrame, names: list[str], min_score: float = 0.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (dets with `type`, `iou`, `gt_index`, `class`) and (gt with `matched`, `missed`).

    `gt`: image_name, category, x1..y2 (native pixels). `dets`: predictions.PRED_COLS.
    `gt_index` is the row label in `gt` of the box a detection was compared with (-1 for bg).
    """
    name_set = set(names)
    gt = gt[gt["image_name"].isin(name_set)].copy()
    dets = dets[dets["image_name"].isin(name_set) & (dets["score"] >= min_score)].copy()
    gt["label"] = gt["category"].map(CLASS_TO_ID).astype(int)
    det_type = pd.Series("bg", index=dets.index, dtype=object)
    det_iou = pd.Series(0.0, index=dets.index)
    det_gt = pd.Series(-1, index=dets.index, dtype=np.int64)
    matched = pd.Series(False, index=gt.index)
    seen = pd.Series(False, index=gt.index)

    gt_groups = dict(tuple(gt.groupby("image_name", sort=False)))
    for name, d in dets.groupby("image_name", sort=False):
        g = gt_groups.get(name)
        if g is None:
            continue
        d = d.sort_values("score", ascending=False, kind="stable")
        ious = iou_matrix(d[COLS].to_numpy(float), g[COLS].to_numpy(float))
        g_lab = g["label"].to_numpy()
        g_idx = g.index.to_numpy()
        used = np.zeros(len(g), bool)
        seen_any = (ious >= BG_IOU).any(axis=0)
        seen.loc[g_idx[seen_any]] = True
        for i, (di, lab) in enumerate(zip(d.index, d["label"].to_numpy())):
            row = ious[i]
            same = g_lab == lab
            fg_same = same & (row >= FG_IOU)
            if fg_same.any():
                free = fg_same & ~used
                if free.any():
                    j = int(np.argmax(np.where(free, row, -1)))
                    used[j] = True
                    det_type[di] = "tp"
                else:
                    j = int(np.argmax(np.where(fg_same, row, -1)))
                    det_type[di] = "duplicate"
            elif (~same & (row >= FG_IOU)).any():
                j = int(np.argmax(np.where(~same, row, -1)))
                det_type[di] = "cls"
            elif (same & (row >= BG_IOU)).any():
                j = int(np.argmax(np.where(same, row, -1)))
                det_type[di] = "loc"
            elif (row >= BG_IOU).any():
                j = int(np.argmax(row))
                det_type[di] = "both"
            else:
                continue
            det_iou[di] = float(row[j])
            det_gt[di] = int(g_idx[j])
        matched.loc[g_idx[used]] = True

    dets["type"], dets["iou"], dets["gt_index"] = det_type, det_iou, det_gt
    dets["class"] = dets["label"].map(ID_TO_CLASS)
    gt["matched"] = matched
    gt["missed"] = ~seen
    return dets, gt


def error_counts(dets: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Rows = classes (+ total); columns = tp, each error type, unmatched GT, missed GT."""
    t = pd.crosstab(dets["class"], dets["type"]).reindex(columns=["tp", *ERROR_TYPES], fill_value=0)
    t["unmatched_gt"] = gt[~gt["matched"]].groupby("category").size()
    t["missed_gt"] = gt[gt["missed"]].groupby("category").size()
    t = t.reindex(list(CLASS_TO_ID)).fillna(0).astype(int)
    t.loc["total"] = t.sum()
    return t
