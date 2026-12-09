"""COCO -> our classes for the B0 baseline (Phase 2, step 3).

COCO has no "rider": a person on a bike is just "person". B0 therefore never
predicts rider (rider AP = 0), and its "person" detections on cyclists count
as person false positives in BDD's labels. `rider_as_person_hits` measures
that so the report can state it (DECISIONS.md "B0 rider").
"""

from __future__ import annotations

import pandas as pd
import torch
from perception.data.classes import CLASS_TO_ID
from torchvision.ops import box_iou

from perception.models.detector import COCO_WEIGHTS

# COCO name -> our class. Rider deliberately unmapped.
COCO_NAME_TO_OURS = {
    "car": "car", "truck": "truck", "bus": "bus", "person": "person",
    "bicycle": "bike", "motorcycle": "motor",
}
_COCO_CATS = COCO_WEIGHTS.meta["categories"]  # index = torchvision COCO label id
COCO_ID_TO_OURS_ID = {_COCO_CATS.index(c): CLASS_TO_ID[o] for c, o in COCO_NAME_TO_OURS.items()}


def remap_coco_outputs(outputs: list[dict], max_dets: int = 100) -> list[dict]:
    """Keep only mapped COCO classes, relabel to our ids, then keep the top `max_dets`."""
    lut = torch.zeros(len(_COCO_CATS), dtype=torch.int64)
    for c, o in COCO_ID_TO_OURS_ID.items():
        lut[c] = o
    remapped = []
    for out in outputs:
        labels = lut.to(out["labels"].device)[out["labels"]]
        keep = labels > 0
        scores = out["scores"][keep]
        order = torch.argsort(scores, descending=True)[:max_dets]
        remapped.append({"boxes": out["boxes"][keep][order], "scores": scores[order],
                         "labels": labels[keep][order]})
    return remapped


def rider_as_person_hits(
    gt: pd.DataFrame, dets: pd.DataFrame, iou: float = 0.5, min_score: float = 0.5
) -> dict:
    """Confident "person" detections (score >= min_score) that overlap a GT rider box
    (IoU >= iou): class-mismatch hits that count as person false positives."""
    person = dets[(dets["label"] == CLASS_TO_ID["person"]) & (dets["score"] >= min_score)]
    riders = gt[gt["category"] == "rider"]
    hits = 0
    cols = ["x1", "y1", "x2", "y2"]
    for name, r in riders.groupby("image_name"):
        p = person[person["image_name"] == name]
        if p.empty:
            continue
        m = box_iou(torch.tensor(p[cols].to_numpy(), dtype=torch.float32),
                    torch.tensor(r[cols].to_numpy(), dtype=torch.float32))
        hits += int((m.max(dim=1).values >= iou).sum())
    return {"rider_as_person_hits": hits,
            "confident_person_dets": len(person),
            "gt_riders": len(riders)}
