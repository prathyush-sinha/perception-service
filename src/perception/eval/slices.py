"""Per-slice evaluation (Phase 2, step 2).

Image slices evaluate only the images in the slice:
    day, night, dawn_dusk (timeofday), rainy, snowy (weather),
    and each hard-case tag (on the hard-case set).
Object slices keep all images and mark the other GT boxes as ignored:
    occluded. ("small" is COCO's built-in mAP_small, which works the same way.)
"""

from __future__ import annotations

import pandas as pd
from perception.data.hard_cases import TAGS

from perception.eval.metrics import evaluate

IMAGE_SLICES = {
    "day": ("timeofday", "daytime"),
    "night": ("timeofday", "night"),
    "dawn_dusk": ("timeofday", "dawn/dusk"),
    "rainy": ("weather", "rainy"),
    "snowy": ("weather", "snowy"),
}


def image_slices(images: pd.DataFrame, names: list[str]) -> dict[str, list[str]]:
    """Slice name -> image names, from manifest `images` (image_name, timeofday, weather)."""
    meta = images.set_index("image_name").loc[names]
    return {s: [n for n, v in zip(names, meta[col].astype(str)) if v == val]
            for s, (col, val) in IMAGE_SLICES.items()}


def hard_case_slices(hard: pd.DataFrame) -> dict[str, list[str]]:
    """Hard-case tag -> image names (from hard_cases.parquet)."""
    return {f"hard_{t}": sorted(hard.loc[hard[t].astype(bool), "image_name"]) for t in TAGS}


def evaluate_slices(
    boxes: pd.DataFrame,
    dets: pd.DataFrame,
    names: list[str],
    images: pd.DataFrame | None = None,
    hard: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per slice: images, gt_boxes and every metric from `evaluate`.

    `boxes` must have the `occluded` column (coco.load_eval_boxes). Pass `images`
    for the timeofday/weather slices and `hard` to evaluate each hard-case tag
    (then `names` should be the hard-case image names).
    """
    rows = {"all": evaluate(boxes, dets, names)}
    in_names = boxes["image_name"].isin(set(names))
    rows["occluded"] = evaluate(boxes, dets, names, ignore=~boxes["occluded"])
    rows["occluded"]["gt_boxes"] = int((boxes["occluded"] & in_names).sum())
    if images is not None:
        for s, ns in image_slices(images, names).items():
            if ns:
                rows[s] = evaluate(boxes, dets, ns)
    name_set = set(names)
    if hard is not None:
        for s, ns in hard_case_slices(hard).items():
            ns = [n for n in ns if n in name_set]
            if ns:
                rows[s] = evaluate(boxes, dets, ns)
    return pd.DataFrame(rows).T
