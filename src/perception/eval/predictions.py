"""Model predictions as a flat table, saved per run (Phase 2, step 2).

Columns: image_name, x1, y1, x2, y2 (native 1280x720 pixels), score, label
(class id 1-7, see perception.data.classes). Saving them lets eval be re-run
without new inference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from perception.eval.coco import IMG_H, IMG_W

PRED_COLS = ["image_name", "x1", "y1", "x2", "y2", "score", "label"]
MAX_DETS = 100  # COCO standard; no score cutoff


def outputs_to_frame(
    names: list[str],
    outputs: list[dict],
    input_size: tuple[int, int] = (960, 540),
    max_dets: int = MAX_DETS,
) -> pd.DataFrame:
    """torchvision detector outputs (one dict per image: boxes, scores, labels, in the
    model's input pixels) -> prediction rows in native pixels, top `max_dets` per image."""
    sx, sy = IMG_W / input_size[0], IMG_H / input_size[1]
    frames = []
    for name, out in zip(names, outputs, strict=True):
        boxes = out["boxes"].detach().cpu().numpy().astype(np.float64)
        scores = out["scores"].detach().cpu().numpy().astype(np.float64)
        labels = out["labels"].detach().cpu().numpy().astype(np.int64)
        order = np.argsort(-scores, kind="stable")[:max_dets]
        boxes, scores, labels = boxes[order], scores[order], labels[order]
        boxes *= np.array([sx, sy, sx, sy])
        frames.append(pd.DataFrame({
            "image_name": name, "x1": boxes[:, 0], "y1": boxes[:, 1], "x2": boxes[:, 2],
            "y2": boxes[:, 3], "score": scores, "label": labels,
        }))
    if not frames:
        return empty_predictions()
    return pd.concat(frames, ignore_index=True)[PRED_COLS]


def empty_predictions() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object" if c == "image_name" else
                                      ("int64" if c == "label" else "float64")) for c in PRED_COLS})


def save_predictions(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df[PRED_COLS].to_parquet(path, index=False)


def load_predictions(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = set(PRED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"predictions file lacks columns {sorted(missing)}")
    return df[PRED_COLS]
