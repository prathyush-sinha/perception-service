"""Failure gallery: crops of the worst errors per type (Phase 2, step 6)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

PRED_COLOR, GT_COLOR = (230, 50, 50), (40, 200, 80)


def _crop_box(boxes: list[tuple[float, float, float, float]], w: int, h: int, pad: float = 1.0,
              min_side: int = 160):
    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    side = max(side, min_side)
    return (int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
            int(min(w, cx + side / 2)), int(min(h, cy + side / 2)))


def error_crop(images_dir: str | Path, det: pd.Series, gt: pd.DataFrame | None,
               size: int = 256, box_color=PRED_COLOR) -> Image.Image:
    """One crop around a detection (red) and the GT box it was compared with (green)."""
    img = Image.open(Path(images_dir) / f"{det['image_name']}.jpg").convert("RGB")
    pb = (det["x1"], det["y1"], det["x2"], det["y2"])
    boxes = [pb]
    gb = None
    if gt is not None and det.get("gt_index", -1) in gt.index:
        g = gt.loc[det["gt_index"]]
        gb = (g["x1"], g["y1"], g["x2"], g["y2"])
        boxes.append(gb)
    draw = ImageDraw.Draw(img)
    if gb is not None:
        draw.rectangle(gb, outline=GT_COLOR, width=3)
    draw.rectangle(pb, outline=box_color, width=3)
    crop = img.crop(_crop_box(boxes, *img.size))
    crop.thumbnail((size, size))
    return crop


def gallery_figure(images_dir: str | Path, dets: pd.DataFrame, gt: pd.DataFrame | None,
                   title: str, n: int = 12, cols: int = 4, box_color=PRED_COLOR,
                   legend: str = "red = prediction, green = ground truth"):
    """Grid of the `n` highest-score detections in `dets`, captioned with class, score, GT."""
    import matplotlib.pyplot as plt

    top = dets.sort_values("score", ascending=False).head(n)
    rows = max(1, -(-len(top) // cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, d) in zip(axes.flat, top.iterrows()):
        ax.imshow(error_crop(images_dir, d, gt, box_color=box_color))
        cap = f"{d['class']} {d['score']:.2f}"
        if gt is not None and d.get("gt_index", -1) in gt.index:
            cap += f" | GT {gt.loc[d['gt_index'], 'category']} IoU {d['iou']:.2f}"
        ax.set_title(cap, fontsize=8)
    fig.suptitle(f"{title}  ({legend})", fontsize=10)
    fig.tight_layout()
    return fig


def missed_figure(images_dir: str | Path, missed: pd.DataFrame, title: str, n: int = 12,
                  cols: int = 4):
    """Grid of missed GT boxes (largest first: the least excusable misses)."""
    m = missed.assign(score=(missed["x2"] - missed["x1"]) * (missed["y2"] - missed["y1"]),
                      **{"class": missed["category"]}, gt_index=-1, iou=0.0)
    m[["x1", "y1", "x2", "y2"]] = m[["x1", "y1", "x2", "y2"]].astype(float)
    fig = gallery_figure(images_dir, m, None, title, n=n, cols=cols, box_color=GT_COLOR,
                         legend="green = missed ground truth")
    for ax, (_, d) in zip(fig.axes, m.sort_values("score", ascending=False).head(n).iterrows()):
        ax.set_title(f"missed {d['category']} ({int(d['score'])} px²)", fontsize=8)
    return fig
