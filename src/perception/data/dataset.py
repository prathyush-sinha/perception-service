"""PyTorch Dataset for BDD100K detection (Phase 2, step 1).

Reads images from a flat folder (`<images_dir>/<image_name>.jpg`, the
unzipped `images_subset.zip`) and boxes from the step 3 manifest. Keeps the
7 target classes, drops degenerate boxes, resizes to 960x540 (DECISIONS.md
"Input size") and returns torchvision detection targets:

    image  float tensor [3, H, W] in [0, 1]
    target {"boxes": float [N, 4] xyxy pixels, "labels": int64 [N], "image_id": int64}

Images with no target-class boxes are kept with empty targets
(torchvision detectors accept them as pure background).

Note for the model: torchvision's Faster R-CNN resizes again internally
(min_size=800 by default). Build it with min_size=540, max_size=960 so the
input stays at the agreed size.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

from perception.data.classes import CLASS_TO_ID

DEFAULT_SIZE = (960, 540)  # (width, height)
BOX_COLS = ["image_name", "category", "x1", "y1", "x2", "y2", "is_degenerate"]


def load_split_names(splits_path: str | Path, split: str) -> list[str]:
    """Image names of one split ("train", "val" or "test") from splits.parquet."""
    splits = pd.read_parquet(splits_path, columns=["image_name", "split"])
    names = splits.loc[splits["split"].astype(str) == split, "image_name"]
    if names.empty:
        raise ValueError(f"no images for split {split!r} in {splits_path}")
    return sorted(names)


def load_hard_case_names(hard_cases_path: str | Path, tag: str | None = None) -> list[str]:
    """Hard-case image names, optionally only those with one tag (e.g. "night")."""
    hard = pd.read_parquet(hard_cases_path)
    if tag is not None:
        hard = hard[hard[tag]]
    return sorted(hard["image_name"])


def load_boxes(manifest_dir: str | Path, names: list[str] | None = None) -> pd.DataFrame:
    """Target-class, non-degenerate boxes from the manifest's `objects` table."""
    objects = pd.read_parquet(Path(manifest_dir) / "objects", columns=BOX_COLS)
    return filter_boxes(objects, names)


def filter_boxes(objects: pd.DataFrame, names: list[str] | None = None) -> pd.DataFrame:
    """Keep target classes and non-degenerate boxes. Safe to call twice: an already
    filtered frame (no `is_degenerate` column) is just re-filtered on class and names."""
    keep = objects["category"].astype(str).isin(CLASS_TO_ID)
    if "is_degenerate" in objects.columns:
        keep &= ~objects["is_degenerate"].astype(bool)
    if names is not None:
        keep &= objects["image_name"].isin(set(names))
    out = objects.loc[keep, ["image_name", "category", "x1", "y1", "x2", "y2"]].copy()
    out["category"] = out["category"].astype(str)
    return out


class BDDDetection(Dataset):
    """Detection dataset over a fixed list of image names."""

    def __init__(
        self,
        images_dir: str | Path,
        names: list[str],
        boxes: pd.DataFrame,
        size: tuple[int, int] | None = DEFAULT_SIZE,
        hflip_prob: float = 0.0,
        depth_store=None,
    ):
        """`hflip_prob` > 0 only for training. Flips use torch's RNG, which
        DataLoader seeds per worker, so workers don't repeat each other.
        `depth_store` (Phase 4, a `perception.depth.store.DepthStore`) adds the teacher
        depth map as `target["depth"]` (float [1, 180, 320], metres), flipped with the image."""
        self.images_dir = Path(images_dir)
        self.names = list(names)
        self.size = size
        self.hflip_prob = hflip_prob
        self.depth_store = depth_store

        boxes = filter_boxes(boxes, self.names)
        self._boxes: dict[str, np.ndarray] = {}
        self._labels: dict[str, np.ndarray] = {}
        for name, g in boxes.groupby("image_name", sort=False):
            self._boxes[name] = g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
            self._labels[name] = g["category"].map(CLASS_TO_ID).to_numpy(np.int64)

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int):
        name = self.names[idx]
        img = Image.open(self.images_dir / f"{name}.jpg").convert("RGB")
        w0, h0 = img.size
        boxes = self._boxes.get(name, np.zeros((0, 4), np.float32)).copy()
        labels = self._labels.get(name, np.zeros((0,), np.int64)).copy()

        if self.size is not None and (w0, h0) != tuple(self.size):
            w, h = self.size
            img = img.resize((w, h), Image.BILINEAR)
            boxes *= np.array([w / w0, h / h0, w / w0, h / h0], np.float32)
        w, h = img.size

        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, labels = boxes[valid], labels[valid]

        image = pil_to_tensor(img).float().div_(255.0)
        depth = None
        if self.depth_store is not None:
            depth = torch.from_numpy(self.depth_store.get(name)).unsqueeze(0)
        if self.hflip_prob > 0 and torch.rand(()).item() < self.hflip_prob:
            image = image.flip(-1)
            boxes = boxes.copy()
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            if depth is not None:
                depth = depth.flip(-1)

        target = {
            "boxes": torch.from_numpy(boxes).reshape(-1, 4),
            "labels": torch.from_numpy(labels),
            "image_id": torch.tensor(idx, dtype=torch.int64),
        }
        if depth is not None:
            target["depth"] = depth
        return image, target


def collate_fn(batch):
    """Detection batches are lists: images differ in box count."""
    return tuple(zip(*batch))
