"""Repeat-factor sampling (RFS) for rare classes (Phase 3, A2; DECISIONS.md "Rare-class method").

Rule (Gupta et al., LVIS 2019):
  f_c   = share of train images with at least one box of class c
  r_c   = max(1, sqrt(t / f_c))           classes rarer than t get r_c > 1
  r_img = max r_c over the image's classes (1.0 for an image with no target box)
Training draws len(train) images per epoch with weight r_img, with replacement, so the
steps per epoch stay the same as B1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler

from perception.data.classes import CLASSES


def class_image_freq(boxes: pd.DataFrame, names: list[str]) -> pd.Series:
    """f_c per class (index = CLASSES; 0 for a class with no image)."""
    sub = boxes[boxes["image_name"].isin(set(names))]
    n_img = sub.groupby("category")["image_name"].nunique()
    return (n_img.reindex(CLASSES).fillna(0) / len(names)).astype(float)


def class_repeat_factors(freq: pd.Series, t: float) -> pd.Series:
    """r_c = max(1, sqrt(t / f_c)); a class with f_c = 0 gets 1 (it never occurs)."""
    if t <= 0:
        raise ValueError(f"RFS threshold t must be > 0, got {t}")
    f = freq.where(freq > 0)
    return np.maximum(1.0, np.sqrt(t / f)).fillna(1.0)


def image_repeat_factors(boxes: pd.DataFrame, names: list[str], t: float) -> np.ndarray:
    """r_img for each name, in the order of `names`."""
    r_c = class_repeat_factors(class_image_freq(boxes, names), t)
    per_box = boxes[boxes["image_name"].isin(set(names))].assign(
        r=lambda d: d["category"].map(r_c).fillna(1.0))
    r_img = per_box.groupby("image_name")["r"].max()
    return r_img.reindex(names).fillna(1.0).to_numpy(dtype=float)


def rfs_sampler(boxes: pd.DataFrame, names: list[str], t: float, seed: int) -> WeightedRandomSampler:
    """len(names) weighted draws per epoch, with replacement, seeded."""
    weights = torch.as_tensor(image_repeat_factors(boxes, names, t), dtype=torch.double)
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=len(names), replacement=True, generator=gen)
