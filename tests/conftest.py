"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

CATS = ["car", "truck", "bus", "person", "rider", "bike", "motor", "traffic sign"]


@pytest.fixture
def fake_project(tmp_path):
    """Manifest (partitioned Parquet), splits, 10 images, like the real Drive layout."""
    names = [f"img{i}" for i in range(10)]
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    rng = np.random.default_rng(0)
    for n in names:
        Image.fromarray(rng.integers(0, 255, (72, 128, 3), dtype=np.uint8)).save(img_dir / f"{n}.jpg")
    man = tmp_path / "manifest"
    man.mkdir()
    pd.DataFrame({"image_name": names, "split": "train", "timeofday": ["daytime", "night"] * 5,
                  "weather": "clear"}).to_parquet(man / "images", partition_cols=["split"])
    rows = []
    for n in names:
        for k in range(4):
            x, y = rng.uniform(0, 90), rng.uniform(0, 40)
            rows.append((n, "train", k, CATS[k], x, y, x + 30, y + 25, bool(k % 2), False))
    pd.DataFrame(rows, columns=["image_name", "split", "object_id", "category", "x1", "y1", "x2",
                                "y2", "occluded", "is_degenerate"]).to_parquet(
        man / "objects", partition_cols=["split"])
    splits = tmp_path / "splits.parquet"
    pd.DataFrame({"image_name": names, "split": ["train"] * 7 + ["val"] * 3}).to_parquet(splits)
    return tmp_path, splits, man, img_dir
