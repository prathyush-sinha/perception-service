"""Train/val/test splits for the 20k subset (Phase 1, step 6).

Agreed scheme (option A):
- test  = subset images from BDD100K's official val split (keeps test comparable to BDD val)
- val   = a stratified sample of `val_size` subset images from BDD100K's official train split
- train = the remaining subset images from BDD100K's official train split

Stratification key: timeofday x weather x has_rider. Allocation per stratum uses the
largest-remainder method, so the val size is exact and every stratum gets its fair share.
Pure pandas/numpy: runs the same on the laptop and on Colab.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STRATA = ["timeofday", "weather", "has_rider"]
SPLIT_NAMES = ["train", "val", "test"]


class SplitError(Exception):
    """Raised when the splits break an invariant (overlap, wrong source, wrong size)."""


def add_strata(images: pd.DataFrame) -> pd.DataFrame:
    out = images.copy()
    out["has_rider"] = out["n_rider"].fillna(0).astype(int) > 0
    out["stratum"] = (out["timeofday"].astype(str) + "|" + out["weather"].astype(str)
                      + "|rider=" + out["has_rider"].map({True: "1", False: "0"}))
    return out


def _allocate(sizes: pd.Series, total: int) -> pd.Series:
    """Split `total` across strata in proportion to `sizes` (largest-remainder, exact sum)."""
    quota = sizes / sizes.sum() * total
    base = np.floor(quota).astype(int)
    short = total - int(base.sum())
    # Ties broken by stratum name so the result never depends on row order.
    order = (quota - base).rename("rem").to_frame().assign(key=quota.index)
    order = order.sort_values(["rem", "key"], ascending=[False, True]).index[:short]
    base.loc[order] += 1
    return base


def make_splits(images: pd.DataFrame, val_size: int, seed: int = 42) -> pd.DataFrame:
    """Return one row per subset image: image_name, bdd_split, split, stratum."""
    sub = add_strata(images[images["in_subset_20k"].astype(bool)])
    sub["bdd_split"] = sub["split"].astype(str)
    pool = sub[sub["bdd_split"] == "train"].sort_values("image_name")
    if val_size > len(pool):
        raise SplitError(f"val_size {val_size:,} > {len(pool):,} subset images from BDD train")

    rng = np.random.default_rng(seed)
    per_stratum = _allocate(pool.groupby("stratum").size(), val_size)
    val_names = []
    for stratum, k in per_stratum.items():
        names = pool.loc[pool["stratum"] == stratum, "image_name"].to_numpy()
        if k:
            val_names.extend(rng.choice(names, size=k, replace=False))

    out = sub[["image_name", "bdd_split", "stratum"]].copy()
    out["split"] = np.where(out["bdd_split"] == "val", "test", "train")
    out.loc[out["image_name"].isin(val_names), "split"] = "val"
    out = out.sort_values("image_name").reset_index(drop=True)
    check_splits(out, n_subset=len(sub), val_size=val_size)
    return out[["image_name", "bdd_split", "split", "stratum"]]


def check_splits(splits: pd.DataFrame, n_subset: int, val_size: int) -> None:
    """Leakage and sanity checks. Raises SplitError listing every problem."""
    problems = []
    if splits["image_name"].duplicated().any():
        problems.append("an image is in more than one split")
    if len(splits) != n_subset:
        problems.append(f"{len(splits):,} images in splits, expected {n_subset:,}")
    if set(splits["split"]) - set(SPLIT_NAMES):
        problems.append(f"unknown split names: {set(splits['split']) - set(SPLIT_NAMES)}")
    if (splits.loc[splits["split"] == "test", "bdd_split"] != "val").any():
        problems.append("test has images from BDD train")
    if (splits.loc[splits["split"] != "test", "bdd_split"] != "train").any():
        problems.append("train/val has images from BDD val")
    if (splits["split"] == "val").sum() != val_size:
        problems.append(f"val has {(splits['split'] == 'val').sum():,} images, expected {val_size:,}")
    if problems:
        raise SplitError("; ".join(problems))


def strata_table(splits: pd.DataFrame) -> pd.DataFrame:
    """Share of each stratum per split (to eyeball that val mirrors train)."""
    t = pd.crosstab(splits["stratum"], splits["split"], normalize="columns")
    return t.reindex(columns=[c for c in SPLIT_NAMES if c in t.columns])
