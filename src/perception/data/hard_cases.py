"""Hard-case evaluation set (Phase 1, step 6). Eval only: never used for training.

Pool = every manifest image that is NOT in our train or val split, i.e. the test split plus the
60k images outside the 20k subset. The extra pool is what gives enough fog and tunnel images.

Each rule ("tag") picks candidates from the pool; at most `cap_per_tag` are sampled per tag
(fixed seed), and the union is the hard-case set. Every selected image carries a boolean
column for every tag it matches, so counts per tag can exceed the cap (overlaps).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TAGS = ["night", "rainy", "snowy", "foggy", "tunnel", "rider", "many_small", "heavy_occlusion"]

DEFAULT_PARAMS = {
    "cap_per_tag": 500,
    "min_small_objects": 20,     # placeholder; freeze to the subset's p90 after the first run
    "min_occluded_share": 0.7,   # share of boxes with occluded=true ...
    "min_boxes_for_occlusion": 5,  # ... counted only on images with at least this many boxes
}


def per_image_box_stats(objects: pd.DataFrame) -> pd.DataFrame:
    """Small-box count and occlusion share per image, on non-degenerate boxes only."""
    clean = objects.loc[~objects["is_degenerate"].astype(bool),
                        ["image_name", "size_bucket", "occluded"]]
    occ = clean["occluded"].astype("boolean")
    stats = pd.DataFrame({
        "image_name": clean["image_name"],
        "is_small": clean["size_bucket"] == "small",
        "occ_known": occ.notna(),
        "occ_true": occ.fillna(False).astype(bool),
    }).groupby("image_name").sum()
    stats["n_small"] = stats.pop("is_small").astype(int)
    stats["n_occ_known"] = stats.pop("occ_known").astype(int)
    stats["occluded_share"] = (stats.pop("occ_true") / stats["n_occ_known"].where(
        stats["n_occ_known"] > 0)).fillna(0.0)
    return stats.reset_index()


def tag_images(images: pd.DataFrame, box_stats: pd.DataFrame, params: dict) -> pd.DataFrame:
    p = {**DEFAULT_PARAMS, **params}
    df = images[["image_name", "split", "weather", "scene", "timeofday", "n_rider",
                 "in_subset_20k"]].merge(box_stats, on="image_name", how="left")
    df[["n_small", "n_occ_known"]] = df[["n_small", "n_occ_known"]].fillna(0).astype(int)
    df["occluded_share"] = df["occluded_share"].fillna(0.0)
    df["night"] = df["timeofday"] == "night"
    for w in ["rainy", "snowy", "foggy"]:
        df[w] = df["weather"] == w
    df["tunnel"] = df["scene"] == "tunnel"
    df["rider"] = df["n_rider"].fillna(0) > 0
    df["many_small"] = df["n_small"] >= p["min_small_objects"]
    df["heavy_occlusion"] = ((df["n_occ_known"] >= p["min_boxes_for_occlusion"])
                             & (df["occluded_share"] >= p["min_occluded_share"]))
    return df


def small_object_p90(images: pd.DataFrame, box_stats: pd.DataFrame) -> float:
    """p90 of small boxes per image over the 20k subset (the agreed basis for min_small_objects)."""
    sub = images.loc[images["in_subset_20k"].astype(bool), ["image_name"]]
    n = sub.merge(box_stats, on="image_name", how="left")["n_small"].fillna(0)
    return float(n.quantile(0.9))


def make_hard_cases(images: pd.DataFrame, objects: pd.DataFrame, splits: pd.DataFrame,
                    params: dict, seed: int = 42) -> pd.DataFrame:
    """Return one row per hard-case image: image_name, source, one bool column per tag, n_tags."""
    p = {**DEFAULT_PARAMS, **params}
    tagged = tag_images(images, per_image_box_stats(objects), p)
    used = set(splits.loc[splits["split"].isin(["train", "val"]), "image_name"])
    test = set(splits.loc[splits["split"] == "test", "image_name"])
    pool = tagged[~tagged["image_name"].isin(used)].sort_values("image_name")

    rng = np.random.default_rng(seed)
    chosen = set()
    for tag in TAGS:  # fixed order + fixed seed = reproducible
        names = pool.loc[pool[tag], "image_name"].to_numpy()
        if len(names) > p["cap_per_tag"]:
            names = rng.choice(names, size=p["cap_per_tag"], replace=False)
        chosen.update(names)

    out = pool[pool["image_name"].isin(chosen)].copy()
    out["source"] = np.where(out["image_name"].isin(test), "test", "outside_subset")
    out["n_tags"] = out[TAGS].sum(axis=1)
    out = out[["image_name", "source", *TAGS, "n_tags"]].reset_index(drop=True)

    if out["image_name"].isin(used).any():  # leakage guard
        raise AssertionError("hard-case set overlaps train/val")
    return out


def tag_summary(hard: pd.DataFrame, images: pd.DataFrame, objects: pd.DataFrame,
                splits: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Per tag: candidates in the pool vs selected (and how many came from test)."""
    tagged = tag_images(images, per_image_box_stats(objects), params)
    used = set(splits.loc[splits["split"].isin(["train", "val"]), "image_name"])
    pool = tagged[~tagged["image_name"].isin(used)]
    rows = []
    for tag in TAGS:
        sel = hard[hard[tag]]
        rows.append({"tag": tag, "pool": int(pool[tag].sum()), "selected": len(sel),
                     "from_test": int((sel["source"] == "test").sum())})
    return pd.DataFrame(rows)
