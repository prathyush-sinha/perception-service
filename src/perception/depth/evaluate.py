"""Depth evaluation (Phase 4, step 5; DECISIONS.md "Step 5 plan").

1. Per-box distance on ground-truth boxes: the same median rule (`box_distances`) on the
   maps of each model, compared with the teacher Large (the 320x180 pseudo-labels).
   Ground-truth boxes keep detection errors out: this scores depth only.
2. Speed of whole pipelines on one GPU at batch 1: D1 (detector + depth head) vs
   detector + separate depth model (Small or Large).

Maps of the models on val are stored in the step 2 shard format, so they are made
with `run_shards` (resumable) and read with `DepthStore`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from torchvision.transforms.functional import pil_to_tensor

from perception.depth.teacher import agreement, box_distances, distance_band, latency

BOX = ["x1", "y1", "x2", "y2"]


def per_box_distances(get_map: Callable[[str], np.ndarray], boxes: pd.DataFrame,
                      img_wh: tuple[int, int] = (1280, 720), col: str = "dist_m") -> pd.DataFrame:
    """`boxes` (native pixels) + one distance column from `get_map(image_name)`."""
    parts = []
    for name, g in boxes.groupby("image_name", sort=False):
        g = g.copy()
        g[col] = box_distances(get_map(name), g[BOX].to_numpy(), img_wh=img_wh)
        parts.append(g)
    return pd.concat(parts) if parts else boxes.assign(**{col: np.nan}).iloc[:0]


def compare_to_reference(df: pd.DataFrame, ref: str, models: list[str],
                         night_col: str = "timeofday") -> pd.DataFrame:
    """Agreement of each model's distance column with `ref`, overall and by group.

    Groups: all, class, distance band (of the reference), and night vs not night.
    Returns rows (model, group_type, group) with n, abs_rel, mae_m, delta_1.25.
    """
    d = df.copy()
    d["band"] = distance_band(d[ref]).astype(str)
    d["night"] = np.where(d[night_col].astype(str) == "night", "night", "day/dawn/dusk")
    rows = []
    for m in models:
        for gtype, key in [("all", None), ("class", "category"), ("band", "band"),
                           ("time", "night")]:
            groups = [("all", d)] if key is None else d.groupby(key, sort=False)
            for gname, g in groups:
                rows.append({"model": m, "group_type": gtype, "group": str(gname),
                             **agreement(g[ref].to_numpy(), g[m].to_numpy())})
    return pd.DataFrame(rows)


def wide_table(cmp: pd.DataFrame, metric: str = "delta_1.25") -> pd.DataFrame:
    """One row per group, one column per model (easy to read side by side)."""
    t = cmp.pivot_table(index=["group_type", "group"], columns="model", values=metric, sort=False)
    n = cmp.drop_duplicates(["group_type", "group"]).set_index(["group_type", "group"])["n"]
    return t.assign(n=n).reset_index()


def d1_predict_fn(model, device: str = "cuda") -> Callable[[list], np.ndarray]:
    """For `run_shards`: list of PIL images -> D1 depth maps [B, 180, 320] (metres)."""
    @torch.inference_mode()
    def predict(images: list) -> np.ndarray:
        x = [pil_to_tensor(im).float().div_(255).to(device) for im in images]
        with torch.autocast("cuda", dtype=torch.float16, enabled=device != "cpu"):
            outs = model(x)
        return torch.stack([o["depth"].float() for o in outs]).cpu().numpy()
    return predict


def pipeline_latency(pipelines: dict[str, Callable[[], object]], n: int = 30,
                     warmup: int = 5) -> pd.DataFrame:
    """p50 / p95 ms and FPS (1000 / p50) per pipeline, one image at a time."""
    rows = {name: latency(fn, n=n, warmup=warmup) for name, fn in pipelines.items()}
    t = pd.DataFrame(rows).T
    t["fps_p50"] = 1000.0 / t["p50_ms"]
    return t


def make_maps(out_dir, names: list[str], images_dir, load_predict: Callable[[], tuple],
              local_path, model_id: str, shard_size: int = 500, batch_size: int = 8,
              num_workers: int = 2):
    """Depth maps of one model for `names`, as resumable shards in `out_dir` (Drive), then
    joined into a local store. `load_predict()` -> (predict(list_of_PIL), cleanup()); it is
    only called if some shards are missing. Returns a DepthStore."""
    from perception.depth.pseudo_labels import (
        LABEL_HW,
        run_shards,
        shard_names,
        shards_todo,
        write_meta,
    )
    from perception.depth.store import DepthStore, build_local_store

    shards = shard_names(names, shard_size)
    write_meta(out_dir, {"model": model_id, "label_hw": list(LABEL_HW), "dtype": "float16",
                         "units": "metres", "shard_size": shard_size, "images": len(names),
                         "image_list": "split names (sorted)"})
    todo = shards_todo(out_dir, shards)
    if todo:
        predict, cleanup = load_predict()
        run_shards(predict, images_dir, out_dir, shards, todo, batch_size=batch_size,
                   num_workers=num_workers)
        cleanup()
    return DepthStore(build_local_store(out_dir, local_path))
