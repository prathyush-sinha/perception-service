"""DVC stage `make_splits` (Phase 1, step 6): manifest -> splits + hard-case set.

Run by `dvc repro` (see dvc.yaml); reads everything from params.yaml.
    python -m perception.data.make_splits            # uses ./params.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from perception.data.hard_cases import (
    make_hard_cases,
    per_image_box_stats,
    small_object_p90,
    tag_summary,
)
from perception.data.splits import make_splits

IMAGE_COLS = ["image_name", "split", "weather", "scene", "timeofday", "n_rider", "in_subset_20k"]
OBJECT_COLS = ["image_name", "size_bucket", "occluded", "is_degenerate"]


def main(params_path: str = "params.yaml") -> dict:
    params = yaml.safe_load(Path(params_path).read_text())
    seed = params["seed"]
    manifest = Path(params["manifest_dir"])
    out_cfg = params["outputs"]

    images = pd.read_parquet(manifest / "images", columns=IMAGE_COLS)
    objects = pd.read_parquet(manifest / "objects", columns=OBJECT_COLS)
    images["split"] = images["split"].astype(str)

    splits = make_splits(images, val_size=params["splits"]["val_size"], seed=seed)
    hard = make_hard_cases(images, objects, splits, params["hard_cases"], seed=seed)

    for key, df in [("splits", splits), ("hard_cases", hard)]:
        path = Path(out_cfg[key])
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)

    tags = tag_summary(hard, images, objects, splits, params["hard_cases"])
    summary = {
        "splits": splits["split"].value_counts().reindex(["train", "val", "test"]).to_dict(),
        "hard_cases": {"images": len(hard),
                       "from_test": int((hard["source"] == "test").sum()),
                       "per_tag": {r.tag: {"pool": r.pool, "selected": r.selected}
                                   for r in tags.itertuples()}},
        "small_objects_p90_subset": small_object_p90(images, per_image_box_stats(objects)),
        "min_small_objects_used": params["hard_cases"]["min_small_objects"],
    }
    Path(out_cfg["summary"]).parent.mkdir(parents=True, exist_ok=True)
    Path(out_cfg["summary"]).write_text(json.dumps(summary, indent=2, default=int) + "\n")
    print(json.dumps(summary, indent=2, default=int))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    main(ap.parse_args().params)
