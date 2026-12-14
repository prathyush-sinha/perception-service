"""Depth pseudo-labels (Phase 4, step 2): teacher depth maps for every image, in shards.

The teacher (Depth Anything V2 metric outdoor Large) runs once over the 23,157
images of `images_subset.zip`. Maps are stored at 320x180 (the FPN stride-4 size
at 1280x720), float16, raw metres (0-80):

    <out_dir>/labels.json          what made the labels (model, size, shard size, image count)
    <out_dir>/shard_000.npz        names [N] (str), depth [N, 180, 320] (float16)
    ...

Shard k holds images k*shard_size ... (k+1)*shard_size - 1 of the sorted image list.
A shard is written to a temp file and renamed, so a half-written shard never counts
as done; a re-run skips every valid shard. `session` / `n_sessions` split the shards
over parallel Colab sessions (session 0 takes even shards, 1 odd, ...).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset

LABEL_HW = (180, 320)        # (H, W): 1/4 of 1280x720
SHARD_SIZE = 1000


def shard_names(names: Sequence[str], shard_size: int = SHARD_SIZE) -> list[list[str]]:
    names = list(names)
    return [names[k:k + shard_size] for k in range(0, len(names), shard_size)]


def shard_path(out_dir: str | Path, k: int) -> Path:
    return Path(out_dir) / f"shard_{k:03d}.npz"


def write_meta(out_dir: str | Path, meta: dict) -> None:
    """Write labels.json once; refuse to mix labels made with different settings."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / "labels.json"
    if f.exists():
        old = json.loads(f.read_text())
        diff = {k: (old.get(k), v) for k, v in meta.items() if old.get(k) != v}
        if diff:
            raise ValueError(f"{f} was made with other settings (old, new): {diff}. "
                             "Use a new out_dir or delete the old labels.")
        return
    f.write_text(json.dumps(meta, indent=1) + "\n")


def shard_ok(path: str | Path, expected: Sequence[str], hw: tuple[int, int] = LABEL_HW) -> bool:
    """True if the shard exists, lists exactly `expected` and has finite maps of size hw."""
    path = Path(path)
    if not path.exists():
        return False
    try:
        with np.load(path) as z:
            names, depth = z["names"].tolist(), z["depth"]
            return (names == list(expected) and depth.shape == (len(expected), *hw)
                    and depth.dtype == np.float16 and bool(np.isfinite(depth).all()))
    except Exception:  # noqa: BLE001 (any unreadable shard means: redo it)
        return False


def shards_todo(out_dir: str | Path, shards: list[list[str]], session: int | None = None,
                n_sessions: int = 1, hw: tuple[int, int] = LABEL_HW) -> list[int]:
    """Shard indexes this session still has to make."""
    ks = [k for k in range(len(shards)) if session is None or k % n_sessions == session]
    return [k for k in ks if not shard_ok(shard_path(out_dir, k), shards[k], hw)]


def save_shard(out_dir: str | Path, k: int, names: Sequence[str], depth: np.ndarray) -> Path:
    """Write the shard to a temp file, then rename (atomic on the same disk)."""
    final = shard_path(out_dir, k)
    tmp = final.with_name(final.stem + ".tmp.npz")
    np.savez(tmp, names=np.asarray(list(names)), depth=depth.astype(np.float16))
    os.replace(tmp, final)
    return final


class _ImageFiles(Dataset):
    def __init__(self, images_dir: str | Path, names: Sequence[str]):
        self.dir, self.names = Path(images_dir), list(names)

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        return Image.open(self.dir / f"{self.names[i]}.jpg").convert("RGB")


def make_shard(predict: Callable[[list], np.ndarray], images_dir: str | Path, names: Sequence[str],
               batch_size: int = 8, num_workers: int = 2) -> np.ndarray:
    """Depth maps [N, H, W] for `names`. `predict(list_of_PIL) -> [B, H, W]`.
    Images are decoded in `num_workers` background processes while the GPU runs."""
    loader = DataLoader(_ImageFiles(images_dir, names), batch_size=batch_size,
                        num_workers=num_workers, collate_fn=list)
    return np.concatenate([predict(batch) for batch in loader]).astype(np.float16)


def run_shards(predict: Callable[[list], np.ndarray], images_dir: str | Path, out_dir: str | Path,
               shards: list[list[str]], todo: list[int], batch_size: int = 8, num_workers: int = 2,
               log: Callable[[str], None] = print) -> list[int]:
    """Make and save every shard in `todo`; returns the shards written."""
    done, t_start = [], time.perf_counter()
    for j, k in enumerate(todo, start=1):
        t0 = time.perf_counter()
        depth = make_shard(predict, images_dir, shards[k], batch_size, num_workers)
        save_shard(out_dir, k, shards[k], depth)
        done.append(k)
        per = (time.perf_counter() - t_start) / j
        log(f"shard {k:03d}: {len(shards[k])} images in {time.perf_counter() - t0:.0f} s | "
            f"{j}/{len(todo)} done, ~{per * (len(todo) - j) / 60:.0f} min left")
    return done


def shard_stats(path: str | Path, cap_m: float = 76.0) -> dict:
    """Quick numbers for one shard: mean / median depth and the share of pixels near the cap."""
    with np.load(path) as z:
        d = z["depth"].astype(np.float32)
    return {"images": int(d.shape[0]), "mean_m": float(d.mean()), "median_m": float(np.median(d)),
            "share_px_at_cap": float((d >= cap_m).mean())}
