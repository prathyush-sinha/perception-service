"""Depth labels on local disk for training (Phase 4, step 3).

The 24 pseudo-label shards on Drive (step 2) are joined once per Colab session into
one uncompressed `.npy` file on local disk ([N, 180, 320] float16, ~2.7 GB) plus a
names list. Training then reads any image's map by memory-mapping that file, which
is fast for random access from several DataLoader workers.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from perception.depth.pseudo_labels import LABEL_HW

MAX_DEPTH_M = 80.0


def build_local_store(shards_dir: str | Path, out_path: str | Path, workers: int = 4) -> Path:
    """Join `shard_*.npz` from `shards_dir` into `out_path` (.npy) + `<out_path>.names.json`.

    Skips the work if both files exist and match the shards' image count (the names
    file is written last, so a half-built store is rebuilt). Shards are read in
    parallel threads (Drive reads are the slow part).
    """
    shards = sorted(Path(shards_dir).glob("shard_[0-9][0-9][0-9].npz"))
    if not shards:
        raise FileNotFoundError(f"no shard_NNN.npz in {shards_dir}")
    meta = json.loads((Path(shards_dir) / "labels.json").read_text())
    n, hw = int(meta["images"]), tuple(meta["label_hw"])
    out_path = Path(out_path)
    names_path = out_path.with_suffix(".names.json")
    if (out_path.exists() and names_path.exists()
            and len(json.loads(names_path.read_text())) == n):
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names_path.unlink(missing_ok=True)

    def load(p: Path):
        with np.load(p) as z:
            return z["names"].tolist(), z["depth"]

    arr = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(n, *hw))
    names: list[str] = []
    with ThreadPoolExecutor(workers) as ex:
        for shard_names_, depth in ex.map(load, shards):      # keeps shard order
            arr[len(names):len(names) + len(shard_names_)] = depth
            names += shard_names_
    if len(names) != n:
        raise ValueError(f"shards hold {len(names)} images, labels.json says {n}")
    arr.flush()
    del arr
    names_path.write_text(json.dumps(names))
    return out_path


class DepthStore:
    """name -> teacher depth map (float32 [H, W], metres). Opens the file lazily, so the
    object can be pickled into DataLoader workers before first use."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        names = json.loads(self.path.with_suffix(".names.json").read_text())
        self.index = {n: i for i, n in enumerate(names)}
        self._arr = None

    def __contains__(self, name: str) -> bool:
        return name in self.index

    def __getstate__(self):
        return {"path": self.path, "index": self.index, "_arr": None}

    def get(self, name: str) -> np.ndarray:
        if self._arr is None:
            self._arr = np.load(self.path, mmap_mode="r")
        return np.asarray(self._arr[self.index[name]], dtype=np.float32)

    @property
    def hw(self) -> tuple[int, int]:
        if self._arr is None:
            self._arr = np.load(self.path, mmap_mode="r")
        return tuple(self._arr.shape[1:])


def write_store_for_tests(path: str | Path, maps: dict[str, np.ndarray]) -> Path:
    """Small helper: write a store from {name: map} (used by tests and smoke checks)."""
    path = Path(path)
    names = list(maps)
    np.save(path, np.stack([maps[n] for n in names]).astype(np.float16))
    path.with_suffix(".names.json").write_text(json.dumps(names))
    return path


__all__ = ["LABEL_HW", "MAX_DEPTH_M", "DepthStore", "build_local_store", "write_store_for_tests"]
