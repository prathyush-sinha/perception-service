"""Train/val data for Lightning (Phase 2, step 4)."""

from __future__ import annotations

import lightning as L
import numpy as np
from perception.data.dataset import BDDDetection, collate_fn, load_boxes, load_split_names
from perception.eval.coco import load_eval_boxes
from torch.utils.data import DataLoader


def _limit(names: list[str], n: int | None, seed: int) -> list[str]:
    if n is None or n >= len(names):
        return names
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(names, size=n, replace=False).tolist())


class BDDDataModule(L.LightningDataModule):
    def __init__(self, cfg_data, paths, seed: int = 42):
        super().__init__()
        self.cfg, self.paths, self.seed = cfg_data, paths, seed
        self.train_ds = self.val_ds = None
        self.val_gt = None  # native-pixel GT with `occluded`, for the eval harness

    def setup(self, stage: str | None = None) -> None:
        if self.train_ds is not None:
            return
        train_names = _limit(load_split_names(self.paths.splits, "train"), self.cfg.train_limit,
                             self.seed)
        val_names = _limit(load_split_names(self.paths.splits, "val"), self.cfg.val_limit,
                           self.seed)
        boxes = load_boxes(self.paths.manifest, train_names + val_names)
        size = tuple(self.cfg.input_size)
        self.train_ds = BDDDetection(self.paths.images_dir, train_names, boxes, size=size,
                                     hflip_prob=self.cfg.hflip_prob)
        self.val_ds = BDDDetection(self.paths.images_dir, val_names, boxes, size=size)
        self.val_gt = load_eval_boxes(self.paths.manifest, val_names)

    def _loader(self, ds, shuffle: bool) -> DataLoader:
        return DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=shuffle,
                          num_workers=self.cfg.num_workers, collate_fn=collate_fn,
                          persistent_workers=self.cfg.num_workers > 0, pin_memory=True)

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_ds, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_ds, shuffle=False)
