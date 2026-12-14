"""Batched inference into the predictions table (Phase 2, step 3)."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import torch
from torch.utils.data import DataLoader

from perception.data.dataset import BDDDetection, collate_fn
from perception.eval.coco import IMG_H, IMG_W
from perception.eval.predictions import MAX_DETS, outputs_to_frame


@torch.inference_mode()
def predict(
    model: torch.nn.Module,
    dataset: BDDDetection,
    batch_size: int = 8,
    num_workers: int = 2,
    device: str | torch.device | None = None,
    postprocess: Callable[[list[dict]], list[dict]] | None = None,
    progress: bool = True,
) -> pd.DataFrame:
    """Run `model` over `dataset` (in order) and return prediction rows in native pixels.
    `postprocess` maps raw outputs first (e.g. coco_map.remap_coco_outputs for B0)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval().to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=collate_fn)
    input_size = tuple(dataset.size) if dataset.size is not None else (IMG_W, IMG_H)
    if progress:
        from tqdm.auto import tqdm
        loader = tqdm(loader, desc="predict")
    frames, i = [], 0
    for images, _ in loader:
        outputs = model([img.to(device) for img in images])
        if postprocess is not None:
            outputs = postprocess(outputs)
        names = dataset.names[i:i + len(images)]
        i += len(images)
        frames.append(outputs_to_frame(names, outputs, input_size=input_size, max_dets=MAX_DETS))
    return pd.concat(frames, ignore_index=True)
