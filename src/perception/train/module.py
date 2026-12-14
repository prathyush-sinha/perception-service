"""LightningModule around torchvision Faster R-CNN (Phase 2, step 4).

Training: sum of torchvision's 4 detection losses. Validation: predictions
on the val set, scored by our own eval harness (pycocotools) at the end of
each epoch; `val/mAP` picks best.ckpt.
"""

from __future__ import annotations

import math

import lightning as L
import pandas as pd
import torch

from perception.data.classes import NUM_CLASSES_WITH_BG
from perception.eval.metrics import evaluate
from perception.eval.predictions import outputs_to_frame
from perception.models.detector import build_detector

LOGGED_VAL_KEYS = ["mAP", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large", "AR100"]


def lr_lambda(step: int, steps_per_epoch: int, warmup_iters: int, warmup_factor: float,
              lr_steps: list[int], gamma: float) -> float:
    """Linear warmup over `warmup_iters` steps, then x`gamma` at each epoch in `lr_steps`."""
    warm = 1.0
    if step < warmup_iters:
        alpha = step / max(1, warmup_iters)
        warm = warmup_factor * (1 - alpha) + alpha
    epoch = step // max(1, steps_per_epoch)
    return warm * gamma ** sum(epoch >= s for s in lr_steps)


class DetectorModule(L.LightningModule):
    def __init__(self, model_cfg: dict, train_cfg: dict, input_size: tuple[int, int]):
        super().__init__()
        self.save_hyperparameters(logger=False)  # run.py logs the full Hydra config instead
        self.model = build_detector(
            num_classes=NUM_CLASSES_WITH_BG, pretrained=model_cfg["pretrained"],
            input_size=tuple(input_size),
            trainable_backbone_layers=model_cfg["trainable_backbone_layers"],
            box_loss=model_cfg.get("box_loss", "smooth_l1"),
            box_loss_weight=model_cfg.get("box_loss_weight", 10.0),
            depth=model_cfg.get("depth"),
        )
        self.train_cfg = train_cfg
        self.input_size = tuple(input_size)
        self._val_frames: list[pd.DataFrame] = []
        self._val_depth = {"abs_rel": 0.0, "delta1": 0.0, "n": 0.0}

    def forward(self, images):
        return self.model(images)

    def training_step(self, batch, batch_idx):
        images, targets = batch
        losses = self.model(list(images), list(targets))
        loss = sum(losses.values())
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"non-finite loss at step {self.global_step}: {losses}")
        bs = len(images)
        self.log("train/loss", loss, prog_bar=True, batch_size=bs)
        for k, v in losses.items():
            self.log(f"train/{k}", v, batch_size=bs)
        return loss

    def on_validation_epoch_start(self) -> None:
        self._val_frames = []
        self._val_depth = {"abs_rel": 0.0, "delta1": 0.0, "n": 0.0}

    def validation_step(self, batch, batch_idx):
        images, targets = batch
        outputs = self.model(list(images))
        names = self.trainer.datamodule.val_ds.names
        batch_names = [names[int(t["image_id"])] for t in targets]
        self._val_frames.append(outputs_to_frame(batch_names, outputs, input_size=self.input_size))
        if outputs and "depth" in outputs[0] and "depth" in targets[0]:   # Phase 4 depth head
            from perception.models.depth_head import depth_metric_sums

            pred = torch.stack([o["depth"] for o in outputs])
            target = torch.stack([t["depth"][0] for t in targets]).to(pred.device)
            if pred.shape[-2:] != target.shape[-2:]:
                pred = torch.nn.functional.interpolate(pred[:, None], size=target.shape[-2:],
                                                       mode="bilinear", align_corners=False)[:, 0]
            for k, v in depth_metric_sums(pred, target).items():
                self._val_depth[k] += v

    def on_validation_epoch_end(self) -> None:
        if self.trainer.sanity_checking or not self._val_frames:
            return
        dm = self.trainer.datamodule
        preds = pd.concat(self._val_frames, ignore_index=True)
        m = evaluate(dm.val_gt, preds, dm.val_ds.names)
        for k in LOGGED_VAL_KEYS:
            self.log(f"val/{k}", 0.0 if math.isnan(m[k]) else m[k], prog_bar=k == "mAP")
        for k, v in m.items():
            if k.startswith("AP"):
                self.log(f"val/{k}", 0.0 if math.isnan(v) else v)
        n = self._val_depth["n"]
        if n:  # pixel-level agreement with the teacher on val
            self.log("val/depth_abs_rel", self._val_depth["abs_rel"] / n)
            self.log("val/depth_delta1", self._val_depth["delta1"] / n)
        self._val_frames = []

    def configure_optimizers(self):
        c = self.train_cfg
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.SGD(params, lr=c["lr"], momentum=c["momentum"],
                              weight_decay=c["weight_decay"])
        steps_per_epoch = max(1, self.trainer.estimated_stepping_batches // c["epochs"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(
            s, steps_per_epoch, c["warmup_iters"], c["warmup_factor"], list(c["lr_steps"]),
            c["lr_gamma"]))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
