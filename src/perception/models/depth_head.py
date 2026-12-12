"""Depth head on the detector's FPN (Phase 4, step 3; DECISIONS.md "Depth head design").

The detector already computes FPN features P2-P5 (keys "0".."3", 256 channels,
strides 4-32). The head:

    each level: 3x3 conv 256 -> 128, GroupNorm, ReLU, upsample to P2 size
    sum the 4 levels, then 2 x (3x3 conv 128, GroupNorm, ReLU), then 1x1 conv -> 1 channel

and predicts log(depth in metres) at stride 4 (320x180 for a 1280x720 image, the
size of the teacher labels). Training loss: SILog (scale-invariant log loss, lambda
0.85) against the teacher map; values >= 80 m count as 80 m ("80+ m").

`add_depth_head(model, ...)` turns a torchvision Faster R-CNN into a
`DepthFasterRCNN`: same weights and names (backbone.*, rpn.*, roi_heads.*) plus
`depth_head.*`. In training mode it returns the detection losses plus
`loss_depth`; in eval mode each output dict also has `depth` (metres, [180, 320]).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.detection import FasterRCNN

from perception.depth.pseudo_labels import LABEL_HW
from perception.depth.teacher import box_distances

MAX_DEPTH_M = 80.0
MIN_DEPTH_M = 0.5
FPN_LEVELS = ("0", "1", "2", "3")     # P2..P5
STRIDE = 4                            # of level "0"


def _conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(32, cout), nn.ReLU(inplace=True))


class DepthHead(nn.Module):
    def __init__(self, in_channels: int = 256, mid_channels: int = 128,
                 levels: tuple[str, ...] = FPN_LEVELS, init_depth_m: float = 20.0):
        super().__init__()
        self.levels = tuple(levels)
        self.lateral = nn.ModuleDict({lvl: _conv(in_channels, mid_channels) for lvl in self.levels})
        self.fuse = nn.Sequential(_conv(mid_channels, mid_channels), _conv(mid_channels, mid_channels))
        self.out = nn.Conv2d(mid_channels, 1, 1)
        nn.init.normal_(self.out.weight, std=1e-3)
        nn.init.constant_(self.out.bias, math.log(init_depth_m))   # start near a typical depth

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        """log depth [B, 1, H/4, W/4] over the padded batch."""
        size = features[self.levels[0]].shape[-2:]
        x = None
        for lvl in self.levels:
            y = self.lateral[lvl](features[lvl])
            if y.shape[-2:] != size:
                y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
            x = y if x is None else x + y
        return self.out(self.fuse(x))


def silog_loss(pred_log: torch.Tensor, target_m: torch.Tensor, lam: float = 0.85,
               min_depth: float = MIN_DEPTH_M, max_depth: float = MAX_DEPTH_M) -> torch.Tensor:
    """Scale-invariant log loss, per image, averaged over the batch (fp32).

    d = pred_log - log(target); loss = sqrt(mean(d^2) - lam * mean(d)^2).
    lam = 1 would ignore the overall scale; 0.85 keeps most of it (metric depth).
    Targets are clamped to [min_depth, max_depth]; pixels with target <= 0 are ignored.
    """
    pred_log, target_m = pred_log.float(), target_m.float()
    valid = (target_m > 0).float()
    d = (pred_log - torch.log(target_m.clamp(min_depth, max_depth))) * valid
    n = valid.flatten(1).sum(1).clamp(min=1)
    m1 = d.flatten(1).sum(1) / n
    m2 = d.pow(2).flatten(1).sum(1) / n
    return torch.sqrt((m2 - lam * m1.pow(2)).clamp(min=1e-8)).mean()


@torch.no_grad()
def depth_metric_sums(pred_m: torch.Tensor, target_m: torch.Tensor,
                      max_depth: float = MAX_DEPTH_M) -> dict[str, float]:
    """Per-pixel sums for AbsRel and delta < 1.25 (add up over batches, then divide by n)."""
    t = target_m.float().clamp(MIN_DEPTH_M, max_depth)
    p = pred_m.float().clamp(MIN_DEPTH_M, max_depth)
    ratio = torch.maximum(p / t, t / p)
    return {"abs_rel": float(((p - t).abs() / t).sum()), "delta1": float((ratio < 1.25).sum()),
            "n": float(t.numel())}


def _crop_resize(log_d: torch.Tensor, image_sizes: list[tuple[int, int]],
                 out_hw: tuple[int, int]) -> torch.Tensor:
    """Cut the padding off each image's map, then resize to out_hw. -> [B, 1, H, W]."""
    outs = []
    for i, (h, w) in enumerate(image_sizes):
        x = log_d[i:i + 1, :, :math.ceil(h / STRIDE), :math.ceil(w / STRIDE)]
        if tuple(x.shape[-2:]) != tuple(out_hw):
            x = F.interpolate(x, size=tuple(out_hw), mode="bilinear", align_corners=False)
        outs.append(x)
    return torch.cat(outs)


class DepthFasterRCNN(FasterRCNN):
    """Faster R-CNN + depth head. Built by `add_depth_head`, not directly."""

    depth_loss_weight: float = 1.0
    silog_lambda: float = 0.85
    depth_out_hw: tuple[int, int] = LABEL_HW

    def forward(self, images, targets=None):
        original_sizes = [tuple(img.shape[-2:]) for img in images]
        images_t, targets_t = self.transform(images, targets)
        features = self.backbone(images_t.tensors)
        proposals, rpn_losses = self.rpn(images_t, features, targets_t)
        detections, det_losses = self.roi_heads(features, proposals, images_t.image_sizes, targets_t)
        detections = self.transform.postprocess(detections, images_t.image_sizes, original_sizes)

        if self.training:
            target = torch.stack([t["depth"] for t in targets_t])           # [B, 1, h, w]
            log_d = _crop_resize(self.depth_head(features), images_t.image_sizes,
                                 tuple(target.shape[-2:]))
            loss = silog_loss(log_d, target, lam=self.silog_lambda)
            return {**det_losses, **rpn_losses, "loss_depth": self.depth_loss_weight * loss}

        log_d = _crop_resize(self.depth_head(features), images_t.image_sizes, self.depth_out_hw)
        depth = log_d.float().exp().clamp(max=MAX_DEPTH_M)[:, 0]
        for det, d in zip(detections, depth):
            det["depth"] = d
        return detections


def add_depth_head(model: FasterRCNN, mid_channels: int = 128, loss_weight: float = 1.0,
                   silog_lambda: float = 0.85, out_hw: tuple[int, int] = LABEL_HW) -> DepthFasterRCNN:
    """Add a depth head to a built torchvision Faster R-CNN (in place; returns it)."""
    model.__class__ = DepthFasterRCNN
    model.depth_head = DepthHead(model.backbone.out_channels, mid_channels)
    model.depth_loss_weight = float(loss_weight)
    model.silog_lambda = float(silog_lambda)
    model.depth_out_hw = tuple(out_hw)
    return model


def add_box_distances(outputs: list[dict], input_size: tuple[int, int]) -> list[dict]:
    """Add `distance_m` (one per box: median depth of the box's central half, the same
    rule as the teacher check) to eval outputs that have `depth`. Boxes are in model
    input pixels, `input_size` = (W, H)."""
    for out in outputs:
        boxes = out["boxes"].detach().cpu().numpy()
        depth = out["depth"].detach().float().cpu().numpy()
        out["distance_m"] = torch.from_numpy(
            box_distances(depth, boxes, img_wh=tuple(input_size)) if len(boxes)
            else np.zeros(0, np.float32))
    return outputs
