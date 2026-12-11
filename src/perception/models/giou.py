"""GIoU box loss for the ROI head (Phase 3, A3).

torchvision's ROI head trains box regression with smooth L1 on encoded offsets
(dx, dy, dw, dh) relative to each proposal. A3 replaces that loss with GIoU
(Rezatofighi et al., CVPR 2019), as in mmdetection's
`faster-rcnn_r50_fpn_giou_1x_coco.py` (loss weight 10). The RPN keeps smooth L1.

The loss receives offsets, not boxes. The predicted and target offsets of a sample are
relative to the same proposal, and decoding is a per-axis shift + scale. IoU, the
enclosing box and so GIoU do not change under the same per-axis shift + scale of both
boxes, so decoding both against one fixed unit box gives the exact GIoU without the
proposals. `tests/test_giou.py` checks this against GIoU on real decoded boxes.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.ops import generalized_box_iou_loss

GIOU_WEIGHT = 10.0  # mmdetection's GIoU config


def decode_unit(deltas: torch.Tensor, weights=(10.0, 10.0, 5.0, 5.0),
                clip: float = math.log(1000.0 / 16)) -> torch.Tensor:
    """(N, 4) offsets -> (N, 4) x1y1x2y2 boxes relative to the unit box (0, 0, 1, 1)."""
    wx, wy, ww, wh = weights
    d = deltas.float()
    cx, cy = d[:, 0] / wx + 0.5, d[:, 1] / wy + 0.5
    w = torch.exp(torch.clamp(d[:, 2] / ww, max=clip))
    h = torch.exp(torch.clamp(d[:, 3] / wh, max=clip))
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)


def giou_fastrcnn_loss(class_logits, box_regression, labels, regression_targets,
                       weights=(10.0, 10.0, 5.0, 5.0), loss_weight: float = GIOU_WEIGHT,
                       clip: float = math.log(1000.0 / 16)):
    """Drop-in for torchvision's `fastrcnn_loss`: same classifier loss and the same
    normalisation (sum over positives / all sampled ROIs), GIoU instead of smooth L1."""
    labels = torch.cat(labels, dim=0)
    regression_targets = torch.cat(regression_targets, dim=0)
    classification_loss = F.cross_entropy(class_logits, labels)

    pos = torch.where(labels > 0)[0]
    labels_pos = labels[pos]
    n = class_logits.shape[0]
    box_regression = box_regression.reshape(n, box_regression.size(-1) // 4, 4)
    pred = decode_unit(box_regression[pos, labels_pos], weights, clip)
    target = decode_unit(regression_targets[pos], weights, clip)
    box_loss = generalized_box_iou_loss(pred, target, reduction="sum")
    box_loss = loss_weight * box_loss / labels.numel()
    return classification_loss, box_loss


class GIoURoIHeads(RoIHeads):
    """RoIHeads (box-only Faster R-CNN) with the GIoU box loss in training.
    Inference is unchanged (calls the parent)."""

    giou_weight: float = GIOU_WEIGHT

    def forward(self, features, proposals, image_shapes, targets=None):
        if not self.training:
            return super().forward(features, proposals, image_shapes, targets)
        if self.has_mask() or self.has_keypoint():
            raise NotImplementedError("GIoURoIHeads supports box-only Faster R-CNN")
        if targets is None:
            raise ValueError("targets are required in training")
        proposals, _, labels, regression_targets = self.select_training_samples(proposals, targets)
        box_features = self.box_head(self.box_roi_pool(features, proposals, image_shapes))
        class_logits, box_regression = self.box_predictor(box_features)
        loss_cls, loss_box = giou_fastrcnn_loss(
            class_logits, box_regression, labels, regression_targets,
            weights=self.box_coder.weights, loss_weight=self.giou_weight,
            clip=self.box_coder.bbox_xform_clip)
        return [], {"loss_classifier": loss_cls, "loss_box_reg": loss_box}


def use_giou_box_loss(model, loss_weight: float = GIOU_WEIGHT):
    """Switch a built torchvision Faster R-CNN to the GIoU ROI box loss, in place."""
    model.roi_heads.__class__ = GIoURoIHeads
    model.roi_heads.giou_weight = float(loss_weight)
    return model
