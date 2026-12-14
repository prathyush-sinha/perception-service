"""Faster R-CNN R50-FPN v2 builders (Phase 2; DECISIONS.md "Detector", "Input size").

torchvision's detector resizes every input itself (min_size=800 by default).
We pass min_size=540, max_size=960 so a 960x540 image goes in unchanged.
"""

from __future__ import annotations

from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from perception.data.classes import NUM_CLASSES_WITH_BG
from perception.models.giou import GIOU_WEIGHT, use_giou_box_loss

COCO_WEIGHTS = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
INPUT_SIZE = (960, 540)  # (width, height)


def _size_kwargs(input_size: tuple[int, int]) -> dict:
    w, h = input_size
    return {"min_size": min(w, h), "max_size": max(w, h)}


def build_coco_detector(
    pretrained: bool = True,
    input_size: tuple[int, int] = INPUT_SIZE,
    box_score_thresh: float = 0.0,
    detections_per_img: int = 300,
):
    """B0: the COCO model as published (91 COCO labels). Keeps 300 detections so that
    after dropping non-target COCO classes the top 100 are still available."""
    return fasterrcnn_resnet50_fpn_v2(
        weights=COCO_WEIGHTS if pretrained else None,
        weights_backbone=None,
        box_score_thresh=box_score_thresh,
        box_detections_per_img=detections_per_img,
        **_size_kwargs(input_size),
    )


def build_detector(
    num_classes: int = NUM_CLASSES_WITH_BG,
    pretrained: bool = True,
    input_size: tuple[int, int] = INPUT_SIZE,
    box_score_thresh: float = 0.0,
    detections_per_img: int = 100,
    trainable_backbone_layers: int = 3,
    box_loss: str = "smooth_l1",
    box_loss_weight: float = GIOU_WEIGHT,
    depth: dict | None = None,
):
    """B1 and later: COCO-pretrained Faster R-CNN with a new box head for our classes.
    `box_loss="giou"` (A3) swaps the ROI head's smooth L1 box loss for GIoU.
    `depth={"enabled": True, ...}` (Phase 4) adds the depth head on the FPN."""
    if box_loss not in ("smooth_l1", "giou"):
        raise ValueError(f"box_loss must be smooth_l1 or giou, got {box_loss!r}")
    model = fasterrcnn_resnet50_fpn_v2(
        weights=COCO_WEIGHTS if pretrained else None,
        weights_backbone=None,
        trainable_backbone_layers=trainable_backbone_layers if pretrained else None,
        box_score_thresh=box_score_thresh,
        box_detections_per_img=detections_per_img,
        **_size_kwargs(input_size),
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    if box_loss == "giou":
        use_giou_box_loss(model, box_loss_weight)
    if depth and depth.get("enabled"):
        from perception.models.depth_head import add_depth_head

        add_depth_head(model, mid_channels=depth.get("mid_channels", 128),
                       loss_weight=depth.get("loss_weight", 1.0),
                       silog_lambda=depth.get("silog_lambda", 0.85))
    return model
