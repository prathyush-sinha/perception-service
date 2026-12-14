"""Tests for A3: GIoU ROI box loss (src/perception/models/giou.py) and its wiring."""

from __future__ import annotations

import pytest
import torch
from hydra import compose, initialize_config_dir
from torchvision.models.detection._utils import BoxCoder
from torchvision.models.detection.roi_heads import RoIHeads, fastrcnn_loss
from torchvision.ops import generalized_box_iou_loss

from perception.models.detector import build_detector
from perception.models.giou import GIoURoIHeads, decode_unit, giou_fastrcnn_loss
from perception.train.run import CONFIG_DIR

W = (10.0, 10.0, 5.0, 5.0)


def _rand_boxes(n, g):
    xy = torch.rand(n, 2, generator=g) * 500
    wh = torch.rand(n, 2, generator=g) * 200 + 5
    return torch.cat([xy, xy + wh], dim=1)


def test_unit_decode_gives_exact_giou():
    g = torch.Generator().manual_seed(0)
    coder = BoxCoder(W)
    proposals, gt, pred_boxes = _rand_boxes(64, g), _rand_boxes(64, g), _rand_boxes(64, g)
    t_gt = coder.encode_single(gt, proposals)
    t_pred = coder.encode_single(pred_boxes, proposals)
    real = generalized_box_iou_loss(pred_boxes, gt, reduction="none")
    unit = generalized_box_iou_loss(decode_unit(t_pred, W), decode_unit(t_gt, W), reduction="none")
    assert torch.allclose(real, unit, atol=1e-4)


def test_zero_offsets_decode_to_unit_box():
    assert torch.allclose(decode_unit(torch.zeros(1, 4)), torch.tensor([[0.0, 0.0, 1.0, 1.0]]))


def _fake_head_outputs(g, n=16, n_cls=8):
    logits = torch.randn(n, n_cls, generator=g)
    reg = torch.randn(n, n_cls * 4, generator=g) * 0.5
    labels = [torch.tensor([0, 1, 4, 0, 7, 2, 0, 0]), torch.tensor([3, 0, 0, 5, 0, 0, 6, 1])]
    targets = [torch.randn(8, 4, generator=g) * 0.5, torch.randn(8, 4, generator=g) * 0.5]
    return logits, reg, labels, targets


def test_giou_loss_same_classifier_and_normalisation():
    g = torch.Generator().manual_seed(1)
    logits, reg, labels, targets = _fake_head_outputs(g)
    cls_ref, _ = fastrcnn_loss(logits, reg, labels, targets)
    cls, box = giou_fastrcnn_loss(logits, reg, labels, targets, loss_weight=1.0)
    assert torch.allclose(cls, cls_ref)
    lab = torch.cat(labels)
    pos = torch.where(lab > 0)[0]
    r = reg.reshape(16, 8, 4)[pos, lab[pos]]
    expected = generalized_box_iou_loss(decode_unit(r), decode_unit(torch.cat(targets)[pos]),
                                        reduction="sum") / 16
    assert torch.allclose(box, expected)
    _, box10 = giou_fastrcnn_loss(logits, reg, labels, targets, loss_weight=10.0)
    assert torch.allclose(box10, 10 * box)


def test_perfect_prediction_has_zero_box_loss():
    g = torch.Generator().manual_seed(2)
    logits, _, labels, targets = _fake_head_outputs(g)
    lab = torch.cat(labels)
    reg = torch.zeros(16, 8, 4)
    reg[torch.arange(16), lab] = torch.cat(targets)
    _, box = giou_fastrcnn_loss(logits, reg.reshape(16, 32), labels, targets)
    assert box.item() == pytest.approx(0.0, abs=1e-5)


def test_build_detector_switch():
    b1 = build_detector(pretrained=False)
    a3 = build_detector(pretrained=False, box_loss="giou", box_loss_weight=10.0)
    assert type(b1.roi_heads) is RoIHeads
    assert isinstance(a3.roi_heads, GIoURoIHeads) and a3.roi_heads.giou_weight == 10.0
    with pytest.raises(ValueError):
        build_detector(pretrained=False, box_loss="l2")


def test_giou_model_trains_and_infers():
    torch.manual_seed(0)
    model = build_detector(pretrained=False, input_size=(128, 72), box_loss="giou")
    imgs = [torch.rand(3, 72, 128) for _ in range(2)]
    tgts = [{"boxes": torch.tensor([[10.0, 10.0, 60.0, 50.0]]), "labels": torch.tensor([5])},
            {"boxes": torch.tensor([[20.0, 5.0, 90.0, 40.0], [0.0, 0.0, 30.0, 30.0]]),
             "labels": torch.tensor([1, 3])}]
    model.train()
    losses = model(imgs, tgts)
    assert set(losses) == {"loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"}
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    model.eval()
    with torch.no_grad():
        out = model(imgs)
    assert len(out) == 2 and "boxes" in out[0]


def test_a3_config():
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose("train", overrides=["experiment=a3_giou"])
        b1 = compose("train", overrides=["experiment=b1"])
    assert cfg.model.box_loss == "giou" and cfg.model.box_loss_weight == 10.0
    assert cfg.change == "roi_giou_w10"
    assert list(cfg.data.input_size) == [960, 540] and cfg.train.epochs == 6
    assert b1.model.box_loss == "smooth_l1" and b1.data.rfs_t is None
