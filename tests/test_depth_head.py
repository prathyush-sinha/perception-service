"""Tests for Phase 4 step 3: depth store, dataset depth targets, depth head, joint training."""

from __future__ import annotations

import pickle

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir

from perception.data.dataset import BDDDetection
from perception.depth.pseudo_labels import save_shard, write_meta
from perception.depth.store import DepthStore, build_local_store, write_store_for_tests
from perception.models.depth_head import (DepthHead, add_box_distances, depth_metric_sums,
                                          silog_loss)
from perception.models.detector import build_detector
from perception.train.run import CONFIG_DIR, train
from perception.train.tracking import saved_run_id

HW = (18, 32)   # label size for 128x72 test images (stride 4)


# ---------- store ----------

def test_build_local_store_joins_shards_and_skips(tmp_path):
    shards = tmp_path / "shards"
    names = [f"n{i}" for i in range(5)]
    write_meta(shards, {"images": 5, "label_hw": list(HW)})
    save_shard(shards, 0, names[:3], np.stack([np.full(HW, i, np.float32) for i in range(3)]))
    save_shard(shards, 1, names[3:], np.stack([np.full(HW, i, np.float32) for i in range(3, 5)]))
    out = build_local_store(shards, tmp_path / "local" / "d.npy")
    store = DepthStore(out)
    assert store.hw == HW and "n4" in store and "x" not in store
    assert store.get("n3").dtype == np.float32 and store.get("n3")[0, 0] == 3
    mtime = out.stat().st_mtime_ns
    assert build_local_store(shards, out) == out and out.stat().st_mtime_ns == mtime  # skipped
    s2 = pickle.loads(pickle.dumps(store))          # DataLoader workers get a copy
    assert s2.get("n1")[0, 0] == 1


def test_build_local_store_count_mismatch(tmp_path):
    shards = tmp_path / "shards"
    write_meta(shards, {"images": 3, "label_hw": list(HW)})
    save_shard(shards, 0, ["a", "b"], np.zeros((2, *HW)))
    with pytest.raises(ValueError, match="labels.json says 3"):
        build_local_store(shards, tmp_path / "d.npy")


# ---------- dataset ----------

def test_dataset_depth_target_flips_with_image(fake_project, tmp_path):
    _, _, man, img_dir = fake_project
    d = np.ones(HW, np.float32)
    d[:, HW[1] // 2:] = 2.0                          # left 1 m, right 2 m
    store = DepthStore(write_store_for_tests(tmp_path / "s.npy", {"img0": d}))
    boxes = pd.DataFrame(columns=["image_name", "category", "x1", "y1", "x2", "y2"])
    plain = BDDDetection(img_dir, ["img0"], boxes, size=(128, 72), depth_store=store)
    flip = BDDDetection(img_dir, ["img0"], boxes, size=(128, 72), hflip_prob=1.0, depth_store=store)
    t0, t1 = plain[0][1]["depth"], flip[0][1]["depth"]
    assert t0.shape == (1, *HW)
    assert t0[0, 0, 0] == 1 and t0[0, 0, -1] == 2
    assert t1[0, 0, 0] == 2 and t1[0, 0, -1] == 1
    assert "depth" not in BDDDetection(img_dir, ["img0"], boxes, size=(128, 72))[0][1]


# ---------- head and loss ----------

def test_head_shape_and_init():
    feats = {"0": torch.randn(2, 256, 18, 32), "1": torch.randn(2, 256, 9, 16),
             "2": torch.randn(2, 256, 5, 8), "3": torch.randn(2, 256, 3, 4)}
    out = DepthHead()(feats)
    assert out.shape == (2, 1, 18, 32)
    assert out.exp().mean().item() == pytest.approx(20.0, rel=0.05)   # starts near 20 m


def test_silog():
    t = torch.rand(2, 1, 4, 5) * 70 + 1
    assert silog_loss(t.log(), t).item() < 1e-3
    assert silog_loss(t.log() + 0.3, t).item() > 0.1                   # wrong scale costs
    assert silog_loss(t.log() + 0.3, t, lam=1.0).item() < 1e-3         # lam 1: scale ignored
    far = torch.full((1, 1, 2, 2), 120.0)                              # "80+ m" counts as 80
    assert silog_loss(torch.full_like(far, np.log(80.0)), far).item() < 1e-3


def test_depth_metric_sums():
    t = torch.full((2, 3, 3), 10.0)
    s = depth_metric_sums(t, t)
    assert s == {"abs_rel": 0.0, "delta1": 18.0, "n": 18.0}
    s = depth_metric_sums(t * 1.5, t)
    assert s["abs_rel"] / s["n"] == pytest.approx(0.5) and s["delta1"] == 0


def _model():
    torch.manual_seed(0)
    return build_detector(pretrained=False, input_size=(128, 72),
                          depth={"enabled": True, "loss_weight": 1.0})


def test_joint_model_train_and_eval():
    m = _model()
    keys = m.state_dict().keys()
    assert any(k.startswith("backbone.") for k in keys) and any(k.startswith("depth_head.") for k in keys)
    images = [torch.rand(3, 72, 128) for _ in range(2)]
    targets = [{"boxes": torch.tensor([[10.0, 10, 60, 50]]), "labels": torch.tensor([1]),
                "depth": torch.full((1, *HW), 15.0)} for _ in range(2)]
    m.train()
    losses = m(images, targets)
    assert {"loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg",
            "loss_depth"} <= set(losses)
    sum(losses.values()).backward()
    assert m.depth_head.out.weight.grad is not None
    assert m.backbone.fpn.layer_blocks[0][0].weight.grad.abs().sum() > 0   # depth trains the FPN too

    m.eval()
    m.depth_out_hw = HW
    with torch.no_grad():
        outs = m(images)
    assert outs[0]["depth"].shape == HW and (outs[0]["depth"] > 0).all()
    outs[0]["boxes"] = torch.tensor([[0.0, 0, 64, 72], [64, 0, 128, 72]])
    outs[0]["depth"] = torch.cat([torch.full((18, 16), 5.0), torch.full((18, 16), 50.0)], 1)
    outs[1]["boxes"] = torch.zeros(0, 4)
    add_box_distances(outs, input_size=(128, 72))
    assert outs[0]["distance_m"].tolist() == pytest.approx([5.0, 50.0])
    assert outs[1]["distance_m"].shape == (0,)


def test_detector_without_depth_unchanged():
    m = build_detector(pretrained=False, input_size=(128, 72))
    assert type(m).__name__ == "FasterRCNN" and not hasattr(m, "depth_head")


# ---------- training run (CPU, fake data) ----------

def test_d1_smoke_training_and_resume(fake_project, tmp_path):
    root, splits, man, img_dir = fake_project
    names = [f"img{i}" for i in range(10)]
    rng = np.random.default_rng(0)
    store = write_store_for_tests(tmp_path / "depth.npy",
                                  {n: rng.uniform(2, 80, HW).astype(np.float32) for n in names})
    db = tmp_path / "mlflow.db"

    def cfg(epochs):
        with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
            return compose("train", overrides=[
                "experiment=d1_smoke", f"train.epochs={epochs}", "train.precision=32-true",
                "train.accelerator=cpu", "train.warmup_iters=2", "train.last_ckpt_every_n_steps=2",
                "model.pretrained=false", "data.input_size=[128,72]", "data.batch_size=2",
                "data.num_workers=0", "data.train_limit=null", "data.val_limit=null",
                f"data.depth_store={store}", f"paths.drive={root}", f"paths.manifest={man}",
                f"paths.splits={splits}", f"paths.images_dir={img_dir}",
                f"tracking.uri=sqlite:///{db}", f"tracking.artifact_root={tmp_path / 'art'}"])

    c = cfg(1)
    assert c.change == "depth_head" and c.model.depth.enabled and c.run_name == "d1_smoke"
    out = train(c)
    run_dir = root / "runs" / "d1_smoke"
    assert (run_dir / "ckpts" / "best.ckpt").exists() and (run_dir / "preds_val.parquet").exists()
    out2 = train(cfg(2))                               # resume
    assert out2["run_id"] == out["run_id"] == saved_run_id(run_dir)
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    client = mlflow.MlflowClient()
    for k in ["val/depth_abs_rel", "val/depth_delta1"]:   # (4 train steps < log interval)
        assert client.get_metric_history(out["run_id"], k), k
    assert len(client.get_metric_history(out["run_id"], "val/depth_abs_rel")) == 2


def test_d1_depth_config_composes():
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        c = compose("train", overrides=["experiment=d1_depth"])
    assert list(c.data.input_size) == [1280, 720] and c.train.epochs == 6
    assert list(c.train.lr_steps) == [4, 5] and c.model.depth.enabled
    assert c.change == "depth_head" and c.data.depth_store.endswith("large_320x180.npy")
