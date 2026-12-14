"""Tests for Phase 3 step 6: the Ray Tune demo sweep (tiny CPU sweep on fake data)."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

from perception.train.run import CONFIG_DIR
from perception.train.tune_demo import DEFAULT_POINT, run_sweep, summarize, trial_name

pytest.importorskip("ray")


def test_tune_demo_config():
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose("train", overrides=["experiment=tune_demo"])
    assert cfg.train.epochs == 2 and list(cfg.train.lr_steps) == [1]
    assert cfg.data.train_limit == 3000 and cfg.data.val_limit == 1000
    assert list(cfg.data.input_size) == [960, 540] and cfg.data.rfs_t is None
    assert cfg.model.box_loss == "smooth_l1" and cfg.change == "tune_demo"


def test_trial_name():
    assert trial_name(0.01, 1e-4) == "tune_demo_lr0.01_wd0.0001"


def test_summarize(tmp_path):
    res = pd.DataFrame({"trial": ["a", "b"], "lr": [0.02, 0.01], "weight_decay": [1e-5, 1e-4],
                        "val_mAP": [0.30, 0.28], "val_mAP50": [0.5, 0.5],
                        "val_mAP_small": [0.1, 0.1], "minutes": [1, 1]})
    s = summarize(res, tmp_path)
    assert s["best"]["trial"] == "a" and s["default_val_mAP"] == 0.28
    assert s["best_minus_default"] == pytest.approx(0.02)
    assert json.loads((tmp_path / "tune_demo_summary.json").read_text())["trials"] == 2
    assert (tmp_path / "tune_demo_results.csv").exists()


def test_tiny_sweep_cpu(fake_project, monkeypatch):
    tmp_path, splits, man, img_dir = fake_project
    monkeypatch.setenv("RAY_CHDIR_TO_TRIAL_DIR", "0")
    overrides = ["train.epochs=1", "train.precision=32-true", "train.accelerator=cpu",
                 "train.warmup_iters=2", "model.pretrained=false", "data.input_size=[128,72]",
                 "data.batch_size=2", "data.num_workers=0", "tracking.enabled=false",
                 f"paths.drive={tmp_path}", f"paths.manifest={man}", f"paths.splits={splits}",
                 f"paths.images_dir={img_dir}"]
    import ray
    try:
        res = run_sweep(2, overrides, tmp_path / "ray", seed=0, gpus=0, cpus=1)
    finally:
        ray.shutdown()
    assert len(res) == 2
    assert ((res["lr"] == DEFAULT_POINT["lr"]) & (res["weight_decay"] == 1e-4)).any()
    for t in res["trial"]:
        assert (tmp_path / "runs" / t / "slices_val.csv").exists()
    assert res["val_mAP"].between(0, 1).all()
