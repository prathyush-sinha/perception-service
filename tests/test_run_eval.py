"""Tests for Phase 2 step 5: scoring a trained run's checkpoint (val + hard), MLflow logging."""

from __future__ import annotations

import mlflow
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from perception.train.run import CONFIG_DIR, train
from perception.train.tracking import saved_run_id

from perception.eval.run_eval import checkpoint_path, evaluate_run

TAGS = ["night", "rainy", "snowy", "foggy", "tunnel", "rider", "many_small", "heavy_occlusion"]


def _cfg(tmp_path, splits, man, img_dir, hard, eval_set):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        return compose("train", overrides=[
            "experiment=b1", "train.epochs=1", "train.lr_steps=[]", "train.precision=32-true",
            "train.accelerator=cpu", "train.warmup_iters=2", "model.pretrained=false",
            "data.input_size=[128,72]", "data.batch_size=2", "data.num_workers=0",
            f"paths.drive={tmp_path}", f"paths.manifest={man}", f"paths.splits={splits}",
            f"paths.hard_cases={hard}", f"paths.images_dir={img_dir}",
            f"tracking.uri=sqlite:///{tmp_path / 'mlflow.db'}",
            f"tracking.artifact_root={tmp_path / 'artifacts'}", f"eval_set={eval_set}",
        ])


def test_b1_config():
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose("train", overrides=["experiment=b1"])
    assert cfg.run_name == "b1" and cfg.train.epochs == 6 and list(cfg.train.lr_steps) == [4, 5]
    assert cfg.eval_set == "val"


def test_evaluate_run_val_and_hard(fake_project):
    tmp_path, splits, man, img_dir = fake_project
    hard = tmp_path / "hard.parquet"
    h = pd.DataFrame({"image_name": ["img7", "img8", "img9"], "source": "test",
                      **{t: [True, False, True] for t in TAGS}})
    h["n_tags"] = 8
    h.to_parquet(hard)

    train(_cfg(tmp_path, splits, man, img_dir, hard, "val"))
    run_dir = tmp_path / "runs" / "b1"
    assert checkpoint_path(run_dir).name == "best.ckpt"

    s_hard = evaluate_run(_cfg(tmp_path, splits, man, img_dir, hard, "hard"))
    assert (run_dir / "preds_hard.parquet").exists() and (run_dir / "slices_hard.csv").exists()
    assert s_hard.loc["all", "images"] == 3 and "hard_night" in s_hard.index

    s_val = evaluate_run(_cfg(tmp_path, splits, man, img_dir, hard, "val"))
    assert s_val.loc["all", "images"] == 3

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    run = mlflow.MlflowClient().get_run(saved_run_id(run_dir))
    assert "hard/mAP" in run.data.metrics and "val/mAP" in run.data.metrics
    arts = {a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id)}
    assert {"slices_hard.csv", "slices_val.csv"} <= arts


def test_bad_eval_set(fake_project):
    tmp_path, splits, man, img_dir = fake_project
    with pytest.raises(ValueError):
        evaluate_run(_cfg(tmp_path, splits, man, img_dir, tmp_path / "x.parquet", "train"))
