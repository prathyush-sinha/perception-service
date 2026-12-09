"""Tests for Phase 2 step 4: a tiny CPU training run on fake data, resume, MLflow (sqlite)."""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from PIL import Image

from perception.train.module import lr_lambda
from perception.train.run import CONFIG_DIR, train
from perception.train.tracking import log_b0_run, saved_run_id, sqlalchemy_uri

CATS = ["car", "truck", "bus", "person", "rider", "bike", "motor", "traffic sign"]


def test_sqlalchemy_uri():
    assert sqlalchemy_uri("postgresql://u:p@h/mlflow?sslmode=require") == \
        "postgresql+psycopg://u:p@h/mlflow?sslmode=require"
    assert sqlalchemy_uri("postgres://u@h/db") == "postgresql+psycopg://u@h/db"
    assert sqlalchemy_uri("sqlite:///x.db") == "sqlite:///x.db"


def test_lr_schedule():
    f = lambda s: lr_lambda(s, steps_per_epoch=10, warmup_iters=5, warmup_factor=0.1,
                            lr_steps=[2, 3], gamma=0.1)
    assert f(0) == pytest.approx(0.1)
    assert f(5) == pytest.approx(1.0) and f(19) == pytest.approx(1.0)
    assert f(20) == pytest.approx(0.1) and f(30) == pytest.approx(0.01)


@pytest.fixture
def fake_project(tmp_path):
    """Manifest (partitioned Parquet), splits, 10 images, like the real Drive layout."""
    names = [f"img{i}" for i in range(10)]
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    rng = np.random.default_rng(0)
    for n in names:
        Image.fromarray(rng.integers(0, 255, (72, 128, 3), dtype=np.uint8)).save(img_dir / f"{n}.jpg")
    man = tmp_path / "manifest"
    man.mkdir()
    pd.DataFrame({"image_name": names, "split": "train", "timeofday": ["daytime", "night"] * 5,
                  "weather": "clear"}).to_parquet(man / "images", partition_cols=["split"])
    rows = []
    for n in names:
        for k in range(4):
            x, y = rng.uniform(0, 90), rng.uniform(0, 40)
            rows.append((n, "train", k, CATS[k], x, y, x + 30, y + 25, bool(k % 2), False))
    pd.DataFrame(rows, columns=["image_name", "split", "object_id", "category", "x1", "y1", "x2",
                                "y2", "occluded", "is_degenerate"]).to_parquet(
        man / "objects", partition_cols=["split"])
    splits = tmp_path / "splits.parquet"
    pd.DataFrame({"image_name": names, "split": ["train"] * 7 + ["val"] * 3}).to_parquet(splits)
    return tmp_path, splits, man, img_dir


def run_tags(client, run_id):
    return client.get_run(run_id).data.tags


def _cfg(tmp_path, splits, man, img_dir, epochs):
    db = tmp_path / "mlflow.db"
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        return compose("train", overrides=[
            "experiment=smoke", f"train.epochs={epochs}", "train.precision=32-true",
            "train.accelerator=cpu", "train.warmup_iters=2", "train.last_ckpt_every_n_steps=2",
            "model.pretrained=false", "data.input_size=[128,72]", "data.batch_size=2",
            "data.num_workers=0", "data.train_limit=null", "data.val_limit=null",
            f"paths.drive={tmp_path}", f"paths.manifest={man}", f"paths.splits={splits}",
            f"paths.images_dir={img_dir}", f"tracking.uri=sqlite:///{db}",
            f"tracking.artifact_root={tmp_path / 'artifacts'}",
        ])


def test_train_resume_and_mlflow(fake_project):
    tmp_path, splits, man, img_dir = fake_project
    out = train(_cfg(tmp_path, splits, man, img_dir, epochs=1))
    run_dir = tmp_path / "runs" / "smoke"
    for f in ["ckpts/last.ckpt", "ckpts/best.ckpt", "config.yaml", "preds_val.parquet",
              "slices_val.csv", "mlflow_run_id.txt"]:
        assert (run_dir / f).exists(), f
    run_id = saved_run_id(run_dir)
    assert out["run_id"] == run_id

    # Resume: same command with more epochs continues from last.ckpt, same MLflow run.
    out2 = train(_cfg(tmp_path, splits, man, img_dir, epochs=2))
    assert out2["run_id"] == run_id
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = mlflow.MlflowClient()
    hist = client.get_metric_history(run_id, "val/mAP")
    assert len(hist) == 2                                   # one per epoch, across the resume
    assert run_tags(client, run_id)["resumes"] == "1"
    run = client.get_run(run_id)
    assert "best_ckpt" in run.data.tags and "best_val/mAP" in run.data.metrics
    arts = {a.path for a in client.list_artifacts(run_id)}
    assert {"config.yaml", "slices_val.csv"} <= arts


def test_log_b0_run_once(tmp_path):
    import json
    s = {"model": "m", "input_size": [960, 540], "score_thresh": 0.0, "max_dets": 100,
         "val": {"mAP": 0.25, "mAP50": 0.437, "mAP_small": None},
         "val_slices_mAP": {"all": 0.25, "night": 0.184},
         "hard": {"mAP": 0.225}, "hard_slices_mAP": {},
         "rider_as_person_val": {"rider_as_person_hits": 87}}
    p = tmp_path / "b0_summary.json"
    p.write_text(json.dumps(s))
    uri = f"sqlite:///{tmp_path / 'm.db'}"
    a = log_b0_run(uri, "exp", str(tmp_path / "art"), p)
    b = log_b0_run(uri, "exp", str(tmp_path / "art"), p)
    assert a == b
    run = mlflow.MlflowClient().get_run(a)
    assert run.data.metrics["val/mAP"] == pytest.approx(0.25)
    assert "val/mAP_small" not in run.data.metrics


def test_cli_entrypoint(fake_project):
    """The command the Colab notebook runs: python -m perception.train.run ..."""
    import os
    import subprocess
    import sys

    tmp_path, splits, man, img_dir = fake_project
    src = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(src)}
    env.pop("MLFLOW_TRACKING_URI", None)
    cmd = [sys.executable, "-m", "perception.train.run", "experiment=smoke", "train.epochs=1",
           "train.precision=32-true", "train.accelerator=cpu", "model.pretrained=false",
           "data.input_size=[128,72]", "data.batch_size=2", "data.num_workers=0",
           f"paths.drive={tmp_path}", f"paths.manifest={man}", f"paths.splits={splits}",
           f"paths.images_dir={img_dir}", "tracking.enabled=false"]
    r = subprocess.run(cmd, check=False, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "runs" / "smoke" / "ckpts" / "best.ckpt").exists()
