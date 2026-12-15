"""Tests for Phase 7 step 2: Airflow-on-Modal helpers and DAG hooks (no Airflow needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# CI runs plain `pytest`, which does not put the repo root on sys.path, so `modal_app`
# (not an installed package) is added here. `python -m pytest` on the laptop hid this.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from perception.pipeline import hooks

modal = pytest.importorskip("modal")
from modal_app.pipeline_airflow import async_url, jwt_secret, sqlalchemy_url

NEON = "postgresql://u:p@ep-x.us-east-2.aws.neon.tech/airflow?sslmode=require&channel_binding=require"


def test_sqlalchemy_url_uses_psycopg2_and_keeps_options():
    u = sqlalchemy_url(NEON)
    assert u.startswith("postgresql+psycopg2://u:p@") and u.endswith("channel_binding=require")
    assert sqlalchemy_url("postgres://u:p@h/airflow").startswith("postgresql+psycopg2://")


def test_async_url_asyncpg_ssl():
    assert async_url(NEON) == "postgresql+asyncpg://u:p@ep-x.us-east-2.aws.neon.tech/airflow?ssl=require"


def test_bad_url_rejected():
    with pytest.raises(ValueError):
        sqlalchemy_url("mysql://u:p@h/airflow")


def test_jwt_secret_stable_and_not_the_password():
    assert jwt_secret("pw123456") == jwt_secret("pw123456") != jwt_secret("other-pw")
    assert "pw123456" not in jwt_secret("pw123456")


def test_hooks_call_and_missing():
    hooks.clear()
    hooks.register("ping", lambda x: {"pong": x})
    assert hooks.call("ping", 1) == {"pong": 1} and hooks.registered() == ["ping"]
    with pytest.raises(RuntimeError, match="no remote step 'train'"):
        hooks.call("train")
    hooks.clear()


def test_sync_paths_cover_both_runs():
    from modal_app.pipeline_airflow import sync_in_extra, sync_out_paths

    inc = sync_in_extra("d1_depth_s44", "d1_depth_s42", "handoff/x.parquet", "handoff/phase7")
    assert "runs/d1_depth_s42/ckpts/best.ckpt" in inc and "handoff/x.parquet" in inc
    assert "data/depth/val_d1_depth_s44_320x180/**" in inc
    out = sync_out_paths("d1_depth_s44", "d1_depth_s42", "handoff/phase7")
    assert "runs/d1_depth_s44/**" in out and "mlflow-artifacts/**" in out
    assert not any(p.startswith("runs/d1_depth_s42/ckpts") for p in out)   # never re-upload prod


def test_ablation_depth_includes():
    from modal_app.ablation import DEPTH_LABELS, sync_in_includes

    md5s = {"data/splits/splits.parquet": "ab" * 16}
    assert f"{DEPTH_LABELS}/**" in sync_in_includes("d1_depth", [44], md5s, depth=True)
    assert f"{DEPTH_LABELS}/**" not in sync_in_includes("a1_size", [42], md5s)
