"""Pure helpers of the Modal launcher (no Modal account needed; skipped without `modal`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("modal")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("modal_ablation", ROOT / "modal_app/ablation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dvc_md5s_match_lock(m):
    md5s = m.dvc_md5s((ROOT / "dvc.lock").read_text())
    assert set(md5s) == {"data/splits/splits.parquet", "data/hard_cases/hard_cases.parquet"}
    assert all(len(v) == 32 for v in md5s.values())


def test_dvc_store_paths(m):
    assert m.dvc_store_paths("01394a6a749eba3a49cc4b7e45f1981f") == [
        "dvc-store/files/md5/01/394a6a749eba3a49cc4b7e45f1981f",
        "dvc-store/01/394a6a749eba3a49cc4b7e45f1981f"]


def test_includes(m):
    inc = m.sync_in_includes("a1_size", [42, 43], {"x": "ab" + "c" * 30})
    for p in ["data/manifest/**", "data/images/images_subset.zip", "runs/b1/preds_val.parquet",
              "runs/b1_s44/slices_val.csv", "runs/a1_size_s43/**", "experiments/results.csv"]:
        assert p in inc
    out = m.sync_out_includes("a1_size", [42, 43])
    assert "handoff/phase3/a1_size/**" in out and "mlflow-artifacts/**" in out
    assert not any(p.startswith("runs/b1") for p in out)  # never re-upload B1


def test_paths_match_colab_config(m):
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(ROOT / "configs/train.yaml")
    assert cfg.paths.drive == m.DRIVE
    assert cfg.paths.images_dir == f"{m.LOCAL_IMAGES}/images"


def test_final_test_includes(m):
    md5 = {"x": "ab" + "c" * 30}
    assert m.B1_TEST_PREDS not in m.sync_in_includes("a1_size", [42], md5)
    inc = m.sync_in_includes("a1_size", [42, 43, 44], md5, final_test=True)
    assert m.B1_TEST_PREDS in inc and "runs/a1_size_s44/**" in inc
    out = m.sync_out_includes("a1_size", [42, 43, 44], final_test=True)
    assert f"{m.FINAL_HANDOFF}/**" in out
    assert not any(p.startswith("runs/b1") for p in out)
