"""MLflow registry of the serving bundle (Phase 6, step 3). Local SQLite MLflow, tiny files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")
import torch

from perception.serve import registry as R
from perception.train.tracking import get_or_create_experiment

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    exp_id = get_or_create_experiment(uri, R.EXPERIMENT, str(tmp_path / "artifacts"))
    yield mlflow.MlflowClient(), exp_id
    mlflow.set_tracking_uri(None)


def _files(tmp_path: Path, tag: bytes = b"") -> dict[str, Path]:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    ck = {"state_dict": {"w": torch.arange(6.0)}, "hyper_parameters": {"lr": 0.01},
          "optimizer_states": [{"big": torch.zeros(1000)}], "loops": {}, "epoch": 5}
    torch.save(ck, src / "full.ckpt")
    R.slim_checkpoint(src / "full.ckpt", src / "best.ckpt")
    (src / "trunk.onnx").write_bytes(b"trunk" + tag)
    (src / "full.onnx").write_bytes(b"full" + tag)
    return {"ckpt": src / "best.ckpt", "trunk_onnx": src / "trunk.onnx", "onnx": src / "full.onnx"}


def _card(files):
    return R.build_card(files, {"test_mAP": 0.3587}, {"train_run_id": "abc", "git_commit": "deadbeef",
                                                      "dvc_splits_md5": "0139"},
                        {"platt": {"a": 0.951, "b": -1.474}, "backend": "trt_hybrid"})


def test_slim_checkpoint_keeps_weights_drops_optimizer(tmp_path):
    files = _files(tmp_path)
    full = torch.load(tmp_path / "src/full.ckpt", weights_only=False)
    slim = torch.load(files["ckpt"], weights_only=False)
    assert "optimizer_states" not in slim and "loops" not in slim
    assert slim["hyper_parameters"] == {"lr": 0.01} and slim["epoch"] == 5
    assert R.same_weights(full["state_dict"], slim["state_dict"])
    assert not R.same_weights(full["state_dict"], {"w": torch.zeros(6)})
    torch.save({"epoch": 1}, tmp_path / "bad.ckpt")
    with pytest.raises(ValueError):
        R.slim_checkpoint(tmp_path / "bad.ckpt", tmp_path / "x.ckpt")


def test_collect_metrics_from_committed_reports():
    m = R.collect_metrics(ROOT / "reports")
    assert m["test_mAP"] == pytest.approx(0.3587)
    assert m["test_ece_platt"] == pytest.approx(0.0053)
    assert m["test_depth_delta1"] == pytest.approx(0.9446)
    assert m["track_HOTA"] == pytest.approx(0.5144, abs=1e-4)
    assert m["t4_fps_end_to_end"] == pytest.approx(14.914, abs=1e-3)


def test_dvc_outs_reads_splits_hash():
    outs = R.dvc_outs(ROOT / "dvc.lock")
    assert outs["data/splits/splits.parquet"] == "01394a6a749eba3a49cc4b7e45f1981f"


def test_register_download_verify_and_idempotent(tmp_path, client):
    cl, exp_id = client
    bundle = R.make_bundle(tmp_path / "bundle", _files(tmp_path))
    assert sorted(p.name for p in bundle.values()) == sorted(R.BUNDLE_FILES.values())
    card = _card(bundle)
    v, created = R.register_bundle(cl, tmp_path / "bundle", card, exp_id)
    assert (v, created) == ("1", True)
    mv = cl.get_model_version_by_alias(R.MODEL_NAME, R.ALIAS)
    assert str(mv.version) == "1" and mv.tags["git_commit"] == "deadbeef"
    run = cl.get_run(mv.run_id)
    assert run.data.metrics["test_mAP"] == pytest.approx(0.3587)
    assert run.data.tags["train_run_id"] == "abc"

    got = R.download_bundle(dst=tmp_path / "dl")
    card_dl = json.loads((got / R.CARD_NAME).read_text())
    assert card_dl["registry"] == {"name": R.MODEL_NAME, "version": 1, "alias": R.ALIAS}
    assert card_dl["files"]["onnx"]["sha256"] == R.sha256(bundle["onnx"])

    # same files again -> same version, nothing new
    v2, created2 = R.register_bundle(cl, tmp_path / "bundle", _card(bundle), exp_id)
    assert (v2, created2) == ("1", False)
    # changed file -> version 2 takes the alias
    b2 = R.make_bundle(tmp_path / "bundle2", _files(tmp_path, b"v2"))
    v3, created3 = R.register_bundle(cl, tmp_path / "bundle2", _card(b2), exp_id)
    assert (v3, created3) == ("2", True)
    assert str(cl.get_model_version_by_alias(R.MODEL_NAME, R.ALIAS).version) == "2"


def test_verify_bundle_catches_changed_file(tmp_path):
    bundle = R.make_bundle(tmp_path / "b", _files(tmp_path))
    card = _card(bundle)
    (tmp_path / "b" / R.CARD_NAME).write_text(json.dumps(card))
    assert R.verify_bundle(tmp_path / "b")["model_name"] == R.MODEL_NAME
    bundle["onnx"].write_bytes(b"tampered")
    with pytest.raises(ValueError, match="d1_s42_fp32.onnx"):
        R.verify_bundle(tmp_path / "b")


def test_serving_config_file_names_match_bundle():
    from perception.serve.config import load_config

    cfg = load_config(env={})
    for key, name in R.BUNDLE_FILES.items():
        assert cfg.files[key] == name
    assert cfg.files["model_card"] == R.CARD_NAME


def test_slim_lightning_checkpoint_loads_like_the_server(tmp_path):
    import lightning as L

    from perception.export.onnx_export import load_checkpoint_model
    from perception.train.module import DetectorModule

    torch.manual_seed(0)
    m = DetectorModule({"pretrained": False, "trainable_backbone_layers": 3,
                        "depth": {"enabled": True}}, {}, (320, 192))
    torch.save({"state_dict": m.state_dict(), "hyper_parameters": dict(m.hparams),
                "pytorch-lightning_version": L.__version__, "epoch": 5, "global_step": 10,
                "optimizer_states": [{"x": torch.zeros(10)}], "loops": {}, "callbacks": {}},
               tmp_path / "full.ckpt")
    R.slim_checkpoint(tmp_path / "full.ckpt", tmp_path / "best.ckpt")
    model = load_checkpoint_model(tmp_path / "best.ckpt")
    assert hasattr(model, "depth_head") and not model.training
    assert R.same_weights(m.model.state_dict(), model.state_dict())
