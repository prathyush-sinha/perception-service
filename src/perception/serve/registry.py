"""MLflow model registry for the served model (Phase 6, step 3; DECISIONS.md "Phase 6 step 3 plan").

The registry holds the "serving bundle": exactly the files the server mounts.

    best.ckpt                 weights for the PyTorch heads (slimmed: no optimizer state)
    d1_s42_trunk_fp32.onnx    TensorRT trunk (GPU backend)
    d1_s42_fp32.onnx          full graph (CPU backend, CI regression gate)
    model_card.json           metrics, lineage, serving settings, sha256 per file

A new MLflow run (`d1_s42_serving`, experiment `perception-detector`) logs the bundle under
the artifact path `bundle/`, tagged with the D1 training run id; the run is registered as
model `perception-d1` and gets the alias `production`. Records live in Neon, files in the
Drive `mlflow-artifacts/` folder (the experiment's artifact location).

Registering the same bundle twice does nothing: a version whose `bundle_sha256` tag matches
is returned instead (a notebook re-run after a Colab disconnect is safe).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import yaml

MODEL_NAME = "perception-d1"
ALIAS = "production"
RUN_NAME = "d1_s42_serving"
EXPERIMENT = "perception-detector"
BUNDLE_PATH = "bundle"
CARD_NAME = "model_card.json"
# bundle key -> file name in the bundle (same names as configs/serve/*.yaml `files`)
BUNDLE_FILES = {"ckpt": "best.ckpt", "trunk_onnx": "d1_s42_trunk_fp32.onnx",
                "onnx": "d1_s42_fp32.onnx"}
CKPT_KEEP = ("state_dict", "hyper_parameters", "pytorch-lightning_version", "epoch",
             "global_step", "hparams_name")
LICENCE = ("Non-commercial use only: the depth head is distilled from Depth Anything V2 "
           "Large (CC-BY-NC-4.0). Detection trained on BDD100K (research licence).")


# ---------------------------------------------------------------- bundle files

def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def slim_checkpoint(src: str | Path, dst: str | Path) -> Path:
    """Copy of a Lightning checkpoint with only what loading the model needs (weights,
    hyper-parameters); optimizer and loop state are dropped (about 2/3 of the file)."""
    import torch

    ck = torch.load(str(src), map_location="cpu", weights_only=False)
    slim = {k: ck[k] for k in CKPT_KEEP if k in ck}
    if "state_dict" not in slim:
        raise ValueError(f"{src}: no state_dict in checkpoint")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    torch.save(slim, str(tmp))
    tmp.replace(dst)
    return dst


def same_weights(a: dict, b: dict) -> bool:
    """Two state_dicts hold the same tensors (names, shapes, values)."""
    import torch

    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------- metrics + lineage

def collect_metrics(reports: str | Path) -> dict[str, float]:
    """Headline numbers of the served model from the committed Phase 4-5 reports."""
    r = Path(reports)
    test = json.loads((r / "d1_test_report.json").read_text())
    depth = json.loads((r / "d1_test_depth_summary.json").read_text())
    track = json.loads((r / "track_report.json").read_text())
    e2e = json.loads((r / "end_to_end_summary.json").read_text())
    ov = test["test_overall_ci"]
    hota = next(h for h in track["headline"]
                if h["tracker"] == "byte" and h["key"] == "all_boxes" and h["slice"] == "all")
    d1 = depth["per_box"]["d1"]["all:all"]
    fast = e2e["table"]["overlapped"]
    m = {"test_mAP": ov["mAP"]["b"], "test_mAP50": ov["mAP50"]["b"],
         "test_mAP75": ov["mAP75"]["b"], "test_mAP_small": ov["mAP_small"]["b"],
         "test_ece_platt": test["calibration"]["test_ece_platt"],
         "test_depth_delta1": d1["delta_1.25"], "test_depth_abs_rel": d1["abs_rel"],
         "track_HOTA": hota["HOTA"], "track_IDF1": hota["IDF1"], "track_MOTA": hota["MOTA"],
         "t4_fps_end_to_end": fast["fps"], "t4_total_p50_ms": fast["total_p50"],
         "t4_total_p95_ms": fast["total_p95"]}
    return {k: round(float(v), 4) for k, v in m.items()}


def dvc_outs(dvc_lock: str | Path, stage: str = "make_splits") -> dict[str, str]:
    """md5 of each output of a DVC stage (the data version of the splits)."""
    lock = yaml.safe_load(Path(dvc_lock).read_text())
    return {o["path"]: o["md5"] for o in lock["stages"][stage]["outs"]}


def build_card(files: dict[str, Path], metrics: dict, lineage: dict, serving: dict,
               version: int | None = None, model_name: str = MODEL_NAME,
               alias: str = ALIAS) -> dict:
    return {"model_name": model_name,
            "registry": {"name": model_name, "version": version, "alias": alias},
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "files": {k: {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)}
                      for k, p in files.items()},
            "metrics": metrics, "lineage": lineage, "serving": serving, "licence": LICENCE}


def bundle_sha(card: dict) -> str:
    """One hash for the bundle's files (order-free); the idempotency key."""
    parts = sorted(f"{k}:{v['sha256']}" for k, v in card["files"].items())
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def make_bundle(out_dir: str | Path, files: dict[str, Path]) -> dict[str, Path]:
    """Copy the bundle files (already slimmed) into `out_dir` under their bundle names."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done = {}
    for key, src in files.items():
        dst = out / BUNDLE_FILES[key]
        if Path(src).resolve() != dst.resolve():
            shutil.copy2(src, dst)
        done[key] = dst
    return done


# ---------------------------------------------------------------- MLflow

def _flat_params(d: dict, prefix: str = "") -> dict[str, str]:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat_params(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = str(v)
    return out


def find_version(client, model_name: str, bsha: str):
    """Existing model version with this bundle hash, or None."""
    from mlflow.exceptions import MlflowException

    try:
        versions = client.search_model_versions(f"name = '{model_name}'")
    except MlflowException:
        return None
    for v in versions:
        if v.tags.get("bundle_sha256") == bsha:
            return v
    return None


def next_version(client, model_name: str) -> int:
    from mlflow.exceptions import MlflowException

    try:
        versions = client.search_model_versions(f"name = '{model_name}'")
    except MlflowException:
        return 1
    return 1 + max((int(v.version) for v in versions), default=0)


def register_bundle(client, bundle_dir: str | Path, card: dict, experiment_id: str,
                    model_name: str = MODEL_NAME, alias: str = ALIAS,
                    run_name: str = RUN_NAME) -> tuple[str, bool]:
    """Log `bundle_dir` (+ the card, with its version filled in) as a new run, register it,
    set the alias. Returns (version, created); created=False if the bundle was already there."""
    import mlflow
    from mlflow.exceptions import MlflowException

    bsha = bundle_sha(card)
    found = find_version(client, model_name, bsha)
    if found is not None:
        client.set_registered_model_alias(model_name, alias, found.version)
        return str(found.version), False

    version = next_version(client, model_name)
    card = {**card, "registry": {"name": model_name, "version": version, "alias": alias}}
    bundle_dir = Path(bundle_dir)
    (bundle_dir / CARD_NAME).write_text(json.dumps(card, indent=1), encoding="utf-8")

    lineage = card["lineage"]
    tags = {"bundle_sha256": bsha, "train_run_id": str(lineage.get("train_run_id")),
            "git_commit": str(lineage.get("git_commit")),
            "dvc_splits_md5": str(lineage.get("dvc_splits_md5")), "role": "serving_bundle"}
    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(_flat_params(card["serving"], "serving."))
        mlflow.log_metrics(card["metrics"])
        mlflow.log_artifacts(str(bundle_dir), artifact_path=BUNDLE_PATH)
        source = f"{run.info.artifact_uri}/{BUNDLE_PATH}"
        run_id = run.info.run_id

    try:
        client.create_registered_model(
            model_name, description="Served perception model: detection + distance "
                                    "(D1 s42 + Platt), TensorRT trunk + PyTorch heads. "
                                    + LICENCE)
    except MlflowException:
        pass   # already exists
    mv = client.create_model_version(model_name, source=source, run_id=run_id, tags=tags,
                                     description=f"{run_name}: bundle {bsha[:12]}")
    if int(mv.version) != version:
        raise RuntimeError(f"registry gave version {mv.version}, card says {version}: "
                           "another registration ran at the same time; register again")
    client.set_registered_model_alias(model_name, alias, mv.version)
    return str(mv.version), True


def download_bundle(model_name: str = MODEL_NAME, alias: str = ALIAS,
                    dst: str | Path = "/models/d1_s42", verify: bool = True) -> Path:
    """`models:/<name>@<alias>` -> local folder (what the server mounts as `model_dir`).
    With `verify`, every file's sha256 must match the model card."""
    import mlflow

    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    path = Path(mlflow.artifacts.download_artifacts(f"models:/{model_name}@{alias}",
                                                    dst_path=str(dst)))
    if verify:
        verify_bundle(path)
    return path


def verify_bundle(path: str | Path) -> dict:
    """Check every file of a downloaded bundle against its model card; returns the card."""
    path = Path(path)
    card = json.loads((path / CARD_NAME).read_text(encoding="utf-8"))
    bad = [f["name"] for f in card["files"].values()
           if not (path / f["name"]).exists() or sha256(path / f["name"]) != f["sha256"]]
    if bad:
        raise ValueError(f"bundle files missing or changed: {bad}")
    return card
