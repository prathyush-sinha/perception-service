"""Airflow on Modal: the Phase 7 pipeline (DECISIONS.md "Airflow platform", "Phase 7 step 3 design").

From the repo root on the laptop, in the `modal-env` venv:

    modal run modal_app/pipeline_airflow.py --step smoke                    # hello DAG (step 2)
    modal run --detach modal_app/pipeline_airflow.py --step pipeline --seed 44   # the real DAG
    modal run modal_app/pipeline_airflow.py --step ui --minutes 30          # UI only (screenshots)

Nothing is deployed: everything stops when the command ends (no schedule, no idle cost).
With --detach the run goes on if the laptop disconnects.

Pieces:
  airflow_image  Airflow 3.4.1 (official constraints for Python 3.11) + src/ + airflow_dags/
  run_dag        one CPU container: `airflow db migrate`, then `dag.test()` in-process. DAG tasks
                 call the Modal functions below by name (`perception.pipeline.hooks`), so the
                 DAG files import no Modal code
  ui             `airflow api-server` as a Modal web server, Airflow login (user `admin`);
                 lives only while the command runs. History: Neon database `airflow`
  steps          sync_in (CPU) -> validate (CPU) -> train (L4, Phase 3 `ablation.train`) ->
                 evaluate (T4, serving image) -> register (CPU) -> gate (CPU, 16 cores) ->
                 sync_out (CPU). Drive files live on the Phase 3 Volume
                 `perception-service-drive` (mounted at the Colab Drive path), model bundles on
                 the Phase 6 Volume `perception-serving` (/models). Every step skips work that is
                 already done, so a re-run after a failure is cheap.

Secret `perception-service`: NEON_AIRFLOW_URL, AIRFLOW_ADMIN_PASSWORD, NEON_MLFLOW_URL,
RCLONE_CONF, DRIVE_REMOTE (modal_app/make_secret.py).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))   # laptop: modal_app/, container: /root
import ablation as A

LOCAL_REPO = Path(__file__).resolve().parents[1]
REPO = "/root/repo"
DRIVE = A.DRIVE
MODELS = "/models"
GOLDEN_VIDEO = "b1cac6a7-04e33135"           # Phase 6 golden clip (106 day frames)
AIRFLOW_HOME = "/root/airflow"
AIRFLOW_VERSION = "3.4.1"
CONSTRAINTS = ("https://raw.githubusercontent.com/apache/airflow/"
               f"constraints-{AIRFLOW_VERSION}/constraints-3.11.txt")
UI_PORT = 8080
EVAL_GPU = "T4"

app = modal.App("perception-airflow")
secret = modal.Secret.from_name(
    "perception-service", required_keys=["NEON_AIRFLOW_URL", "AIRFLOW_ADMIN_PASSWORD",
                                         "NEON_MLFLOW_URL", "RCLONE_CONF", "DRIVE_REMOTE"])
drive_volume = A.volume                                     # perception-service-drive
serving_volume = modal.Volume.from_name("perception-serving", version=2)


def _repo_files(image: modal.Image) -> modal.Image:
    """The repo code every container needs; `add_local_*` must come after build steps."""
    return (image.add_local_dir(LOCAL_REPO / "src", f"{REPO}/src",
                                ignore=["**/__pycache__", "**/*.egg-info"])
            .add_local_dir(LOCAL_REPO / "configs", f"{REPO}/configs")
            .add_local_dir(LOCAL_REPO / "airflow_dags", f"{REPO}/airflow_dags",
                           ignore=["**/__pycache__"])
            .add_local_file(LOCAL_REPO / "params.yaml", f"{REPO}/params.yaml")
            .add_local_file(LOCAL_REPO / "dvc.lock", f"{REPO}/dvc.lock")
            .add_local_file(LOCAL_REPO / "modal_app/ablation.py", "/root/ablation.py"))


airflow_image = _repo_files(
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(f"apache-airflow=={AIRFLOW_VERSION}", "psycopg2-binary", "asyncpg",
                 extra_options=f"--constraint {CONSTRAINTS}")
    .env({"AIRFLOW_HOME": AIRFLOW_HOME, "PYTHONPATH": f"{REPO}/src",
          "AIRFLOW__CORE__DAGS_FOLDER": f"{REPO}/airflow_dags",
          "AIRFLOW__CORE__LOAD_EXAMPLES": "False",
          "AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS": "admin:admin",
          "AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE": f"{AIRFLOW_HOME}/passwords.json",
          "AIRFLOW__LOGGING__LOGGING_LEVEL": "INFO"})
)

# Training / CPU steps: the Phase 3 training image + Pandera (validate).
pipe_image = _repo_files(
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("rclone")
    .pip_install("torch>=2.4", "torchvision>=0.19", "lightning>=2.4", "hydra-core>=1.3",
                 "mlflow>=2.16", "psycopg[binary]>=3.1", "pycocotools>=2.0.7", "pandas>=2.0",
                 "pyarrow>=14", "pyyaml>=6", "pillow>=10", "tqdm", "matplotlib", "scipy",
                 "pandera>=0.20")
    .env({"PYTHONPATH": f"{REPO}/src", "MLFLOW_DISABLE_AGENT_HINT": "1", "MPLBACKEND": "Agg",
          "MLFLOW_DISABLE_TELEMETRY": "true"})
)

# Evaluate: the real GPU serving image (TensorRT trunk + PyTorch heads) + eval / export tools.
eval_image = _repo_files(
    modal.Image.from_dockerfile(LOCAL_REPO / "deploy/docker/Dockerfile.gpu", context_dir=LOCAL_REPO)
    .dockerfile_commands(["USER root"])
    .pip_install("hydra-core>=1.3", "mlflow>=2.16", "psycopg[binary]>=3.1", "onnx>=1.16",
                 "pyarrow>=14", "tqdm", "matplotlib", "transformers>=4.45")
    .env({"PYTHONPATH": f"{REPO}/src", "MLFLOW_DISABLE_AGENT_HINT": "1", "MPLBACKEND": "Agg",
          "MLFLOW_DISABLE_TELEMETRY": "true", "TORCH_HOME": f"{MODELS}/torch_home"})
)

STEP = {"secrets": [secret], "volumes": {DRIVE: drive_volume, MODELS: serving_volume}}


# ---------- pure helpers (tested in tests/test_pipeline_airflow.py) ----------

def sqlalchemy_url(url: str) -> str:
    """Neon `postgresql://...` -> SQLAlchemy URL with the psycopg2 driver."""
    if not re.match(r"^postgres(ql)?://", url):
        raise ValueError("NEON_AIRFLOW_URL should start with postgresql://")
    return re.sub(r"^postgres(ql)?://", "postgresql+psycopg2://", url, count=1)


def async_url(url: str) -> str:
    """Same database for Airflow's async engine (asyncpg). asyncpg does not take libpq query
    options (sslmode, channel_binding), so they are replaced by `ssl=require`."""
    base = sqlalchemy_url(url).split("?", 1)[0]
    return base.replace("postgresql+psycopg2://", "postgresql+asyncpg://", 1) + "?ssl=require"


def jwt_secret(password: str) -> str:
    """Stable JWT signing key for the API server, derived from the admin password (so the
    UI and run_dag containers agree, and nothing extra has to go in the secret)."""
    return hashlib.sha256(f"perception-airflow-jwt:{password}".encode()).hexdigest()


def sync_in_extra(run: str, prod_run: str, depth_boxes: str, handoff: str) -> list[str]:
    """Drive files the pipeline needs beyond the Phase 3 training sync (rclone includes)."""
    return [*[f"runs/{prod_run}/{f}" for f in ("ckpts/best.ckpt", "preds_val.parquet",
                                                "slices_val.csv", "mlflow_run_id.txt",
                                                "preds_hard.parquet", "slices_hard.csv")],
            depth_boxes, f"data/depth/val_{run}_320x180/**", f"{handoff}/{run}/**"]


def sync_out_paths(run: str, prod_run: str, handoff: str) -> list[str]:
    """New files to copy back to Drive (rclone copy never deletes anything on Drive)."""
    return [f"runs/{run}/**", f"runs/{prod_run}/preds_hard.parquet",
            f"runs/{prod_run}/slices_hard.csv", f"data/depth/val_{run}_320x180/**",
            f"{handoff}/{run}/**", "mlflow-artifacts/**"]


# ---------- Airflow containers ----------

def _airflow_env() -> None:
    """Point Airflow at Neon and write the admin password file. Call before importing airflow."""
    pw = os.environ["AIRFLOW_ADMIN_PASSWORD"]
    Path(AIRFLOW_HOME).mkdir(parents=True, exist_ok=True)
    Path(AIRFLOW_HOME, "passwords.json").write_text(json.dumps({"admin": pw}))
    os.environ.update({
        "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN": sqlalchemy_url(os.environ["NEON_AIRFLOW_URL"]),
        "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN_ASYNC": async_url(os.environ["NEON_AIRFLOW_URL"]),
        "AIRFLOW__API_AUTH__JWT_SECRET": jwt_secret(pw),
        "AIRFLOW__API__SECRET_KEY": jwt_secret(pw + ":api"),
    })


def _migrate() -> None:
    subprocess.run(["airflow", "db", "migrate"], check=True)


@app.function(cpu=0.25, memory=512, timeout=300)
def ping(info: dict) -> dict:
    import platform

    return {"pong": True, "modal_host": platform.node(), "received": info}


# ---------- pipeline steps ----------

def _run(experiment: str, seed: int) -> str:
    from perception.pipeline.steps import run_name

    return run_name(experiment, seed)


@app.function(image=pipe_image, cpu=4, memory=8192, timeout=3 * 3600, **STEP)
def p_sync_in(experiment: str, seed: int) -> dict:
    """Drive -> Volume: the Phase 3 training files (+ teacher depth maps) and the production
    run's files, earlier partial outputs of this run (resume)."""
    from perception.pipeline.steps import HANDOFF, PROD_DEPTH_BOXES, PROD_RUN

    A.sync_in.local(experiment, [seed])
    run = _run(experiment, seed)
    A._rclone(os.environ["DRIVE_REMOTE"], DRIVE,
              sync_in_extra(run, PROD_RUN, PROD_DEPTH_BOXES, HANDOFF))
    drive_volume.commit()
    missing = [p for p in (f"runs/{PROD_RUN}/ckpts/best.ckpt", f"runs/{PROD_RUN}/preds_val.parquet",
                           PROD_DEPTH_BOXES) if not (Path(DRIVE) / p).exists()]
    if missing:
        raise FileNotFoundError(f"production files not on Drive: {missing}")
    return {"run": run, "synced": True}


@app.function(image=pipe_image, cpu=8, memory=32768, timeout=3600, **STEP)
def p_validate() -> dict:
    from perception.pipeline.steps import validate

    A._prepare_splits()
    return validate(Path(DRIVE) / "data/manifest", "data/splits/splits.parquet",
                    "data/hard_cases/hard_cases.parquet", "dvc.lock")


@app.function(image=pipe_image, gpu=A.GPU, cpu=8, memory=32768, timeout=24 * 3600,
              retries=modal.Retries(max_retries=2, initial_delay=30.0),
              single_use_containers=True, **STEP)
def p_train(experiment: str, seed: int) -> dict:
    """The Phase 3 training step (resumes from last.ckpt after a retry; skips if finished)."""
    t0 = time.time()
    run = A.train.local(experiment, seed)
    drive_volume.commit()
    return {"run": run, "gpu": A.GPU, "minutes": round((time.time() - t0) / 60, 1)}


def _eval_paths(run: str) -> tuple[Path, Path]:
    from perception.pipeline.steps import HANDOFF

    out = Path(DRIVE) / HANDOFF / run
    out.mkdir(parents=True, exist_ok=True)
    return out, Path(MODELS) / "candidates" / run


@app.function(image=eval_image, gpu=EVAL_GPU, cpu=8, memory=32768, timeout=4 * 3600,
              single_use_containers=True, **STEP)
def p_evaluate(experiment: str, seed: int) -> dict:
    """Candidate vs production, measured here (DECISIONS "Phase 7 step 3 design")."""
    import dataclasses
    import gc

    import pandas as pd
    import torch

    from perception.data.dataset import load_boxes, load_split_names
    from perception.depth.evaluate import d1_predict_fn, per_box_distances
    from perception.depth.pseudo_labels import (
        LABEL_HW,
        run_shards,
        shard_names,
        shards_todo,
        write_meta,
    )
    from perception.depth.store import DepthStore, build_local_store
    from perception.eval.coco import load_eval_boxes
    from perception.eval.predictions import load_predictions
    from perception.export.onnx_export import export_onnx, load_checkpoint_model
    from perception.export.trunk import export_trunk
    from perception.pipeline import steps
    from perception.serve import golden as G
    from perception.serve import registry as R
    from perception.serve.config import load_config
    from perception.serve.engine import Engine
    from perception.train.module import DetectorModule

    run = _run(experiment, seed)
    out_dir, cand_dir = _eval_paths(run)
    done = out_dir / "evaluate.json"
    if done.exists():
        print(f"{run}: evaluate.json exists, skipping")
        return json.loads(done.read_text())
    t_start = time.time()
    os.chdir(REPO)
    A._prepare_splits()
    images_dir = A._prepare_images()
    run_dir, prod_dir = Path(DRIVE) / "runs" / run, Path(DRIVE) / "runs" / steps.PROD_RUN
    ckpt = run_dir / "ckpts/best.ckpt"
    manifest = Path(DRIVE) / "data/manifest"
    res: dict = {"run": run, "production_run": steps.PROD_RUN, "gpu": EVAL_GPU}

    # 1. hard-case predictions for both models (production: no MLflow logging on its old run)
    env = {**os.environ, "MLFLOW_TRACKING_URI": os.environ["NEON_MLFLOW_URL"]}
    for r, extra in ((run, []), (steps.PROD_RUN, ["tracking.enabled=false"])):
        subprocess.run(["python", "-m", "perception.eval.run_eval", f"experiment={experiment}",
                        f"run_name={r}", "eval_set=hard", *extra], check=True, env=env, cwd=REPO)
    drive_volume.commit()
    res["hard_cases_mAP"] = {
        "candidate": float(pd.read_csv(run_dir / "slices_hard.csv", index_col=0).loc["all", "mAP"]),
        "production": float(pd.read_csv(prod_dir / "slices_hard.csv", index_col=0).loc["all", "mAP"])}
    print("hard-case mAP", res["hard_cases_mAP"], flush=True)

    # 2. depth: candidate val maps -> per-box delta1 vs the teacher; production from notebook 17
    val = load_split_names("data/splits/splits.parquet", "val")
    large = DepthStore(build_local_store(Path(DRIVE) / steps.DEPTH_LABELS,
                                         "/content/local/depth/large_320x180.npy"))
    maps_dir = Path(DRIVE) / f"data/depth/val_{run}_320x180"
    write_meta(maps_dir, {"model": str(ckpt), "label_hw": list(LABEL_HW), "dtype": "float16",
                          "units": "metres", "shard_size": 500, "images": len(val),
                          "image_list": "val split (sorted)"})
    shards = shard_names(val, 500)
    todo = shards_todo(maps_dir, shards)
    if todo:
        mod = DetectorModule.load_from_checkpoint(str(ckpt), map_location="cuda").eval()
        run_shards(d1_predict_fn(mod.model), images_dir, maps_dir, shards, todo,
                   batch_size=8, num_workers=2)
        del mod
        gc.collect()
        torch.cuda.empty_cache()
        drive_volume.commit()
    cand_maps = DepthStore(build_local_store(maps_dir, f"/content/local/depth/val_{run}.npy"))
    tod = pd.read_parquet(manifest / "images", columns=["image_name", "timeofday"])
    tod["timeofday"] = tod["timeofday"].astype(str)
    boxes = load_boxes(manifest, val).merge(tod, on="image_name", how="left")
    boxes = per_box_distances(large.get, boxes, col="large")
    boxes = per_box_distances(cand_maps.get, boxes, col="cand")
    boxes.to_parquet(out_dir / "per_box_distances.parquet")
    prod_boxes = pd.read_parquet(Path(DRIVE) / steps.PROD_DEPTH_BOXES)
    res["depth_delta1"] = {"candidate": steps.depth_delta1(boxes, "cand"),
                           "production": steps.depth_delta1(prod_boxes, "d1"),
                           "boxes": len(boxes)}
    print("depth delta1", res["depth_delta1"], flush=True)

    # 3. Platt on val (candidate; production keeps its registered a, b)
    gt_val = load_eval_boxes(manifest, val)
    res["platt"] = steps.platt_on_val(gt_val, load_predictions(run_dir / "preds_val.parquet"), val)
    print("platt", res["platt"], flush=True)

    # 4. bundle files: slim ckpt, trunk ONNX, full ONNX (same names as the v1 bundle)
    cand_dir.mkdir(parents=True, exist_ok=True)
    slim = cand_dir / R.BUNDLE_FILES["ckpt"]
    if not slim.exists():
        R.slim_checkpoint(ckpt, slim)
    model = load_checkpoint_model(slim)
    for key, fn in (("trunk_onnx", export_trunk), ("onnx", export_onnx)):
        if not (cand_dir / R.BUNDLE_FILES[key]).exists():
            fn(model, cand_dir / R.BUNDLE_FILES[key])
    serving_volume.commit()

    # 5. golden: CPU ONNX vs PyTorch on 10 golden frames; expected JSON for this model (CPU)
    gdir = Path(MODELS) / "golden" / GOLDEN_VIDEO
    res["golden"] = steps.golden_parity(model, cand_dir / R.BUNDLE_FILES["onnx"], gdir)
    del model
    gc.collect()
    cpu_cfg = dataclasses.replace(load_config(f"{REPO}/configs/serve/cpu.yaml", env={}),
                                  model_name=run, model_dir=cand_dir,
                                  platt=(res["platt"]["a"], res["platt"]["b"]))
    G.make(gdir, cand_dir / "golden_expected.json", cfg=cpu_cfg)
    print("golden", res["golden"]["pass"], res["golden"]["summary"], flush=True)

    # 6. server latency, both models as served (TensorRT trunk fp16 + PyTorch fp16 heads),
    #    in this container, interleaved on the golden clip
    gpu_cfg = load_config(f"{REPO}/configs/serve/gpu.yaml", env={})
    engines = {"production": Engine(dataclasses.replace(gpu_cfg, model_dir=Path(MODELS) / "d1_s42")),
               "candidate": Engine(dataclasses.replace(
                   gpu_cfg, model_name=run, model_dir=cand_dir,
                   platt=(res["platt"]["a"], res["platt"]["b"])))}
    for e in engines.values():
        e.warmup()
    serving_volume.commit()           # TensorRT engine cache of the candidate
    frames = [p.read_bytes() for p in sorted(gdir.glob("*.jpg"))]
    res["latency"] = steps.server_latency(engines, frames, rounds=2)
    res["providers"] = {k: e.provider for k, e in engines.items()}
    c = res["latency"]["candidate"]
    res["golden"]["engine_ok"] = bool(c["frames"] == 2 * len(frames) and c["objects_per_frame"] > 0)
    print("latency", res["latency"], flush=True)

    res["minutes"] = round((time.time() - t_start) / 60, 1)
    done.write_text(json.dumps(res, indent=1, default=str))
    drive_volume.commit()
    return res


def _mlflow_client():
    import mlflow

    from perception.train.tracking import sqlalchemy_uri

    mlflow.set_tracking_uri(sqlalchemy_uri(os.environ["NEON_MLFLOW_URL"]))
    return mlflow.MlflowClient()


@app.function(image=pipe_image, cpu=4, memory=8192, timeout=3600, **STEP)
def p_register(experiment: str, seed: int, git_sha: str) -> dict:
    """Candidate bundle -> `perception-d1` new version, alias `candidate` (idempotent)."""
    import pandas as pd
    import yaml

    from perception.pipeline import steps
    from perception.serve import registry as R
    from perception.train.tracking import get_or_create_experiment, saved_run_id

    os.chdir(REPO)
    run = _run(experiment, seed)
    out_dir, cand_dir = _eval_paths(run)
    ev = json.loads((out_dir / "evaluate.json").read_text())
    run_dir = Path(DRIVE) / "runs" / run
    files = {k: cand_dir / name for k, name in R.BUNDLE_FILES.items()}
    outs = R.dvc_outs("dvc.lock")
    lineage = {"train_run_id": saved_run_id(run_dir), "train_run_name": run,
               "train_experiment": experiment, "seed": seed, "git_commit": git_sha,
               "dvc_splits_md5": outs["data/splits/splits.parquet"],
               "dvc_hard_cases_md5": outs["data/hard_cases/hard_cases.parquet"],
               "ckpt_drive_path": f"runs/{run}/ckpts/best.ckpt",
               "platt_fit": "val (Phase 7 pipeline, evaluate step)",
               "tracker_tuned_on": "50 MOT val tune videos (Phase 5 step 4)",
               "pipeline": "Airflow DAG perception_pipeline (Phase 7)"}
    serve_cfg = yaml.safe_load(Path("configs/serve/gpu.yaml").read_text())
    serving = {"backend": serve_cfg["backend"], "input_wh": serve_cfg["input_wh"],
               "platt": {"a": round(ev["platt"]["a"], 4), "b": round(ev["platt"]["b"], 4)},
               "score_min": serve_cfg["score_min"], "min_confidence": serve_cfg["min_confidence"],
               "tracker": serve_cfg["tracker"]}
    metrics = steps.model_metrics(pd.read_csv(run_dir / "slices_val.csv", index_col=0),
                                  ev["hard_cases_mAP"]["candidate"],
                                  ev["depth_delta1"]["candidate"], ev["platt"],
                                  ev["latency"]["candidate"])
    card = R.build_card(files, metrics, lineage, serving, alias="candidate")
    exp_id = get_or_create_experiment(os.environ["NEON_MLFLOW_URL"], R.EXPERIMENT,
                                      f"{DRIVE}/mlflow-artifacts")
    version, created = R.register_bundle(_mlflow_client(), cand_dir, card, exp_id,
                                         alias="candidate", run_name=f"{run}_serving")
    serving_volume.commit()
    drive_volume.commit()
    return {"version": version, "created": created, "metrics": metrics}


@app.function(image=pipe_image, cpu=32, memory=65536, timeout=4 * 3600, **STEP)
def p_gate(experiment: str, seed: int, version: str, apply: bool = True) -> dict:
    """Promotion gate: evidence -> decision -> MLflow tags / aliases + report.
    `apply=False` (dry run): decision and report only, the registry is not touched."""
    import pandas as pd

    from perception.data.dataset import load_hard_case_names, load_split_names
    from perception.eval.coco import load_eval_boxes
    from perception.eval.predictions import load_predictions
    from perception.pipeline import steps
    from perception.registry import gate as G

    os.chdir(REPO)
    A._prepare_splits()
    run = _run(experiment, seed)
    out_dir, _ = _eval_paths(run)
    report_path = out_dir / f"gate_v{version}.json"
    if report_path.exists():
        print(f"{report_path.name} exists: gate already ran for v{version}")
        return json.loads(report_path.read_text())
    cfg = G.load_config(f"{REPO}/configs/gate.yaml")
    ev = json.loads((out_dir / "evaluate.json").read_text())
    manifest = Path(DRIVE) / "data/manifest"
    val = load_split_names("data/splits/splits.parquet", "val")
    hard = load_hard_case_names("data/hard_cases/hard_cases.parquet")
    boxes = load_eval_boxes(manifest, val + hard)
    images = pd.read_parquet(manifest / "images", columns=["image_name", "timeofday", "weather"])
    images[["timeofday", "weather"]] = images[["timeofday", "weather"]].astype(str)

    def dets(r: str) -> pd.DataFrame:
        d = Path(DRIVE) / "runs" / r
        return pd.concat([load_predictions(d / "preds_val.parquet"),
                          load_predictions(d / "preds_hard.parquet")], ignore_index=True)

    g = ev["golden"]
    evidence = G.collect_evidence(
        boxes, dets(steps.PROD_RUN), dets(run), val, hard,
        prod_extra={"depth_delta1": ev["depth_delta1"]["production"],
                    "server_p50_ms": ev["latency"]["production"]["server_p50_ms"],
                    "golden_pass": True},   # v1 passes the CI golden gate (commit b0c0994)
        cand_extra={"depth_delta1": ev["depth_delta1"]["candidate"],
                    "server_p50_ms": ev["latency"]["candidate"]["server_p50_ms"],
                    "golden_pass": bool(g["pass"] and g.get("engine_ok"))},
        images=images, cfg=cfg, n_jobs=32)
    evidence["latency"] = ev["latency"]
    decision = G.decide(evidence, cfg)
    G.write_report(report_path, version, evidence, decision, cfg)
    applied = (G.apply_decision(_mlflow_client(), version, decision, cfg,
                                report_uri=f"Drive perception-service/{steps.HANDOFF}/{run}/"
                                           f"{report_path.name}")
               if apply else {"dry_run": True})
    report = json.loads(report_path.read_text())
    report["applied"] = applied
    report_path.write_text(json.dumps(report, indent=1, default=str))
    drive_volume.commit()
    print(f"gate v{version}: {decision['decision']} ({G.reason(decision)})", flush=True)
    return report


@app.function(image=pipe_image, cpu=4, memory=8192, timeout=3 * 3600, **STEP)
def p_sync_out(experiment: str, seed: int) -> dict:
    from perception.pipeline.steps import HANDOFF, PROD_RUN

    drive_volume.reload()
    run = _run(experiment, seed)
    A._rclone(DRIVE, os.environ["DRIVE_REMOTE"], sync_out_paths(run, PROD_RUN, HANDOFF))
    return {"to_drive": True}


REMOTE_STEPS = {"ping": ping, "sync_in": p_sync_in, "validate": p_validate, "train": p_train,
                "evaluate": p_evaluate, "register": p_register, "gate": p_gate,
                "sync_out": p_sync_out}


# ---------- Airflow ----------

@app.function(image=airflow_image, secrets=[secret], cpu=1, memory=2048, timeout=24 * 3600)
def run_dag(dag_id: str, conf: dict | None = None) -> dict:
    import importlib.util

    _airflow_env()
    _migrate()

    from perception.pipeline import hooks

    for name, fn in REMOTE_STEPS.items():
        hooks.register(name, fn.remote)

    path = Path(REPO, "airflow_dags", f"{dag_id}.py")
    spec = importlib.util.spec_from_file_location(dag_id, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from airflow.sdk import DAG

    dags = [v for v in vars(mod).values() if isinstance(v, DAG) and v.dag_id == dag_id]
    if not dags:
        raise RuntimeError(f"no DAG '{dag_id}' in {path}")
    t0 = time.time()
    dr = dags[0].test(run_conf=conf or {})
    tis = {ti.task_id: str(ti.state) for ti in dr.get_task_instances()} if dr else {}
    return {"dag_id": dag_id, "run_id": getattr(dr, "run_id", None),
            "state": str(getattr(dr, "state", None)), "tasks": tis,
            "minutes": round((time.time() - t0) / 60, 1)}


@app.function(image=airflow_image, secrets=[secret], cpu=1, memory=2048, timeout=3600,
              max_containers=1, scaledown_window=300)
@modal.concurrent(max_inputs=50)
@modal.web_server(UI_PORT, startup_timeout=300)
def ui() -> None:
    _airflow_env()
    _migrate()
    subprocess.Popen(["airflow", "api-server", "--port", str(UI_PORT), "--host", "0.0.0.0"])


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=LOCAL_REPO, text=True).strip()


@app.function(image=pipe_image, secrets=[secret], cpu=1, memory=2048, timeout=600)
def registry_status(model_name: str = "perception-d1") -> dict:
    """Every registry version with its aliases and gate tags (read only)."""
    client = _mlflow_client()
    rm = client.get_registered_model(model_name)
    aliases = {}
    for a, v in (rm.aliases or {}).items():
        aliases.setdefault(str(v), []).append(a)
    out = []
    for mv in sorted(client.search_model_versions(f"name = '{model_name}'"),
                     key=lambda m: int(m.version)):
        out.append({"version": str(mv.version), "aliases": aliases.get(str(mv.version), []),
                    "run_id": mv.run_id,
                    "tags": {k: v for k, v in mv.tags.items()
                             if k.startswith("gate") or k in ("git_commit", "train_run_id")}})
    return {"model": model_name, "versions": out}


@app.function(image=airflow_image, secrets=[secret], cpu=1, memory=2048, timeout=600)
def dag_runs(dag_id: str = "perception_pipeline", fail_stale_before: str | None = None) -> list:
    """DAG runs with their task states. `fail_stale_before` (ISO time): runs still marked
    running that started before it are set to failed (left behind by a container restart)."""
    _airflow_env()
    from datetime import datetime

    from airflow.models.dagrun import DagRun
    from airflow.utils.session import create_session
    from airflow.utils.state import DagRunState

    rows = []
    with create_session() as session:
        runs = session.query(DagRun).filter(DagRun.dag_id == dag_id).order_by(DagRun.start_date).all()
        for dr in runs:
            if (fail_stale_before and dr.state == DagRunState.RUNNING and dr.start_date
                    and dr.start_date < datetime.fromisoformat(fail_stale_before)):
                dr.state = DagRunState.FAILED
                dr.end_date = dr.end_date or dr.start_date
            rows.append({"run_id": dr.run_id, "state": str(dr.state),
                         "start": str(dr.start_date), "end": str(dr.end_date),
                         "tasks": {ti.task_id: str(ti.state)
                                   for ti in dr.get_task_instances(session=session)}})
    return rows


@app.local_entrypoint()
def main(step: str = "smoke", experiment: str = "d1_depth", seed: int = 44,
         minutes: int = 0, fail_stale: str = "") -> None:
    url = ui.get_web_url()
    print(f"Airflow UI (user admin, your Airflow password): {url}")
    if step == "smoke":
        result = run_dag.remote("perception_smoke")
    elif step == "pipeline":
        sha = _git("rev-parse", "HEAD")
        if _git("status", "--porcelain", "--", "src", "configs", "airflow_dags", "modal_app"):
            print("note: uncommitted changes in src/configs/airflow_dags/modal_app: the model "
                  "card records the commit with a '-dirty' suffix")
            sha += "-dirty"
        conf = {"experiment": experiment, "seed": seed, "git_sha": sha}
        result = run_dag.remote("perception_pipeline", conf)
    elif step == "dryrun":
        # Pieces without Airflow, training or the registry, on an already trained run
        # (D1 s43): sync_in -> validate -> evaluate -> gate decision (not applied).
        result = None
        for name, fn, args in [("sync_in", p_sync_in, (experiment, seed)),
                               ("validate", p_validate, ()),
                               ("evaluate", p_evaluate, (experiment, seed)),
                               ("gate (dry run)", p_gate, (experiment, seed, "dryrun", False))]:
            t0 = time.time()
            out = fn.remote(*args)
            short = {k: out.get(k) for k in ("decision", "reason")} if name.startswith("gate") else out
            print(f"[{name}] {time.time() - t0:.0f} s\n{json.dumps(short, indent=1, default=str)[:4000]}",
                  flush=True)
    elif step == "status":
        result = None
        print(json.dumps({"registry": registry_status.remote(),
                          "dag_runs": dag_runs.remote("perception_pipeline", fail_stale or None)},
                         indent=1, default=str))
    elif step == "ui":
        result = None
        minutes = minutes or 15
    else:
        raise SystemExit("--step must be smoke, pipeline, dryrun, status or ui")
    if result is not None:
        print(json.dumps(result, indent=1))
        if "success" not in result["state"]:
            raise SystemExit(f"DAG did not succeed: {result['state']}")
    if minutes > 0:
        print(f"UI stays up for {minutes} min (Ctrl-C to stop sooner): {url}")
        try:
            time.sleep(60 * minutes)
        except KeyboardInterrupt:
            pass
