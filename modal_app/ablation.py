"""Run one Phase 3 ablation on Modal, as notebooks/11_ablation.ipynb does on Colab.

From the repo root on the laptop (setup: modal_app/README.md):

    modal run --detach modal_app/ablation.py                                # A1, seeds 42 + 43
    modal run --detach modal_app/ablation.py --experiment a1_size --seeds 42,43
    modal run --detach modal_app/ablation.py --experiment a1_size --seeds 42,43,44 --final-test  # B2
    modal run --detach modal_app/ablation.py --tune-demo                    # Ray Tune demo, 8 trials

Everything runs inside Modal, so the laptop can close once the run has started:

  1. sync_in   rclone: Google Drive -> Modal Volume. The Volume is mounted at
               /content/drive/MyDrive/perception-service, the same path as on Colab, so the
               training code, the DVC store and the MLflow artifact paths work unchanged.
  2. train     one GPU container per seed, in parallel: `python -m perception.train.run`
               (same command as notebook section 5; resumes from last.ckpt after a retry).
  3. summary   perception.eval.ablation_summary (same code as notebook sections 6-7).
  4. sync_out  rclone: Volume -> Drive (new runs, MLflow artifacts, results.csv, handoff).

With --final-test (B2, Phase 3 step 5; test used once), between 3 and 4:
  3a. test_predict  GPU: `perception.eval.run_eval ... eval_set=test +allow_test=true` on <exp>_s42
  3b. test_report   CPU: perception.eval.final_test (bootstrap vs B1 on test, Platt refit on val)

MLflow runs go to the same Neon database (secret NEON_MLFLOW_URL).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

DRIVE = "/content/drive/MyDrive/perception-service"  # same path as on Colab
REPO = "/root/repo"
LOCAL_IMAGES = "/content/local"                        # ensure_local_images() default
# GPU type: L4 by default; for another one set $env:MODAL_GPU="A100" before `modal run`.
GPU = os.environ.get("MODAL_GPU", "L4")
SECRET = "perception-service"
LOCAL_REPO = Path(__file__).resolve().parents[1]

B1_FILES = ["runs/b1/preds_val.parquet", "runs/b1/slices_val.csv", "runs/b1/mlflow_run_id.txt",
            *[f"runs/{r}/{f}" for r in ("b1_s43", "b1_s44")
              for f in ("slices_val.csv", "mlflow_run_id.txt")]]
DVC_OUTS = ["data/splits/splits.parquet", "data/hard_cases/hard_cases.parquet"]
B1_TEST_PREDS = "runs/b1/preds_test.parquet"   # Phase 2's one-time B1 test predictions
FINAL_HANDOFF = "handoff/phase3/b2"
DEPTH_LABELS = "data/depth/large_320x180"      # teacher depth maps (Phase 4), for depth runs


# ---------- pure helpers (tested in tests/test_modal_app.py) ----------

def dvc_md5s(lock_text: str, outs: list[str] = DVC_OUTS) -> dict[str, str]:
    """md5 of each DVC output, from dvc.lock."""
    import yaml

    lock = yaml.safe_load(lock_text)
    found = {o["path"]: o["md5"] for st in lock["stages"].values() for o in st.get("outs", [])}
    return {p: found[p] for p in outs}


def dvc_store_paths(md5: str) -> list[str]:
    """Where a file sits in the DVC remote (DVC 3 layout first, then the DVC 2 layout)."""
    return [f"dvc-store/files/md5/{md5[:2]}/{md5[2:]}", f"dvc-store/{md5[:2]}/{md5[2:]}"]


def sync_in_includes(experiment: str, seeds: list[int], md5s: dict[str, str],
                     final_test: bool = False, depth: bool = False) -> list[str]:
    """Drive files the run needs (rclone --include patterns, relative to perception-service/).
    `depth`: the experiment trains a depth head (needs the teacher maps, ~2.5 GB)."""
    inc = ["data/manifest/**", "data/images/images_subset.zip", "data/images/images_subset.json",
           "experiments/results.csv", *B1_FILES]
    if depth:
        inc.append(f"{DEPTH_LABELS}/**")
    if final_test:
        inc += [B1_TEST_PREDS, f"{FINAL_HANDOFF}/**"]
    for md5 in md5s.values():
        inc += dvc_store_paths(md5)
    inc += [f"runs/{experiment}_s{s}/**" for s in seeds]  # earlier partial runs -> resume
    return inc


def sync_out_includes(experiment: str, seeds: list[int], final_test: bool = False) -> list[str]:
    """New files to copy back to Drive (rclone copy never deletes anything on Drive)."""
    out = [*[f"runs/{experiment}_s{s}/**" for s in seeds], "mlflow-artifacts/**",
           "experiments/results.csv", f"handoff/phase3/{experiment}/**"]
    return out + [f"{FINAL_HANDOFF}/**"] if final_test else out


# ---------- Modal setup ----------

app = modal.App("perception-ablation")
volume = modal.Volume.from_name("perception-service-drive", create_if_missing=True, version=2)
secret = modal.Secret.from_name(SECRET, required_keys=["NEON_MLFLOW_URL", "RCLONE_CONF",
                                                       "DRIVE_REMOTE"])
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("rclone")
    .pip_install("torch>=2.4", "torchvision>=0.19", "lightning>=2.4", "hydra-core>=1.3",
                 "mlflow>=2.16", "psycopg[binary]>=3.1", "pycocotools>=2.0.7", "pandas>=2.0",
                 "pyarrow>=14", "pyyaml>=6", "pillow>=10", "tqdm", "matplotlib",
                 "ray[tune]>=2.40")
    .env({"PYTHONPATH": f"{REPO}/src", "MLFLOW_DISABLE_AGENT_HINT": "1", "MPLBACKEND": "Agg"})
    .add_local_dir(LOCAL_REPO / "src", f"{REPO}/src",
                   ignore=["**/__pycache__", "**/*.egg-info"])
    .add_local_dir(LOCAL_REPO / "configs", f"{REPO}/configs")
    .add_local_file(LOCAL_REPO / "params.yaml", f"{REPO}/params.yaml")
    .add_local_file(LOCAL_REPO / "dvc.lock", f"{REPO}/dvc.lock")
    .add_local_file(LOCAL_REPO / "experiments/results.csv", f"{REPO}/experiments/results.csv")
)
COMMON = {"image": image, "volumes": {DRIVE: volume}, "secrets": [secret]}


def _rclone(src: str, dst: str, includes: list[str]) -> None:
    conf = Path.home() / ".config/rclone/rclone.conf"
    conf.parent.mkdir(parents=True, exist_ok=True)
    conf.write_text(os.environ["RCLONE_CONF"])
    cmd = ["rclone", "copy", src, dst, "--fast-list", "--transfers", "8", "--checkers", "16",
           "--stats", "60s", "--stats-one-line", "-v"]
    for pattern in includes:
        cmd += ["--include", pattern]
    print("$", " ".join(cmd[:4]), f"({len(includes)} include patterns)", flush=True)
    subprocess.run(cmd, check=True)


def _prepare_splits() -> None:
    """splits.parquet + hard_cases.parquet from the DVC store on the Volume, md5 checked against
    dvc.lock (what `dvc pull` does in the notebook)."""
    import hashlib
    import shutil

    os.chdir(REPO)
    for out, md5 in dvc_md5s(Path("dvc.lock").read_text()).items():
        src = next((Path(DRIVE) / p for p in dvc_store_paths(md5) if (Path(DRIVE) / p).exists()),
                   None)
        if src is None:
            raise FileNotFoundError(f"{out} (md5 {md5}) not in the DVC store on the Volume")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, out)
        if hashlib.md5(Path(out).read_bytes()).hexdigest() != md5:
            raise ValueError(f"{out}: md5 does not match dvc.lock")


def _prepare_images() -> Path:
    """Images unzipped to the container's local disk, as ensure_local_images() does on Colab."""
    from perception.data.image_subset import ensure_local_images

    return ensure_local_images(Path(DRIVE) / "data/images/images_subset.zip",
                               Path(DRIVE) / "data/images/images_subset.json", LOCAL_IMAGES)


def _experiment_change(experiment: str) -> str:
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=f"{REPO}/configs", version_base="1.3"):
        cfg = compose("train", overrides=[f"experiment={experiment}"])
    if cfg.change == "none":
        raise ValueError(f"experiment {experiment} must set `change`")
    return cfg.change


def _experiment_depth_store(experiment: str) -> str | None:
    """Local .npy path of the teacher depth maps if the experiment trains a depth head."""
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=f"{REPO}/configs", version_base="1.3"):
        cfg = compose("train", overrides=[f"experiment={experiment}"])
    return cfg.data.get("depth_store") or None


def _prepare_depth(experiment: str) -> None:
    """Depth runs (Phase 4 D1 recipe, used by the Phase 7 pipeline): join the teacher shards
    from the Volume into the local .npy the config names (as notebook 16 does on Colab)."""
    store = _experiment_depth_store(experiment)
    if store:
        from perception.depth.store import build_local_store

        build_local_store(Path(DRIVE) / DEPTH_LABELS, store)


def _mlflow_client():
    import mlflow

    from perception.train.tracking import sqlalchemy_uri

    mlflow.set_tracking_uri(sqlalchemy_uri(os.environ["NEON_MLFLOW_URL"]))
    return mlflow.MlflowClient()


@app.function(**COMMON, cpu=4, memory=8192, timeout=3 * 3600)
def sync_in(experiment: str, seeds: list[int], final_test: bool = False) -> None:
    md5s = dvc_md5s(Path(f"{REPO}/dvc.lock").read_text())
    depth = _experiment_depth_store(experiment) is not None
    _rclone(os.environ["DRIVE_REMOTE"], DRIVE,
            sync_in_includes(experiment, seeds, md5s, final_test, depth=depth))
    volume.commit()
    need = ["data/images/images_subset.zip", *B1_FILES, *([B1_TEST_PREDS] if final_test else [])]
    missing = [f for f in need if not (Path(DRIVE) / f).exists()]
    if missing:
        raise FileNotFoundError(f"not found on Drive ({os.environ['DRIVE_REMOTE']}): {missing}")


@app.function(**COMMON, gpu=GPU, cpu=8, memory=32768, timeout=24 * 3600,
              retries=modal.Retries(max_retries=2, initial_delay=30.0),
              single_use_containers=True)
def train(experiment: str, seed: int) -> str:
    run_name = f"{experiment}_s{seed}"
    if (Path(DRIVE) / f"runs/{run_name}/slices_val.csv").exists():
        print(f"{run_name}: already finished, skipping")
        return run_name
    _prepare_splits()
    _prepare_images()
    _prepare_depth(experiment)
    env = {**os.environ, "MLFLOW_TRACKING_URI": os.environ["NEON_MLFLOW_URL"]}
    cmd = ["python", "-m", "perception.train.run", f"experiment={experiment}", f"seed={seed}",
           f"run_name={run_name}"]
    print("$", " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, check=True, env=env, cwd=REPO)
    finally:
        volume.commit()  # checkpoints are also committed in the background while training
    return run_name


@app.function(**COMMON, cpu=16, memory=32768, timeout=4 * 3600)
def summary(experiment: str, seeds: list[int], git_sha: str) -> list[str]:
    from perception.eval.ablation_summary import summarize_ablation, verdict_lines
    from perception.train.tracking import saved_run_id

    _prepare_splits()
    client = _mlflow_client()
    for s in seeds:
        rid = saved_run_id(Path(DRIVE) / f"runs/{experiment}_s{s}")
        if rid:
            client.set_tag(rid, "platform", "modal")
            client.set_tag(rid, "git_sha", git_sha)
    report, _ = summarize_ablation(
        DRIVE, experiment, _experiment_change(experiment), seeds, "data/splits/splits.parquet",
        Path(DRIVE) / "data/manifest", client=client, repo_results="experiments/results.csv",
        progress=False, extra={"platform": f"Modal {GPU}", "git_sha": git_sha})
    volume.commit()
    print(report.to_string(float_format="{:.4f}".format))
    return verdict_lines(report, experiment)


@app.function(**COMMON, gpu=GPU, cpu=8, memory=32768, timeout=3 * 3600,
              single_use_containers=True)
def test_predict(experiment: str) -> str:
    """B2 test predictions, once: run_eval on <experiment>_s42 (reuses saved predictions)."""
    run_name = f"{experiment}_s42"
    if (Path(DRIVE) / f"runs/{run_name}/preds_test.parquet").exists():
        print(f"{run_name}: test predictions already saved, not predicting again")
        return run_name
    _prepare_splits()
    _prepare_images()
    env = {**os.environ, "MLFLOW_TRACKING_URI": os.environ["NEON_MLFLOW_URL"]}
    cmd = ["python", "-m", "perception.eval.run_eval", f"experiment={experiment}",
           f"run_name={run_name}", "eval_set=test", "+allow_test=true"]
    print("$", " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, check=True, env=env, cwd=REPO)
    finally:
        volume.commit()
    return run_name


@app.function(**COMMON, cpu=16, memory=32768, timeout=4 * 3600)
def test_report(experiment: str, git_sha: str) -> list[str]:
    """B2 vs B1 on test (200-resample paired bootstrap), Platt refit on val, handoff."""
    import datetime

    from perception.eval.final_test import final_test_report, headline
    from perception.train.tracking import saved_run_id

    _prepare_splits()
    run_name = f"{experiment}_s42"
    report = final_test_report(DRIVE, run_name, "data/splits/splits.parquet",
                               Path(DRIVE) / "data/manifest", progress=False,
                               extra={"platform": f"Modal {GPU}", "git_sha": git_sha})
    volume.commit()
    rid = saved_run_id(Path(DRIVE) / f"runs/{run_name}")
    if rid:
        client = _mlflow_client()
        for k, row in report["test_overall_ci"].items():
            client.log_metric(rid, f"test/{k}", float(row["b"]))
        for k in ["platt_a", "platt_b", "test_ece_raw", "test_ece_platt"]:
            client.log_metric(rid, f"calib/{k}", float(report["calibration"][k]))
        client.set_tag(rid, "test_evaluated", datetime.date.today().isoformat())
        client.set_tag(rid, "role", "B2")
        for f in (Path(DRIVE) / f"runs/{run_name}/test").iterdir():
            client.log_artifact(rid, str(f), artifact_path="test")
    return headline(report)


@app.function(**COMMON, gpu=GPU, cpu=8, memory=32768, timeout=12 * 3600,
              single_use_containers=True)
def tune_demo(num_samples: int, git_sha: str) -> list[str]:
    """Phase 3 step 6: Ray Tune demo sweep, trials one after another on one GPU.
    Finished trials are skipped on a re-run (seeded search, same trial folders)."""
    import json

    _prepare_splits()
    _prepare_images()
    env = {**os.environ, "MLFLOW_TRACKING_URI": os.environ["NEON_MLFLOW_URL"],
           "RAY_CHDIR_TO_TRIAL_DIR": "0"}
    cmd = ["python", "-m", "perception.train.tune_demo", "--num-samples", str(num_samples),
           "--cpus", "6"]
    print("$", " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, check=True, env=env, cwd=REPO)
    finally:
        volume.commit()
    out = Path(DRIVE) / "handoff/phase3/tune_demo"
    summary = json.loads((out / "tune_demo_summary.json").read_text())
    summary.update({"platform": f"Modal {GPU}", "git_sha": git_sha})
    (out / "tune_demo_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    volume.commit()
    b = summary["best"]
    return [f"best: lr {b['lr']:.4g}, wd {b['weight_decay']:.2g}, val mAP {b['val_mAP']:.4f}",
            f"default (lr 0.01, wd 1e-4): val mAP {summary['default_val_mAP']}",
            f"best - default: {summary['best_minus_default']} ({summary['note']})"]


@app.function(**COMMON, cpu=1, memory=2048, timeout=13 * 3600)
def tune_pipeline(num_samples: int, git_sha: str) -> list[str]:
    print("[1/3] Drive -> Volume (tune demo)", flush=True)
    sync_in.remote("tune_demo", [])
    print(f"[2/3] Ray Tune demo: {num_samples} trials, one at a time on {GPU}", flush=True)
    lines = tune_demo.remote(num_samples, git_sha)
    print("\n".join(lines), flush=True)
    print("[3/3] Volume -> Drive", flush=True)
    volume_out = ["runs/tune_demo_*/**", "handoff/phase3/tune_demo/**", "mlflow-artifacts/**"]
    sync_paths.remote(volume_out)
    print("Done. Handoff on Drive: handoff/phase3/tune_demo/", flush=True)
    return lines


@app.function(**COMMON, cpu=4, memory=8192, timeout=3 * 3600)
def sync_paths(includes: list[str]) -> None:
    volume.reload()
    _rclone(DRIVE, os.environ["DRIVE_REMOTE"], includes)


@app.function(**COMMON, cpu=4, memory=8192, timeout=3 * 3600)
def sync_out(experiment: str, seeds: list[int], final_test: bool = False) -> None:
    volume.reload()
    _rclone(DRIVE, os.environ["DRIVE_REMOTE"], sync_out_includes(experiment, seeds, final_test))


@app.function(**COMMON, cpu=1, memory=2048, timeout=24 * 3600)
def pipeline(experiment: str, seeds: list[int], git_sha: str,
             final_test: bool = False) -> list[str]:
    """Runs remotely, so the steps go on after the laptop disconnects (modal run --detach)."""
    print(f"[1/4] Drive -> Volume ({experiment}, seeds {seeds})", flush=True)
    sync_in.remote(experiment, seeds, final_test)
    print(f"[2/4] training {len(seeds)} seeds in parallel on {GPU}", flush=True)
    calls = [train.spawn(experiment, s) for s in seeds]
    done = [c.get() for c in calls]
    print("      finished:", done, flush=True)
    print("[3/4] summary vs B1 (200-resample bootstrap)", flush=True)
    lines = summary.remote(experiment, seeds, git_sha)
    print("\n".join(lines), flush=True)
    if final_test:
        print(f"[3a] B2 test predictions, once ({experiment}_s42, {GPU})", flush=True)
        test_predict.remote(experiment)
        print("[3b] B2 vs B1 on test + Platt refit", flush=True)
        test_lines = test_report.remote(experiment, git_sha)
        print("\n".join(test_lines), flush=True)
        lines = lines + test_lines
    print("[4/4] Volume -> Drive", flush=True)
    sync_out.remote(experiment, seeds, final_test)
    print(f"Done. Handoff on Drive: handoff/phase3/{experiment}/", flush=True)
    return lines


@app.local_entrypoint()
def main(experiment: str = "a1_size", seeds: str = "42,43", final_test: bool = False,
         tune_demo: bool = False, num_samples: int = 8):
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], check=False, capture_output=True,
                              text=True, cwd=LOCAL_REPO).stdout.strip()

    sha = git("rev-parse", "HEAD") or "unknown"
    dirty = git("status", "--porcelain", "--", "src", "configs")
    if dirty:
        print("WARNING: uncommitted changes in src/ or configs/ are used for this run:\n" + dirty)
    if tune_demo:
        print(f"Starting the Ray Tune demo ({num_samples} trials) on {GPU} (git {sha[:8]}).")
        print("With --detach you can close the laptop; follow the logs in the Modal dashboard.")
        for line in tune_pipeline.remote(num_samples, sha):
            print(line)
        return
    seed_list = [int(s) for s in seeds.split(",")]
    if 42 not in seed_list:
        raise SystemExit("seed 42 is required: the bootstrap pairs B1 seed 42 with this seed 42")
    if final_test:
        print(f"FINAL TEST: {experiment}_s42 is B2 and is scored on test (used once).")
    print(f"Starting {experiment} seeds {seed_list} on {GPU} (git {sha[:8]}).")
    print("With --detach you can close the laptop; follow the logs in the Modal dashboard.")
    for line in pipeline.remote(experiment, seed_list, sha, final_test):
        print(line)
