"""Serve the model on a Modal T4 (Phase 6, step 5; DECISIONS.md "Phase 6 step 5 plan").

From the repo root on the laptop, in the `modal-env` venv (setup: modal_app/README.md):

    modal run modal_app/serve.py --step setup    # once: bundle + golden clip into the Volume (CPU)
    modal run modal_app/serve.py --step warm     # once: TensorRT engine + COCO weights (T4)
    modal deploy modal_app/serve.py              # the endpoint: FastAPI app on a T4
    modal run modal_app/serve.py --step check    # calls the endpoint -> reports/serve_check.json

Pieces:
  gpu_image   built from deploy/docker/Dockerfile.gpu, so the real serving image is tested
  Volume      `perception-serving` at /models:
                d1_s42/           the `perception-d1@production` bundle (+ trt_cache/)
                torch_home/       COCO weights (downloaded once when the checkpoint loads)
                golden/<video>/   golden clip: one MOT tune video (JPEG frames), reused in
                                  steps 6 (Locust) and 7 (CI regression gate)
  web         the FastAPI app (`perception.serve.app.create_app`) on one T4: Modal proxy auth
              on (Modal-Key / Modal-Secret headers), at most 1 container, stops after 5 idle min
  check       a CPU container in Modal calls the deployed URL: /health, /ready, /version,
              /predict, then streams the golden clip over WebSocket (server ms per stage)

Secrets: `perception-service` (NEON_MLFLOW_URL, RCLONE_CONF, DRIVE_REMOTE; as for the ablations)
and `perception-serve-auth` (MODAL_KEY, MODAL_SECRET: a proxy auth token, for `check` and Locust).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import modal

LOCAL_REPO = Path(__file__).resolve().parents[1]
REPO = "/root/repo"
MODELS = "/models"
BUNDLE_DIR = f"{MODELS}/d1_s42"
GOLDEN_DIR = f"{MODELS}/golden"
DRIVE_PREFIX = "/content/drive/MyDrive/perception-service/"   # MLflow artifact paths start here
MOT_ZIP = "data/raw/mot/images20-track-val-1.zip"
FRAME_RE = re.compile(r"(?:^|/)([0-9a-f]{8}-[0-9a-f]{8})/\1-(\d{7})\.jpg$")  # as track/detections.py
GPU = "T4"
NB22_SERVER_P50_MS = 65.8   # notebook 22, overlapped: trunk 22.2 + heads 40.0 + post 1.8 + track 1.8
PASS_FACTOR = 1.2


# ---------- pure helpers (tested in tests/test_modal_serve.py) ----------

def bundle_drive_path(source: str) -> str:
    """MLflow model version source (file:// URI on the Colab Drive path) -> path relative to
    the Drive folder `perception-service/` (what rclone needs)."""
    path = source.removeprefix("file://")
    if not path.startswith(DRIVE_PREFIX):
        raise ValueError(f"bundle is not on the perception-service Drive folder: {source}")
    return path[len(DRIVE_PREFIX):].rstrip("/")


def video_members(names: list[str], video: str) -> list[tuple[int, str]]:
    """Zip member names of one video's frames -> sorted (frame_index, member)."""
    out = []
    for n in names:
        hit = FRAME_RE.search(n)
        if hit and hit.group(1) == video:
            out.append((int(hit.group(2)) - 1, n))
    return sorted(out)


def summarize_timings(rows: list[dict], wall_s: float) -> dict:
    """Per-frame `timing_ms` dicts from /stream + wall seconds -> p50/p95 per stage, server
    total (model + post + track), FPS seen by the client, and the pass rule."""
    import numpy as np

    out = {"frames": len(rows), "wall_s": round(wall_s, 2),
           "client_fps": round(len(rows) / wall_s, 2) if wall_s > 0 else None}
    for k in ["decode", "model", "post", "track", "server", "client_rtt"]:
        vals = [r[k] for r in rows if k in r]
        if vals:
            out[f"{k}_p50"] = round(float(np.percentile(vals, 50)), 2)
            out[f"{k}_p95"] = round(float(np.percentile(vals, 95)), 2)
    limit = round(PASS_FACTOR * NB22_SERVER_P50_MS, 1)
    out["pass_rule"] = f"server_p50 <= {PASS_FACTOR} x notebook 22 ({NB22_SERVER_P50_MS} ms) = {limit} ms"
    out["pass"] = bool(out.get("server_p50") is not None and out["server_p50"] <= limit)
    return out


def server_ms(timing: dict) -> float:
    """Server time per frame without JPEG decode (as notebook 22's main thread)."""
    return sum(timing.get(k, 0.0) for k in ("model", "post", "track"))


# ---------- Modal setup ----------

app = modal.App("perception-serve")
volume = modal.Volume.from_name("perception-serving", create_if_missing=True, version=2)
drive_secret = modal.Secret.from_name("perception-service",
                                      required_keys=["NEON_MLFLOW_URL", "RCLONE_CONF", "DRIVE_REMOTE"])
auth_secret = modal.Secret.from_name("perception-serve-auth", required_keys=["MODAL_KEY", "MODAL_SECRET"])


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LOCAL_REPO, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001 - inside a container: no git, value comes from the image
        return os.environ.get("GIT_COMMIT", "unknown")


# The serving image itself. USER root: Modal runs its own runtime in the container and the
# Volume is owned by root (the image's non-root user is for plain Docker hosts).
# GIT_COMMIT goes in a small env layer, so a new commit does not rebuild the whole image.
gpu_image = (
    modal.Image.from_dockerfile(LOCAL_REPO / "deploy/docker/Dockerfile.gpu", context_dir=LOCAL_REPO)
    .dockerfile_commands(["USER root"])
    .env({"GIT_COMMIT": _git_commit(), "MLFLOW_DISABLE_TELEMETRY": "true"})
)

# Small CPU image for setup and check (no torch).
tool_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("rclone")
    .pip_install("mlflow>=2.16", "psycopg[binary]>=3.1", "pyyaml>=6", "numpy", "pandas>=2.0",
                 "httpx>=0.27", "websockets>=14")
    .env({"PYTHONPATH": f"{REPO}/src", "MLFLOW_DISABLE_AGENT_HINT": "1",
          "MLFLOW_DISABLE_TELEMETRY": "true"})
    .add_local_dir(LOCAL_REPO / "src", f"{REPO}/src", ignore=["**/__pycache__"])
    .add_local_file(LOCAL_REPO / "experiments/mot_split.csv", f"{REPO}/experiments/mot_split.csv")
)


def _rclone(src: str, dst: str, extra: list[str] = ()) -> None:
    conf = Path.home() / ".config/rclone/rclone.conf"
    conf.parent.mkdir(parents=True, exist_ok=True)
    conf.write_text(os.environ["RCLONE_CONF"])
    cmd = ["rclone", "copy", src, dst, "--transfers", "8", "--stats", "30s", "--stats-one-line",
           "-v", *extra]
    print("$ rclone copy", src.split(":")[-1], "->", dst, flush=True)
    subprocess.run(cmd, check=True)


@app.function(image=tool_image, volumes={MODELS: volume}, secrets=[drive_secret], cpu=4,
              memory=8192, timeout=3600)
def setup(model_name: str = "perception-d1", alias: str = "production") -> dict:
    """Bundle of `<model_name>@<alias>` from Drive into the Volume (sha256 checked) and the
    golden clip (first notebook-22 tune video) from the MOT zip. Skips what is already there."""
    import zipfile

    import mlflow
    import pandas as pd

    from perception.export.pipeline import pick_videos
    from perception.serve.registry import verify_bundle
    from perception.train.tracking import sqlalchemy_uri

    mlflow.set_tracking_uri(sqlalchemy_uri(os.environ["NEON_MLFLOW_URL"]))
    mv = mlflow.MlflowClient().get_model_version_by_alias(model_name, alias)
    remote = os.environ["DRIVE_REMOTE"].rstrip("/")
    card_path = Path(BUNDLE_DIR) / "model_card.json"
    have = json.loads(card_path.read_text())["registry"]["version"] if card_path.exists() else None
    if str(have) != str(mv.version):
        _rclone(f"{remote}/{bundle_drive_path(mv.source)}", BUNDLE_DIR)
    card = verify_bundle(BUNDLE_DIR)
    if str(card["registry"]["version"]) != str(mv.version):
        raise ValueError(f"bundle card says v{card['registry']['version']}, registry v{mv.version}")
    volume.commit()

    split = pd.read_csv(f"{REPO}/experiments/mot_split.csv")
    video = pick_videos(split)[0]
    gdir = Path(GOLDEN_DIR) / video
    if not (gdir / "clip.json").exists():
        tmp = Path("/tmp/mot")
        _rclone(f"{remote}/{Path(MOT_ZIP).parent.as_posix()}", str(tmp),
                ["--include", Path(MOT_ZIP).name])
        gdir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp / Path(MOT_ZIP).name) as zf:
            members = video_members(zf.namelist(), video)
            for idx, m in members:
                (gdir / f"{idx:06d}.jpg").write_bytes(zf.read(m))
        row = split.set_index("video").loc[video]
        (gdir / "clip.json").write_text(json.dumps(
            {"video": video, "frames": len(members), "set": row["set"],
             "daynight": row["daynight"], "source": MOT_ZIP}, indent=1))
        volume.commit()
    clip = json.loads((gdir / "clip.json").read_text())
    return {"model_version": str(mv.version), "bundle_files": sorted(card["files"]),
            "golden": clip}


@app.function(image=gpu_image, gpu=GPU, volumes={MODELS: volume}, timeout=3600)
def warm() -> dict:
    """Load the served stack once: builds the TensorRT engine (cached in the Volume) and
    downloads the COCO weights (TORCH_HOME in the Volume)."""
    from perception.serve.config import load_config
    from perception.serve.engine import Engine

    t0 = time.time()
    eng = Engine(load_config())
    t1 = time.time()
    eng.warmup()
    volume.commit()
    return {"provider": eng.provider, "load_s": round(t1 - t0, 1),
            "warmup_s": round(time.time() - t1, 1), "git_commit": os.environ.get("GIT_COMMIT")}


@app.function(image=gpu_image, gpu=GPU, volumes={MODELS: volume}, max_containers=1,
              scaledown_window=300, timeout=3600)
@modal.concurrent(max_inputs=16)
@modal.asgi_app(requires_proxy_auth=True)
def web():
    from perception.serve.app import create_app

    return create_app()


@app.function(image=tool_image, volumes={MODELS: volume}, secrets=[auth_secret], cpu=2,
              timeout=1800)
def check(url: str, max_frames: int | None = None) -> dict:
    """Call the deployed endpoint like a client would; returns the report dict."""
    import asyncio

    import httpx
    import websockets

    key, sec = os.environ["MODAL_KEY"].strip(), os.environ["MODAL_SECRET"].strip()
    print(f"proxy auth: key {key[:3]}...{key[-4:]} ({len(key)} chars), secret {sec[:3]}... "
          f"({len(sec)} chars)", flush=True)
    if not (key.startswith("wk-") and sec.startswith("ws-")):
        raise ValueError("secret perception-serve-auth: MODAL_KEY must start with wk-, "
                         "MODAL_SECRET with ws- (token ID and token secret swapped or mistyped?)")
    headers = {"Modal-Key": key, "Modal-Secret": sec}
    gdir = next(p for p in Path(GOLDEN_DIR).iterdir() if (p / "clip.json").exists())
    clip = json.loads((gdir / "clip.json").read_text())
    frames = sorted(gdir.glob("*.jpg"))[:max_frames]
    report: dict = {"url": url, "golden": clip}

    with httpx.Client(base_url=url, headers=headers, timeout=60) as c:
        t0 = time.time()
        while True:                       # cold start: container + model load
            r = c.get("/ready")
            if r.status_code == 200:
                break
            if r.status_code == 401:
                raise RuntimeError("401 from Modal's proxy: the token in secret "
                                   "perception-serve-auth is not valid for this workspace")
            if r.status_code not in (503, 502, 504) or time.time() - t0 > 900:
                raise RuntimeError(f"/ready {r.status_code}: {r.text[:300]}")
            time.sleep(5)
        report["ready_after_s"] = round(time.time() - t0, 1)
        report["ready"] = r.json()
        report["health"] = c.get("/health").status_code
        report["unauthorized_status"] = httpx.get(f"{url}/health", timeout=30).status_code
        v = c.get("/version").json()
        report["version"] = {k: v.get(k) for k in ("model_name", "backend", "provider",
                                                   "git_commit")}
        report["version"]["registry"] = (v.get("model_card") or {}).get("registry")
        pred = []
        for f in frames[:5]:
            t = time.perf_counter()
            r = c.post("/predict", content=f.read_bytes(), headers={"Content-Type": "image/jpeg"})
            r.raise_for_status()
            body = r.json()
            pred.append({**body["timing_ms"], "server": server_ms(body["timing_ms"]),
                         "client_rtt": (time.perf_counter() - t) * 1000,
                         "objects": len(body["objects"])})
        report["predict"] = pred

    async def stream() -> tuple[list[dict], float, list[int]]:
        ws_url = url.replace("https://", "wss://").replace("http://", "ws://") + "/stream"
        rows, ids = [], set()
        async with websockets.connect(ws_url, additional_headers=headers, max_size=2**24) as ws:
            w0 = time.perf_counter()
            for f in frames:
                t = time.perf_counter()
                await ws.send(f.read_bytes())
                m = json.loads(await ws.recv())
                if "error" in m:
                    raise RuntimeError(f"stream error at {f.name}: {m['error']}")
                rows.append({**m["timing_ms"], "server": server_ms(m["timing_ms"]),
                             "client_rtt": (time.perf_counter() - t) * 1000,
                             "objects": len(m["objects"])})
                ids.update(o["track_id"] for o in m["objects"])
            return rows, time.perf_counter() - w0, sorted(ids)

    rows, wall, ids = asyncio.run(stream())
    report["stream"] = summarize_timings(rows, wall)
    report["stream"]["objects_mean"] = round(sum(r["objects"] for r in rows) / len(rows), 2)
    report["stream"]["track_ids"] = len(ids)
    return report


@app.local_entrypoint()
def main(step: str = "check", max_frames: int = 0):
    """--step setup | warm | check (deploy first: `modal deploy modal_app/serve.py`)."""
    if step == "setup":
        print(json.dumps(setup.remote(), indent=1))
    elif step == "warm":
        print(json.dumps(warm.remote(), indent=1))
    elif step == "check":
        url = modal.Function.from_name("perception-serve", "web").get_web_url()
        rep = check.remote(url, max_frames or None)
        rep["checked_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rep["gpu"] = GPU
        out = LOCAL_REPO / "reports/serve_check.json"
        out.write_text(json.dumps(rep, indent=1))
        s = rep["stream"]
        print(json.dumps({k: rep[k] for k in ("ready_after_s", "unauthorized_status", "version")},
                         indent=1))
        print(f"stream: {s['frames']} frames, server p50/p95 {s.get('server_p50')}/"
              f"{s.get('server_p95')} ms (model {s.get('model_p50')}), client FPS "
              f"{s['client_fps']}, round trip p50 {s.get('client_rtt_p50')} ms")
        print(("PASS " if s["pass"] else "FAIL ") + s["pass_rule"])
        print("written:", out)
    else:
        raise SystemExit(f"unknown --step {step!r}: setup | warm | check")
