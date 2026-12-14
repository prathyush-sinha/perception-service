"""Modal serving app (Phase 6, step 5): pure helpers + the `check` client against a local
server (no Modal account needed; skipped without `modal`)."""

from __future__ import annotations

import importlib.util
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("modal")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("modal_serve", ROOT / "modal_app/serve.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bundle_drive_path(m):
    src = ("file:///content/drive/MyDrive/perception-service/mlflow-artifacts/"
           "a32219fe005548508aecb72f5f7ccc2e/artifacts/bundle")
    assert m.bundle_drive_path(src) == "mlflow-artifacts/a32219fe005548508aecb72f5f7ccc2e/artifacts/bundle"
    with pytest.raises(ValueError):
        m.bundle_drive_path("s3://bucket/bundle")


def test_video_members_sorted_and_filtered(m):
    names = ["x/b1c66a42-6f7d68ca/b1c66a42-6f7d68ca-0000002.jpg",
             "x/b1c66a42-6f7d68ca/b1c66a42-6f7d68ca-0000001.jpg",
             "x/b1c81faa-3df17267/b1c81faa-3df17267-0000001.jpg", "x/readme.txt"]
    got = m.video_members(names, "b1c66a42-6f7d68ca")
    assert [i for i, _ in got] == [0, 1] and got[0][1].endswith("-0000001.jpg")


def test_summarize_timings_and_pass_rule(m):
    rows = [{"decode": 10, "model": 60, "post": 2, "track": 2, "server": 64, "client_rtt": 90}] * 9
    rows.append({"decode": 10, "model": 200, "post": 2, "track": 2, "server": 204, "client_rtt": 230})
    s = m.summarize_timings(rows, wall_s=1.0)
    assert s["frames"] == 10 and s["client_fps"] == 10.0
    assert s["server_p50"] == 64 and s["server_p95"] > 64 and s["pass"] is True
    assert m.server_ms({"decode": 9, "model": 60, "post": 2, "track": 2}) == 64
    slow = m.summarize_timings([{**rows[0], "server": 80.0}], wall_s=1.0)
    assert slow["pass"] is False and "79.0 ms" in slow["pass_rule"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def local_server(tmp_path_factory):
    """A real uvicorn server with a small random-weight ONNX model on the CPU + golden clip."""
    pytest.importorskip("onnxruntime")
    import os

    import httpx
    import numpy as np
    import torch
    import yaml
    from PIL import Image

    from perception.export.onnx_export import export_onnx
    from perception.models.detector import build_detector

    tmp = tmp_path_factory.mktemp("serve")
    hw = (192, 320)
    torch.manual_seed(0)
    model = build_detector(pretrained=False, input_size=(hw[1], hw[0]), depth={"enabled": True})
    export_onnx(model.eval(), tmp / "d1_s42_fp32.onnx", hw)
    (tmp / "model_card.json").write_text(json.dumps({"registry": {"version": 1}}))
    cfg = yaml.safe_load((ROOT / "configs/serve/cpu.yaml").read_text())
    cfg["input_wh"], cfg["warmup_frames"] = [hw[1], hw[0]], 1
    (tmp / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    gdir = tmp / "golden" / "b1c66a42-6f7d68ca"
    gdir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(4):
        Image.fromarray(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)).save(gdir / f"{i:06d}.jpg")
    (gdir / "clip.json").write_text(json.dumps({"video": gdir.name, "frames": 4}))

    port = _free_port()
    env = {**os.environ, "PERCEPTION_SERVE_CONFIG": str(tmp / "cfg.yaml"),
           "PERCEPTION_MODEL_DIR": str(tmp), "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "--factory",
                             "perception.serve.app:create_app", "--port", str(port)], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(300):
            try:
                if httpx.get(url + "/ready").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        yield url, tmp / "golden"
    finally:
        proc.terminate()
        proc.wait(10)


def test_check_client_against_local_server(m, local_server, monkeypatch):
    """The `check` function's client code (httpx + websockets) against the real app."""
    pytest.importorskip("websockets")
    url, golden = local_server
    monkeypatch.setattr(m, "GOLDEN_DIR", str(golden))
    monkeypatch.setenv("MODAL_KEY", "wk-test1234")
    monkeypatch.setenv("MODAL_SECRET", "ws-test5678")
    rep = m.check.local(url)
    assert rep["health"] == 200 and rep["ready"]["ready"] is True
    assert rep["version"]["registry"] == {"version": 1}
    assert len(rep["predict"]) == 4
    s = rep["stream"]
    assert s["frames"] == 4 and s["server_p50"] > 0 and "pass" in s


@pytest.mark.parametrize("mode", ["rest", "stream"])
def test_locust_against_local_server(m, local_server, tmp_path, mode):
    """deploy/load/locustfile.py headless for a few seconds, then the table row."""
    import os

    # Not importorskip: importing locust here runs gevent's monkey patching inside pytest,
    # which can hang the whole run (locust runs in its own process below anyway).
    if importlib.util.find_spec("locust") is None:
        pytest.skip("locust not installed")
    pytest.importorskip("websocket")

    url, golden = local_server
    prefix = tmp_path / mode
    run_s = 6
    env = {**os.environ, "GOLDEN_DIR": str(golden), "STREAM_FPS": "5", "MODAL_KEY": "wk-x",
           "MODAL_SECRET": "ws-y"}
    subprocess.run([sys.executable, "-m", "locust", "-f", str(ROOT / "deploy/load/locustfile.py"),
                    m.LOAD_CLASSES[mode], "--headless", "-u", "2", "-r", "2", "-t", f"{run_s}s",
                    "--host", url, "--csv", str(prefix), "--only-summary", "--stop-timeout", "5"],
                   env=env, check=False, timeout=120, capture_output=True)
    row = m.summarize_locust((tmp_path / f"{mode}_stats.csv").read_text(), mode, 2, run_s)
    assert row["requests"] > 0 and row["failures"] == 0
    assert row["client_p50_ms"] > 0 and row["server_p50_ms"] > 0 and row["model_p50_ms"] > 0
    if mode == "stream":
        assert 0 < row["fps_per_stream"] <= 5.5     # paced at 5 FPS
