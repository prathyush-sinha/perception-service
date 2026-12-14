"""FastAPI service (Phase 6, step 2). Fake model, FastAPI TestClient, CPU only."""

from __future__ import annotations

import json
import threading
from dataclasses import replace

import pytest
from serve_helpers import FakeModel, _jpeg

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from perception.serve.app import MAX_IMAGE_BYTES, create_app
from perception.serve.config import load_config
from perception.serve.engine import Engine


@pytest.fixture
def cfg(tmp_path):
    return replace(load_config(env={"PERCEPTION_MODEL_DIR": str(tmp_path)}), warmup_frames=1)


def _client(cfg, model=None, **kw):
    model = model or FakeModel(shift=5.0)
    app = create_app(cfg, engine_factory=lambda c: Engine(c, model, provider="fake"),
                     load_in_background=False, **kw)
    return TestClient(app)


def test_health_ready_version(cfg):
    with _client(cfg) as c:
        assert c.get("/health").json() == {"status": "ok"}
        r = c.get("/ready")
        assert r.status_code == 200 and r.json()["ready"] is True
        v = c.get("/version").json()
        assert v["model_name"] == "d1_s42" and v["provider"] == "fake"
        assert v["platt"] == {"a": 0.951, "b": -1.474} and v["tracker"]["track_thresh"] == 0.4
        assert v["model_card"] is None


def test_version_reads_model_card(cfg):
    (cfg.model_dir / "model_card.json").write_text(json.dumps({"registry_version": 1}))
    with _client(cfg) as c:
        assert c.get("/version").json()["model_card"] == {"registry_version": 1}


def test_predict_raw_body_and_multipart(cfg):
    with _client(cfg) as c:
        r = c.post("/predict", content=_jpeg(), headers={"Content-Type": "image/jpeg"})
        assert r.status_code == 200
        body = r.json()
        assert body["model"] == "d1_s42" and body["image_wh"] == [1280, 720]
        assert [o["class"] for o in body["objects"]] == ["car"]
        assert "model;dur=" in r.headers["server-timing"]
        assert set(body["timing_ms"]) == {"decode", "model", "post"}
        r2 = c.post("/predict", files={"file": ("a.jpg", _jpeg(), "image/jpeg")},
                    params={"min_confidence": 0.0})
        assert r2.status_code == 200 and len(r2.json()["objects"]) == 2


def test_predict_errors(cfg):
    with _client(cfg) as c:
        assert c.post("/predict", content=b"").status_code == 400
        assert c.post("/predict", content=b"not an image").status_code == 400
        assert c.post("/predict", content=b"x" * (MAX_IMAGE_BYTES + 1)).status_code == 413
        assert c.post("/predict", content=_jpeg(), params={"min_confidence": 2}).status_code == 422
        assert c.post("/predict", files={"other": ("a", b"1")}).status_code == 400


def test_not_ready_until_loaded_and_load_error_reported(cfg):
    gate = threading.Event()

    def slow_factory(c):
        gate.wait(5)
        return Engine(c, FakeModel(), provider="fake")

    app = create_app(cfg, engine_factory=slow_factory, load_in_background=True)
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 503
        assert c.post("/predict", content=_jpeg()).status_code == 503
        with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect("/stream") as ws:
            ws.receive_json()
        assert e.value.code == 1013
        gate.set()
        for _ in range(100):
            if c.get("/ready").status_code == 200:
                break
            threading.Event().wait(0.02)
        assert c.get("/ready").status_code == 200

    def broken(c):
        raise FileNotFoundError("best.ckpt")

    with TestClient(create_app(cfg, engine_factory=broken, load_in_background=False)) as c:
        r = c.get("/ready")
        assert r.status_code == 503 and "best.ckpt" in r.json()["error"]


def test_stream_tracks_resets_and_survives_bad_frames(cfg):
    with _client(cfg) as c, c.websocket_connect("/stream") as ws:
        ids = []
        for i in range(3):
            ws.send_bytes(_jpeg(seed=i))
            m = ws.receive_json()
            assert m["frame"] == i and "track" in m["timing_ms"]
            ids.append({o["track_id"] for o in m["objects"]})
        assert ids[0] == ids[1] == ids[2] == {1}
        ws.send_bytes(b"broken")
        assert "error" in ws.receive_json()
        ws.send_text("hello")
        assert "error" in ws.receive_json()
        ws.send_text("reset")
        assert ws.receive_json() == {"reset": True}
        ws.send_bytes(_jpeg())
        m = ws.receive_json()
        assert m["frame"] == 0 and {o["track_id"] for o in m["objects"]} == {1}


def test_two_streams_have_separate_trackers(cfg):
    with (_client(cfg) as c, c.websocket_connect("/stream") as a,
          c.websocket_connect("/stream") as b):
        for _ in range(2):
            a.send_bytes(_jpeg())
            a.receive_json()
        b.send_bytes(_jpeg())
        mb = b.receive_json()
        assert mb["frame"] == 0
