"""FastAPI service (Phase 6, step 2).

    POST /predict     one image (JPEG / PNG) -> objects, no tracking
    WS   /stream      video: binary JPEG frames in order -> tracked objects per frame
    GET  /health      liveness: the process answers (200 even while the model loads)
    GET  /ready       readiness: 200 once the model is loaded and warmed up, else 503
    GET  /version     model name, backend, Platt, tracker settings, git commit, model card

Run:  uvicorn --factory perception.serve.app:create_app --host 0.0.0.0 --port 8000
      (config from PERCEPTION_SERVE_CONFIG, default configs/serve/gpu.yaml)

The model loads in a background thread at start-up (TensorRT builds or loads its engine,
then a few warm-up frames), so /health works at once and /ready says when to send traffic.
Model calls run in a worker thread, so the event loop stays free for other requests.

`/predict` takes the image as the raw body (`Content-Type: image/jpeg`) or as a multipart
form field `file`. Query `min_confidence` (0-1) overrides the config default (0.5).
Timing per stage goes in the `Server-Timing` header (decode, model, post, track), so a load
test can split network time from server time.

`/stream` protocol: client sends binary messages (one JPEG each) in frame order; server
answers one JSON message per frame: {"frame", "objects", "image_wh", "timing_ms"}.
A text message "reset" starts a new video (new tracker, ids from 1). A frame that is not
an image gets {"error": ...} and the stream goes on.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from perception.serve.config import ServeConfig, load_config
from perception.serve.engine import BadImage, Engine

API_VERSION = "1.0"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
WS_TRY_AGAIN = 1013   # WebSocket close code: "try again later" (model not ready)


def server_timing(ms: dict[str, float]) -> str:
    return ", ".join(f"{k};dur={v:.1f}" for k, v in ms.items())


class ModelState:
    """Engine + load status, shared by the endpoints."""

    def __init__(self, cfg: ServeConfig, factory: Callable[[ServeConfig], Engine]):
        self.cfg, self.factory = cfg, factory
        self.engine: Engine | None = None
        self.error: str | None = None
        self.load_s: float | None = None

    def load(self) -> None:
        t0 = time.perf_counter()
        try:
            eng = self.factory(self.cfg)
            eng.warmup()
            self.engine = eng
        except Exception as e:  # noqa: BLE001 - reported by /ready
            self.error = f"{type(e).__name__}: {e}"
        self.load_s = time.perf_counter() - t0

    @property
    def ready(self) -> bool:
        return self.engine is not None and self.engine.ready

    def model_card(self) -> dict | None:
        p: Path = self.cfg.path("model_card") if "model_card" in self.cfg.files else None
        if p is None or not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))


def create_app(cfg: ServeConfig | None = None,
               engine_factory: Callable[[ServeConfig], Engine] = Engine,
               load_in_background: bool = True) -> FastAPI:
    cfg = cfg or load_config()
    state = ModelState(cfg, engine_factory)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if load_in_background:
            threading.Thread(target=state.load, daemon=True, name="model-load").start()
        else:
            state.load()
        yield

    app = FastAPI(title="perception-service", version=API_VERSION, lifespan=lifespan)
    app.state.model = state

    def _engine() -> Engine:
        if not state.ready:
            raise HTTPException(503, detail=state.error or "model is loading")
        return state.engine

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        body = {"ready": state.ready, "load_s": state.load_s, "error": state.error}
        return JSONResponse(body, status_code=200 if state.ready else 503)

    @app.get("/version")
    def version():
        return {"api_version": API_VERSION, "model_name": cfg.model_name,
                "backend": cfg.backend,
                "provider": state.engine.provider if state.engine else None,
                "input_wh": list(cfg.input_wh),
                "platt": {"a": cfg.platt[0], "b": cfg.platt[1]},
                "min_confidence": cfg.min_confidence, "tracker": cfg.tracker,
                "git_commit": os.environ.get("GIT_COMMIT"),
                "model_card": state.model_card()}

    @app.post("/predict")
    async def predict(request: Request,
                      min_confidence: float | None = Query(None, ge=0.0, le=1.0)):
        eng = _engine()
        ctype = request.headers.get("content-type", "")
        if ctype.startswith("multipart/form-data"):
            form = await request.form()
            f = form.get("file")
            if f is None or not hasattr(f, "read"):
                raise HTTPException(400, detail="multipart body needs a 'file' field")
            data = await f.read()
        else:
            data = await request.body()
        if not data:
            raise HTTPException(400, detail="empty body: send a JPEG or PNG image")
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, detail=f"image larger than {MAX_IMAGE_BYTES} bytes")
        try:
            objs, info = await run_in_threadpool(eng.predict, data, min_confidence)
        except BadImage as e:
            raise HTTPException(400, detail=str(e)) from e
        body = {"model": cfg.model_name, "image_wh": info["image_wh"], "objects": objs,
                "timing_ms": {k: round(v, 2) for k, v in info["ms"].items()}}
        return JSONResponse(body, headers={"Server-Timing": server_timing(info["ms"])})

    @app.websocket("/stream")
    async def stream(ws: WebSocket):
        await ws.accept()
        if not state.ready:
            await ws.close(code=WS_TRY_AGAIN, reason="model is loading")
            return
        session = state.engine.session()
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("text") is not None:
                    if msg["text"].strip() == "reset":
                        session = state.engine.session()
                        await ws.send_json({"reset": True})
                    else:
                        await ws.send_json({"error": "send JPEG frames as binary messages, "
                                                     "or the text 'reset'"})
                    continue
                data = msg.get("bytes") or b""
                if len(data) > MAX_IMAGE_BYTES:
                    await ws.send_json({"error": f"frame larger than {MAX_IMAGE_BYTES} bytes"})
                    continue
                try:
                    objs, info = await run_in_threadpool(session.step, data)
                except BadImage as e:
                    await ws.send_json({"error": str(e)})
                    continue
                await ws.send_json({"frame": info["frame"], "image_wh": info["image_wh"],
                                    "objects": objs,
                                    "timing_ms": {k: round(v, 2) for k, v in info["ms"].items()}})
        except WebSocketDisconnect:
            pass

    return app

