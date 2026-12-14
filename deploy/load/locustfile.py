"""Load test of the serving endpoint (Phase 6, step 6; DECISIONS.md "Phase 6 step 6 plan").

Two user types (pick one by class name on the command line):

    PredictUser   REST: POST /predict with golden-clip frames, back to back (no wait)
    StreamUser    video: one WebSocket stream per user, frames paced at STREAM_FPS (5, the
                  BDD camera rate); a frame is sent when it is due, or at once if the
                  previous answer came late (then the stream falls behind real time)

Achieved FPS per stream = "/stream frame" requests / (users x run seconds).
Besides Locust's own client-side latency, each answer's server time is recorded as an extra
Locust entry (type SERVER: model, server = model + post + track), so the stats show how much
of the latency is the GPU and how much is queueing + network.

    locust -f deploy/load/locustfile.py PredictUser --headless -u 4 -r 4 -t 2m --host <URL>

Environment: GOLDEN_DIR (folder with *.jpg frames), MODAL_KEY / MODAL_SECRET (proxy auth),
STREAM_FPS (default 5).
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path

from locust import HttpUser, User, events, task

STREAM_FPS = float(os.environ.get("STREAM_FPS", "5"))


def auth_headers() -> dict[str, str]:
    key, sec = os.environ.get("MODAL_KEY", "").strip(), os.environ.get("MODAL_SECRET", "").strip()
    return {"Modal-Key": key, "Modal-Secret": sec} if key and sec else {}


def load_frames(golden_dir: str | None = None) -> list[bytes]:
    root = Path(golden_dir or os.environ.get("GOLDEN_DIR", "/models/golden"))
    frames = sorted(root.rglob("*.jpg"))
    if not frames:
        raise FileNotFoundError(f"no *.jpg frames under {root}")
    return [f.read_bytes() for f in frames]


def parse_server_timing(header: str) -> dict[str, float]:
    """'decode;dur=15.2, model;dur=60.8' -> {'decode': 15.2, 'model': 60.8}"""
    out = {}
    for part in header.split(","):
        name, _, rest = part.strip().partition(";")
        if rest.startswith("dur="):
            with contextlib.suppress(ValueError):
                out[name] = float(rest[4:])
    return out


def next_send_time(start: float, sent: int, fps: float, now: float) -> float:
    """When frame number `sent` (0-based) is due at `fps`, never earlier than now."""
    return max(now, start + sent / fps)


def _fire_server(env, name: str, ms: dict[str, float]) -> None:
    """Server-side times as extra Locust entries (type SERVER)."""
    if "model" in ms:
        env.events.request.fire(request_type="SERVER", name=f"{name} model", response_time=ms["model"],
                                response_length=0, exception=None, context={})
        total = sum(ms.get(k, 0.0) for k in ("model", "post", "track"))
        env.events.request.fire(request_type="SERVER", name=f"{name} server", response_time=total,
                                response_length=0, exception=None, context={})


FRAMES: list[bytes] = []


@events.init.add_listener
def _load(environment, **_kw):
    FRAMES.extend(load_frames())


class PredictUser(HttpUser):
    """REST client: one frame per request, next request as soon as the answer arrives."""

    def on_start(self):
        self.i = 0
        self.client.headers.update(auth_headers())

    @task
    def predict(self):
        data = FRAMES[self.i % len(FRAMES)]
        self.i += 1
        with self.client.post("/predict", data=data, headers={"Content-Type": "image/jpeg"},
                              name="/predict", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}: {r.text[:120]}")
                return
            r.success()
        _fire_server(self.environment, "predict", parse_server_timing(r.headers.get("Server-Timing", "")))


class StreamUser(User):
    """Video client: one WebSocket per user, frames at STREAM_FPS, answer awaited per frame."""

    def on_start(self):
        import websocket  # websocket-client (blocking; Locust's gevent makes it cooperative)

        url = self.host.replace("https://", "wss://").replace("http://", "ws://") + "/stream"
        hdr = [f"{k}: {v}" for k, v in auth_headers().items()]
        self.ws = websocket.create_connection(url, header=hdr, timeout=60)
        self.start, self.sent = time.perf_counter(), 0

    def on_stop(self):
        with contextlib.suppress(Exception):
            self.ws.close()

    @task
    def frame(self):
        import gevent

        now = time.perf_counter()
        due = next_send_time(self.start, self.sent, STREAM_FPS, now)
        if due > now:
            gevent.sleep(due - now)
        if self.sent and self.sent % len(FRAMES) == 0:   # clip ends: new video, new tracker
            self.ws.send("reset")
            json.loads(self.ws.recv())
        data = FRAMES[self.sent % len(FRAMES)]
        t0 = time.perf_counter()
        exc, ms = None, {}
        try:
            self.ws.send_binary(data)
            msg = json.loads(self.ws.recv())
            if "error" in msg:
                exc = RuntimeError(msg["error"])
            ms = msg.get("timing_ms", {})
        except Exception as e:  # noqa: BLE001 - reported to Locust as a failure
            exc = e
        self.sent += 1
        self.environment.events.request.fire(
            request_type="WS", name="/stream frame", response_time=(time.perf_counter() - t0) * 1000,
            response_length=len(data), exception=exc, context={})
        if exc is None:
            _fire_server(self.environment, "stream", ms)
