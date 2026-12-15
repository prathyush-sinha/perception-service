"""Serving engine (Phase 6, step 1): image bytes in, objects out.

One object per detected (or tracked) road user, the output the plan doc asks for:

    {"track_id": 7 | None, "class": "car", "bbox": [x1, y1, x2, y2],
     "confidence": 0.93, "est_distance_m": 24.1 | None}

`bbox` is in the pixels of the image the client sent; `confidence` is the Platt-calibrated
score (probability that the box is right); `track_id` is set only on the video stream.

Two model backends (DECISIONS.md "Phase 5 serving stack"):
    trt_hybrid   GPU: TensorRT trunk fp16 + PyTorch fp16 heads (`HybridRunner`), ~15 FPS on a T4
    onnx_cpu     CPU: full-graph ONNX fp32 (~2.7 s per frame), for CI and laptop checks only
    stub         no model: fixed boxes after a CPU busy loop (public CI, Kubernetes demos)
Any callable `image float32 [3, H, W] -> {"boxes", "scores", "labels", "depth"?}` also works
(tests use a fake one).

The GPU runs one frame at a time: a lock around the model call keeps parallel requests
from sharing it. Each video stream gets its own `StreamSession` (own ByteTrack state).
"""

from __future__ import annotations

import io
import threading
import time
from collections.abc import Callable

import numpy as np

from perception.data.classes import ID_TO_CLASS
from perception.serve.config import ServeConfig

Backend = Callable[[np.ndarray], dict[str, np.ndarray]]


class BadImage(ValueError):
    """The request body is not an image PIL can read."""


# ---------------------------------------------------------------- backends

class StubModel:
    """No model files: burns `busy_ms` of CPU per frame (so CPU-based autoscaling sees
    real load), then returns two fixed cars and a person, depth 20 m everywhere.
    Phase 8: public CI and the Kubernetes demos. Never real predictions."""

    def __init__(self, busy_ms: float = 300.0):
        self.busy_ms = float(busy_ms)

    def __call__(self, img: np.ndarray) -> dict[str, np.ndarray]:
        end = time.perf_counter() + self.busy_ms / 1000
        x = 0
        while time.perf_counter() < end:
            x = (x * 31 + 7) % 1_000_003
        h, w = img.shape[1:]
        return {"boxes": np.array([[0.10 * w, 0.40 * h, 0.30 * w, 0.70 * h],
                                   [0.55 * w, 0.45 * h, 0.70 * w, 0.62 * h],
                                   [0.80 * w, 0.40 * h, 0.84 * w, 0.60 * h]], np.float32),
                "scores": np.array([0.99, 0.97, 0.95], np.float32),
                "labels": np.array([1, 1, 4], np.int64),
                "depth": np.full((h // 4, w // 4), 20.0, np.float32)}


def make_backend(cfg: ServeConfig) -> tuple[Backend, str]:
    """-> (backend, provider label). Imports only what the chosen backend needs."""
    if cfg.backend == "stub":
        return StubModel(cfg.stub_busy_ms), "stub"
    if cfg.backend == "onnx_cpu":
        from perception.export.builds import cpu_session
        from perception.export.onnx_export import run_ort

        sess = cpu_session(cfg.path("onnx"), threads=cfg.cpu_threads)
        return (lambda img: run_ort(sess, img)), sess.get_providers()[0]
    if cfg.backend == "trt_hybrid":
        from perception.export.run_build import make_runner

        runner, provider = make_runner("trt_trunk_fp16", {
            "ckpt": str(cfg.path("ckpt")), "trunk_onnx": str(cfg.path("trunk_onnx")),
            "trt_cache": str(cfg.path("trt_cache"))})
        return runner, provider
    raise ValueError(f"unknown backend {cfg.backend!r}")


# ---------------------------------------------------------------- image in

def decode_image(data: bytes, input_wh: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """JPEG / PNG bytes -> (float32 [3, H, W] 0-1 at the model's input size, original (W, H)).
    Other sizes are resized (bilinear); boxes are scaled back later."""
    from PIL import Image, UnidentifiedImageError

    try:
        im = Image.open(io.BytesIO(data))
        im = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise BadImage(f"not a readable image: {e}") from e
    orig = im.size
    if orig != tuple(input_wh):
        im = im.resize(tuple(input_wh), Image.BILINEAR)
    arr = np.asarray(im).transpose(2, 0, 1)
    return np.ascontiguousarray(arr, dtype=np.float32) / 255.0, orig


# ---------------------------------------------------------------- objects out

def _obj(track_id, label: int, box: np.ndarray, conf: float, dist: float) -> dict:
    return {"track_id": None if track_id is None else int(track_id),
            "class": ID_TO_CLASS.get(int(label), str(int(label))),
            "bbox": [round(float(v), 1) for v in box],
            "confidence": round(float(conf), 4),
            "est_distance_m": None if not np.isfinite(dist) else round(float(dist), 1)}


def _scale(boxes: np.ndarray, input_wh, orig_wh) -> np.ndarray:
    sx, sy = orig_wh[0] / input_wh[0], orig_wh[1] / input_wh[1]
    return np.asarray(boxes, float).reshape(-1, 4) * np.array([sx, sy, sx, sy])


class Engine:
    """Model + Platt + distances (+ ByteTrack per stream). Thread-safe."""

    def __init__(self, cfg: ServeConfig, backend: Backend | None = None,
                 provider: str = "custom"):
        self.cfg = cfg
        if backend is None:
            backend, provider = make_backend(cfg)
        self.backend, self.provider = backend, provider
        self._lock = threading.Lock()
        self.ready = False

    def warmup(self) -> None:
        """A few frames through the model (CUDA / TensorRT set-up), then `ready`."""
        w, h = self.cfg.input_wh
        img = np.full((3, h, w), 0.5, dtype=np.float32)
        for _ in range(self.cfg.warmup_frames):
            self._model(img)
        self.ready = True

    def _model(self, img: np.ndarray) -> dict[str, np.ndarray]:
        with self._lock:
            return self.backend(img)

    def detect(self, img: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Model input image -> boxes (model pixels), labels, Platt scores, distances for
        every box with raw score >= score_min; plus ms per stage (model, post)."""
        from perception.depth.teacher import box_distances
        from perception.eval.calibration import apply_platt

        t0 = time.perf_counter()
        out = self._model(img)
        t1 = time.perf_counter()
        raw = np.asarray(out["scores"], float)
        keep = raw >= self.cfg.score_min
        boxes = np.asarray(out["boxes"], float).reshape(-1, 4)[keep]
        labels = np.asarray(out["labels"]).astype(int)[keep]
        scores = apply_platt(raw[keep], *self.cfg.platt) if keep.any() else np.zeros(0)
        if "depth" in out and len(boxes):
            dists = np.asarray(box_distances(np.asarray(out["depth"]), boxes,
                                             img_wh=self.cfg.input_wh), float)
        else:
            dists = np.full(len(boxes), np.nan)
        t2 = time.perf_counter()
        dets = {"boxes": boxes, "labels": labels, "scores": scores, "dists": dists}
        return dets, {"model": (t1 - t0) * 1000, "post": (t2 - t1) * 1000}

    def predict(self, data: bytes, min_confidence: float | None = None) -> tuple[list[dict], dict]:
        """One image (no tracking) -> (objects with confidence >= min_confidence, info)."""
        conf_min = self.cfg.min_confidence if min_confidence is None else float(min_confidence)
        t0 = time.perf_counter()
        img, orig = decode_image(data, self.cfg.input_wh)
        dec = (time.perf_counter() - t0) * 1000
        d, ms = self.detect(img)
        boxes = _scale(d["boxes"], self.cfg.input_wh, orig)
        objs = [_obj(None, lab, b, s, dist)
                for b, lab, s, dist in zip(boxes, d["labels"], d["scores"], d["dists"])
                if s >= conf_min]
        objs.sort(key=lambda o: -o["confidence"])
        return objs, {"image_wh": list(orig), "ms": {"decode": dec, **ms}}

    def session(self) -> StreamSession:
        """New video stream: own tracker, ids start at 1."""
        return StreamSession(self)


class StreamSession:
    """One video stream: frames in order -> tracked objects (track_id set)."""

    def __init__(self, engine: Engine):
        from perception.track.bytetrack import ByteTracker

        self.engine = engine
        self.tracker = ByteTracker(engine.cfg.tracker_config())
        self.frames = 0

    def step(self, data: bytes) -> tuple[list[dict], dict]:
        cfg = self.engine.cfg
        t0 = time.perf_counter()
        img, orig = decode_image(data, cfg.input_wh)
        dec = (time.perf_counter() - t0) * 1000
        d, ms = self.engine.detect(img)
        t1 = time.perf_counter()
        tracks = self.tracker.update(d["boxes"], d["scores"], d["labels"], d["dists"])
        trk = (time.perf_counter() - t1) * 1000
        self.frames += 1
        if tracks:
            boxes = _scale(np.stack([t[2] for t in tracks]), cfg.input_wh, orig)
        objs = [_obj(tid, lab, boxes[i], s, dist)
                for i, (tid, lab, _, s, dist) in enumerate(tracks)]
        objs.sort(key=lambda o: o["track_id"])
        return objs, {"frame": self.frames - 1, "image_wh": list(orig),
                      "ms": {"decode": dec, **ms, "track": trk}}
