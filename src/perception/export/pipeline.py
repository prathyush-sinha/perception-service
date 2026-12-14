"""End-to-end pipeline timing: JPEG -> served model -> Platt + distances -> ByteTrack
(Phase 5, step 7; DECISIONS.md "Phase 5 step 7 plan").

One frame at a time, as a live camera would send them. Stages, timed per frame:

    decode   JPEG bytes -> float32 [3, H, W] (CPU)
    trunk    image to the GPU + TensorRT trunk (backbone, FPN, depth head)
    heads    RPN + RoI heads + post-processing + depth crop (PyTorch fp16), outputs to the CPU
    post     keep raw score >= 0.05, Platt score, per-box distance (numpy)
    track    ByteTrack update (CPU)
    total    sum of the stages above that run in the main thread

Two modes:
    serial       decode, then model, then tracker, frame after frame
    overlapped   a 2nd thread decodes the next frames while the main thread runs the model
                 and tracker (queue of 4 frames); decode time is then hidden from the wall time
FPS = frames / wall time of each mode (the number a server would see).
"""

from __future__ import annotations

import io
import queue
import threading
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

STAGES = ["decode", "trunk", "heads", "post", "track"]
MODES = ["serial", "overlapped"]


def decode_jpeg(data: bytes) -> np.ndarray:
    """JPEG bytes -> float32 [3, H, W], RGB, 0-1 (what the model takes)."""
    from PIL import Image

    img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32) / 255.0


def _cuda_sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Pipeline:
    """runner = HybridRunner (has `trunk` and `heads`); tracker settings = TrackerConfig."""

    def __init__(self, runner, platt: tuple[float, float], tracker_cfg, score_min: float = 0.05,
                 input_wh: tuple[int, int] = (1280, 720), sync: Callable[[], None] = _cuda_sync):
        self.runner, self.platt, self.cfg = runner, platt, tracker_cfg
        self.score_min, self.input_wh, self.sync = score_min, tuple(input_wh), sync
        self.reset()

    def reset(self) -> None:
        """New video: fresh tracker (ids start again at 1)."""
        from perception.track.bytetrack import ByteTracker

        self.tracker = ByteTracker(self.cfg)

    def step(self, img: np.ndarray) -> tuple[list, dict[str, float]]:
        """One frame -> (tracks shown this frame, ms per stage without decode)."""
        from perception.eval.calibration import apply_platt
        from perception.models.depth_head import box_distances

        t0 = time.perf_counter()
        t = self.runner.trunk(img)
        self.sync()
        t1 = time.perf_counter()
        out = self.runner.heads(t)                  # ends with copies to the CPU
        t2 = time.perf_counter()
        keep = out["scores"] >= self.score_min
        boxes, labels = out["boxes"][keep], out["labels"][keep]
        scores = apply_platt(out["scores"][keep], *self.platt)
        dists = (box_distances(out["depth"], boxes, img_wh=self.input_wh)
                 if "depth" in out and len(boxes) else np.full(len(boxes), np.nan))
        t3 = time.perf_counter()
        tracks = self.tracker.update(boxes, scores, labels, dists)
        t4 = time.perf_counter()
        ms = {"trunk": t1 - t0, "heads": t2 - t1, "post": t3 - t2, "track": t4 - t3}
        return tracks, {k: v * 1000 for k, v in ms.items()} | {"boxes": int(keep.sum()),
                                                              "tracks": len(tracks)}


def _row(video: str, i: int, decode_ms: float, ms: dict) -> dict:
    return {"video": video, "frame": i, "decode": decode_ms, **ms}


def run_serial(pipe: Pipeline, video: str, frames: list[bytes]) -> tuple[pd.DataFrame, float]:
    """Decode -> model -> tracker, one frame after the other. Returns (rows, wall seconds)."""
    pipe.reset()
    rows = []
    w0 = time.perf_counter()
    for i, data in enumerate(frames):
        t0 = time.perf_counter()
        img = decode_jpeg(data)
        dec = (time.perf_counter() - t0) * 1000
        _, ms = pipe.step(img)
        rows.append(_row(video, i, dec, ms))
    return pd.DataFrame(rows), time.perf_counter() - w0


def run_overlapped(pipe: Pipeline, video: str, frames: list[bytes],
                   depth: int = 4) -> tuple[pd.DataFrame, float]:
    """A 2nd thread decodes ahead (queue of `depth` frames) while the main thread runs the
    model and the tracker. Returns (rows, wall seconds)."""
    pipe.reset()
    q: queue.Queue = queue.Queue(maxsize=depth)
    errors: list[BaseException] = []

    def producer():
        try:
            for i, data in enumerate(frames):
                t0 = time.perf_counter()
                img = decode_jpeg(data)
                q.put((i, img, (time.perf_counter() - t0) * 1000))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
        finally:
            q.put(None)

    rows = []
    w0 = time.perf_counter()
    th = threading.Thread(target=producer, daemon=True)
    th.start()
    while (item := q.get()) is not None:
        i, img, dec = item
        _, ms = pipe.step(img)
        rows.append(_row(video, i, dec, ms))
    th.join()
    if errors:
        raise errors[0]
    return pd.DataFrame(rows), time.perf_counter() - w0


RUNNERS = {"serial": run_serial, "overlapped": run_overlapped}


def add_totals(rows: pd.DataFrame, mode: str) -> pd.DataFrame:
    """`total` = main-thread time per frame (decode counts only in serial mode)."""
    main = [s for s in STAGES if s != "decode" or mode == "serial"]
    return rows.assign(mode=mode, total=rows[main].sum(axis=1))


def summarize(rows: pd.DataFrame, walls: dict[str, float]) -> pd.DataFrame:
    """rows (all modes, with `mode` and `total`) + wall seconds per mode -> one row per mode:
    p50 / p95 ms per stage, frames, wall time, FPS (= frames / wall)."""
    out = []
    for mode, g in rows.groupby("mode", sort=False):
        r = {"mode": mode, "frames": len(g), "wall_s": walls[mode], "fps": len(g) / walls[mode]}
        for s in [*STAGES, "total"]:
            r[f"{s}_p50"] = float(np.percentile(g[s], 50))
            r[f"{s}_p95"] = float(np.percentile(g[s], 95))
        r["boxes_mean"], r["tracks_mean"] = float(g["boxes"].mean()), float(g["tracks"].mean())
        out.append(r)
    return pd.DataFrame(out).set_index("mode")


def pick_videos(split: pd.DataFrame, n_day: int = 6, n_night: int = 4, seed: int = 0) -> list[str]:
    """Tune-set videos for the speed run (no labels used): n_day day + n_night night."""
    t = split[split["set"] == "tune"]
    rng = np.random.default_rng(seed)
    out = []
    for dn, n in [("day", n_day), ("night", n_night)]:
        v = sorted(t.loc[t["daynight"] == dn, "video"])
        out += sorted(rng.choice(v, min(n, len(v)), replace=False).tolist())
    return out
