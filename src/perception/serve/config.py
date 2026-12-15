"""Serving config (Phase 6, step 1): one YAML file, see `configs/serve/gpu.yaml`.

Environment variables override some keys, so the same image works on Modal, in CI and
on the laptop:
    PERCEPTION_SERVE_CONFIG   path of the YAML file (default configs/serve/gpu.yaml)
    PERCEPTION_MODEL_DIR      folder with the model files (mounted, never in the image)
    PERCEPTION_BACKEND        trt_hybrid | onnx_cpu | stub
    PERCEPTION_CPU_THREADS    onnx_cpu intra-op threads (match the pod's CPU limit in Kubernetes)
    PERCEPTION_STUB_BUSY_MS   stub backend only: CPU busy time per frame (ms)

`stub` needs no model files: fixed boxes after a CPU busy loop. It is for public CI and
the Kubernetes demos (Phase 8), never for real predictions.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

BACKENDS = ("trt_hybrid", "onnx_cpu", "stub")
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "serve" / "gpu.yaml"


@dataclass(frozen=True)
class ServeConfig:
    model_name: str
    backend: str
    model_dir: Path
    files: dict[str, str]
    input_wh: tuple[int, int] = (1280, 720)
    platt: tuple[float, float] = (0.951, -1.474)
    score_min: float = 0.05
    min_confidence: float = 0.5
    cpu_threads: int | None = None
    warmup_frames: int = 3
    stub_busy_ms: float = 300.0
    tracker: dict = field(default_factory=dict)

    def path(self, key: str) -> Path:
        """Absolute path of one model file (`files[key]` inside `model_dir`)."""
        return self.model_dir / self.files[key]

    def tracker_config(self):
        from perception.track.bytetrack import TrackerConfig

        return TrackerConfig(**self.tracker)


def load_config(path: str | Path | None = None, env: dict | None = None) -> ServeConfig:
    env = os.environ if env is None else env
    path = Path(path or env.get("PERCEPTION_SERVE_CONFIG") or DEFAULT_CONFIG)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    backend = env.get("PERCEPTION_BACKEND") or raw["backend"]
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    platt = raw.get("platt", {})
    return ServeConfig(
        model_name=raw["model_name"],
        backend=backend,
        model_dir=Path(env.get("PERCEPTION_MODEL_DIR") or raw["model_dir"]),
        files=dict(raw["files"]),
        input_wh=tuple(raw.get("input_wh", (1280, 720))),
        platt=(float(platt.get("a", 0.951)), float(platt.get("b", -1.474))),
        score_min=float(raw.get("score_min", 0.05)),
        min_confidence=float(raw.get("min_confidence", 0.5)),
        cpu_threads=(int(env["PERCEPTION_CPU_THREADS"]) if env.get("PERCEPTION_CPU_THREADS")
                     else raw.get("cpu_threads")),
        warmup_frames=int(raw.get("warmup_frames", 3)),
        stub_busy_ms=float(env.get("PERCEPTION_STUB_BUSY_MS") or raw.get("stub_busy_ms", 300.0)),
        tracker=dict(raw.get("tracker", {})),
    )
