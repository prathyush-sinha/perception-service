"""Serving engine (Phase 6, step 1). Fake model for most tests; one small random-weight
ONNX model for the CPU backend. CPU only."""

from __future__ import annotations

import io
import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from perception.eval.calibration import apply_platt
from perception.serve.config import DEFAULT_CONFIG, load_config
from perception.serve.engine import BadImage, Engine, decode_image

ROOT = Path(__file__).resolve().parents[1]
W, H = 1280, 720


def _jpeg(w: int = W, h: int = H, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


class FakeModel:
    """Two cars and a person (raw scores .9 / .3 / .02), depth 20 m everywhere.
    Each call can shift the boxes (a moving scene); counts overlapping calls."""

    def __init__(self, shift: float = 0.0, delay: float = 0.0):
        self.shift, self.delay, self.calls, self.active, self.max_active = shift, delay, 0, 0, 0
        self._m = threading.Lock()

    def __call__(self, img: np.ndarray) -> dict[str, np.ndarray]:
        with self._m:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        dx = self.shift * self.calls
        self.calls += 1
        with self._m:
            self.active -= 1
        h, w = img.shape[1:]
        return {"boxes": np.array([[100 + dx, 200, 300 + dx, 400], [600, 300, 700, 380],
                                   [50, 50, 60, 70]], np.float32),
                "scores": np.array([0.9, 0.3, 0.02], np.float32),
                "labels": np.array([1, 1, 4]),
                "depth": np.full((h // 4, w // 4), 20.0, np.float32)}


@pytest.fixture
def cfg():
    return load_config(env={})


def test_config_defaults_and_tracker_match_phase5(cfg):
    assert cfg.backend == "trt_hybrid" and cfg.input_wh == (1280, 720)
    assert cfg.platt == (0.951, -1.474)
    best = json.loads((ROOT / "experiments" / "track_best.json").read_text())["best"]["byte"]
    best.pop("config")
    assert cfg.tracker == best
    assert cfg.tracker_config().track_thresh == 0.4
    cpu = load_config(DEFAULT_CONFIG.parent / "cpu.yaml", env={})
    assert cpu.backend == "onnx_cpu" and cpu.tracker == cfg.tracker


def test_config_env_overrides(tmp_path):
    c = load_config(env={"PERCEPTION_MODEL_DIR": str(tmp_path), "PERCEPTION_BACKEND": "onnx_cpu"})
    assert c.backend == "onnx_cpu" and c.path("onnx") == tmp_path / "d1_s42_fp32.onnx"
    with pytest.raises(ValueError):
        load_config(env={"PERCEPTION_BACKEND": "tpu"})


def test_decode_resizes_and_rejects_bad_bytes():
    img, orig = decode_image(_jpeg(640, 360), (W, H))
    assert img.shape == (3, H, W) and img.dtype == np.float32 and orig == (640, 360)
    assert 0.0 <= img.min() and img.max() <= 1.0
    with pytest.raises(BadImage):
        decode_image(b"not an image", (W, H))


def test_predict_objects_platt_filter_and_distance(cfg):
    eng = Engine(cfg, FakeModel())
    objs, info = eng.predict(_jpeg())
    p = apply_platt(np.array([0.9, 0.3]), *cfg.platt)
    assert len(objs) == 1                      # .3 raw -> Platt below .5; .02 < score_min
    o = objs[0]
    assert set(o) == {"track_id", "class", "bbox", "confidence", "est_distance_m"}
    assert o["track_id"] is None and o["class"] == "car"
    assert o["bbox"] == [100.0, 200.0, 300.0, 400.0]
    assert o["confidence"] == pytest.approx(p[0], abs=1e-4)
    assert o["est_distance_m"] == pytest.approx(20.0, abs=0.1)
    assert info["image_wh"] == [W, H] and set(info["ms"]) == {"decode", "model", "post"}
    low, _ = eng.predict(_jpeg(), min_confidence=0.0)
    assert len(low) == 2 and low[0]["confidence"] >= low[1]["confidence"]


def test_predict_scales_boxes_back_to_client_size(cfg):
    objs, info = Engine(cfg, FakeModel()).predict(_jpeg(640, 360))
    assert info["image_wh"] == [640, 360]
    assert objs[0]["bbox"] == [50.0, 100.0, 150.0, 200.0]


def test_no_depth_output_gives_null_distance(cfg):
    def model(img):
        out = FakeModel()(img)
        out.pop("depth")
        return out

    objs, _ = Engine(cfg, model).predict(_jpeg())
    assert objs[0]["est_distance_m"] is None


def test_stream_keeps_track_ids_and_sessions_are_separate(cfg):
    eng = Engine(cfg, FakeModel(shift=5.0))
    s1 = eng.session()
    ids = []
    for i in range(4):
        objs, info = s1.step(_jpeg(seed=i))
        assert info["frame"] == i and "track" in info["ms"]
        ids.append([o["track_id"] for o in objs if o["class"] == "car"])
    assert ids[-1] and all(x == ids[-1] for x in ids if x)   # one stable car id
    car = next(o for o in s1.step(_jpeg())[0] if o["class"] == "car")
    assert car["bbox"][0] == pytest.approx(120.0)            # 5th frame: detection box moved 4 x 5 px
    s2 = eng.session()
    s2.step(_jpeg())
    objs2, _ = s2.step(_jpeg())
    assert [o["track_id"] for o in objs2] == [1]             # new stream: ids start again


def test_model_calls_never_overlap(cfg):
    fake = FakeModel(delay=0.02)
    eng = Engine(cfg, fake)
    threads = [threading.Thread(target=eng.predict, args=(_jpeg(),)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert fake.calls == 6 and fake.max_active == 1


def test_warmup_sets_ready(cfg):
    fake = FakeModel()
    eng = Engine(replace(cfg, warmup_frames=2), fake)
    assert not eng.ready
    eng.warmup()
    assert eng.ready and fake.calls == 2


def test_onnx_cpu_backend_runs_small_model(tmp_path):
    pytest.importorskip("onnxruntime")
    import torch

    from perception.export.onnx_export import export_onnx
    from perception.models.detector import build_detector

    hw = (192, 320)
    torch.manual_seed(0)
    model = build_detector(pretrained=False, input_size=(hw[1], hw[0]),
                           depth={"enabled": True}).eval()
    export_onnx(model, tmp_path / "d1_s42_fp32.onnx", hw)
    cfg = replace(load_config(DEFAULT_CONFIG.parent / "cpu.yaml",
                              env={"PERCEPTION_MODEL_DIR": str(tmp_path)}),
                  input_wh=(hw[1], hw[0]), warmup_frames=1)
    eng = Engine(cfg)
    assert eng.provider == "CPUExecutionProvider"
    eng.warmup()
    objs, info = eng.predict(_jpeg(640, 384), min_confidence=0.0)
    assert info["image_wh"] == [640, 384]
    for o in objs:
        x1, y1, x2, y2 = o["bbox"]
        assert 0 <= x1 <= x2 <= 640 and 0 <= y1 <= y2 <= 384
        assert o["est_distance_m"] is None or 0 < o["est_distance_m"] <= 80
