"""Golden-clip regression gate (Phase 6, step 7). Fake model; CPU only."""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest
from serve_helpers import FakeModel, _jpeg

from perception.serve import golden
from perception.serve.config import DEFAULT_CONFIG, load_config
from perception.serve.engine import Engine


@pytest.fixture
def setup(tmp_path):
    """CPU config on a tmp model dir (dummy ONNX file, only hashed) + 10 frames."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "d1_s42_fp32.onnx").write_bytes(b"not a real model")
    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(12):
        (frames / f"{i:06d}.jpg").write_bytes(_jpeg(seed=i))
    cfg = load_config(DEFAULT_CONFIG.parent / "cpu.yaml",
                      env={"PERCEPTION_MODEL_DIR": str(model_dir)})
    return cfg, frames, tmp_path / "expected.json"


def _obj(cls="car", box=(100, 200, 300, 400), conf=0.9, dist=20.0, tid=None):
    return {"track_id": tid, "class": cls, "bbox": list(map(float, box)), "confidence": conf,
            "est_distance_m": dist}


def test_make_then_check_passes_and_platt_change_fails(setup):
    cfg, frames, out = setup
    res = golden.make(frames, out, cfg, Engine(cfg, FakeModel(shift=5.0)))
    assert len(res["frames"]) == golden.N_FRAMES and res["frames"][0]["name"] == "000000.jpg"
    assert res["frames"][0]["predict"] and res["frames"][-1]["stream"]
    saved = json.loads(out.read_text())
    assert saved["onnx_sha256"] and saved["tolerance"]["box_iou"] == 0.98
    assert golden.check(frames, out, cfg, Engine(cfg, FakeModel(shift=5.0))) == []

    other = replace(cfg, platt=(0.8, -1.474))
    problems = golden.check(frames, out, other, Engine(other, FakeModel(shift=5.0)))
    assert any("confidence" in p for p in problems)
    moved = golden.check(frames, out, cfg, Engine(cfg, FakeModel(shift=9.0)))
    assert any("box moved" in p for p in moved)


def test_check_refuses_another_model_file(setup):
    cfg, frames, out = setup
    golden.make(frames, out, cfg, Engine(cfg, FakeModel()))
    cfg.path("onnx").write_bytes(b"another model")
    problems = golden.check(frames, out, cfg, Engine(cfg, FakeModel()))
    assert len(problems) == 1 and "wrong release asset" in problems[0]


def test_make_needs_cpu_backend(setup):
    cfg, frames, out = setup
    gpu = replace(cfg, backend="trt_hybrid")
    with pytest.raises(ValueError):
        golden.make(frames, out, gpu, Engine(gpu, FakeModel()))


def test_list_frames_needs_enough(tmp_path):
    (tmp_path / "000000.jpg").write_bytes(_jpeg())
    with pytest.raises(FileNotFoundError):
        golden.list_frames(tmp_path)


def test_compare_objects_tolerances_and_threshold_margin():
    tol = golden.Tolerance()
    exp = [_obj(), _obj("person", (600, 300, 640, 380), conf=0.31)]
    same = copy.deepcopy(exp)
    same[0]["confidence"] += 0.005
    same[0]["est_distance_m"] += 0.3
    assert golden.compare_objects(exp, same, "f", tol, 0.3)[0] == []
    # the 0.31 person is within the margin of 0.3: may disappear
    assert golden.compare_objects(exp, same[:1], "f", tol, 0.3)[0] == []
    # a 0.9 car may not
    p, _ = golden.compare_objects(exp, same[1:], "f", tol, 0.3)
    assert len(p) == 1 and p[0].startswith("f: missing car")
    new = [*same, _obj("bus", (0, 0, 50, 50), conf=0.6)]
    assert golden.compare_objects(exp, new, "f", tol, 0.3)[0][0].startswith("f: new bus")
    far = copy.deepcopy(exp)
    far[0]["est_distance_m"] = 25.0
    far[1]["class"] = "rider"                          # other class: not the same object
    p, _ = golden.compare_objects(exp, far, "f", tol, 0.0)
    assert any("distance" in x for x in p) and any("missing person" in x for x in p)
    nodist = copy.deepcopy(exp)
    nodist[0]["est_distance_m"] = None
    assert any("distance" in x for x in golden.compare_objects(exp, nodist, "f", tol, 0.3)[0])


def test_iou_zero_area_boxes():
    assert golden.iou([10, 5, 10, 50], [10, 5, 10, 50]) == 1.0
    assert golden.iou([10, 5, 10, 50], [14, 5, 14, 50]) == 0.0
    assert golden.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert golden.iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


def test_compare_track_ids_as_identities():
    def clip(ids_per_frame):
        return {"frames": [{"name": f"{i}.jpg", "predict": [],
                            "stream": [_obj(box=(100 + 300 * k, 200, 300 + 300 * k, 400), tid=t)
                                       for k, t in enumerate(ids)]}
                           for i, ids in enumerate(ids_per_frame)]}

    exp = clip([[1, 2], [1, 2], [1, 2]])
    assert golden.compare(exp, clip([[1, 2], [1, 2], [1, 2]])) == []
    assert golden.compare(exp, clip([[5, 7], [5, 7], [5, 7]])) == []      # renumbered: fine
    p = golden.compare(exp, clip([[1, 2], [1, 2], [2, 1]]))                 # swap: not fine
    assert p and all("identity switch" in x for x in p)
    assert golden.compare(exp, {"frames": exp["frames"][:2]})[0].startswith("frame names")


def test_main_exit_codes(setup, monkeypatch, capsys):
    cfg, frames, out = setup
    monkeypatch.setattr(golden, "_engine", lambda c=None, e=None: (cfg, Engine(cfg, FakeModel())))
    assert golden.main(["make", "--frames", str(frames), "--out", str(out)]) == 0
    assert golden.main(["check", "--frames", str(frames), "--expected", str(out)]) == 0
    assert "GOLDEN PASS" in capsys.readouterr().out
    data = json.loads(out.read_text())
    data["frames"][0]["predict"][0]["confidence"] = 0.1
    out.write_text(json.dumps(data))
    assert golden.main(["check", "--frames", str(frames), "--expected", str(out)]) == 1
    assert "GOLDEN FAIL" in capsys.readouterr().out
