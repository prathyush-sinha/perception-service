"""ONNX export + parity (Phase 5, step 5). Small random-weight models, CPU only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from perception.export.onnx_export import (  # noqa: E402
    compare_outputs,
    export_onnx,
    load_image,
    ort_session,
    outputs_to_rows,
    parity_checks,
    parity_run,
    run_ort,
    run_torch,
    summarize_parity,
)
from perception.models.detector import build_detector  # noqa: E402

HW = (192, 320)   # small input keeps the test fast; D1 is (720, 1280)


def _model(depth: bool):
    torch.manual_seed(0)
    return build_detector(pretrained=False, input_size=(HW[1], HW[0]),
                          depth={"enabled": True} if depth else None).eval()


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    model = _model(depth=True)
    path = export_onnx(model, tmp_path_factory.mktemp("onnx") / "d.onnx", HW)
    return model, path


def test_export_writes_valid_graph_with_depth_output(exported):
    model, path = exported
    assert path.exists() and not path.with_suffix(".tmp.onnx").exists()
    g = onnx.load(str(path))
    assert [i.name for i in g.graph.input] == ["image"]
    assert [o.name for o in g.graph.output] == ["boxes", "scores", "labels", "depth"]
    assert not model.training   # export must not leave the model in train mode


def test_onnx_matches_torch(exported):
    model, path = exported
    sess = ort_session(path, device="cpu")
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(2):
        img = rng.random((3, *HW), dtype=np.float32)
        ref, new = run_torch(model, img), run_ort(sess, img)
        assert new["depth"].shape == ref["depth"].shape == (180, 320)
        assert new["labels"].dtype == np.int64
        rows.append(compare_outputs(ref, new, score_min=0.0))
    s = summarize_parity(pd.DataFrame(rows))
    assert s["matched_mean"] >= 0.95          # random weights: many near-equal scores
    assert s["max_score"] < 1e-4
    assert s["max_depth_rel"] < 1e-3


def test_export_without_depth_head(tmp_path):
    path = export_onnx(_model(depth=False), tmp_path / "det.onnx", HW)
    assert [o.name for o in onnx.load(str(path)).graph.output] == ["boxes", "scores", "labels"]


def _out(boxes, scores, labels, depth=None):
    o = {"boxes": np.array(boxes, np.float32).reshape(-1, 4), "scores": np.array(scores, np.float32),
         "labels": np.array(labels, np.int64)}
    if depth is not None:
        o["depth"] = np.asarray(depth, np.float32)
    return o


def test_compare_outputs_identical_and_shifted():
    a = _out([[0, 0, 10, 10], [20, 20, 40, 40]], [0.9, 0.6], [1, 2], depth=np.full((4, 4), 10.0))
    r = compare_outputs(a, a)
    assert r["matched"] == 1.0 and r["max_box_px"] == 0 and r["max_score"] == 0
    assert r["max_depth_rel"] == 0 and r["depth_delta1"] == 1.0

    b = _out([[0, 0, 10, 10.01], [20, 20, 40, 40]], [0.9002, 0.6], [1, 3], depth=np.full((4, 4), 13.0))
    r = compare_outputs(a, b)
    assert r["matched"] == 0.5                     # second box has another label
    assert r["max_box_px"] == pytest.approx(0.01, abs=1e-4)
    assert r["max_score"] == pytest.approx(2e-4, abs=1e-6)
    assert r["max_depth_rel"] == pytest.approx(0.3, abs=1e-6)
    assert r["depth_delta1"] == 0.0                # 1.3x is outside 1.25x


def test_compare_outputs_ignores_low_scores_and_empty():
    a = _out([[0, 0, 10, 10], [5, 5, 9, 9]], [0.9, 0.01], [1, 1])
    b = _out([[0, 0, 10, 10]], [0.9], [1])
    assert compare_outputs(a, b)["matched"] == 1.0
    e = _out([], [], [])
    assert compare_outputs(e, e)["matched"] == 1.0
    assert compare_outputs(a, e)["matched"] == 0.0


def test_parity_checks_rules():
    ok = parity_checks({"matched_mean": 0.999, "max_score": 1e-5, "max_depth_rel": 1e-4,
                        "map_abs_diff": 0.0})
    assert ok["pass"].all() and len(ok) == 4
    bad = parity_checks({"matched_mean": 0.9, "max_score": 0.01})
    assert not bad["pass"].any() and len(bad) == 2


def test_outputs_to_rows_native_pixels():
    df = outputs_to_rows("img0", _out([[1, 2, 30, 40]], [0.5], [3]))
    assert list(df.columns) == ["image_name", "x1", "y1", "x2", "y2", "score", "label"]
    assert df.iloc[0][["x1", "y1", "x2", "y2"]].tolist() == [1, 2, 30, 40]


def test_parity_run_on_image_files(exported, tmp_path):
    model, path = exported
    rng = np.random.default_rng(2)
    for n in ["a", "b"]:
        Image.fromarray(rng.integers(0, 255, (*HW, 3), dtype=np.uint8)).save(tmp_path / f"{n}.jpg")
    img = load_image(tmp_path, "a")
    assert img.shape == (3, *HW) and img.dtype == np.float32 and img.max() <= 1.0
    rows, p_ref, p_new = parity_run(model, ort_session(path, "cpu"), tmp_path, ["a", "b"],
                                    device="cpu", progress=False)
    assert list(rows["image_name"]) == ["a", "b"]
    assert set(p_ref["image_name"]) <= {"a", "b"} and len(p_new) > 0
