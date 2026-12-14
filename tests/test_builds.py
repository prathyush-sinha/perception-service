"""Speed builds: INT8 QDQ copy, runners, scoring, table (Phase 5, step 6). CPU only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from perception.export.builds import (  # noqa: E402
    ImageCalibrationReader,
    build_table,
    load_rows,
    load_tensorrt_libs,
    ort_cuda_build_major,
    ort_runner,
    quantize_int8,
    run_build,
    save_build,
    score_build,
    torch_runner,
)
from perception.export.onnx_export import export_onnx, ort_session  # noqa: E402
from perception.models.detector import build_detector  # noqa: E402

HW = (192, 320)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("builds")
    torch.manual_seed(0)
    model = build_detector(pretrained=False, input_size=(HW[1], HW[0]), depth={"enabled": True}).eval()
    fp32 = export_onnx(model, d / "fp32.onnx", HW)
    imgs = d / "images"
    imgs.mkdir()
    rng = np.random.default_rng(0)
    names = [f"im{i}" for i in range(3)]
    for n in names:
        Image.fromarray(rng.integers(0, 255, (*HW, 3), dtype=np.uint8)).save(imgs / f"{n}.jpg")
    return model, fp32, imgs, names, d


def test_calibration_reader_ranges(setup):
    _, _, imgs, names, _ = setup
    r = ImageCalibrationReader(imgs, names)
    assert len(r) == 3
    r.set_range(1, 2)
    first = r.get_next()
    assert first["image"].shape == (3, *HW) and r.get_next() is None
    r.rewind()
    assert sum(1 for _ in iter(r.get_next, None)) == 3


def test_quantize_int8_writes_qdq_graph_and_cache(setup):
    _, fp32, imgs, names, d = setup
    cache = d / "calib.json"
    rep = quantize_int8(fp32, d / "int8.onnx", imgs, names[:2], method="minmax",
                        providers=["CPUExecutionProvider"], cache_path=cache)
    g = onnx.load(str(d / "int8.onnx")).graph
    ops = {n.op_type for n in g.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= ops
    assert rep["excluded_nodes"] == ["/model/depth_head/out/Conv"]
    # the excluded conv reads a plain float tensor, not a DequantizeLinear output
    producers = {o: n.op_type for n in g.node for o in n.output}
    out_conv = next(n for n in g.node if n.name == "/model/depth_head/out/Conv")
    assert producers.get(out_conv.input[1]) != "DequantizeLinear"   # weight stays fp32
    assert not (d / "int8.tmp.onnx").exists()
    sess = ort_session(d / "int8.onnx", "cpu")
    assert [o.name for o in sess.get_outputs()] == ["boxes", "scores", "labels", "depth"]


def test_run_score_and_table(setup, monkeypatch):
    model, fp32, imgs, names, d = setup
    ref = run_build(torch_runner(model, device="cpu"), imgs, names, keep_depth=True, warmup=1,
                    progress=False)
    assert ref["depth"].shape == (3, 180, 320) and ref["depth"].dtype == np.float16
    assert len(ref["ms"]) == 3 and (ref["ms"] > 0).all()
    onx = run_build(ort_runner(ort_session(fp32, "cpu")), imgs, names, ref_depth=ref["depth"],
                    warmup=1, progress=False)
    s = onx["depth_sums"]
    assert s["n"] == 3 * 180 * 320 and s["delta1"] / s["n"] > 0.999

    gt = pd.DataFrame({"image_name": names, "category": "car", "x1": 10.0, "y1": 10.0, "x2": 60.0,
                       "y2": 50.0, "occluded": False, "is_degenerate": False})
    rows = [score_build("pytorch_fp32", ref, gt, names), score_build("ort_cuda_fp32", onx, gt, names)]
    assert "depth_delta1_vs_fp32" not in rows[0] and rows[1]["depth_delta1_vs_fp32"] > 0.999
    t = build_table(rows, target_ms=1e9)
    assert t.loc["ort_cuda_fp32", "d_mAP_vs_ort_cuda_fp32"] == 0 and t["map_ok"].all()
    assert t["under_target"].all()

    save_build(d / "out", "ort_cuda_fp32", onx, rows[1])
    assert load_rows(d / "out")["ort_cuda_fp32"]["build"] == "ort_cuda_fp32"
    assert (d / "out/ort_cuda_fp32/preds_val.parquet").exists()


def test_build_table_flags_map_loss():
    rows = [{"build": "ort_cuda_fp32", "mAP": 0.40, "p50_ms": 180.0},
            {"build": "ort_trt_int8", "mAP": 0.38, "p50_ms": 30.0}]
    t = build_table(rows)
    assert not t.loc["ort_trt_int8", "map_ok"] and t.loc["ort_trt_int8", "under_target"]
    assert t.loc["ort_trt_int8", "speedup_vs_ort_cuda_fp32"] == pytest.approx(6.0)


def test_env_helpers_do_not_fail():
    assert isinstance(load_tensorrt_libs(), list)
    assert ort_cuda_build_major() is None or ort_cuda_build_major() >= 11


def test_trunk_export_and_hybrid_match_torch(setup):
    from perception.export.onnx_export import compare_outputs, load_image, run_torch
    from perception.export.trunk import HybridRunner, export_trunk

    model, _, imgs, names, d = setup
    trunk = export_trunk(model, d / "trunk.onnx", HW)
    sess = ort_session(trunk, "cpu")
    assert [o.name for o in sess.get_outputs()] == ["feat_0", "feat_1", "feat_2", "feat_3",
                                                    "feat_pool", "log_depth"]
    h = HybridRunner(model, sess, device="cpu", input_hw=HW)
    img = load_image(imgs, names[0])
    r = compare_outputs(run_torch(model, img), h(img), score_min=0.0)
    assert r["matched"] >= 0.95 and r["max_score"] < 1e-4 and r["max_depth_rel"] < 1e-3
    # the INT8 exclusion finds the same depth-head conv in the trunk graph
    rep = quantize_int8(trunk, d / "trunk_int8.onnx", imgs, names[:1], method="minmax",
                        providers=["CPUExecutionProvider"])
    assert len(rep["excluded_nodes"]) == 1 and rep["excluded_nodes"][0].endswith("depth_head/out/Conv")


def test_load_failures(tmp_path):
    from perception.export.builds import load_failures

    (tmp_path / "ort_trt_fp16").mkdir()
    (tmp_path / "ort_trt_fp16" / "failed.txt").write_text("Segmentation fault")
    (tmp_path / "pytorch_fp32").mkdir()
    (tmp_path / "pytorch_fp32" / "failed.txt").write_text("old")
    (tmp_path / "pytorch_fp32" / "row.json").write_text("{}")      # re-run succeeded
    assert load_failures(tmp_path) == {"ort_trt_fp16": "Segmentation fault"}


def test_sample_names_and_extract_images(tmp_path):
    import zipfile

    from perception.export.builds import extract_images, sample_names

    names = [f"img{i:03d}" for i in range(20)]
    a, b = sample_names(names, 5, seed=0), sample_names(names, 5, seed=0)
    assert a == b and len(a) == 5 and a == sorted(a) and set(a) <= set(names)
    assert sample_names(names, 50) == sorted(names)
    zp = tmp_path / "imgs.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        for n in names:
            zf.writestr(f"images/{n}.jpg", n.encode())
    out = tmp_path / "out"
    assert extract_images(zp, a, out) == 5
    assert extract_images(zp, a, out) == 0           # already there: skipped
    assert (out / f"{a[0]}.jpg").read_bytes() == a[0].encode()
    assert not list(out.glob("*.tmp"))
    with pytest.raises(FileNotFoundError):
        extract_images(zp, ["nope"], out)


def test_cpu_session_runs_int8_copy(setup):
    from perception.export.builds import cpu_session

    _, _, imgs, names, d = setup
    if not (d / "int8.onnx").exists():
        quantize_int8(d / "fp32.onnx", d / "int8.onnx", imgs, names[:2], method="minmax",
                      providers=["CPUExecutionProvider"])
    res = run_build(ort_runner(cpu_session(d / "int8.onnx", threads=2)), imgs, names, warmup=1,
                    progress=False)
    assert len(res["ms"]) == 3 and set(res["preds"].columns) >= {"image_name", "score"}


def test_pipeline_serial_and_overlapped_match(setup):
    import io

    from perception.export.pipeline import (STAGES, Pipeline, add_totals, decode_jpeg,
                                            pick_videos, run_overlapped, run_serial, summarize)
    from perception.export.trunk import HybridRunner, export_trunk
    from perception.track.bytetrack import TrackerConfig

    model, _, imgs, names, d = setup
    trunk = d / "trunk.onnx"
    if not trunk.exists():
        export_trunk(model, trunk, HW)
    h = HybridRunner(model, ort_session(trunk, "cpu"), device="cpu", input_hw=HW)
    frames = [(imgs / f"{n}.jpg").read_bytes() for n in names] * 2
    img = decode_jpeg(frames[0])
    a, b = h(img), h.heads(h.trunk(img))
    assert np.allclose(a["scores"], b["scores"]) and np.allclose(a["depth"], b["depth"])
    pipe = Pipeline(h, (0.951, -1.474), TrackerConfig(track_thresh=0.0, low_thresh=0.0),
                    score_min=0.0, input_wh=(HW[1], HW[0]), sync=lambda: None)
    rs, ws = run_serial(pipe, "v", frames)
    ro, wo = run_overlapped(pipe, "v", frames)
    assert len(rs) == len(ro) == 6 and list(ro["frame"]) == list(range(6))
    assert (rs["boxes"].to_numpy() == ro["boxes"].to_numpy()).all()
    assert (rs["tracks"].to_numpy() == ro["tracks"].to_numpy()).all()
    rows = pd.concat([add_totals(rs, "serial"), add_totals(ro, "overlapped")])
    s = summarize(rows, {"serial": ws, "overlapped": wo})
    assert list(s.index) == ["serial", "overlapped"] and (s["fps"] > 0).all()
    assert all(f"{k}_p95" in s for k in [*STAGES, "total"])
    sr = rows[rows["mode"] == "serial"]
    assert np.allclose(sr["total"], sr[STAGES].sum(axis=1))
    split = pd.DataFrame({"video": [f"d{i}" for i in range(8)] + [f"n{i}" for i in range(8)],
                          "set": ["tune"] * 16, "daynight": ["day"] * 8 + ["night"] * 8})
    v = pick_videos(split)
    assert len(v) == 10 and sum(x.startswith("n") for x in v) == 4 and v == pick_videos(split)
