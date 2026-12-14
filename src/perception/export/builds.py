"""Speed builds of the served model and the mAP vs latency table (Phase 5, step 6).

Builds (DECISIONS.md "Phase 5 step 6 plan"), all batch 1, 1280 x 720, one image at a time:

    pytorch_fp32    the checkpoint, fp32
    pytorch_fp16    the checkpoint under autocast fp16 (as in Phase 4)
    ort_cuda_fp32   the step 5 ONNX file on ONNX Runtime's CUDA provider
    ort_trt_fp16    same file on ONNX Runtime's TensorRT provider, fp16 allowed
    ort_trt_int8    an INT8 copy (QDQ: quantize / dequantize nodes around each Conv,
                    scales from 200 calibration images) on the TensorRT provider, fp16 + int8
    trt_trunk_*     fallback: TensorRT only for the trunk (perception.export.trunk),
                    detection heads in PyTorch fp16

TensorRT runs the parts of the graph it supports; ONNX Runtime runs the rest on CUDA.
Each build is scored on the same images: mAP (our eval harness), depth agreement
with pytorch_fp32 (delta < 1.25 and AbsRel per pixel), and p50 / p95 latency of the
model call (image decode not included; outputs copied back to the CPU, as a server would).
"""

from __future__ import annotations

import ctypes
import glob
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from perception.export.onnx_export import INPUT_NAME, load_image, outputs_to_rows, run_ort

WARMUP = 20                 # first calls not timed (CUDA / TensorRT warm-up)
INT8_OP_TYPES = ["Conv"]
# Conv layers kept in fp32 in the INT8 build: the depth head's last 1x1 conv writes
# log-depth directly, so rounding there shows up in metres.
INT8_EXCLUDE_PATTERNS = ["depth_head/out/"]


# ---------------------------------------------------------------- TensorRT / ORT sessions

def load_tensorrt_libs() -> list[str]:
    """Load the TensorRT libraries from the pip wheel (`tensorrt-cu12-libs` / `-cu13-libs`)
    so ONNX Runtime's TensorRT provider finds them without LD_LIBRARY_PATH. Returns the
    files loaded (empty if the wheel is not installed)."""
    loaded = []
    try:
        import tensorrt_libs
        roots = list(tensorrt_libs.__path__)
    except ImportError:
        return loaded
    for pattern in ["libnvinfer.so.*", "libnvinfer_plugin.so.*", "libnvonnxparser.so.*"]:
        for root in roots:
            for f in sorted(glob.glob(os.path.join(root, pattern))):
                ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
                loaded.append(f)
                break
    return loaded


def ort_cuda_build_major() -> int | None:
    """CUDA major version ONNX Runtime was built for (12, 13, ...), from its build info."""
    import onnxruntime as ort

    info = ""
    try:
        info = ort.capi._pybind_state.get_build_info()
    except Exception:  # noqa: BLE001, S110 (old builds lack this call)
        pass
    for part in info.replace(",", " ").split():
        if part.startswith("cuda_version="):
            return int(part.split("=")[1].split(".")[0])
    return None


def trt_session(path: str | Path, cache_dir: str | Path, fp16: bool = True, int8: bool = False,
                workspace_gb: int = 4, verbose: bool = False):
    """ONNX Runtime session with the TensorRT provider first, then CUDA, then CPU.
    Engines are cached in `cache_dir`: the first session takes minutes to build them,
    later sessions load them in seconds."""
    import onnxruntime as ort

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    trt = {"trt_fp16_enable": fp16, "trt_int8_enable": int8,
           "trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache_dir),
           "trt_timing_cache_enable": True, "trt_timing_cache_path": str(cache_dir),
           "trt_max_workspace_size": workspace_gb * 2**30}
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if verbose:      # INFO: shows how the graph is split between TensorRT and CUDA
        so.log_severity_level = 1
    return ort.InferenceSession(str(path), so, providers=[
        ("TensorrtExecutionProvider", trt), "CUDAExecutionProvider", "CPUExecutionProvider"])


# ---------------------------------------------------------------- INT8 (QDQ) quantization

class ImageCalibrationReader:
    """Feeds calibration images to ONNX Runtime's calibrator, one at a time.
    `set_range` lets the calibrator take the images in small groups ("CalibStridedMinMax"),
    so it never holds every layer's output for all images in RAM (~1.5 GB per image here)."""

    def __init__(self, images_dir: str | Path, names: list[str]):
        self.images_dir, self.names = Path(images_dir), list(names)
        self.i, self.end = 0, len(self.names)

    def __len__(self) -> int:
        return len(self.names)

    def set_range(self, start_index: int, end_index: int) -> None:
        self.i, self.end = start_index, min(end_index, len(self.names))

    def get_next(self):
        if self.i >= self.end:
            return None
        self.i += 1
        return {INPUT_NAME: load_image(self.images_dir, self.names[self.i - 1])}

    def rewind(self):
        self.i, self.end = 0, len(self.names)


def nodes_matching(model_path: str | Path, patterns: list[str], op_types: list[str]) -> list[str]:
    import onnx

    g = onnx.load(str(model_path), load_external_data=False).graph
    return [n.name for n in g.node if n.op_type in op_types and any(p in n.name for p in patterns)]


def quantize_int8(fp32_path: str | Path, out_path: str | Path, images_dir: str | Path,
                  names: list[str], method: str = "percentile", percentile: float = 99.999,
                  providers: list[str] | None = None,
                  exclude_patterns: list[str] = INT8_EXCLUDE_PATTERNS,
                  cache_path: str | Path | None = None, cpu_style: bool = False) -> dict:
    """INT8 QDQ copy of the ONNX file: Conv weights per channel, activations per tensor,
    both symmetric (what TensorRT wants). Scales come from `names` (calibration images),
    one image at a time. `cache_path` (JSON) keeps the computed ranges: if it exists,
    calibration is skipped (needs an onnxruntime that has `calibration_cache_path`).
    `cpu_style`: activations uint8 with a zero point (asymmetric), the layout ONNX Runtime's
    x86 CPU int8 kernels are fastest with (TensorRT needs the default symmetric int8).
    Written to a temp name, then renamed. Returns a small report."""
    import inspect

    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    class _Reader(ImageCalibrationReader, CalibrationDataReader):
        pass

    methods = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
               "entropy": CalibrationMethod.Entropy}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.onnx")
    exclude = nodes_matching(fp32_path, exclude_patterns, INT8_OP_TYPES)
    kwargs = {}
    if cache_path is not None and "calibration_cache_path" in inspect.signature(quantize_static).parameters:
        kwargs["calibration_cache_path"] = str(cache_path)
    t0 = time.time()
    quantize_static(
        str(fp32_path), str(tmp), _Reader(images_dir, names), quant_format=QuantFormat.QDQ,
        op_types_to_quantize=INT8_OP_TYPES, per_channel=True,
        activation_type=QuantType.QUInt8 if cpu_style else QuantType.QInt8,
        weight_type=QuantType.QInt8, nodes_to_exclude=exclude, calibrate_method=methods[method],
        calibration_providers=providers,
        extra_options={"ActivationSymmetric": not cpu_style, "WeightSymmetric": True,
                       "CalibPercentile": percentile, "CalibMovingAverage": False,
                       "CalibStridedMinMax": 1},   # one image per pass (any method)
        **kwargs)
    tmp.replace(out_path)
    return {"method": method, "percentile": percentile if method == "percentile" else None,
            "calibration_images": len(names), "op_types": INT8_OP_TYPES, "excluded_nodes": exclude,
            "activations": "uint8 asymmetric" if cpu_style else "int8 symmetric",
            "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- CPU builds (laptop)

def cpu_session(path: str | Path, threads: int | None = None):
    """ONNX Runtime CPU session, all graph optimizations (QDQ Conv -> int8 Conv kernels).
    `threads` = intra-op threads (None = ONNX Runtime default, one per physical core)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def sample_names(names: list[str], n: int, seed: int = 0) -> list[str]:
    """`n` names drawn without replacement (seeded), sorted; all if n >= len(names)."""
    if n >= len(names):
        return sorted(names)
    return sorted(np.random.default_rng(seed).choice(sorted(names), n, replace=False).tolist())


def extract_images(zip_path: str | Path, names: list[str], out_dir: str | Path,
                   arc_dir: str = "images") -> int:
    """Copy `<arc_dir>/<name>.jpg` from the image zip to `<out_dir>/<name>.jpg`
    (files already there are skipped; temp name, then rename). Returns the number copied."""
    import zipfile

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (out_dir / f"{n}.jpg").exists()]
    if not todo:
        return 0
    with zipfile.ZipFile(zip_path) as zf:
        members = set(zf.namelist())
        missing = [n for n in todo if f"{arc_dir}/{n}.jpg" not in members]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images not in {zip_path}, e.g. {missing[:3]}")
        for n in todo:
            tmp = out_dir / f"{n}.jpg.tmp"
            tmp.write_bytes(zf.read(f"{arc_dir}/{n}.jpg"))
            tmp.replace(out_dir / f"{n}.jpg")
    return len(todo)


# ---------------------------------------------------------------- runners and scoring

Runner = Callable[[np.ndarray], dict[str, np.ndarray]]


def torch_runner(model, fp16: bool = False, device: str = "cuda") -> Runner:
    """image [3, H, W] float32 -> outputs on the CPU (the timed call includes the copy)."""
    model = model.float().eval().to(device)

    @torch.inference_mode()
    def run(img: np.ndarray) -> dict[str, np.ndarray]:
        x = torch.from_numpy(img).to(device, non_blocking=False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and device != "cpu"):
            out = model([x])[0]
        return {k: (v.float() if v.is_floating_point() else v).cpu().numpy()
                for k, v in out.items() if k in ("boxes", "scores", "labels", "depth")}
    return run


def ort_runner(sess) -> Runner:
    return lambda img: run_ort(sess, img)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_build(runner: Runner, images_dir: str | Path, names: list[str],
              ref_depth: np.ndarray | None = None, keep_depth: bool = False,
              warmup_image: str | None = None, warmup: int = WARMUP,
              progress: bool = True) -> dict:
    """Run one build over `names` (batch 1). Returns predictions (native pixels),
    per-image model time in ms, depth metric sums vs `ref_depth` ([n, h, w], same order),
    and the depth maps (fp16) if `keep_depth`."""
    w = load_image(images_dir, warmup_image or names[0])
    for _ in range(warmup):
        runner(w)
    _sync()
    it = names
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(names, desc="images")
    preds, ms, depth = [], [], []
    sums = {"abs_rel": 0.0, "delta1": 0.0, "n": 0.0}
    for i, name in enumerate(it):
        img = load_image(images_dir, name)
        t0 = time.perf_counter()
        out = runner(img)
        ms.append((time.perf_counter() - t0) * 1000)
        preds.append(outputs_to_rows(name, out))
        if "depth" in out:
            d = out["depth"].astype(np.float32)
            if keep_depth:
                depth.append(d.astype(np.float16))
            if ref_depth is not None:
                r = np.clip(ref_depth[i].astype(np.float32), 0.5, None)
                p = np.clip(d, 0.5, None)
                sums["abs_rel"] += float((np.abs(p - r) / r).sum())
                sums["delta1"] += float((np.maximum(p / r, r / p) < 1.25).sum())
                sums["n"] += float(r.size)
    return {"preds": pd.concat(preds, ignore_index=True), "ms": np.asarray(ms),
            "depth_sums": sums, "depth": np.stack(depth) if keep_depth and depth else None}


def score_build(name: str, res: dict, gt: pd.DataFrame, names: list[str]) -> dict:
    """One row of the build table."""
    from perception.eval.metrics import evaluate

    m = evaluate(gt, res["preds"], names)
    s, ms = res["depth_sums"], res["ms"]
    row = {"build": name, "images": len(names), "mAP": m["mAP"], "mAP50": m["mAP50"],
           "mAP_small": m["mAP_small"],
           "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
           "mean_ms": float(ms.mean())}
    row["fps_p50"] = 1000.0 / row["p50_ms"]
    if s["n"]:
        row["depth_delta1_vs_fp32"] = s["delta1"] / s["n"]
        row["depth_absrel_vs_fp32"] = s["abs_rel"] / s["n"]
    return row


def build_table(rows: list[dict], base: str = "ort_cuda_fp32", max_map_loss: float = 0.01,
                target_ms: float = 40.0) -> pd.DataFrame:
    """Rows of `score_build` -> table with mAP change vs `base`, speed-up and pass columns."""
    t = pd.DataFrame(rows).set_index("build")
    if base in t.index:
        t["d_mAP_vs_" + base] = t["mAP"] - t.loc[base, "mAP"]
        t["speedup_vs_" + base] = t.loc[base, "p50_ms"] / t["p50_ms"]
        t["map_ok"] = t["d_mAP_vs_" + base] >= -max_map_loss
    t["under_target"] = t["p50_ms"] < target_ms
    return t


# ---------------------------------------------------------------- saved results (resume)

def save_build(out_dir: str | Path, name: str, res: dict, row: dict) -> None:
    """Predictions, times and the table row of one build; the row file is written last,
    so its presence means the build is complete."""
    d = Path(out_dir) / name
    d.mkdir(parents=True, exist_ok=True)
    res["preds"].to_parquet(d / "preds_val.parquet", index=False)
    np.save(d / "ms.npy", res["ms"])
    (d / "row.json").write_text(json.dumps(row, indent=1))


def load_rows(out_dir: str | Path) -> dict[str, dict]:
    return {p.parent.name: json.loads(p.read_text()) for p in sorted(Path(out_dir).glob("*/row.json"))}


def load_failures(out_dir: str | Path) -> dict[str, str]:
    """Builds that crashed: {build: last lines of their output}."""
    return {p.parent.name: p.read_text() for p in sorted(Path(out_dir).glob("*/failed.txt"))
            if not (p.parent / "row.json").exists()}
