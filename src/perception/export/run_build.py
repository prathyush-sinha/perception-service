"""Run ONE speed build on the val images in its own process (Phase 5, step 6).

    python -m perception.export.run_build --build trt_trunk_fp16 --config build_config.json

A TensorRT engine build can crash the whole Python process (no Python error). Notebook 20
starts each build with this module, so a crash only ends this process: the notebook
keeps going, saves the last lines of output as `<out>/<build>/failed.txt`, and moves on.

Builds:
    pytorch_fp32, pytorch_fp16      checkpoint in PyTorch
    ort_cuda_fp32                   full ONNX graph, ONNX Runtime CUDA
    ort_trt_fp16, ort_trt_int8      full ONNX graph, ONNX Runtime TensorRT (+ CUDA for the rest)
    trt_trunk_fp16, trt_trunk_int8  trunk on TensorRT, heads in PyTorch fp16 (perception.export.trunk)

`--config` JSON keys: ckpt, fp32_onnx, int8_onnx, trunk_onnx, trunk_int8_onnx, images_dir,
splits, manifest, out, trt_cache, ref_depth, gpu.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

BUILDS = ["pytorch_fp32", "pytorch_fp16", "ort_cuda_fp32", "ort_trt_fp16", "ort_trt_int8",
          "trt_trunk_fp16", "trt_trunk_int8"]


def make_runner(build: str, c: dict):
    """-> (runner, provider label)."""
    from perception.export.builds import load_tensorrt_libs, ort_runner, torch_runner, trt_session
    from perception.export.onnx_export import load_checkpoint_model, ort_session

    if build.startswith("pytorch"):
        return torch_runner(load_checkpoint_model(c["ckpt"]), fp16=build.endswith("fp16")), "torch"
    if build == "ort_cuda_fp32":
        s = ort_session(c["fp32_onnx"], device="cuda")
        return ort_runner(s), s.get_providers()[0]
    import onnxruntime as ort

    try:
        ort.preload_dlls()
    except Exception as e:  # noqa: BLE001
        print("preload_dlls:", e)
    libs = load_tensorrt_libs()
    print("TensorRT libs:", [Path(f).name for f in libs], flush=True)
    int8 = build.endswith("int8")
    cache = Path(c["trt_cache"]) / build
    t0 = time.time()
    if build.startswith("ort_trt"):
        s = trt_session(c["int8_onnx"] if int8 else c["fp32_onnx"], cache, fp16=True, int8=int8,
                        verbose=False)
        runner = ort_runner(s)
    else:
        from perception.export.trunk import HybridRunner

        s = trt_session(c["trunk_int8_onnx"] if int8 else c["trunk_onnx"], cache, fp16=True,
                        int8=int8, verbose=False)
        runner = HybridRunner(load_checkpoint_model(c["ckpt"]), s, device="cuda")
    print(f"session ready in {time.time() - t0:.0f} s, providers {s.get_providers()}", flush=True)
    return runner, s.get_providers()[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True, choices=BUILDS)
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="first n val images (smoke test)")
    args = ap.parse_args()
    c = json.loads(Path(args.config).read_text())

    from perception.data.dataset import load_split_names
    from perception.eval.coco import load_eval_boxes
    from perception.export.builds import run_build, save_build, score_build

    names = load_split_names(c["splits"], "val")[: args.limit]
    gt = load_eval_boxes(c["manifest"], names)
    ref_path = Path(c["ref_depth"])
    ref = None
    if args.build != "pytorch_fp32" and ref_path.exists():
        ref = np.load(ref_path, mmap_mode="r")[: len(names)]
    runner, provider = make_runner(args.build, c)
    res = run_build(runner, c["images_dir"], names, ref_depth=ref,
                    keep_depth=args.build == "pytorch_fp32", progress=False)
    if args.build == "pytorch_fp32" and args.limit is None:
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(ref_path, res["depth"])
    row = score_build(args.build, res, gt, names)
    row.update({"providers": provider, "gpu": c.get("gpu", "")})
    out = Path(c["out"]) if args.limit is None else Path(c["out"]) / "_smoke"
    save_build(out, args.build, res, row)
    print(f"{args.build}: mAP {row['mAP']:.4f} | p50 {row['p50_ms']:.1f} ms | "
          f"p95 {row['p95_ms']:.1f} ms", flush=True)


if __name__ == "__main__":
    main()
