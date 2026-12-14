"""Phase 5 step 6, laptop CPU column: ONNX Runtime fp32 vs INT8 on the CPU only (no GPU).

Same scoring as notebook 20 (mAP with our eval harness, depth agreement, p50 / p95 ms per
image, batch 1, 1280 x 720), on 500 val images (seed 0). Question it answers: can the
served model run without a GPU, and how much does INT8 help on a CPU?

    ort_cpu_fp32   models/d1_s42/d1_s42_fp32.onnx        (step 5 file, full graph)
    ort_cpu_int8   models/d1_s42/d1_s42_int8_qdq.onnx    (notebook 20's full-graph INT8 copy,
                   int8 symmetric activations = TensorRT style; made here if missing:
                   200 train images, same settings, CPU heavy)
    ort_cpu_int8_u8  models/d1_s42/d1_s42_int8_u8_qdq.onnx  (made here: same calibration ranges,
                   uint8 activations with a zero point = the CPU-friendly layout ONNX Runtime
                   recommends for x86; the TensorRT-style copy can be slower than fp32 on a CPU)

Depth agreement is vs ort_cpu_fp32 on the same images. Each finished build is saved
(`<out>/<build>/row.json` last) and skipped on a re-run. ONNX Runtime uses all cores
for each image (intra-op threads), so the run is single-process.

`--drive` is a folder laid out like MyDrive/perception-service: a local copy (data/drive)
or the Google Drive for desktop folder (e.g. "G:/My Drive/perception-service"). It needs
data/manifest/, data/images/images_subset.zip and models/d1_s42/d1_s42_fp32.onnx.

    python scripts/cpu_builds_local.py --drive data/drive
    python scripts/cpu_builds_local.py --drive data/drive --limit 20     # smoke test (a few min)
    python scripts/cpu_builds_local.py --drive "G:/My Drive/perception-service" \
        --manifest data/drive/data/manifest
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BUILDS = ["ort_cpu_fp32", "ort_cpu_int8", "ort_cpu_int8_u8"]
N_IMAGES = 500
N_CALIB = 200
WARMUP_CPU = 3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drive", required=True, help="folder laid out like MyDrive/perception-service")
    ap.add_argument("--splits", default=str(ROOT / "data/splits/splits.parquet"))
    ap.add_argument("--images", default=str(ROOT / "data/cpu_bench/images"),
                    help="local folder for the extracted JPEGs (gitignored data/)")
    ap.add_argument("--manifest", default=None,
                    help="default: <drive>/data/manifest (on Google Drive for desktop, use the local "
                         "copy data/drive/data/manifest: Windows puts a desktop.ini there that "
                         "the Parquet reader cannot read)")
    ap.add_argument("--out", default=None, help="default: <drive>/handoff/phase5/builds_cpu")
    ap.add_argument("--n", type=int, default=N_IMAGES)
    ap.add_argument("--threads", type=int, default=0, help="ORT intra-op threads (0 = default)")
    ap.add_argument("--limit", type=int, default=None, help="first n images only (smoke test)")
    args = ap.parse_args()

    sys.path.insert(0, str(SRC))
    import numpy as np
    import onnxruntime as ort
    import pandas as pd

    from perception.data.dataset import load_split_names
    from perception.eval.coco import load_eval_boxes
    from perception.export.builds import (
        build_table,
        cpu_session,
        extract_images,
        load_rows,
        ort_runner,
        quantize_int8,
        run_build,
        sample_names,
        save_build,
        score_build,
    )

    drive = Path(args.drive)
    models = drive / "models/d1_s42"
    fp32, int8 = models / "d1_s42_fp32.onnx", models / "d1_s42_int8_qdq.onnx"
    int8_u8 = models / "d1_s42_int8_u8_qdq.onnx"
    cache = models / "int8_calibration_ranges.json"
    files = {"ort_cpu_fp32": fp32, "ort_cpu_int8": int8, "ort_cpu_int8_u8": int8_u8}
    zip_path = drive / "data/images/images_subset.zip"
    manifest = Path(args.manifest) if args.manifest else drive / "data/manifest"
    for p in [Path(args.splits), manifest, zip_path, fp32]:
        if not p.exists():
            raise FileNotFoundError(p)
    out = Path(args.out) if args.out else drive / "handoff/phase5/builds_cpu"
    if args.limit:
        out = out / "_smoke"
    out.mkdir(parents=True, exist_ok=True)
    cpu = platform.processor() or platform.machine()
    print(f"CPU: {cpu} | logical cores: {os.cpu_count()} | onnxruntime {ort.__version__} | "
          f"threads: {args.threads or 'default'}", flush=True)

    names = sample_names(load_split_names(args.splits, "val"), args.n, seed=0)[: args.limit]
    n_new = extract_images(zip_path, names, args.images)
    print(f"{len(names)} val images ({n_new} extracted to {args.images})", flush=True)
    gt = load_eval_boxes(manifest, names)

    calib = sample_names(load_split_names(args.splits, "train"), N_CALIB, seed=0)
    for path, cpu_style in [(int8, False), (int8_u8, True)]:
        if path.exists():
            continue
        print(f"{path.name} not found: making it ({'reuses ' + cache.name if cache.exists() else '200 train images, slow'}) ...",
              flush=True)
        extract_images(zip_path, calib, args.images)   # used only if there is no cache
        rep = quantize_int8(fp32, path, args.images, calib, method="percentile",
                            percentile=99.999, providers=["CPUExecutionProvider"],
                            cache_path=cache, cpu_style=cpu_style)
        (out / f"{path.stem}_report.json").write_text(json.dumps(rep, indent=1))
        print("written:", rep, flush=True)

    ref_path = out / "ref_depth_ort_cpu_fp32.npy"
    for build in BUILDS:
        if (out / build / "row.json").exists():
            print(f"{build}: done before, skipped", flush=True)
            continue
        ref = np.load(ref_path, mmap_mode="r") if build != "ort_cpu_fp32" and ref_path.exists() else None
        sess = cpu_session(files[build], args.threads or None)
        t0 = time.time()
        res = run_build(ort_runner(sess), args.images, names, ref_depth=ref,
                        keep_depth=build == "ort_cpu_fp32", warmup=WARMUP_CPU, progress=True)
        if build == "ort_cpu_fp32":
            np.save(ref_path, res["depth"])
        row = score_build(build, res, gt, names)
        row.update({"providers": "CPUExecutionProvider", "cpu": cpu, "logical_cores": os.cpu_count(),
                    "threads": args.threads or "default", "onnxruntime": ort.__version__,
                    "wall_min": round((time.time() - t0) / 60, 1)})
        save_build(out, build, res, row)
        print(f"{build}: mAP {row['mAP']:.4f} | p50 {row['p50_ms']:.0f} ms | "
              f"p95 {row['p95_ms']:.0f} ms | {row['wall_min']} min", flush=True)

    rows = load_rows(out)
    table = build_table([rows[b] for b in BUILDS if b in rows], base="ort_cpu_fp32")
    cols = [c for c in ["images", "mAP", "mAP50", "mAP_small", "d_mAP_vs_ort_cpu_fp32",
                        "depth_delta1_vs_fp32", "depth_absrel_vs_fp32", "p50_ms", "p95_ms",
                        "fps_p50", "speedup_vs_ort_cpu_fp32", "map_ok"] if c in table]
    pd.set_option("display.width", 200)
    print(table[cols].to_string(float_format=lambda v: f"{v:.4g}"))
    table.to_csv(out / "cpu_build_table.csv")
    if not args.limit:
        (ROOT / "reports").mkdir(exist_ok=True)
        table.to_csv(ROOT / "reports/cpu_build_table.csv")
        print("saved", ROOT / "reports/cpu_build_table.csv")


if __name__ == "__main__":
    main()
