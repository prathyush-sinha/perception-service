"""Phase 7 pipeline steps (DECISIONS.md "Phase 7 step 3 design").

Plain functions over paths and tables; the Modal functions in
`modal_app/pipeline_airflow.py` call them inside containers. Each is testable without
Modal or Airflow.

    validate        Pandera checks on the manifest + split / hard-case files vs dvc.lock
    platt_on_val    Platt calibration fit on val detections (as Phase 4 step 6)
    depth_delta1    agreement of a model's per-box distance with the teacher (delta < 1.25)
    server_latency  server ms per frame (model + post + track) for several engines on the
                    same frames, interleaved, so both models see the same GPU and load
    golden_parity   CPU ONNX vs PyTorch fp32 on the golden frames (Phase 5 parity rules)
    model_metrics   card metrics for a candidate from its evaluation results
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

PROD_RUN = "d1_depth_s42"                       # registry v1 = D1 s42
DEPTH_LABELS = "data/depth/large_320x180"       # teacher maps (Phase 4 step 2)
PROD_DEPTH_BOXES = "handoff/phase4/depth_eval/per_box_distances.parquet"   # notebook 17
HANDOFF = "handoff/phase7"
EXPECTED_SPLITS = {"train": 15_020, "val": 2_500, "test": 2_480}   # DECISIONS "Phase 1 step 6"
EXPECTED_HARD = 3_157


def run_name(experiment: str, seed: int) -> str:
    return f"{experiment}_s{seed}"


def _md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- validate

def split_problems(splits: pd.DataFrame, hard: pd.DataFrame) -> tuple[dict, list[str]]:
    counts = {k: int(v) for k, v in splits["split"].value_counts().items()}
    problems = [f"{s}: {counts.get(s, 0)} images, expected {n}"
                for s, n in EXPECTED_SPLITS.items() if counts.get(s, 0) != n]
    if len(hard) != EXPECTED_HARD:
        problems.append(f"hard cases: {len(hard)} images, expected {EXPECTED_HARD}")
    # The hard-case pool includes test (DECISIONS "Hard-case set": 104 from test), so only
    # train / val overlap is a leak.
    seen = set(splits.loc[splits["split"].isin(["train", "val"]), "image_name"])
    leak = set(hard["image_name"]) & seen
    if leak:
        problems.append(f"{len(leak)} hard-case images are in train/val (eval-only set leaked)")
    counts["hard_from_test"] = len(set(hard["image_name"])
                                   & set(splits.loc[splits["split"] == "test", "image_name"]))
    return counts, problems


def validate(manifest_dir: str | Path, splits_path: str | Path, hard_path: str | Path,
             dvc_lock: str | Path) -> dict:
    """Raises (stopping the DAG) if a data check fails; returns what was checked."""
    from perception.data.checks import run_all
    from perception.data.schemas import IMAGE_COLS, OBJECT_COLS
    from perception.serve.registry import dvc_outs

    manifest_dir = Path(manifest_dir)
    # Only the schema's columns (as notebook 03): the schemas are strict, and the partitioned
    # Parquet adds columns the checks do not cover.
    report = run_all(pd.read_parquet(manifest_dir / "images")[IMAGE_COLS],
                     pd.read_parquet(manifest_dir / "objects")[OBJECT_COLS], verbose=True)
    want = dvc_outs(dvc_lock)
    got = {"data/splits/splits.parquet": _md5(splits_path),
           "data/hard_cases/hard_cases.parquet": _md5(hard_path)}
    problems = [f"{k}: md5 {v} but dvc.lock says {want.get(k)}"
                for k, v in got.items() if want.get(k) != v]
    counts, more = split_problems(pd.read_parquet(splits_path), pd.read_parquet(hard_path))
    problems += more
    if problems:
        raise ValueError("data validation failed:\n  - " + "\n  - ".join(problems))
    return {"pandera_groups_passed": report.passed, "warnings": report.warnings,
            "md5": got, "split_counts": counts, "hard_cases": EXPECTED_HARD}


# ---------------------------------------------------------------- calibration

def platt_on_val(gt_val: pd.DataFrame, preds_val: pd.DataFrame, names: list[str]) -> dict:
    """Platt (a, b) fit on all val detections >= CAL_MIN (as `final_test.calibration_report`).
    The ECEs are in-sample (fit and scored on val): a sanity check, not a test number."""
    from perception.eval.calibration import apply_platt, ece, fit_platt
    from perception.eval.errors import classify_detections
    from perception.eval.final_test import CAL_MIN

    dv, _ = classify_detections(gt_val, preds_val, names, CAL_MIN)
    correct = dv["type"] == "tp"
    a, b = fit_platt(dv["score"], correct)
    return {"a": float(a), "b": float(b), "detections": len(dv),
            "val_ece_raw": float(ece(dv["score"], correct)),
            "val_ece_platt": float(ece(apply_platt(dv["score"], a, b), correct))}


# ---------------------------------------------------------------- depth

def depth_delta1(boxes: pd.DataFrame, model_col: str, ref_col: str = "large") -> float:
    """delta < 1.25 of `model_col` vs `ref_col` over all boxes (notebook 17's "all" row).
    `boxes` needs `timeofday` (compare_to_reference groups by it)."""
    from perception.depth.evaluate import compare_to_reference

    cmp = compare_to_reference(boxes, ref_col, [model_col])
    row = cmp[(cmp["group_type"] == "all")].iloc[0]
    return float(row["delta_1.25"])


# ---------------------------------------------------------------- latency

def server_latency(engines: dict, frames: list[bytes], rounds: int = 2) -> dict:
    """Each engine streams the clip (new tracker each time), engines interleaved per round.
    Server ms per frame = model + post + track (no JPEG decode), as Phase 6 step 5."""
    ms: dict[str, list[float]] = {k: [] for k in engines}
    stats = {k: {"objects": 0, "track_ids": set()} for k in engines}
    for _ in range(rounds):
        for name, eng in engines.items():
            sess = eng.session()
            for f in frames:
                objs, info = sess.step(f)
                t = info["ms"]
                ms[name].append(t["model"] + t["post"] + t["track"])
                stats[name]["objects"] += len(objs)
                stats[name]["track_ids"].update(o["track_id"] for o in objs)
    out = {}
    for name, v in ms.items():
        out[name] = {"frames": len(v), "rounds": rounds,
                     "server_p50_ms": round(float(np.percentile(v, 50)), 2),
                     "server_p95_ms": round(float(np.percentile(v, 95)), 2),
                     "objects_per_frame": round(stats[name]["objects"] / max(1, len(v)), 2),
                     "track_ids": len(stats[name]["track_ids"])}
    return out


# ---------------------------------------------------------------- golden

def golden_parity(model, onnx_path: str | Path, frames_dir: str | Path, n: int = 10) -> dict:
    """CPU ONNX Runtime vs PyTorch fp32 (CPU) on the first `n` golden frames, judged by the
    Phase 5 parity rules (`onnx_export.PARITY_RULES`, without the mAP rule: no labels)."""
    from perception.export.onnx_export import (
        ort_session,
        parity_checks,
        parity_run,
        summarize_parity,
    )
    from perception.serve.golden import list_frames

    frames = list_frames(frames_dir, n)
    rows, _, _ = parity_run(model, ort_session(onnx_path, device="cpu"), Path(frames_dir),
                            [p.stem for p in frames], device="cpu", progress=False)
    summary = summarize_parity(rows)
    checks = parity_checks(summary)
    return {"frames": len(frames), "summary": summary,
            "checks": checks.to_dict("records"), "pass": bool(checks["pass"].all())}


# ---------------------------------------------------------------- card

def model_metrics(slices_val: pd.DataFrame, hard_map: float, depth: float, platt: dict,
                  latency: dict) -> dict[str, float]:
    """Flat metrics for the model card / MLflow (names like `reports` metrics in Phase 6)."""
    row = slices_val.loc["all"]
    m = {f"val_{k}": float(row[k]) for k in ("mAP", "mAP50", "mAP75", "mAP_small")
         if k in row and pd.notna(row[k])}
    for s in ("night", "rainy"):
        if s in slices_val.index:
            m[f"val_{s}_mAP"] = float(slices_val.loc[s, "mAP"])
    m.update({"hard_cases_mAP": float(hard_map), "val_depth_delta1_vs_large": float(depth),
              "platt_a": float(platt["a"]), "platt_b": float(platt["b"]),
              "server_p50_ms_t4": float(latency["server_p50_ms"]),
              "server_p95_ms_t4": float(latency["server_p95_ms"])})
    return {k: round(v, 4) for k, v in m.items()}
