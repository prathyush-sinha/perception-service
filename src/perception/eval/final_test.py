"""Phase 3 step 5 (B2): the one-time test evaluation of the final model, vs B1 on test.

Same steps as notebooks/10_seeds_and_test.ipynb sections 7-8, as a function so the Modal
launcher (`modal_app/ablation.py --final-test`) and a notebook write the same files:

    runs/<run>/test/ci_vs_b1_test.csv          paired bootstrap B1 s42 vs B2 s42, overall
    runs/<run>/test/ci_slices_vs_b1_test.csv   same, mAP per slice
    runs/<run>/test/reliability_test.png       before / after Platt (fit on this run's val)
    runs/<run>/test/b2_test_report.json
    handoff/phase3/b2/                         b2_test_report.json, figures/b2_test_reliability.png

Needs runs/b1/preds_test.parquet (Phase 2) and runs/<run>/preds_test.parquet +
preds_val.parquet. Test predictions are made by `perception.eval.run_eval ... eval_set=test
+allow_test=true` before this; every step here is cached, so a re-run never predicts again.

Phase 4 step 6 reuses it for D1: `final_test_report(..., run="d1_depth_s42",
base_run="a1_size_s42", name="d1", handoff="handoff/phase4/d1", slices=False)` writes
`d1_test_report.json` and `figures/d1_test_reliability.png` (B2 vs D1 on test).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from perception.data.classes import CLASSES

KEYS = ["mAP", "mAP50", "mAP75", "mAP_small", "AR100", *[f"AP50_{c}" for c in CLASSES]]
CAL_MIN = 0.05   # calibration on detections >= 0.05 (as Phase 2)
N_BOOT = 200
HANDOFF = "handoff/phase3/b2"


def _r4(x):
    if isinstance(x, str) or x is None:
        return x
    return None if pd.isna(x) else round(float(x), 4)


def calibration_report(gt_val, p_val, val_names, gt_test, p_test, test_names, fig_title: str):
    """Platt fit on all val (final calibrator) + temperature for reference; ECE on test.
    Also the val half check (fit on half A, report on half B), as in Phase 2."""
    from perception.eval.calibration import (apply_platt, apply_temperature, ece, fit_platt,
                                             fit_temperature, reliability_bins,
                                             reliability_figure, split_names)
    from perception.eval.errors import classify_detections

    dv, _ = classify_detections(gt_val, p_val, val_names, CAL_MIN)
    dt, _ = classify_detections(gt_test, p_test, test_names, CAL_MIN)
    dv["correct"], dt["correct"] = dv["type"] == "tp", dt["type"] == "tp"
    ha, hb = split_names(val_names, seed=42)
    A, Bh = dv[dv["image_name"].isin(set(ha))], dv[dv["image_name"].isin(set(hb))]
    a_h, b_h = fit_platt(A["score"], A["correct"])
    a, b = fit_platt(dv["score"], dv["correct"])
    T = fit_temperature(dv["score"], dv["correct"])
    cal = {
        "platt_a": a, "platt_b": b, "temperature_T": T,
        "val_half_b_ece_raw": ece(Bh["score"], Bh["correct"]),
        "val_half_b_ece_platt": ece(apply_platt(Bh["score"], a_h, b_h), Bh["correct"]),
        "test_ece_raw": ece(dt["score"], dt["correct"]),
        "test_ece_temperature": ece(apply_temperature(dt["score"], T), dt["correct"]),
        "test_ece_platt": ece(apply_platt(dt["score"], a, b), dt["correct"]),
        "test_detections": int(len(dt)),
    }
    per_class = {}
    for c in CLASSES:
        m = (dt["class"] == c).to_numpy()
        if m.sum() >= 50:
            per_class[c] = {"detections": int(m.sum()),
                            "ece_raw": ece(dt["score"][m], dt["correct"][m]),
                            "ece_platt": ece(apply_platt(dt["score"][m], a, b), dt["correct"][m])}
    fig = reliability_figure(reliability_bins(dt["score"], dt["correct"]),
                             reliability_bins(apply_platt(dt["score"], a, b), dt["correct"]),
                             f"{fig_title} (Platt a={a:.2f}, b={b:.2f}, fit on val)",
                             after_label="Platt")
    return cal, per_class, fig


def final_test_report(drive: str | Path, run: str, splits_path: str | Path,
                      manifest: str | Path, base_run: str = "b1", n_boot: int = N_BOOT,
                      n_jobs: int = -1, progress: bool = True, extra: dict | None = None,
                      name: str = "b2", handoff: str = HANDOFF, slices: bool = True) -> dict:
    """Test metrics of `run` vs `base_run` (paired bootstrap), slices, calibration; writes
    the files listed in the module docstring and returns the report dict. `name` names the
    report files; `slices=False` skips the per-slice bootstraps (the slow part)."""
    from perception.data.dataset import load_split_names
    from perception.eval.coco import load_eval_boxes
    from perception.eval.metrics import paired_bootstrap
    from perception.eval.predictions import load_predictions
    from perception.eval.slices import image_slices

    drive, manifest = Path(drive), Path(manifest)
    run_dir, out = drive / f"runs/{run}", drive / f"runs/{run}/test"
    out.mkdir(parents=True, exist_ok=True)
    for f in [drive / f"runs/{base_run}/preds_test.parquet", run_dir / "preds_test.parquet",
              run_dir / "preds_val.parquet"]:
        if not f.exists():
            raise FileNotFoundError(f)

    test_names = load_split_names(splits_path, "test")
    gt = load_eval_boxes(manifest, test_names)
    meta = pd.read_parquet(manifest / "images", columns=["image_name", "timeofday", "weather"])
    meta[["timeofday", "weather"]] = meta[["timeofday", "weather"]].astype(str)
    p_base = load_predictions(drive / f"runs/{base_run}/preds_test.parquet")
    p_new = load_predictions(run_dir / "preds_test.parquet")

    ci_path = out / f"ci_vs_{base_run}_test.csv"
    if ci_path.exists():
        ci = pd.read_csv(ci_path, index_col=0)
    else:
        ci = paired_bootstrap(gt, p_base, p_new, test_names, KEYS, n=n_boot, seed=42,
                              n_jobs=n_jobs, progress=progress)
        ci.to_csv(ci_path)

    sl_path = out / f"ci_slices_vs_{base_run}_test.csv"
    if not slices:
        ci_sl = pd.DataFrame()
    elif sl_path.exists():
        ci_sl = pd.read_csv(sl_path, index_col=0)
    else:
        sets = {"occluded": (test_names, ~gt["occluded"])}
        sets.update({s: (ns, None) for s, ns in image_slices(meta, test_names).items() if ns})
        rows = {}
        for s, (ns, ign) in sets.items():
            r = paired_bootstrap(gt, p_base, p_new, ns, ["mAP"], n=n_boot, seed=42, ignore=ign,
                                 n_jobs=n_jobs).loc["mAP"]
            rows[s] = {"images": len(ns), **r.to_dict()}
        ci_sl = pd.DataFrame(rows).T
        ci_sl.to_csv(sl_path)

    val_names = load_split_names(splits_path, "val")
    cal, per_class, fig = calibration_report(
        load_eval_boxes(manifest, val_names), load_predictions(run_dir / "preds_val.parquet"),
        val_names, gt, p_new, test_names, f"{name.upper()} ({run}) reliability on test")
    fig.savefig(out / "reliability_test.png", dpi=150)

    val_row = pd.read_csv(run_dir / "slices_val.csv", index_col=0).loc["all"]
    report = {
        "run": run, "base_run": base_run, "test_images": len(test_names),
        "bootstrap": {"n": n_boot, "seed": 42, "min_score": 0.0, "pair": f"{base_run} vs {run}"},
        "val_mAP": _r4(val_row["mAP"]),
        "test_overall_ci": {k: {c: _r4(v) for c, v in row.items()} for k, row in ci.iterrows()},
        "test_slices_mAP_ci": {k: {c: _r4(v) for c, v in row.items()}
                               for k, row in ci_sl.iterrows()},
        "calibration": {**{k: _r4(v) if isinstance(v, float) else v for k, v in cal.items()},
                        "min_score": CAL_MIN, "bins": 10, "iou": 0.5,
                        "per_class_test": {c: {k: _r4(v) for k, v in d.items()}
                                           for c, d in per_class.items()}},
        **(extra or {}),
    }
    (out / f"{name}_test_report.json").write_text(json.dumps(report, indent=2) + "\n")
    hand = drive / handoff
    (hand / "figures").mkdir(parents=True, exist_ok=True)
    shutil.copy(out / f"{name}_test_report.json", hand / f"{name}_test_report.json")
    shutil.copy(out / "reliability_test.png", hand / f"figures/{name}_test_reliability.png")
    return report


def headline(report: dict, base: str = "B1", new: str = "B2") -> list[str]:
    """Short lines for the log: `new` vs `base` on test, and calibration."""
    o, c = report["test_overall_ci"], report["calibration"]
    lines = []
    for k in ["mAP", "mAP_small", "mAP75"]:
        r = o[k]
        lines.append(f"test {k}: {base} {r['a']:.4f} -> {new} {r['b']:.4f} [{r['b_ci_low']:.4f}, "
                     f"{r['b_ci_high']:.4f}]; Δ {r['delta']:+.4f} "
                     f"[{r['delta_ci_low']:+.4f}, {r['delta_ci_high']:+.4f}]")
    lines.append(f"test ECE: raw {c['test_ece_raw']:.4f} -> Platt {c['test_ece_platt']:.4f} "
                 f"(a={c['platt_a']:.3f}, b={c['platt_b']:.3f})")
    return lines
