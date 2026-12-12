"""Phase 3: summary of one ablation vs B1 (sections 6-7 of notebooks/11_ablation.ipynb).

Shared by the Colab notebook and the Modal launcher (`modal_app/ablation.py`), so both write the
same files to the same Drive folders:

    experiments/results.csv                       B1 rows + this change's rows (upsert by run)
    runs/<experiment>_s42/ci_vs_b1_val.csv        paired bootstrap, B1 s42 vs change s42
    handoff/phase3/<experiment>/                  results.csv, <experiment>_report.csv,
                                                  <experiment>_summary.json

Rule: experiments/protocol.md (gain = mean Δ > 2 × B1 seed std AND CI above 0).

Phase 4 (D1 depth head) reuses this with B2 as the baseline: `baseline=B2`, which reads the
a1_size runs, names the CI file `ci_vs_b2_val.csv` and writes to `handoff/phase4/<experiment>/`.
"""

from __future__ import annotations

import datetime
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from perception.eval.ablation import METRIC_KEYS, ablation_report, result_row, upsert_results

B1_RUNS = [("b1", 42), ("b1_s43", 43), ("b1_s44", 44)]
B2_RUNS = [("a1_size_s42", 42), ("a1_size_s43", 43), ("a1_size_s44", 44)]


@dataclass(frozen=True)
class Baseline:
    """Runs to compare against, their `change` value in results.csv, a short label, and the
    handoff folder (phase)."""
    runs: tuple[tuple[str, int], ...]
    change: str
    label: str
    phase: str

    @property
    def run_s42(self) -> str:
        return next(r for r, s in self.runs if s == 42)


B1 = Baseline(tuple(B1_RUNS), "none", "b1", "phase3")
B2 = Baseline(tuple(B2_RUNS), "input_1280x720", "b2", "phase4")
# Target metric per ablation (protocol.md rule 4); overall mAP is always reported too.
TARGETS = {"a1_size": ["val_mAP_small"], "a2_rfs": ["AP50_rider", "AP50_motor"],
           "a3_giou": ["val_mAP75"], "d1_depth": []}   # D1: overall mAP must not drop
REPORT_METRICS = ["val_mAP", "val_mAP50", "val_mAP75", "val_mAP_small",
                  *[m for m in METRIC_KEYS if m.startswith("AP50_")]]
N_BOOT = 200


def run_names(experiment: str, seeds: list[int]) -> dict[int, str]:
    return {s: f"{experiment}_s{s}" for s in seeds}


def missing_runs(drive: Path, experiment: str, seeds: list[int],
                 baseline: Baseline = B1) -> list[str]:
    """Runs (baseline and this change) without a slices_val.csv yet."""
    runs = [r for r, _ in baseline.runs] + list(run_names(experiment, seeds).values())
    return [r for r in runs if not (Path(drive) / f"runs/{r}/slices_val.csv").exists()]


def _r4(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, str) or x is None:
        return x
    return None if pd.isna(x) else round(float(x), 4)


def summarize_ablation(
    drive: str | Path,
    experiment: str,
    change: str,
    seeds: list[int],
    splits_path: str | Path,
    manifest: str | Path,
    client=None,
    repo_results: str | Path = "experiments/results.csv",
    n_boot: int = N_BOOT,
    n_jobs: int = -1,
    progress: bool = True,
    extra: dict | None = None,
    baseline: Baseline = B1,
) -> tuple[pd.DataFrame, dict]:
    """Write results.csv, the bootstrap CI, the verdict table and the handoff files.

    `client` is an mlflow.MlflowClient (None = no MLflow reads/writes). `extra` is merged
    into the summary JSON (e.g. platform info). Returns (report table, summary dict).
    """
    from perception.data.dataset import load_split_names
    from perception.eval.coco import load_eval_boxes
    from perception.eval.metrics import paired_bootstrap
    from perception.eval.predictions import load_predictions
    from perception.train.tracking import saved_run_id

    drive = Path(drive)
    runs = run_names(experiment, seeds)
    missing = missing_runs(drive, experiment, seeds, baseline)
    if missing:
        raise RuntimeError(f"not finished yet: {missing}")

    def info(rid):
        if client is None or not rid:
            return {}, None
        run = client.get_run(rid)
        i = run.info
        hours = round((i.end_time - i.start_time) / 3.6e6, 2) if i.end_time else None
        return run.data.tags, hours

    # 1. results.csv (baseline rows rebuilt from their slice files, so new columns get filled too)
    today = datetime.date.today().isoformat()
    rows, hours = [], {}
    for run, ch, seed in [*[(r, baseline.change, s) for r, s in baseline.runs],
                          *[(runs[s], change, s) for s in seeds]]:
        s = pd.read_csv(drive / f"runs/{run}/slices_val.csv", index_col=0).loc["all"]
        rid = saved_run_id(drive / f"runs/{run}")
        tags, h = info(rid)
        rows.append(result_row(run, ch, seed, s, tags.get("gpu", "see MLflow"), rid, today))
        if ch != baseline.change:
            hours[run] = h
    res_path = drive / "experiments/results.csv"
    base = pd.read_csv(res_path) if res_path.exists() else pd.read_csv(repo_results)
    results = upsert_results(base, rows)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(res_path, index=False, float_format="%.4f")

    # 2. Paired bootstrap on val: baseline seed 42 vs this change seed 42 (cached on Drive)
    ci_path = drive / f"runs/{runs[42]}/ci_vs_{baseline.label}_val.csv"
    if ci_path.exists():
        ci = pd.read_csv(ci_path, index_col=0)
    else:
        val_names = load_split_names(splits_path, "val")
        gt = load_eval_boxes(manifest, val_names)
        p_b1 = load_predictions(drive / f"runs/{baseline.run_s42}/preds_val.parquet")
        p_ch = load_predictions(drive / f"runs/{runs[42]}/preds_val.parquet")
        ci = paired_bootstrap(gt, p_b1, p_ch, val_names, [METRIC_KEYS[m] for m in REPORT_METRICS],
                              n=n_boot, seed=42, n_jobs=n_jobs, progress=progress)
        ci.to_csv(ci_path)

    # 3. Verdict table
    targets = TARGETS.get(experiment, [])
    report = ablation_report(results, change, ci, REPORT_METRICS, baseline=baseline.change,
                             base_label=baseline.label)
    report.insert(0, "target", [m in targets or m == "val_mAP" for m in report.index])

    # 4. Handoff + MLflow
    handoff = drive / f"handoff/{baseline.phase}/{experiment}"
    handoff.mkdir(parents=True, exist_ok=True)
    report.to_csv(handoff / f"{experiment}_report.csv", float_format="%.4f")
    shutil.copy(res_path, handoff / "results.csv")
    summary = {
        "experiment": experiment, "change": change, "seeds": list(seeds), "targets": targets,
        "baseline": baseline.label,
        "bootstrap": {"n": n_boot, "seed": 42, "min_score": 0.0,
                      "pair": f"{baseline.run_s42} vs {runs[42]}"},
        "train_hours": hours, **(extra or {}),
        "report": {m: {k: _r4(v) for k, v in row.items()} for m, row in report.iterrows()},
    }
    (handoff / f"{experiment}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if client is not None:
        for s in seeds:
            rid = saved_run_id(drive / f"runs/{runs[s]}")
            if not rid:
                continue
            for m in [*targets, "val_mAP"]:
                client.set_tag(rid, f"verdict/{m}", report.loc[m, "verdict"])
            if s == 42:
                client.log_artifact(rid, str(ci_path))
                client.log_artifact(rid, str(handoff / f"{experiment}_report.csv"))
    return report, summary


def verdict_lines(report: pd.DataFrame, experiment: str) -> list[str]:
    out = []
    for m in [*TARGETS.get(experiment, []), "val_mAP"]:
        r = report.loc[m]
        out.append(f"{m}: Δ {r['delta_mean']:+.4f} (bar {r['bar']:.4f}), "
                   f"CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] -> {r['verdict']}")
    return out
