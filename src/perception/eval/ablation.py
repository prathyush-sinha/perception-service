"""Phase 3 ablation bookkeeping (experiments/protocol.md).

One row per training run goes into `experiments/results.csv`. From that file:
    seed_summary()   mean ± std per change and metric
    ablation_report() Δ vs B1, the 2 × std bar, the paired bootstrap CI and a verdict
Numbers are computed from the file, never typed by hand (protocol.md "Results table").
"""

from __future__ import annotations

import pandas as pd

from perception.data.classes import CLASSES

BASELINE = "none"  # `change` value of the B1 runs
# results.csv column -> metric key in slices_val.csv / paired_bootstrap
METRIC_KEYS: dict[str, str] = {
    "val_mAP": "mAP", "val_mAP50": "mAP50", "val_mAP75": "mAP75", "val_mAP_small": "mAP_small",
    **{f"AP50_{c}": f"AP50_{c}" for c in CLASSES},
}
RESULT_COLS = ["run", "change", "seed", *METRIC_KEYS, "gpu", "mlflow_run_id", "date"]


def result_row(run: str, change: str, seed: int, slices_all: pd.Series, gpu: str,
               run_id: str | None, date: str) -> dict:
    """A results.csv row from the `all` row of a run's slices_val.csv."""
    return {"run": run, "change": change, "seed": int(seed),
            **{col: float(slices_all[key]) for col, key in METRIC_KEYS.items()},
            "gpu": gpu, "mlflow_run_id": run_id, "date": date}


def upsert_results(results: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    """Add rows, replacing any row with the same `run` (so re-running a notebook is safe).
    Columns missing in old rows (e.g. a newly added metric) stay NaN."""
    new = pd.DataFrame(rows)
    keep = results[~results["run"].isin(set(new["run"]))] if len(results) else results
    out = pd.concat([keep, new], ignore_index=True) if len(keep) else new
    cols = [c for c in RESULT_COLS if c in out.columns] + \
           [c for c in out.columns if c not in RESULT_COLS]
    return out[cols].sort_values(["change", "seed"], key=_baseline_first).reset_index(drop=True)


def _baseline_first(col: pd.Series) -> pd.Series:
    return col.map(lambda v: "" if v == BASELINE else v) if col.name == "change" else col


def seed_summary(results: pd.DataFrame, metrics: list[str] | None = None) -> pd.DataFrame:
    """Rows (change, metric): n seeds, mean, std (sample std, ddof = 1)."""
    metrics = metrics or [m for m in METRIC_KEYS if m in results.columns]
    long = results.melt(id_vars=["change"], value_vars=metrics, var_name="metric")
    g = long.groupby(["change", "metric"], sort=False)["value"]
    return pd.DataFrame({"n": g.count(), "mean": g.mean(), "std": g.std(ddof=1)})


def verdict(delta_mean: float, bar: float, ci_low: float, ci_high: float) -> str:
    """protocol.md rule 4: a real gain needs mean Δ > bar AND a CI above 0 (a loss: mirror)."""
    if delta_mean > bar and ci_low > 0:
        return "gain"
    if delta_mean < -bar and ci_high < 0:
        return "loss"
    return "no clear effect"


def ablation_report(results: pd.DataFrame, change: str, ci: pd.DataFrame,
                    metrics: list[str], baseline: str = BASELINE,
                    base_label: str = "b1") -> pd.DataFrame:
    """One row per metric for `change` vs the baseline (default B1, `change` "none").

    `ci` is paired_bootstrap(..., dets_a=baseline seed 42, dets_b=change seed 42) indexed by
    metric key (e.g. "mAP", "AP50_rider"). bar = 2 × baseline seed std. Phase 4 (D1) uses
    baseline="input_1280x720" (B2 = the a1_size runs), base_label="b2".
    """
    s = seed_summary(results, metrics)
    rows = {}
    for m in metrics:
        base, ch = s.loc[(baseline, m)], s.loc[(change, m)]
        bar = 2 * base["std"]
        delta = ch["mean"] - base["mean"]
        c = ci.loc[METRIC_KEYS[m]]
        rows[m] = {
            f"{base_label}_mean": base["mean"], f"{base_label}_std": base["std"], "bar": bar,
            "mean": ch["mean"], "std": ch["std"], "seeds": int(ch["n"]), "delta_mean": delta,
            "delta_s42": c["delta"], "ci_low": c["delta_ci_low"], "ci_high": c["delta_ci_high"],
            "verdict": verdict(delta, bar, c["delta_ci_low"], c["delta_ci_high"]),
        }
    return pd.DataFrame(rows).T.infer_objects()  # numeric columns back to float
