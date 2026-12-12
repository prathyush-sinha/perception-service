"""Phase 3 step 6: small Ray Tune demo sweep (DECISIONS.md "Ray Tune demo").

Trends only, not a model result: 1 seed, 2 epochs, 960x540, 3,000 train / 1,000 val images
(configs/experiment/tune_demo.yaml). Searches lr and weight decay; trial 1 is the current
default (lr 0.01, wd 1e-4) so the others are compared on the same budget.

    python -m perception.train.tune_demo --num-samples 8 [hydra overrides ...]

Each trial calls perception.train.run.train() in-process (same code as every run) and writes
${paths.runs}/tune_demo_<lr>_<wd>/. A finished trial (slices_val.csv exists) is not re-trained,
so re-running the sweep after a crash only does the missing trials (the search is seeded).
Outputs: ${paths.drive}/handoff/phase3/tune_demo/{tune_demo_results.csv,tune_demo_summary.json}.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

EXPERIMENT = "tune_demo"
DEFAULT_POINT = {"lr": 0.01, "weight_decay": 1.0e-4}
SEARCH = {"lr": (0.003, 0.03), "weight_decay": (1.0e-5, 1.0e-3)}
NOTE = ("Trends only: 1 seed, 2 epochs, 960x540, 3,000 train / 1,000 val images; "
        "not comparable to the 6-epoch ablations")


def trial_name(lr: float, weight_decay: float) -> str:
    return f"{EXPERIMENT}_lr{lr:.4g}_wd{weight_decay:.2g}"


def compose_trial_cfg(params: dict, overrides: list[str]):
    from hydra import compose, initialize_config_dir

    from perception.train.run import CONFIG_DIR

    name = trial_name(params["lr"], params["weight_decay"])
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        return compose("train", overrides=[
            f"experiment={EXPERIMENT}", *overrides, f"run_name={name}",
            f"train.lr={params['lr']}", f"train.weight_decay={params['weight_decay']}"])


def run_trial(params: dict, overrides: list[str]) -> dict:
    """Train one trial (or read a finished one). Returns metrics for the results table."""
    from perception.train.run import train

    cfg = compose_trial_cfg(params, overrides)
    run_dir = Path(cfg.paths.run_dir)
    t0 = time.time()
    if not (run_dir / "slices_val.csv").exists():
        train(cfg)
    row = pd.read_csv(run_dir / "slices_val.csv", index_col=0).loc["all"]
    return {"trial": cfg.run_name, "lr": params["lr"], "weight_decay": params["weight_decay"],
            "val_mAP": float(row["mAP"]), "val_mAP50": float(row["mAP50"]),
            "val_mAP_small": float(row["mAP_small"]),
            "minutes": round((time.time() - t0) / 60, 1)}


def _trainable(config: dict, overrides: list[str]) -> None:
    from ray import tune

    tune.report(run_trial({"lr": config["lr"], "weight_decay": config["weight_decay"]},
                          overrides))


def run_sweep(num_samples: int, overrides: list[str], storage: str | Path, seed: int = 42,
              gpus: float | None = None, cpus: int = 4) -> pd.DataFrame:
    """Ray Tune random search, one trial at a time; returns the results table."""
    import ray
    from ray import tune
    from ray.tune.search.basic_variant import BasicVariantGenerator

    os.environ.setdefault("RAY_CHDIR_TO_TRIAL_DIR", "0")  # keep relative repo paths working
    if gpus is None:
        import torch

        gpus = 1 if torch.cuda.is_available() else 0
    if not ray.is_initialized():
        ray.init(include_dashboard=False, num_gpus=int(gpus > 0), num_cpus=max(cpus, 1),
                 log_to_driver=True, runtime_env={"env_vars": {"RAY_CHDIR_TO_TRIAL_DIR": "0"}})
    trainable = tune.with_resources(tune.with_parameters(_trainable, overrides=overrides),
                                    {"cpu": cpus, "gpu": gpus})
    tuner = tune.Tuner(
        trainable,
        param_space={k: tune.loguniform(lo, hi) for k, (lo, hi) in SEARCH.items()},
        tune_config=tune.TuneConfig(
            metric="val_mAP", mode="max", num_samples=num_samples, max_concurrent_trials=1,
            search_alg=BasicVariantGenerator(points_to_evaluate=[DEFAULT_POINT],
                                             random_state=seed)),
        run_config=tune.RunConfig(name=EXPERIMENT, storage_path=str(Path(storage).resolve())),
    )
    grid = tuner.fit()
    errors = [r.error for r in grid if r.error]
    if errors:
        raise RuntimeError(f"{len(errors)} trial(s) failed; first: {errors[0]}")
    cols = ["trial", "lr", "weight_decay", "val_mAP", "val_mAP50", "val_mAP_small", "minutes"]
    return pd.DataFrame([{c: r.metrics[c] for c in cols} for r in grid]).sort_values(
        "val_mAP", ascending=False).reset_index(drop=True)


def summarize(results: pd.DataFrame, out_dir: str | Path, extra: dict | None = None) -> dict:
    """Write the results table + summary JSON (best vs default trial)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "tune_demo_results.csv", index=False, float_format="%.4g")
    is_default = (results["lr"].sub(DEFAULT_POINT["lr"]).abs() < 1e-12) & \
        (results["weight_decay"].sub(DEFAULT_POINT["weight_decay"]).abs() < 1e-15)
    best = results.loc[results["val_mAP"].idxmax()]
    default = results[is_default].iloc[0] if is_default.any() else None
    summary = {
        "experiment": EXPERIMENT, "note": NOTE, "trials": int(len(results)),
        "search": {k: list(v) for k, v in SEARCH.items()}, "default": DEFAULT_POINT,
        "best": {k: (float(best[k]) if k != "trial" else best[k])
                 for k in ["trial", "lr", "weight_decay", "val_mAP"]},
        "default_val_mAP": None if default is None else float(default["val_mAP"]),
        "best_minus_default": None if default is None
        else round(float(best["val_mAP"] - default["val_mAP"]), 4),
        "val_mAP_range": [float(results["val_mAP"].min()), float(results["val_mAP"].max())],
        **(extra or {}),
    }
    (out / "tune_demo_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("overrides", nargs="*", help="Hydra overrides for every trial")
    a = ap.parse_args(argv)
    cfg = compose_trial_cfg(DEFAULT_POINT, a.overrides)
    drive = Path(cfg.paths.drive)
    # Ray workers may not start in this folder: pass the repo-relative data paths absolute.
    overrides = [*a.overrides, f"paths.splits={Path(cfg.paths.splits).resolve()}",
                 f"paths.hard_cases={Path(cfg.paths.hard_cases).resolve()}"]
    results = run_sweep(a.num_samples, overrides, drive / "ray_results", a.seed, cpus=a.cpus)
    summary = summarize(results, drive / f"handoff/phase3/{EXPERIMENT}")
    print(results.to_string(index=False, float_format="{:.4g}".format))
    print(json.dumps({k: summary[k] for k in ["best", "default_val_mAP", "best_minus_default"]}))


if __name__ == "__main__":
    main()
