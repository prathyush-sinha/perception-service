# Ablation protocol

Every model change in Phase 3 is tested the same way, so its effect can be told apart from noise.
Agreed in Phase 2, step 7 (see `DECISIONS.md`).

## Fixed for every run

| What | Value |
|---|---|
| Data | `data/splits/splits.parquet` from the DVC stage `make_splits` (hash in `dvc.lock`); train 15,020 / val 2,500 |
| Budget | `configs/experiment/b1.yaml`: 6 epochs, lr 0.01 ×0.1 at epochs 4 and 5, batch 8, fp16 AMP, 960×540, horizontal flip |
| Baseline | B1 (same recipe, no change), seeds 42, 43, 44 |
| Evaluation | val only, with `perception.eval` (pycocotools, native 1280×720, 100 detections/image, no score cut-off); best checkpoint by val mAP |
| Test set | not used for ablations; touched once per phase, for the final model only |

## Rules

1. **One change at a time.** A run differs from B1 in exactly one config group or code path, named in its
   `experiment/<name>.yaml` and in the MLflow tag `change`.
2. **Seeds:** each change runs with seeds 42 and 43 (`seed=42`, `seed=43`); B1 has 42, 43, 44.
3. **Same GPU type is not required** (it changes speed, not results), but record it.
4. **A change is a real gain** only if both hold:
   - mean Δ val mAP over its seeds (vs B1's mean) **> 2 × B1's seed std**, and
   - the paired bootstrap 95% CI of Δ val mAP (seed 42 vs B1 seed 42, 200 resamples, no score cut-off)
     **excludes 0**.
   For a targeted change (e.g. rare classes), apply the same rule to its target metric (e.g. rider AP50),
   and also report overall mAP so a gain on one class can't hide a loss elsewhere.
5. **Report everything,** including changes that don't help.

B1 seed std (val mAP): **filled in from `experiments/results.csv` after the step 7 seed runs.**

## Results table

`experiments/results.csv`, one row per run:

| Column | Meaning |
|---|---|
| `run` | MLflow run name, e.g. `b1_s43`, `focal_s42` |
| `change` | `none` for B1, else the change's name |
| `seed` | 42 / 43 / 44 |
| `val_mAP`, `val_mAP50`, `val_mAP_small`, `AP50_<class>` | from the run's `slices_val.csv`, row `all` |
| `gpu`, `mlflow_run_id`, `date` | provenance |

Summaries (mean ± std per change, Δ vs B1, the rule above) are computed from this file, never typed by hand.
