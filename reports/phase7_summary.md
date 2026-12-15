# Phase 7 summary: Airflow pipeline + promotion gate

Date: 2026-12-15. Numbers come from `reports/gate_v2.json` (real run, D1 seed 44), `reports/phase7_evaluate_s44.json`
(evaluate step) and `reports/gate_dryrun_s43.json` (dry run). Agreed choices are in `DECISIONS.md`
("Phase 7 ...", "Airflow platform", "Promotion gate rule", "Gate rule change" rows).
Scope (DECISIONS "Final scope"): plan doc week 8 only. This is the last build phase.

## 1. What was built

| Step | What | Where |
|---|---|---|
| 1 | Promotion gate: candidate vs `production` on val (2,500) + hard-case set (3,157); decision JSON; MLflow tags; alias moves (`production` / `candidate` / `previous` for rollback) | `src/perception/registry/gate.py`, `configs/gate.yaml`, `tests/test_gate.py` |
| 2 | Airflow 3.4.1 on Modal (CPU container, no laptop install); metadata db on Neon (`airflow`); UI as a Modal URL with login (user `admin`) | `modal_app/pipeline_airflow.py`, `airflow_dags/perception_smoke.py` |
| 3 | DAG `perception_pipeline`: sync_in → validate → train → evaluate → register → gate → sync_out. Each task calls a Modal function (L4 train, T4 evaluate, CPU gate) and skips finished work on a re-run | `airflow_dags/perception_pipeline.py`, `src/perception/pipeline/` |
| 4 | One end-to-end run: D1 recipe, seed 44 → registry `perception-d1` v2 → gate **reject** (correct) | this file |

Commands (from the repo root, `modal-env` venv): `modal run --detach modal_app/pipeline_airflow.py --step pipeline --seed 44`;
`--step dryrun` (no Airflow, no training, registry untouched); `--step status` (registry versions + DAG runs); `--step ui`.

## 2. Gate rule (DECISIONS "Promotion gate rule" + "Gate rule change")

Promote only if every check passes:

| Check | Rule |
|---|---|
| map_noninferior | val mAP Δ (cand − prod), paired bootstrap CI low ≥ −0.005 |
| slice_* (day, night, rainy, small, occluded, hard_cases) | fails only if the drop is > 0.02 **and** the slice's bootstrap CI excludes 0 |
| depth_delta1 | depth δ<1.25 vs teacher drops ≤ 0.01 |
| golden | CPU ONNX matches its own PyTorch outputs on 10 golden frames + serving engine runs the clip |
| better | mAP clearly better (CI low > 0 **and** Δ ≥ 0.010 = 2 × D1 seed std) **or** server p50 ≥ 10% lower (same T4, interleaved) |

The two "Gate rule change" fixes came from the dry run (section 4).

## 3. End-to-end run (step 4): D1 seed 44

DAG run `manual__2026-12-15T02:02:21`: all 7 tasks succeeded; 4 h 34 min wall clock (train on L4, evaluate 26 min on T4).

| | Production (v1, D1 s42) | Candidate (v2, D1 s44) | Check |
|---|---|---|---|
| val mAP | 0.3568 | 0.3594 | Δ +0.0026, CI [−0.0039, +0.0092] → non-inferior ✓, not clearly better |
| day / night | 0.3798 / 0.2976 | 0.3864 / 0.2950 | ✓ (CIs include 0) |
| rainy (183 imgs) | 0.3698 | 0.3601 | ✓ (−0.0097, CI [−0.029, +0.007]) |
| small / occluded | 0.1380 / 0.2847 | 0.1430 / 0.2872 | ✓ |
| hard-case set | 0.3414 | 0.3414 | ✓ |
| depth δ<1.25 | 0.9421 | 0.9428 | ✓ |
| golden | passes (CI, commit b0c0994) | 512/512 boxes match | ✓ |
| server p50 / p95 (T4) | 69.1 / 70.5 ms | 69.1 / 70.6 ms | not faster |
| Platt (val) | a 0.951, b −1.474 | a 0.941, b −1.434 (ECE 0.142 → 0.005) | |

**Decision: reject** ("better" fails: same recipe, new seed, within noise). This is the expected outcome for a
retrain with no change: the gate keeps `production` on v1. Registry after the run:

| Version | Alias | Gate tags |
|---|---|---|
| v1 (D1 s42) | `production` | (promoted in Phase 6) |
| v2 (D1 s44) | `candidate` | `gate=reject`, reason, time, report path |

v2's model card records the commit as `f7e8a25…-dirty` (Phase 7 code was not committed yet when the run started).

## 4. Dry run (step 3): D1 seed 43 as stand-in candidate

Ran sync_in → validate → evaluate → gate without Airflow or training (registry untouched). It found two
pipeline bugs (validate read extra columns; the hard-case set includes 104 test images by design) and two gate
weaknesses:

1. s43 counted as "clearly better" (Δ +0.0072, CI low +0.0005) from seed luck alone: the image bootstrap ignores
   seed noise → "clearly better" now also needs Δ ≥ 2 × seed std.
2. It was rejected on the rainy slice (183 images, −0.044) that was noise → slices now fail only when the drop is
   also real by its CI.

## 5. Incidents

| What | Effect | Handling |
|---|---|---|
| The `run_dag` container (CPU) was restarted by Modal at 18:02 PT, 6 min into training | Modal re-ran the input: a second DAG run started; the first run's train call was cancelled at epoch 0 (17%) | ~8 L4 minutes lost. The orphan DAG run was marked failed afterwards (`--step status --fail-stale`). Every task skips finished work, so a restart is cheap |

## 6. What it costs when idle

Nothing is deployed: Airflow and the UI exist only while `modal run` runs. Idle cost = Modal Volume storage
(within the free 1 TiB) + Neon free tier.

## 7. Not done (out of scope)

- Promote path was exercised only in tests (`tests/test_gate.py`), not live: no candidate in this phase was better.
- Possible hardening: make the `run_dag` container non-preemptible; a scheduled (cron) DAG trigger.
