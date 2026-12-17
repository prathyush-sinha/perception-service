# perception-service: final report

Date: 2026-12-15. This report pulls together Phases 1–7. Every number comes from a file in `reports/` or from a
dated row in `DECISIONS.md`; the phase summaries hold the details and the CIs not repeated here.

## 1. Problem and outcome

**Goal:** driving-scene perception on BDD100K dashcam video. For every car, truck, bus, person, rider, bicycle and
motorcycle in a frame, return a box, a class, a calibrated confidence, a track id and a distance in metres, as a
GPU web service with an MLOps loop around it.

**Outcome:** one network (Faster R-CNN v2, ResNet-50 FPN, 1280×720, plus a distilled depth head) behind a FastAPI
service on a Modal T4, registered in MLflow as `perception-d1` v1 @ `production` (= D1 seed 42 + Platt scaling),
with CI, a golden-clip regression gate, and an Airflow retrain pipeline that ends in a promotion gate.

## 2. Results (held-out test set, 2,480 images, unless noted)

| Area | Result | Baseline |
|---|---|---|
| Detection mAP | **0.359** (D1); CI [0.343, 0.374] | COCO weights, no training: 0.251; first fine-tune B1: 0.337 |
| Small objects mAP | 0.145 | B1 0.115 |
| Calibration (ECE) | **0.005** after Platt scaling | 0.156 raw; temperature scaling did not help |
| Distance vs teacher, δ<1.25 | **0.945** (night 0.930) | separate Depth Anything V2 Small: 0.751 (night 0.471) |
| Tracking (150 BDD MOT val videos) | HOTA **0.514**, IDF1 0.590 | IoU-only tracker: 0.502 / 0.569 (Δ +0.012 [+0.009, +0.015]) |
| Model speed (T4) | TensorRT fp16 trunk + PyTorch fp16 heads: **56.6 ms**; 14.9 FPS end to end | PyTorch fp32: 172 ms |
| Service (Modal T4) | server p50 **63.7 ms**; ~14 frames/s = 2 live 5 FPS cameras per GPU; 0 errors under load | – |
| Retrain pipeline | Airflow DAG validate → train → evaluate → register → gate ran end to end (4 h 34 min); same-recipe retrain correctly **rejected** | – |

## 3. Method by phase

| Phase | What was done | What won / what we learned |
|---|---|---|
| 1 Data | PySpark manifest (Parquet) on Colab; Neon Postgres + slice queries; Pandera checks; DVC splits train 15,020 / val 2,500 / test 2,480 + 3,157 eval-only hard cases | Data checks pass (0 bad boxes); rare classes are thin (rider 0.35%, motor 0.23%) |
| 2 Baseline + rigor | B0 (COCO weights), B1 fine-tune (6 epochs), eval harness per class / slice / hard-case tag, calibration, error types, seed protocol | B1 +0.086 mAP over B0; confident false positives mostly localisation (52%) and background (33%); B1 seed std 0.0014 |
| 3 Ablations | A1 native 1280×720, A2 repeat-factor sampling, A3 GIoU box loss, Ray Tune demo | Only A1 is a gain (+0.019 mAP, +0.031 mAP_small on val); A2 / A3 no clear effect; defaults best in tuning |
| 4 Distance | Depth Anything V2 Large as teacher → pseudo-labels on 23k images → dense head on the FPN, joint training (D1) | Depth head costs no detection accuracy, adds ~9–11 ms, beats a separate Small model, above all at night |
| 5 Tracking + speed | Own per-class ByteTrack + TrackEval, ONNX export (exact parity), fp16 / INT8 / TensorRT builds | ByteTrack beats IoU-only; full-graph TensorRT fails on this model, so trunk-only TensorRT; INT8 on CPU still too slow for live video |
| 6 Serving | FastAPI (`/predict`, WS `/stream`), MLflow registry with lineage, CPU + GPU Docker images, Modal T4 endpoint, Locust, GitHub Actions CI/CD + golden gate | The model is the throughput limit, not the API; heads are ~55% of model time |
| 7 Pipeline + gate | Promotion gate (candidate vs `production` on val + hard cases), Airflow 3.4.1 on Modal, DAG with resumable steps, dry run, one real run | Dry run exposed two gate flaws (seed luck, noisy small slices), fixed before the real run |

## 4. Evaluation rigor

- **Fixed splits** versioned with DVC; the hard-case set is eval-only.
- **Test set used once per phase** (B1, B2, D1); every choice before that used val only.
- **Paired bootstrap CIs** (200 image resamples) on every comparison; slices and classes reported with their CIs.
- **Seeds:** a change is a gain only if mean Δ > 2 × seed std **and** the CI excludes 0 (`experiments/protocol.md`).
  Ablations that failed are kept in the tables.
- **Val vs test** agree within 0.004 mAP for B1, B2 and D1, so there is no sign of overfitting to val.
- **Calibration** is re-fit (Platt) whenever the model changes, and checked on test.

## 5. MLOps

| Piece | How |
|---|---|
| Experiment tracking | MLflow on Neon Postgres; tags `change`, `seed`, `gpu`; artifacts on Drive |
| Registry | `perception-d1`; aliases `production` / `candidate` / `previous` (rollback); model card with git commit, DVC md5s, Platt fit, tracker settings; sha256 per file |
| CI/CD | GitHub Actions: ruff, pytest, golden-clip gate (CPU ONNX, 10 frames), CPU image to GHCR. The model comes from a private Modal Volume because the repo is public |
| Serving | GPU image on a Modal T4 web endpoint; TensorRT engine cache on a Volume; `Server-Timing` header splits model and network time |
| Retrain pipeline | Airflow 3.4.1 in a Modal CPU container (metadata on Neon); each task calls a Modal function (L4 train, T4 evaluate, CPU gate); every step skips finished work, so a restart is cheap |
| Promotion gate | Promote only if: mAP non-inferior (CI low ≥ −0.005); no gated slice drops > 0.02 with a CI that excludes 0; depth δ1 drop ≤ 0.01; golden passes; and mAP clearly better (CI low > 0 and Δ ≥ 2 × seed std) or ≥ 10% faster |

**Proof that the gate works:** retraining the same recipe with seed 44 gave val mAP 0.3594 vs 0.3568
(Δ +0.0026, CI [−0.0039, +0.0092]). Every safety check passed, but it was not better, so the gate rejected it and
`production` stayed on v1. Details in [`phase7_summary.md`](phase7_summary.md).

## 6. Limits

- **Distance is relative to a teacher.** BDD100K has no depth ground truth, so δ<1.25 measures agreement with
  Depth Anything V2 Large, not true metres. The teacher caps at 80 m (15% of cars).
- **Near objects (0–10 m) are the weak band:** D1 MAE 1.0 m vs Small 0.7 m (3% of test boxes).
- **Thin classes** (rider, motorcycle, bicycle) have wide CIs; tracking HOTA for them is only 0.23–0.35.
- **Night** is still ~0.06 mAP below day.
- **Speed:** 63.7 ms per frame misses the 40 ms target from the plan; the PyTorch heads are the bottleneck.
- **The promote path ran only in tests,** not live: no candidate in this project beat production.
- **Licence:** the depth head is distilled from a CC-BY-NC-4.0 model, so the trained model is non-commercial and the
  weights are not published.

## 7. Future work (out of scope by choice, plan doc weeks 9–12)

- Faster heads: fewer RPN proposals at test time, or a one-stage detector that TensorRT can compile whole.
- Metric depth check on a dataset with lidar (KITTI).
- Drift monitoring on live traffic, and a scheduled retrain that feeds the existing gate.
- Live promotion of a real improvement (for example a stronger backbone) through the gate.

## 8. Cost and infrastructure

| Resource | Use |
|---|---|
| Google Colab Pro | PySpark, training, depth labels, builds (T4 / L4) |
| Modal | Parallel training (L4), T4 service, Locust, Airflow pipeline; pay per second, nothing runs when idle |
| Neon | Postgres for the manifest, MLflow and Airflow metadata (free tier) |
| Google Drive | Data, checkpoints, DVC remote (private; archived after the project) |
| GitHub Actions / GHCR | CI and the CPU image |

Idle cost is about zero: nothing is deployed, and the Modal Volumes fit in the free 1 TiB.
