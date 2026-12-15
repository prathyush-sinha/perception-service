# CLAUDE.md

## Project
perception-service: driving-scene perception on BDD100K (detect, track and estimate the distance of cars, pedestrians and cyclists), built as an end-to-end ML Engineer + MLOps portfolio project.

## How we work (most important)
- We are project partners. Every decision is made together with the user.
- Read `DECISIONS.md` at the start of every session. It is the source of truth.
- The original "ML Perception Project Plan" document is guidance only. Nothing in it is final unless it is in `DECISIONS.md`.
- Propose first, then wait for an explicit OK before creating or editing files, running commands, or installing packages.
- Add a row to `DECISIONS.md` only after the user agrees to that decision.
- Do not commit or push. The user does git commits and pushes.
- Keep replies short. Prefer lists and tables over paragraphs.

## Environment
- Windows laptop, PowerShell, Python 3.11.9, virtual env in `.venv`. No local Linux, no NVIDIA GPU.
- PySpark jobs and GPU training run on Colab Pro (not Kaggle). Colab clones the public GitHub repo `perception-service`.
- Modal is the GPU option when Colab has no GPU (used for A1): `modal run --detach modal_app/ablation.py` from the repo root in the `modal-env` venv (Modal CLI). It uploads the laptop's code, syncs Drive <-> Modal Volume `perception-service-drive` with rclone (mounted at the Colab Drive path), trains seeds in parallel on L4, and writes the same Drive files as notebook 11. Secret `perception-service` (NEON_MLFLOW_URL, RCLONE_CONF, DRIVE_REMOTE) made by `modal_app/make_secret.py`; rclone uses Sally's own Google OAuth client ID. Setup: `modal_app/README.md`.
- PostgreSQL is hosted on Neon. Connection string lives in `.env` (`NEON_DATABASE_URL`), never committed.
- Data lives on Google Drive. Never commit data, model weights or secrets.

## Current status
- Phase 1 (data foundation), steps 1-6 done: repo skeleton; BDD100K zips in `MyDrive/perception-service/data/raw/`; Parquet manifest (`images`, `objects`) in `MyDrive/perception-service/data/manifest/`, built by `notebooks/01_build_manifest.ipynb` on Colab.
- Step 4: manifest loaded into Neon (`images`, `objects`, view `objects_clean`) by `notebooks/02_load_neon.ipynb`; slice queries in `sql/02_slice_queries.sql`.
- Step 5: Pandera checks in `src/perception/data/` (`schemas.py`, `checks.py`), run by `notebooks/03_validate_manifest.ipynb`; all 5 check groups pass on the real manifest (0 out-of-bounds boxes, 0 images without boxes; rare classes: rider 0.35%, motor 0.23%, train 0.01%). Note: `image_name` has no `.jpg` extension.
- Step 6: splits + hard-case set built by the DVC stage `make_splits` (`dvc.yaml`, `params.yaml`, code in `src/perception/data/`), run by `notebooks/04_make_splits.ipynb` on Colab; outputs `data/splits/splits.parquet` (train 15,020 / val 2,500 / test 2,480) and `data/hard_cases/hard_cases.parquet` (3,157 eval-only images); DVC remote `MyDrive/perception-service/dvc-store/`; metrics in `reports/step6_summary.json`.
- Phase 1 complete. Phase 2 (baseline + eval rigor) agreed 2026-12-08.
- Phase 2 step 1 done: `notebooks/05_prepare_images.ipynb` built `MyDrive/perception-service/data/images/images_subset.zip` (23,053 unique images; unzip to Colab disk each session); `BDDDetection` Dataset in `src/perception/data/dataset.py` (7 classes, 960×540). Thin val classes: rider 151 boxes, motor 109.
- Phase 2 step 2 done (code): eval harness in `src/perception/eval/` (pycocotools, native 1280×720, per class / slice / hard-case tag). 
- Phase 2 step 3 done: B0 (COCO Faster R-CNN v2, no training) via `notebooks/06_baseline_b0.ipynb`; val mAP 0.250 / mAP50 0.437 / small 0.070, night 0.184, rider 0 (87 of 151 riders called "person"); hard-case set 0.225; `reports/b0_summary.json`. 
- Phase 2 step 4 done: training pipeline (`src/perception/train/`, `configs/`, `notebooks/07_train.ipynb`); smoke run passed incl. resume; MLflow on Neon db `mlflow`. T4 speed 1.19 it/s at batch 8 (~26 min/epoch on full train + ~6 min val). 
- Phase 2 step 5 done: B1 fine-tune (`configs/experiment/b1.yaml`, `notebooks/08_b1.ipynb`); val mAP 0.340 / mAP50 0.596 / small 0.112, rider AP50 0.464, night 0.295; hard-case set 0.317; Drive `runs/b1/`, MLflow run `b1`, `reports/b1_summary.json`. B1 is the ablation baseline. 
- Phase 2 step 6 done: `notebooks/09_eval_rigor.ipynb`; B1 − B0 Δ mAP +0.090 [0.079, 0.104]; ECE 0.156 (temperature scaling doesn't help); confident FPs mostly loc (52%) and bg (33%); top cls errors / big misses mostly label noise; `reports/b1_eval_rigor.json`, `reports/figures/`. Next: step 7 (seeds, protocol, test eval).
- Phase 2 step 7 done: `notebooks/10_seeds_and_test.ipynb`; B1 seed std (val mAP) 0.0014, rule in `experiments/protocol.md`; test (used once) B1 0.337 [0.321, 0.354] vs B0 0.251; Platt calibration test ECE 0.156 → 0.006; `reports/b1_test_report.json`, `reports/phase2_summary.md`. Phase 2 complete.
- Phase 3 (ablations) agreed 2026-12-10.
- Phase 3 step 1 done: ablation runner (`configs/experiment/a1_size.yaml`, `change` key + MLflow tags `change`/`seed`/`gpu`, `src/perception/eval/ablation.py`, `src/perception/eval/ablation_summary.py` shared by notebook 11 and Modal, `notebooks/11_ablation.ipynb`, `modal_app/`).
- Phase 3 step 2 (A1) done 2026-12-11: native 1280×720 is a **gain**: val mAP_small 0.144 vs 0.114 (Δ +0.030 [0.020, 0.050]), mAP 0.359 vs 0.339 (Δ +0.021 [0.010, 0.028]); mAP75 / bus / rider / motor no clear effect; ~1.8× pixels (slower training); `reports/a1_size_report.csv`, `reports/a1_size_summary.json`, `experiments/results.csv`. B2 candidate.
- Phase 3 step 3 (A2) done 2026-12-11: RFS t = 0.2 has **no clear effect**: rider AP50 Δ +0.005 [−0.021, +0.040], motor Δ +0.015, mAP Δ −0.001; car/truck slightly down. `reports/a2_rfs_report.csv`, `reports/a2_rfs_summary.json`. 
- Phase 3 step 4 (A3) done 2026-12-11: GIoU (weight 10) in the ROI head has **no clear effect**: mAP75 Δ −0.000 [−0.007, +0.019], mAP Δ −0.002. `reports/a3_giou_report.csv`, `reports/a3_giou_summary.json`. 
- Phase 3 step 5 (B2) done 2026-12-12: B2 = A1 recipe (`a1_size_s42`); test mAP 0.355 [0.341, 0.373], Δ vs B1 +0.018 [0.010, 0.027]; Platt a=0.929, b=−1.414 (test ECE 0.005); `reports/phase3_summary.md`, `reports/b2_test_report.json`. Step 6 (Ray Tune demo) done 2026-12-12: defaults (lr 0.01, wd 1e-4) best of 8 trials; recipe unchanged. **Phase 3 DONE.**
- Phase 4 (depth head, Colab only) agreed 2026-12-12.
- Phase 4 step 1 done 2026-12-12: teacher check (`notebooks/13_depth_teacher.ipynb`); Large passes (pinhole rank corr 0.82, car median 51 m, 15% at 80 m cap); Small fails at night (δ<1.25 0.45); Large 179 ms/img on T4; `reports/teacher_check_summary.json`. 
- Phase 4 step 2 done 2026-12-12: pseudo-labels (`notebooks/14_depth_labels.ipynb`), 24 shards, 23,053 images, Drive `data/depth/large_320x180/`; `reports/depth_labels_summary.json`. 
- Phase 4 step 3 done 2026-12-12: depth head (`src/perception/models/depth_head.py`, `src/perception/depth/store.py`, `configs/experiment/d1_smoke.yaml` / `d1_depth.yaml`); smoke run `notebooks/15_depth_smoke.ipynb` passed 7/7, loss weight 1.0, head +9 ms. 
- Phase 4 step 4 done 2026-12-13: D1 (`notebooks/16_d1_depth.ipynb`) vs B2: val mAP 0.3604 vs 0.3579, no clear effect (passes); depth vs teacher AbsRel 0.10, δ<1.25 0.90. 
- Phase 4 step 5 done 2026-12-13: depth eval (`notebooks/17_depth_eval.ipynb`); vs Large on val GT boxes D1 δ<1.25 0.942 vs Small 0.749 (night 0.940 vs 0.491); weak 0–10 m; T4 p50 D1 73 ms vs detector + Small 97 ms. B2 checkpoints were deleted; D1 s42 is the model to keep. 
- Phase 4 step 6 done 2026-12-13: test once (`notebooks/18_d1_test.ipynb` + `scripts/d1_test_local.py` for the bootstrap on the 16-core laptop): D1 mAP 0.3587 vs B2 0.3554 (no clear effect); Platt a=0.951, b=−1.474 (test ECE 0.005); depth vs Large δ<1.25 0.945 (Small 0.751). **Phase 4 DONE** (`reports/phase4_summary.md`). Model to serve = D1 s42 + Platt. Next: plan the next phase (plan doc week 6: ByteTrack, ONNX, FP16/INT8).
- Phase 5 (tracking + ONNX, plan doc week 6) agreed 2026-12-13. Official tracking labels (BDD MOT 2020 `box_track_20`) are not on the portal; we use the MASA copy (DECISIONS "Tracking labels source"). ONNX steps 5–6 go first.
- Phase 5 step 1 done 2026-12-13: labels = MASA copy of BDD MOT 2020 val (`data/raw/mot/`), 200 videos, 39,973 frames; 10/10 checks; split 50 tune / 150 report; 0 videos in our train/val; `reports/mot_data_summary.json`.
- Phase 5 step 5 done 2026-12-13: ONNX parity passes (mAP 0.4151 both); fp32 T4 batch 1: PyTorch 181 ms, ORT 186 ms. Next: step 6 (fp16 / INT8 builds).
- Phase 5 steps 2-4, 6, 7 done 2026-12-14: detections cached (200 videos); ByteTrack vs IoU-only on 150 report videos HOTA 0.514 vs 0.502 (+0.012, clear), IDF1 0.590 vs 0.569; full-graph TensorRT failed, TensorRT trunk fp16 + PyTorch fp16 heads = build to serve (56.6 ms model, mAP −0.0007); CPU INT8 (CPU style) 1.4 s/frame, not viable for live video; end to end 14.9 FPS on a T4. **Phase 5 DONE** (`reports/phase5_summary.md`). Serving stack in DECISIONS "Phase 5 serving stack". Next: plan the next phase (plan doc week 7).
- Phase 6 (serving, plan doc week 7 + MLflow model registry) agreed 2026-12-14. Airflow and the promotion gate (week 8) = Phase 7.
- Phase 6 done 2026-12-14: FastAPI service, MLflow registry (`perception-d1` v1 @ `production`), Docker (CPU on GHCR, GPU on Modal), Modal T4 endpoint (server p50 63.7 ms), Locust (~14 frames/s = 2 live streams per T4), CI/CD with a golden-clip gate. The repo is public: never commit weights, data or secrets; CI gets the model from the Modal Volume. **Phase 6 DONE** (`reports/phase6_summary.md`). Next: plan Phase 7 (plan doc week 8: Airflow, promotion gate).
- Phase 7 (plan doc week 8: Airflow + promotion gate) agreed 2026-12-14. **Final build phase** (core scope only, weeks 9–12 out); after it: final report + README updates.
- Phase 7 done 2026-12-15: promotion gate (`src/perception/registry/gate.py`, `configs/gate.yaml`), Airflow 3.4.1 on Modal (`modal_app/pipeline_airflow.py`, DAG `airflow_dags/perception_pipeline.py`), dry run on D1 s43 led to 2 gate-rule fixes; end-to-end run D1 s44 → `perception-d1` v2 @ `candidate`, gate **reject** (mAP Δ +0.0026 within noise), `production` stays v1. **Phase 7 DONE** (`reports/phase7_summary.md`). All build phases done.
- Final report + README done 2026-12-15: `reports/final_report.md`, README (Phase 7, final report link), `modal_app/README.md` Phase 7 section. **Project complete.**
- Scope extended 2026-12-15 (DECISIONS "Scope extension"): Phases 8-10 = plan doc weeks 9-11. Stopped after Phase 8 step 1 (DECISIONS "Extension stopped"). **Project complete.**

## Phase 1 plan
1. Repo skeleton (done)
2. Register at BDD100K and download into Drive (done)
3. PySpark job on Colab: label JSON -> Parquet manifest with slice attributes (time of day, weather, object size) (done)
4. Neon: schema, load the manifest, slice queries in SQL (done)
5. Pandera data-quality checks (done)
6. Train/val/test splits + hard-case set, versioned with DVC on Drive (done)

## Phase 2 plan (baseline + eval rigor)
1. (done) Training data prep: smaller zip on Drive with only the 20k subset + 3,157 hard-case images (unzipped to Colab disk each session); PyTorch Dataset over the splits, degenerate boxes dropped
2. (done) Eval harness: pycocotools mAP@.5 and @.5:.95, overall, per class, per slice (day/night/rain/small/occluded) and per hard-case tag
3. (done) B0 pretrained baseline: COCO weights, no training, classes mapped; first val numbers
4. (done) Training pipeline: Lightning + Hydra + MLflow, checkpoint to Drive every epoch with resume; smoke run on 200 images
5. (done) B1 fine-tune, must beat B0 on val; B1 is the baseline for all ablations
6. (done) Eval rigor on B1: per-slice report, calibration (ECE + reliability diagram, before/after temperature scaling), failure gallery by error type
7. (done) Ablation protocol (fixed splits, budget, 2-3 seeds), B1 test numbers, Phase 2 summary

## Phase 3 plan (ablations)
Every ablation follows `experiments/protocol.md` (2 seeds, val only, 2 × std bar + CI excludes 0).
1. (done) Ablation runner: one experiment config per change, summary script over `experiments/results.csv` (mean ± std, Δ vs B1, pass/fail), notebook that runs 2 seeds in parallel
2. (done, gain) A1 input size: 960×540 → native 1280×720 (target mAP_small)
3. (done, no clear effect) A2 rare classes: repeat-factor sampling t = 0.2, same steps per epoch (target rider AP50)
4. (done, no clear effect) A3 box loss: GIoU in the ROI head, weight 10 (target mAP75, mAP)
5. (done) B2: combine the winners (= A1 only), 3 seeds, ablation table, refit Platt, test used once
6. (done) Ray Tune demo (trends only): 8 trials of lr × weight decay on a 2-epoch, 3k-image budget; defaults were best; B2 stays the Phase 3 model

## Phase 4 plan (depth head, Google Colab only)
Long steps save partial results to Drive and skip finished work on a re-run; parallel option by default.
1. (done) Teacher check: Depth Anything V2 metric outdoor Small and Large on ~200 val images; distances plausible, speed
2. (done) Pseudo-labels: Large on all 23,053 images, 320×180 fp16 maps in shards of 1,000 on Drive (resumable, can split over 2 sessions)
3. (done) Depth head code: dense head on the FPN, depth loss, per-box distance (median in box); tests + smoke run
4. (done) D1 joint training: B2 recipe + depth loss, seeds 42 and 43 in parallel, compared to B2 under the protocol
5. (done) Depth eval: agreement with the teacher on val (by class, distance band, day/night); joint vs detector + Small (accuracy, p50/p95 latency)
6. (done) Test used once, `reports/phase4_summary.md`, DECISIONS rows

## Phase 5 plan (tracking + ONNX, plan doc week 6)
GPU steps: Colab T4 (inference only). CPU-heavy steps: laptop script, 16 cores. Modal only as a fallback. Long steps save to Drive and skip finished work.
1. (done) MOT val data: MASA label copy → tables + TrackEval GT (`python -m perception.track.mot_data`, laptop), checks, leak check, split 50 tune / 150 report videos (`experiments/mot_split.csv`)
2. (done) Detection cache: D1 + Platt on all frames (score ≥ 0.05, with distances), one parquet per video on Drive, 2 sessions (even / odd videos)
3. (done) ByteTrack (own small per-class version) + TrackEval wrapper + tests
4. (done) Tune on 50 videos, report once on 150: HOTA, MOTA, IDF1 (overall, per class, day/night) vs an IoU-only tracker (laptop); ByteTrack HOTA 0.514 vs IoU-only 0.502 (+0.012, clear)
5. (done) ONNX export (detections + depth map, 1280×720) + parity check vs PyTorch on 200 val images (Colab T4, `notebooks/19_onnx_export.ipynb`)
6. (done) Builds: PyTorch fp32 / fp16, ORT CUDA fp32, TensorRT trunk fp16 / INT8 (full-graph TensorRT failed; heads in PyTorch fp16; INT8 calibrated on 200 train images): val mAP, depth δ1, p50/p95 latency (T4, `notebooks/20_builds.ipynb`); serve = TensorRT trunk fp16 (56.6 ms p50); laptop CPU (`scripts/cpu_builds_local.py`): CPU-style INT8 1.4 s vs fp32 2.7 s per frame, CPU not viable for live video
7. (done) End-to-end FPS (model + tracker, `notebooks/22_end_to_end.ipynb`): 14.9 FPS on a T4 (heads = bottleneck), `reports/phase5_summary.md`, DECISIONS rows

## Phase 6 plan (serving, plan doc week 7 + model registry)
No Docker Desktop on the laptop: images are built on GitHub Actions (CPU) and Modal (GPU). GPU service = Modal T4 web endpoint.
1. (done) Serving core (`src/perception/serve/`): engine around the served stack (GPU: TensorRT trunk + PyTorch fp16 heads; CPU: full-graph ONNX for tests and CI), Platt, distances; output per object [track_id, class, bbox, confidence, est_distance_m]; tests with a fake model
2. (done) FastAPI app: POST `/predict` (image), WebSocket `/stream` (video, one ByteTrack per connection), `/health`, `/ready`, `/version`; TestClient tests
3. (done, `perception-d1` v1 @ `production`) MLflow registry: register D1 s42 (metrics + lineage: git commit, data version, Platt, tracker settings) on the Neon MLflow, alias `production`; a model card file that `/version` reads
4. (done) Docker: GPU image + small CPU image; model files mounted, not in the image
5. (done, server p50 63.7 ms) GPU service on a Modal T4 web endpoint from the GPU image; TensorRT engine cache on a Modal Volume; FPS check vs notebook 22
6. (done, ~14 frames/s per T4, 2 live 5 FPS streams) Locust (in a Modal CPU container) vs the Modal URL: 1/2/4/8 users, p50/p95, requests/s, errors; a server timing header splits network time from model time
7. (done, commit b0c0994) GitHub Actions: ruff, pytest, golden-clip regression gate (CPU ONNX, 10 frames vs `tests/golden/expected_d1_v1.json`); CD: push the CPU image to GHCR; model + frames for CI come from the private Modal Volume (repo is public)
8. (done) `reports/phase6_summary.md`, recruiter `README.md`, DECISIONS rows

## Phase 7 plan (Airflow + promotion gate, plan doc week 8, final build phase)
Airflow 3.4.1 on Modal (CPU), metadata db on Neon (`airflow`); GPU work on Modal (L4 train, T4 latency). Gate rule in DECISIONS "Promotion gate rule".
1. (done) Promotion gate code: candidate vs `production` on val + hard cases, decision JSON + MLflow tags; tests for pass and reject (laptop)
2. (done) Airflow on Modal: container, Neon metadata db, UI as a Modal URL with auth
3. (done) DAG: validate (Pandera + DVC hash) → train (D1 recipe) → evaluate (slices, Platt, depth δ1, T4 latency) → register as `candidate` → gate → promote or reject
4. (done, reject) One end-to-end run: D1 recipe, seed 44 (4 h 34 min)
5. (done) `reports/phase7_summary.md`, DECISIONS rows

## Phases 8-10 plan (extension: plan doc weeks 9-11)
**STOPPED 2026-12-15 after step 1 of Phase 8** (DECISIONS "Extension stopped"). Steps below are a record only.
Platform and tools in DECISIONS "Phases 8-10 platform" and "Phases 8-10 tools". kind in a Codespace + GitHub Actions `k8s-e2e`; CPU image; GPU stays on Modal.

Phase 8 (week 9, Kubernetes)
1. (built, not run yet) kind cluster + Helm chart (Deployment, Service, ConfigMap, resource limits, probes on `/health` and `/ready`): `deploy/helm/perception/`, `deploy/k8s/`, `scripts/k8s_up.sh`, `.devcontainer/`, `stub` backend, CI job `helm` + `k8s-e2e.yml`
2. HPA; show scale-up under Locust load
3. Rolling update
4. Canary at 10% with Argo Rollouts, then rollback
5. Summary + DECISIONS rows

Phase 9 (week 10, monitoring + drift-triggered retrain)
1. `/metrics` in FastAPI: latency, throughput, errors, confidence histogram
2. Prometheus + Grafana in kind; dashboard JSON in the repo
3. Evidently input drift (brightness, contrast, blur) + prediction drift (confidence, class mix, boxes per frame); reference day/clear val, drift = held-out night and rain
4. Drift alert -> existing Airflow retrain DAG (short demo retrain) -> gate -> promote or reject; decision logged
5. Canary auto-rollback from Prometheus metrics
6. Summary

Phase 10 (week 11, Terraform on AWS)
1. Billing alarm + budget first
2. Terraform: S3 (DVC remote + artifacts), ECR (CPU image), one small EC2 running the service
3. Record the demo, `terraform destroy`, check nothing is left
4. Summary; then final report, README, resume / interview docs
