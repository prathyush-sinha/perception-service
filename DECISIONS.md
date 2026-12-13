# Decisions

Every project decision agreed on, with its date. The original plan document is guidance only; this file is the source of truth.

| Date | Area | Decision |
|---|---|---|
| 2026-12-07 | Goal | Target ML Engineer and MLOps roles, weighted equally |
| 2026-12-07 | Timeline | No deadline; quality over schedule |
| 2026-12-07 | Scope | Core first, Stretch only after Core works end to end |
| 2026-12-07 | Core scope | Data, baseline, fine-tune, per-slice eval + calibration, 2-3 ablations, tracking, ONNX, FastAPI + Docker, CI, MLflow registry + promotion gate |
| 2026-12-07 | Stretch scope | Airflow, Kubernetes, drift monitoring + retraining, depth head, DDP, Ray Tune, Terraform, GenAI layer |
| 2026-12-07 | Compute | Colab Pro for GPU work; Kaggle as backup |
| 2026-12-07 | Code location | Local folder on Windows; user commits and pushes to a public GitHub repo `perception-service`; Colab clones the repo |
| 2026-12-07 | Environment | Hybrid: code and light scripts on Windows (Python 3.11), PySpark and training on Colab, no local Linux |
| 2026-12-07 | Dataset | BDD100K, 20k-image subset |
| 2026-12-07 | Label processing | PySpark, run on Colab |
| 2026-12-07 | Metadata store | PostgreSQL, hosted on Neon (free plan) |
| 2026-12-07 | Data storage | Google Drive |
| 2026-12-07 | Repo skeleton | Phase 1 folders only; add others when reached |
| 2026-12-07 | Tooling | Claude Code for building (in this folder); a Claude Project for big-picture discussion. `CLAUDE.md` holds the working rules |
| 2026-12-07 | Git | User does commits and pushes |
| 2026-12-08 | Subset source | 20k subset sampled from BDD100K train + val; test split excluded (no public labels) |
| 2026-12-08 | Raw data location | Images zip via Colab, labels zip via laptop upload; both in `MyDrive/perception-service/data/raw/` |
| 2026-12-08 | Labels source | Original BDD100K "Labels" release (per-image JSON, 2018 boxes + image attributes); the portal's Detection 2020 link serves the wrong file |
| 2026-12-08 | Manifest scope | Manifest covers all 80k labelled train + val images; the 20k subset is a fixed-seed flag (`in_subset_20k`, seed 42) |
| 2026-12-08 | Object size buckets | COCO pixel area: small < 32², medium 32²–96², large > 96² |
| 2026-12-08 | Manifest categories | Keep all 10 box2d categories; filter to target classes later |
| 2026-12-08 | Dropped labels | poly2d labels (lanes, drivable area) are not in the manifest |
| 2026-12-08 | Step 3 code | Self-contained Colab notebook `notebooks/01_build_manifest.ipynb`; no local PySpark |
| 2026-12-08 | Degenerate boxes | Zero-width/height boxes (447 of 1,473,983, ~0.03%) are kept in the manifest with `is_degenerate = true`; excluded from per-image counts; filtered later |
| 2026-12-08 | Neon load scope | All 80k images + 1,473,983 boxes loaded; 20k subset kept as the `in_subset_20k` flag (~285 MB of the 1 GB free plan) |
| 2026-12-08 | Neon schema | Tables `images` + `objects` (weather/scene/timeofday only on `images`); view `objects_clean` drops degenerate boxes |
| 2026-12-08 | DB secret | `NEON_DATABASE_URL` from a Colab secret or getpass (Colab) and `.env` (laptop); never in committed files or chat |
| 2026-12-08 | Step 4 code | Colab notebook `notebooks/02_load_neon.ipynb` + `sql/01_schema.sql`, `sql/02_slice_queries.sql` |
| 2026-12-08 | Data checks | pandas + Pandera on Colab; every problem in a group is collected, then the run stops at the first failing group |
| 2026-12-08 | Check limits | Degenerate and out-of-bounds (outside 1280×720) boxes each ≤ 0.1%; a class missing from a split fails; a class under 0.5% of a split only warns |
| 2026-12-08 | Step 5 code | `src/perception/data/schemas.py`, `src/perception/data/checks.py`, `notebooks/03_validate_manifest.ipynb`, `tests/test_checks.py` |
| 2026-12-08 | Splits | 20k subset only: test = subset's BDD-val images (2,480); val = 2,500 stratified (timeofday × weather × has_rider) from the subset's BDD-train images; train = the rest (15,020); seed 42 |
| 2026-12-08 | Hard-case set | Eval only, never trained on; pool = test + the 60k images outside the subset; 8 tags (night, rainy, snowy, foggy, tunnel, rider, many_small, heavy_occlusion), ≤ 500 images per tag, seed 42 (3,157 images) |
| 2026-12-08 | Hard-case thresholds | many_small: ≥ N small boxes, N = p90 of the 20k subset = 20 (in `params.yaml`); heavy_occlusion: ≥ 70% of boxes occluded on images with ≥ 5 boxes |
| 2026-12-08 | Data versioning | DVC pipeline (`dvc.yaml` stage `make_splits`, settings in `params.yaml`); remote = plain folder on mounted Drive `MyDrive/perception-service/dvc-store/` (DVC's built-in Google Drive login is blocked by Google) |
| 2026-12-08 | Step 6 code | `src/perception/data/splits.py`, `hard_cases.py`, `make_splits.py`, `notebooks/04_make_splits.ipynb`, `dvc.yaml`, `params.yaml`, `tests/test_splits.py` |
| 2026-12-08 | Phase 2 scope | Baseline + eval rigor, 7 steps (listed in `CLAUDE.md`); DDP stays in Stretch |
| 2026-12-08 | Detector | torchvision Faster R-CNN R50-FPN v2, COCO-pretrained; own training loop |
| 2026-12-08 | Target classes | 7 road users: car, truck, bus, person, rider, bike, motor (traffic light, traffic sign, train dropped) |
| 2026-12-08 | Input size | Train and eval at 960×540; native 1280×720 kept for the small-object ablation |
| 2026-12-08 | Baselines | B0 = COCO weights, no training, classes mapped; B1 = fine-tuned, the baseline for every ablation |
| 2026-12-08 | Experiment tracking | MLflow: run metadata in a separate Neon database, artifacts on Drive |
| 2026-12-08 | Test-set use | Val for every decision; test evaluated once, at the end of Phase 2 |
| 2026-12-08 | Training images | Smaller zip on Drive with only the 20k subset + hard-case images, unzipped to Colab local disk each session |
| 2026-12-08 | Laptop tests | CPU-only torch in `.venv` so pytest covers the Dataset and eval code |
| 2026-12-08 | Image subset | `MyDrive/perception-service/data/images/images_subset.zip` (23,053 unique images (20k subset + 3,157 hard cases, 104 in both; count corrected 2026-12-12), native 1280×720, stored) + `images_subset.json` index with sha256; not DVC-tracked, rebuildable from splits + hard cases |
| 2026-12-08 | Images with no target box | Kept as background-only images (train 94, val 15, test 20) |
| 2026-12-08 | Step 1 code | `src/perception/data/classes.py`, `image_subset.py`, `dataset.py`, `notebooks/05_prepare_images.ipynb`, `tests/test_dataset.py`; baseline augmentation = horizontal flip only |
| 2026-12-08 | Step 2 code | `src/perception/eval/` (`coco.py`, `metrics.py`, `predictions.py`, `slices.py`), `tests/test_eval.py`; mAP in native 1280×720 via pycocotools; occluded slice ignores other boxes (COCO crowd); small = COCO mAP_small; bootstrap CI only in final reports |
| 2026-12-09 | B0 rider | No rider rule: B0 rider AP = 0; report the rider-as-person count instead (val: 87 of 151 riders) |
| 2026-12-09 | B0 result | Val mAP 0.250 / mAP50 0.437 / mAP_small 0.070; hard-case set mAP 0.225; results in Drive `runs/b0/`, summary `reports/b0_summary.json` |
| 2026-12-09 | Step 3 code | `src/perception/models/` (`detector.py`, `coco_map.py`), `src/perception/eval/inference.py`, `ensure_local_images()`, `notebooks/06_baseline_b0.ipynb`, `tests/test_models.py`; B0 drops other COCO classes before the top 100, score threshold 0, fp32 |
| 2026-12-09 | Training stack | Lightning module + Hydra configs (`configs/`), run as `python -m perception.train.run experiment=<name>` from Colab; training code lives in `src/`, not notebooks |
| 2026-12-09 | Default recipe | SGD (momentum 0.9, wd 1e-4), lr 0.01 at batch 8, 500-step warmup, ×0.1 at epochs 8 and 11 of 12, fp16 AMP, horizontal flip |
| 2026-12-09 | Checkpoints | Drive `runs/<run>/ckpts/`: `best.ckpt` (val mAP) + `last.ckpt` (each epoch and every 500 steps); re-running the same command resumes |
| 2026-12-09 | MLflow | Neon database `mlflow` (Colab secret `NEON_MLFLOW_URL`), artifacts in Drive `mlflow-artifacts/`; params logged on first start only; B0 logged as run `b0` |
| 2026-12-09 | Step 4 code | `src/perception/train/` (`module`, `datamodule`, `run`, `tracking`), `configs/`, `notebooks/07_train.ipynb`, `tests/test_train.py`; smoke run passed (T4: 1.19 it/s at batch 8) |
| 2026-12-09 | B1 recipe | `configs/experiment/b1.yaml`: 6 epochs, lr 0.01 ×0.1 at epochs 4 and 5, batch 8, fp16 AMP, hflip, seed 42; this is the fixed budget for every ablation |
| 2026-12-09 | B1 result | Val mAP 0.340 / mAP50 0.596 / mAP_small 0.112 (B0: 0.250 / 0.437 / 0.070); rider AP50 0.464; hard-case set 0.317; passes the "beats B0" rule; summary `reports/b1_summary.json` |
| 2026-12-09 | "Beats B0" rule | Val mAP above B0, no class AP50 more than 0.02 below B0, rider AP50 > 0 |
| 2026-12-09 | Step 5 code | `configs/experiment/b1.yaml`, `src/perception/eval/run_eval.py`, `notebooks/08_b1.ipynb`, `tests/test_run_eval.py`, `tests/conftest.py` |
| 2026-12-09 | B1 CIs (val) | Paired bootstrap, 100 resamples: Δ mAP +0.090 [0.079, 0.104]; rider AP50 0.464 [0.361, 0.535]. AR100 CIs invalid (score cut-off 0.05 in resamples); future bootstraps use no cut-off |
| 2026-12-09 | Calibration | Correct = tp at IoU 0.5, dets ≥ 0.05, 10 bins; B1 ECE 0.156; temperature scaling doesn't help (T = 1.06, ECE 0.160); B1 is overconfident at mid scores |
| 2026-12-09 | Error analysis | TIDE-style types at score ≥ 0.5: loc 52%, bg 33%, dup 6%, cls 6%, both 3%; top cls errors and largest misses are mostly label noise |
| 2026-12-09 | Step 6 code | `src/perception/eval/{calibration,errors,gallery}.py`, `paired_bootstrap()` in `metrics.py`, `notebooks/09_eval_rigor.ipynb`, `tests/test_{calibration,errors}.py`; outputs `reports/b1_eval_rigor.json`, `reports/figures/` |
| 2026-12-10 | B1 seed noise | Seeds 42/43/44 on val: mAP 0.3385 ± 0.0014 (2 × std bar 0.003); rider AP50 0.469 ± 0.006; motor AP50 0.42 ± 0.027; table in `experiments/protocol.md`, runs in `experiments/results.csv` |
| 2026-12-10 | Ablation protocol | `experiments/protocol.md`: fixed data, budget and val-only eval; one change at a time; 2 seeds per change (B1 has 3); real gain = mean Δ > 2 × B1 seed std AND paired bootstrap CI (200 resamples, no score cut-off) excludes 0 |
| 2026-12-10 | B1 test result | Test used once (2,480 images, 200 resamples, no cut-off): B1 mAP 0.337 [0.321, 0.354] vs B0 0.251; Δ +0.086 [0.074, 0.100]; matches val; motor Δ not significant (+0.010 [−0.070, 0.078]) |
| 2026-12-10 | Calibration (Platt) | Platt a = 0.94, b = −1.55, fit on val; test ECE 0.156 → 0.006 (temperature 0.160); every class ≤ 0.036; Platt is the serving calibration step (mAP unchanged) |
| 2026-12-10 | Step 7 code | `paired_bootstrap()` n_jobs in `metrics.py`, `fit_platt`/`apply_platt` in `calibration.py`, test guard in `run_eval.py` (`+allow_test=true`), `tests/test_step7.py`, `experiments/protocol.md`, `experiments/results.csv`, `notebooks/10_seeds_and_test.ipynb`; outputs `reports/b1_test_report.json`, `reports/figures/b1_test_reliability.png`, `reports/phase2_summary.md` |
| 2026-12-10 | Phase 3 scope | Ablations, 6 steps (listed in `CLAUDE.md`): A1 input size, A2 rare-class sampling, A3 GIoU; night augmentation dropped; Ray Tune kept as an optional last step on the B2 recipe |
| 2026-12-10 | Rare-class method | Repeat-factor sampling, not focal loss (focal loss suits one-stage detectors; Faster R-CNN already balances its samples) |
| 2026-12-10 | Depth head | Moved to Phase 4 (new feature, not an ablation; would muddle the ablation table) |
| 2026-12-10 | Phase 3 step 1 code | `configs/experiment/a1_size.yaml`, `change: none` in `configs/train.yaml`, MLflow tags `change`/`seed`/`gpu` in `run.py`, `src/perception/eval/ablation.py`, `notebooks/11_ablation.ipynb`, `tests/test_ablation.py`; results.csv gains `val_mAP75`; verdict per metric = gain / loss / no clear effect (protocol rule 4) |
| 2026-12-10 | Training platform | Colab stays the default; Kaggle rejected (T4 only, would need batch 4 × 2, data outside Drive); a T4 fits A1 (peak 8 GB at 1280×720, batch 8) but was not used |
| 2026-12-11 | Modal launcher | `modal_app/ablation.py` runs notebook 11's steps on Modal: rclone Drive → Volume (mounted at the Colab Drive path, so no config changes), seeds in parallel on L4, summary, Volume → Drive; MLflow on the same Neon db; tags `platform=modal`, `git_sha`; rclone with Sally's own Google OAuth client ID (rclone's shared ID is retired); secret `perception-service` |
| 2026-12-11 | Shared ablation summary | Notebook 11 sections 6–7 moved to `src/perception/eval/ablation_summary.py` so Colab and Modal write identical files (`experiments/results.csv`, `runs/<exp>_s42/ci_vs_b1_val.csv`, `handoff/phase3/<exp>/`); tests `tests/test_ablation_summary.py`, `tests/test_modal_app.py` |
| 2026-12-11 | A1 result | Gain: val mAP_small 0.1435 vs 0.1136 (Δ +0.030, CI [0.020, 0.050]); mAP 0.359 vs 0.339 (Δ +0.021, CI [0.010, 0.028]); mAP75, bus, rider, motor no clear effect; s42 Modal L4, s43 A100; A1 is a B2 candidate; `reports/a1_size_report.csv`, `reports/a1_size_summary.json` |
| 2026-12-11 | A2 design | Repeat-factor sampling on the B1 recipe (960×540), threshold t = 0.2 (train image share f_c: rider 0.050, motor 0.033, bike 0.062, bus 0.130 → r_c 2.0 / 2.47 / 1.8 / 1.24; 20% of train images repeated, mean r_img 1.127); 15,020 weighted draws per epoch with replacement (same steps as B1); seeds 42, 43 on Modal L4; targets rider AP50, motor AP50, plus mAP; `src/perception/data/rfs.py`, `data.rfs_t` (null = off), `configs/experiment/a2_rfs.yaml`, `tests/test_rfs.py`, `notebooks/12_a2_rfs.ipynb` |
| 2026-12-11 | A2 result | No clear effect: rider AP50 0.474 vs 0.469 (Δ +0.005, CI [−0.021, +0.040], bar 0.013); motor AP50 Δ +0.015 (CI [−0.083, +0.070]); mAP Δ −0.001 (CI [−0.012, +0.003]); car and truck AP50 slightly down (CI below 0, Δ just under the bar); ~2 h per seed on L4; `reports/a2_rfs_report.csv`, `reports/a2_rfs_summary.json` |
| 2026-12-11 | A3 design | ROI head box loss smooth L1 → GIoU, weight 10 (mmdetection `faster-rcnn_r50_fpn_giou_1x_coco`), RPN unchanged; B1 recipe (960×540); offsets decoded against a unit box (exact GIoU, no proposals needed); seeds 42, 43 on Modal L4; targets mAP75, mAP; `src/perception/models/giou.py`, `model.box_loss` (default `smooth_l1`), `configs/experiment/a3_giou.yaml`, `tests/test_giou.py` |
| 2026-12-11 | A3 result | No clear effect: mAP75 0.335 vs 0.335 (Δ −0.000, CI [−0.007, +0.019], bar 0.009); mAP Δ −0.002 (CI [−0.006, +0.008]); no class changes beyond its bar; seeds spread more than B1 (mAP 0.341 / 0.333); ~2.1 h per seed on L4; `reports/a3_giou_report.csv`, `reports/a3_giou_summary.json` |
| 2026-12-12 | B2 recipe | B2 = A1 recipe (the only Phase 3 gain): `configs/experiment/a1_size.yaml`, seeds 42/43 reused + 44 new; B2 model = `a1_size_s42`; A2 (RFS) and A3 (GIoU) left out (no clear effect), code kept with defaults off; Modal `--final-test` mode + `src/perception/eval/final_test.py` |
| 2026-12-12 | B2 result | Val 3 seeds: mAP 0.3579 ± 0.0025, mAP_small 0.1446 (both gain vs B1). Test once (2,480 imgs, 200 resamples): mAP 0.355 [0.341, 0.373] vs B1 0.337, Δ +0.018 [0.010, 0.027]; mAP_small Δ +0.023 [0.011, 0.034]; rider AP50 Δ +0.053 [0.015, 0.084]; Platt refit a=0.929, b=−1.414, test ECE 0.137 → 0.005; `reports/b2_test_report.json`, `reports/phase3_summary.md` |
| 2026-12-12 | Ray Tune demo (Phase 3 step 6) | Full sweep skipped (~25–35 L4 h, gain likely below seed noise, test already used for B2); small demo instead, trends only: 8 trials, lr 0.003–0.03 × weight decay 1e-5–1e-3 (log-uniform, seeded random search, trial 1 = defaults lr 0.01 / wd 1e-4), 2 epochs, 960×540, 3,000 train / 1,000 val images, one L4, trials sequential; `src/perception/train/tune_demo.py`, `configs/experiment/tune_demo.yaml`, Modal `--tune-demo`. B2 (`a1_size_s42` + Platt a=0.929, b=−1.414) stays the Phase 3 model |
| 2026-12-12 | Ray Tune demo result | Default lr 0.01 / wd 1e-4 was the best of 8 trials (val mAP 0.249 on the demo budget; range 0.227–0.249); lr ≈ 0.004 clearly worse, lr 0.007–0.022 within ~0.01; no clear weight-decay effect; ~13.4 min per trial on L4; recipe unchanged; **Phase 3 done**; `reports/tune_demo_results.csv`, `reports/tune_demo_summary.json`, `reports/phase3_summary.md` section 6 |
| 2026-12-12 | Phase 4 scope | Depth head (plan doc week 5 rest), 6 steps (listed in `CLAUDE.md`): teacher check, pseudo-labels, depth head code, D1 joint training, depth eval + joint vs separate depth (accuracy, latency), test once + summary; ByteTrack / ONNX (week 6) go to the next phase |
| 2026-12-12 | Phase 4 platform | Google Colab runtimes only, not Modal; long steps save partial results to Drive (shards, checkpoints) so a re-run skips finished work; parallel option by default (e.g. shards or seeds split over 2 Colab sessions) |
| 2026-12-12 | Depth teacher | Depth Anything V2 metric outdoor (BDD100K has no depth labels): Large makes the pseudo-labels (one-time cost); Small is the "separate depth model" baseline for the joint vs separate comparison; Large is non-commercial (CC-BY-NC-4.0), fine for a portfolio |
| 2026-12-12 | Depth head type | Dense depth map head on the FPN, distilled from 320×180 teacher maps; per-box `est_distance_m` = median depth inside the box |
| 2026-12-12 | D1 training | Full joint run from COCO weights on the B2 recipe (1280×720) + depth loss, seeds 42 and 43 in parallel; compared to B2 under `experiments/protocol.md` (does depth hurt or help detection) |
| 2026-12-12 | Depth ground truth | No metric ground truth: depth is scored as agreement with the teacher; a KITTI metric check is a stretch goal |
| 2026-12-12 | Teacher check result | 200 val images (50 night), T4 fp16: Large pinhole rank corr 0.82 (Small 0.74), implied focal ~1,350 px for cars and persons; car median 51 m, 15% at the 80 m cap; Small vs Large δ<1.25 0.88 day / 0.45 night; Large 179 ms/img, Small 51 ms/img (batch 8); Large makes the labels; `notebooks/13_depth_teacher.ipynb`, `src/perception/depth/teacher.py`, `tests/test_depth_teacher.py`, `reports/teacher_check_summary.json`, `reports/figures/teacher_check.png` |
| 2026-12-12 | Pseudo-labels (step 2) | Large on all 23,053 subset + hard-case images (unique; 104 hard cases are also test images); 320×180 fp16 maps, raw values (0–80 m, "far" handling decided in step 3); 24 shards of 1,000 images in Drive `data/depth/large_320x180/shard_NNN.npz`; a re-run skips finished shards; optional 2 Colab sessions (even / odd shards); `src/perception/depth/pseudo_labels.py`, `notebooks/14_depth_labels.ipynb`, `tests/test_depth_labels.py` |
| 2026-12-12 | Pseudo-labels result | 24/24 shards OK, 23,053 images, 2.66 GB on Drive (T4); mean depth 26.5 m, 1.3% of pixels at the 80 m cap; `reports/depth_labels_summary.json` |
| 2026-12-12 | Depth head design (step 3) | Head on FPN P2–P5 (each upsampled to P2 and summed, then 3 convs), output log depth at 320×180 (exp → metres); loss SILog λ = 0.85; target values ≥ 80 m kept as 80 ("80+ m"); start loss weight 1.0, final weight set after the smoke run; hflip flips the depth label too; per-box distance = median of the box's central half; shards copied to Colab disk and joined into one file; smoke run 200 images, 1 epoch |
| 2026-12-12 | Depth smoke result | 7/7 checks pass (T4, 200 train / 50 val, 2 epochs, resume OK); loss_depth / detection losses = 0.41 at weight 1.0, so the weight stays 1.0; depth head adds ~9 ms at batch 1 (71 → 80 ms p50, fp16); `notebooks/15_depth_smoke.ipynb`, `tests/test_depth_head.py` |
| 2026-12-12 | D1 plan (step 4) | `configs/experiment/d1_depth.yaml` = B2 recipe (1280×720, 6 epochs) + depth head (weight 1.0); seeds 42 and 43, one per Colab session, in parallel; baseline = B2 (a1_size s42/s43/s44, bar = 2 × B2 seed std); pass = val mAP shows no clear loss vs B2 (a gain is a bonus); ablation summary gets a `baseline` setting (default B1, unchanged; `B2` writes `ci_vs_b2_val.csv` and `handoff/phase4/d1_depth/`); `notebooks/16_d1_depth.ipynb` |
| 2026-12-13 | D1 result | Detection vs B2: no clear effect (val mAP 0.3604 ± 0.0051 vs 0.3579 ± 0.0025, Δ +0.0025, CI [−0.0114, +0.0047]); no class beyond its bar; passes "no clear loss". Depth vs teacher (val pixels, last epoch): AbsRel 0.102 / 0.103, δ<1.25 0.898 / 0.898 (s42 / s43); ~1.5 h per seed; `reports/d1_depth_report.csv`, `reports/d1_depth_summary.json` |
| 2026-12-13 | Step 5 plan | Model = D1 s42; per-box depth on ground-truth val boxes (median of the central half) for D1 head and Small vs Large (the 320×180 labels): AbsRel, MAE, δ<1.25 by class, distance band, day/night; Small run on val at 320×180 and saved to Drive; speed on one T4, batch 1, fp16, 1280×720: D1 vs B2 + Small vs B2 + Large (p50/p95, FPS); gallery of 6 val images; `notebooks/17_depth_eval.ipynb`, resumable |
