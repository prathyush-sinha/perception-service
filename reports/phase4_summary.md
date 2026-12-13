# Phase 4 summary: depth head (D1)

Date: 2026-12-13. All numbers come from `reports/teacher_check_summary.json`, `reports/depth_labels_summary.json`,
`reports/d1_depth_report.csv` / `d1_depth_summary.json` (val, detection), `reports/depth_eval_summary.json`,
`reports/per_box_vs_large.csv`, `reports/speed.csv` (val, depth and speed) and `reports/d1_test_report.json`,
`reports/d1_test_depth_summary.json`, `reports/per_box_vs_large_test.csv` (test, used once). Rules:
`experiments/protocol.md`. Agreed choices are in `DECISIONS.md`. Everything ran on Google Colab (T4 for depth and
speed); the test bootstrap ran on the laptop (16 cores, `scripts/d1_test_local.py`).

## 1. What was built

BDD100K has no depth labels, so the depth head is **distilled** from a teacher:

| Step | What | Notebook |
|---|---|---|
| 1 | Teacher check: Depth Anything V2 metric outdoor, Small and Large, on 200 val images | `13_depth_teacher` |
| 2 | Pseudo-labels: Large on all 23,053 images, 320×180 fp16 maps, 24 shards on Drive (2.66 GB) | `14_depth_labels` |
| 3 | Depth head on the FPN (P2–P5 → stride 4), log depth, SILog loss (λ 0.85), weight 1.0; smoke run | `15_depth_smoke` |
| 4 | D1 = B2 recipe (1280×720, 6 epochs) + depth head, seeds 42 and 43 | `16_d1_depth` |
| 5 | Depth on val ground-truth boxes (D1 and Small vs Large) + speed of whole pipelines | `17_depth_eval` |
| 6 | Test, used once: detection vs B2, Platt refit, depth on test boxes | `18_d1_test` |

Per-box distance (`est_distance_m`) = median depth in the central half of the box (same rule in every step).

## 2. Teacher check (step 1, 200 val images, T4)

| | Small | Large |
|---|---|---|
| Pinhole check: rank corr(distance, 1 / box height), cars | 0.74 | **0.82** |
| Implied focal length (cars / persons) | ~1,220 / 1,260 px | ~1,350 / 1,360 px |
| Speed, batch 8 (ms / image) | 51 | 179 |
| Agreement with Large, δ < 1.25: day / night | 0.88 / **0.45** | – |

Large makes the labels. Cars: median 51 m, 15% at the 80 m cap (the teacher cannot see past 80 m).

## 3. Detection: D1 vs B2 (val, 2 seeds; B2 = 3 seeds)

Pass rule (DECISIONS "D1 plan"): **no clear loss** in val mAP vs B2. Bar = 2 × B2 seed std.

| Metric | B2 | D1 | Δ mean | CI (s42 pair) | Verdict |
|---|---|---|---|---|---|
| mAP | 0.3579 ± 0.0025 | 0.3604 ± 0.0051 | +0.0025 | [−0.0114, +0.0047] | no clear effect |
| mAP_small | 0.1446 | 0.1413 | −0.0033 | [−0.0180, +0.0027] | no clear effect |
| mAP75 | 0.3482 | 0.3550 | +0.0068 | [−0.0205, +0.0157] | no clear effect |

No class AP50 changes beyond its bar. **D1 passes**: the depth head costs detection nothing measurable.

## 4. Test, used once (2,480 images; B2 s42 vs D1 s42; paired bootstrap, 200 resamples, no score cut-off)

| Metric | B2 test | D1 test [95% CI] | Δ [95% CI] |
|---|---|---|---|
| mAP | 0.3554 | 0.3587 [0.3430, 0.3740] | +0.0033 [−0.0033, +0.0101] |
| mAP50 | 0.6256 | 0.6242 | −0.0014 [−0.0127, +0.0094] |
| mAP75 | 0.3383 | 0.3448 | +0.0065 [−0.0073, +0.0203] |
| mAP_small | 0.1377 | 0.1454 | +0.0077 [−0.0030, +0.0177] |
| AR100 | 0.5095 | 0.5105 | +0.0010 [−0.0059, +0.0090] |

Per class AP50: car +0.004 [+0.001, +0.007] (the only CI above 0, tiny); every other class's CI includes 0
(truck −0.004, bus −0.007, person +0.000, rider −0.013, bike +0.025, motor −0.016).

- Test agrees with val: no clear difference from B2. On val D1 s42 was slightly below B2 s42 (−0.0025), on test
  slightly above (+0.0033): both are noise.
- **Calibration (Platt, refit on D1's val):** a = 0.951, b = −1.474; test ECE 0.146 → **0.005**. These values must
  ship with the D1 checkpoint (B2's a = 0.929, b = −1.414 do not apply).

## 5. Depth: D1 head vs a separate model (ground-truth boxes, reference = Large)

**Caveat:** the reference is the teacher itself. D1 was trained to copy Large, so this measures agreement with the
teacher, not error in real metres (DECISIONS "Depth ground truth"). δ < 1.25 = share of boxes within ±25% of Large.

| | Val D1 | Val Small | **Test D1** | **Test Small** |
|---|---|---|---|---|
| Boxes | 30,805 | 30,805 | 30,359 | 30,359 |
| δ < 1.25 | 0.942 | 0.749 | **0.945** | 0.751 |
| AbsRel | 0.083 | 0.160 | **0.081** | 0.156 |
| MAE | 3.6 m | 7.9 m | **3.5 m** | 7.6 m |
| Night δ < 1.25 | 0.940 | 0.491 | **0.930** | 0.471 |
| Night MAE | 3.7 m | 13.9 m | **3.8 m** | 13.5 m |

By distance band (test, AbsRel D1 / Small): 0–10 m **0.128 / 0.085**, 10–20 m 0.083 / 0.123, 20–40 m
0.093 / 0.153, 40–60 m 0.091 / 0.175, 60+ m 0.059 / 0.158.

- D1 beats Small for every class, at night and from 10 m out.
- **Weak spot: 0–10 m** (899 test boxes, 3%): D1 MAE 1.0 m vs Small 0.7 m. A likely cause is the coarse stride-4
  map near the bonnet. A box-weighted depth loss is a possible later fix.
- 60+ m agreement is inflated: D1 learned the teacher's 80 m cap.

## 6. Speed (T4, batch 1, fp16, 1280×720, plain PyTorch, model only)

| Pipeline | p50 ms | p95 ms | FPS (p50) |
|---|---|---|---|
| Detector only | 62 | 65 | 16.2 |
| **D1 (detector + depth head)** | **73** | **74** | **13.8** |
| Detector + Small (separate) | 97 | 100 | 10.3 |
| Detector + Large (separate) | 234 | 236 | 4.3 |

The depth head adds ~11 ms; a separate Small adds ~36 ms, Large ~172 ms. **D1 is 25% faster than detector + Small
and 69% faster than detector + Large**, and more accurate than Small (section 5). The "detector only" row is D1 s42
run without its head (same architecture as B2; B2 checkpoints were deleted). The 25 FPS target is for the
optimized serving path (ONNX / TensorRT, next phase).

## 7. Takeaways

1. Distillation works: a 9 ms head on the shared FPN gets within ±25% of the Large teacher for 94% of boxes, day and
   night, while a separate Small model manages 75% (47% at night).
2. Depth costs detection nothing: D1 = B2 on val and test.
3. D1 s42 + Platt (a = 0.951, b = −1.474) replaces B2 as the model to serve: same detection, plus `est_distance_m`.
   Keep `runs/d1_depth_s42/ckpts/best.ckpt` (the only trained 1280×720 checkpoint left).
4. Open limits: no metric ground truth (KITTI check = stretch goal); near objects (0–10 m) are the weak band;
   distances saturate at 80 m.
