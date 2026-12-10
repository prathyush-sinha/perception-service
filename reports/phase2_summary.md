# Phase 2 summary: baseline and eval rigor

Date: 2026-12-10. All numbers come from `reports/b0_summary.json`, `reports/b1_summary.json`,
`reports/b1_eval_rigor.json` (val), `reports/b1_test_report.json` (test) and `experiments/results.csv`.
Agreed choices are in `DECISIONS.md`.

## 1. What Phase 2 built

| Step | Output |
|---|---|
| 1 Data prep | Image zip on Drive (20k subset + hard cases); `BDDDetection` Dataset, 7 classes, 960×540 |
| 2 Eval harness | `src/perception/eval/`: pycocotools in native 1280×720, per class / slice / hard-case tag |
| 3 B0 | COCO Faster R-CNN R50-FPN v2, no training, COCO classes mapped (no rider) |
| 4 Pipeline | Lightning + Hydra + MLflow (Neon), checkpoints on Drive with resume |
| 5 B1 | Fine-tune, 6 epochs, the fixed budget for every ablation |
| 6 Eval rigor | Paired bootstrap CIs, calibration (ECE), TIDE-style error types, failure galleries |
| 7 Protocol + test | 3 B1 seeds, `experiments/protocol.md`, Platt calibration, test set used once |

## 2. Headline: B1 vs B0

Test: 2,480 images, used once. CIs are 95% paired bootstrap, 200 resamples, no score cut-off.

| Metric | B0 val | B1 val | B0 test | B1 test | Δ test [95% CI] |
|---|---|---|---|---|---|
| mAP | 0.250 | 0.340 | 0.251 | 0.337 | **+0.086 [0.074, 0.100]** |
| mAP50 | 0.437 | 0.596 | 0.438 | 0.592 | +0.154 [0.131, 0.179] |
| mAP75 | – | – | 0.239 | 0.325 | +0.086 [0.069, 0.105] |
| mAP_small | 0.070 | 0.112 | 0.069 | 0.115 | +0.047 [0.034, 0.067] |
| AR100 | 0.395 | 0.496 | 0.395 | 0.490 | +0.095 [0.083, 0.108] |

- Val and test agree within 0.003 mAP for both models. We did not overfit to val.
- B1 test mAP CI: [0.321, 0.354].

## 3. Per class (test AP50)

| Class | B0 | B1 | Δ [95% CI] | Note |
|---|---|---|---|---|
| car | 0.695 | 0.803 | +0.109 [0.103, 0.114] | |
| truck | 0.489 | 0.618 | +0.129 [0.105, 0.152] | |
| bus | 0.521 | 0.626 | +0.106 [0.079, 0.139] | |
| person | 0.580 | 0.670 | +0.090 [0.076, 0.104] | |
| rider | 0.000 | 0.484 | +0.484 [0.391, 0.575] | B0 has no rider class; wide CI (few riders) |
| bike | 0.349 | 0.498 | +0.149 [0.086, 0.211] | |
| motor | 0.435 | 0.445 | +0.010 [−0.070, 0.078] | **No clear gain on test** (val CI was [0.010, 0.151]) |

## 4. Slices (test mAP)

| Slice | Images | B0 | B1 | Δ [95% CI] |
|---|---|---|---|---|
| day | 1,306 | 0.273 | 0.355 | +0.083 [0.067, 0.099] |
| night | 964 | 0.194 | 0.295 | +0.101 [0.079, 0.124] |
| dawn/dusk | 204 | 0.246 | 0.331 | +0.085 [0.053, 0.136] |
| rainy | 203 | 0.273 | 0.338 | +0.065 [0.030, 0.114] |
| snowy | 186 | 0.224 | 0.314 | +0.091 [0.061, 0.132] |
| occluded objects | 2,480 | 0.170 | 0.263 | +0.092 [0.079, 0.108] |

Night is still 0.06 below day. Occluded objects and small objects are the weakest groups.

## 5. Seed noise (B1, val, seeds 42 / 43 / 44)

| Metric | Mean ± std | Bar for a real gain (2 × std) |
|---|---|---|
| mAP | 0.3385 ± 0.0014 | 0.0028 |
| mAP_small | 0.1136 ± 0.0016 | 0.0032 |
| rider AP50 | 0.469 ± 0.006 | 0.013 |
| motor AP50 | 0.420 ± 0.027 | 0.054 |

Training is stable for mAP. Motor is the noisy class. Full rule: `experiments/protocol.md`.

## 6. Calibration

"Correct" = true positive at IoU 0.5; detections with score ≥ 0.05; 10 bins.

| Method | Test ECE |
|---|---|
| Raw scores | 0.156 |
| Temperature scaling (T = 1.07) | 0.160 |
| **Platt (a = 0.94, b = −1.55), fit on val** | **0.006** |

- Raw B1 scores are too high: a score of 0.85 is right about 50% of the time.
- Temperature scaling only stretches scores, so it cannot fix a constant offset. Platt adds a shift (b), which fixes it.
- Platt ECE per class on test is 0.007 to 0.036. Platt keeps the ranking, so mAP does not change.
- Plot: `reports/figures/b1_test_reliability.png`.

## 7. Errors (B1, val, score ≥ 0.5)

| Type | Share of confident false positives |
|---|---|
| Localization (right class, IoU 0.1–0.5) | 52% |
| Background | 33% |
| Duplicate | 6% |
| Wrong class | 6% |
| Class + localization | 3% |

- Precision at score ≥ 0.5 is 66%.
- The top wrong-class errors and the largest misses are mostly label noise or objects that are not visible
  (`reports/figures/b1_gallery_cls.png`, `b1_gallery_missed.png`).

## 8. Caveats

- Rider and motor have few boxes (val 151 / 109), so their CIs are wide.
- The hard-case set is only a little harder than val (B1 0.317 vs 0.340). Its tags may need a review.
- Step 6 AR100 CIs were wrong (0.05 score cut-off in resamples). Step 7 uses no cut-off.
- The slice bootstrap with no cut-off is slow (the occluded slice took about 1 h on an A100).

## 9. Candidate ablations for Phase 3 (proposals, not decided)

| Change | Target metric | Evidence |
|---|---|---|
| Higher input size (e.g. native 1280×720) | mAP_small | Small objects at 0.115 |
| Rare-class sampling (e.g. repeat-factor) | rider AP50 | Rider/motor rare (0.35% / 0.23% of boxes) |
| Box-loss change (e.g. GIoU) | mAP75, mAP | Localization is 52% of confident FPs |
| Night / photometric augmentation | night mAP | Night 0.06 below day |

Each change follows `experiments/protocol.md`: 2 seeds, val only, the 2 × std bar and a CI that excludes 0.
Platt scaling is a post-processing step for serving, not an ablation.
