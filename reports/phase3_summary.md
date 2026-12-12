# Phase 3 summary: ablations and B2

Date: 2026-12-12. All numbers come from `experiments/results.csv`, `reports/<exp>_report.csv`,
`reports/<exp>_summary.json` (val) and `reports/b2_test_report.json` (test). Rules:
`experiments/protocol.md`. Agreed choices are in `DECISIONS.md`.

## 1. Ablation table (val, vs B1)

One change at a time on the B1 recipe (6 epochs, batch 8). B1 = 3 seeds; A2/A3 = 2 seeds; A1 = 3 seeds.
A **gain** needs mean Δ > 2 × B1 seed std **and** a paired-bootstrap 95% CI (200 resamples) above 0.

| Run | Change | Target | Target Δ [95% CI] | mAP | Δ mAP [95% CI] | Verdict |
|---|---|---|---|---|---|---|
| B0 | COCO weights, no training | – | – | 0.250 | – | reference |
| B1 | fine-tune, 960×540 | – | – | 0.3385 ± 0.0014 | – | baseline |
| A1 | input 1280×720 (native) | mAP_small | +0.031 [+0.020, +0.050] | 0.3579 ± 0.0025 | +0.019 [+0.010, +0.028] | **gain** |
| A2 | repeat-factor sampling, t = 0.2 | rider AP50 | +0.005 [−0.021, +0.040] | 0.3376 | −0.001 [−0.012, +0.003] | no clear effect |
| A3 | GIoU ROI box loss, weight 10 | mAP75 | −0.000 [−0.007, +0.019] | 0.3368 | −0.002 [−0.006, +0.008] | no clear effect |

Notes:
- A1 also gains on mAP50, car, truck, person and bike AP50 (val); costs ~1.8× pixels (~3 h vs ~2 h per seed on L4).
- A2 slightly lowered car and truck AP50 (CI below 0, Δ just under the bar): common images are drawn less often.
- A3 matches mmdetection's small COCO effect (+0.2 mAP); its two seeds spread more than B1's.

## 2. B2 = A1 recipe

Only A1 passed, so B2 = `configs/experiment/a1_size.yaml`, runs `a1_size_s42/43/44` (seeds 42 and 43 are the A1
runs). B2 for test and deployment = `a1_size_s42`.

## 3. Test, used once (2,480 images; B1 s42 vs B2 s42; paired bootstrap, 200 resamples, no score cut-off)

| Metric | B1 test | B2 test [95% CI] | Δ [95% CI] |
|---|---|---|---|
| mAP | 0.337 | 0.355 [0.341, 0.373] | **+0.018 [+0.010, +0.027]** |
| mAP50 | 0.592 | 0.626 | +0.034 [+0.015, +0.051] |
| mAP75 | 0.325 | 0.338 | +0.013 [−0.003, +0.031] |
| mAP_small | 0.115 | 0.138 | **+0.023 [+0.011, +0.034]** |
| AR100 | 0.490 | 0.510 | +0.019 [+0.011, +0.027] |

- Val vs test for B2: 0.359 vs 0.355 mAP. Like B1, no sign of overfitting to val.

Per class (test AP50):

| Class | B1 | B2 | Δ [95% CI] |
|---|---|---|---|
| car | 0.803 | 0.822 | +0.018 [+0.016, +0.023] |
| truck | 0.618 | 0.639 | +0.021 [+0.002, +0.039] |
| bus | 0.626 | 0.664 | +0.038 [+0.014, +0.060] |
| person | 0.670 | 0.703 | +0.033 [+0.023, +0.046] |
| rider | 0.484 | 0.537 | +0.053 [+0.015, +0.084] |
| bike | 0.498 | 0.523 | +0.025 [−0.041, +0.089] |
| motor | 0.445 | 0.491 | +0.047 [−0.014, +0.125] |

Per slice (test mAP):

| Slice | Images | B1 | B2 | Δ [95% CI] |
|---|---|---|---|---|
| day | 1,306 | 0.355 | 0.374 | +0.019 [+0.011, +0.027] |
| night | 964 | 0.295 | 0.310 | +0.014 [−0.003, +0.033] |
| dawn/dusk | 204 | 0.331 | 0.346 | +0.015 [−0.018, +0.048] |
| rainy | 203 | 0.338 | 0.388 | +0.051 [+0.014, +0.101] |
| snowy | 186 | 0.314 | 0.321 | +0.007 [−0.018, +0.032] |
| occluded boxes | 2,480 | 0.263 | 0.279 | +0.016 [+0.009, +0.027] |

## 4. Calibration (B2; Platt refit on B2's val, checked on test)

Detections ≥ 0.05, correct = TP at IoU 0.5, 10 bins.

| | B1 (Phase 2) | B2 |
|---|---|---|
| Platt a, b | 0.940, −1.548 | 0.929, −1.414 |
| Test ECE raw | 0.156 | 0.137 |
| Test ECE, temperature | 0.160 | 0.141 |
| Test ECE, Platt | 0.006 | **0.005** |

Per class after Platt: all ≤ 0.047 (worst: motor 0.047, rider 0.039; few detections).
Figure: `reports/figures/b2_test_reliability.png`.

## 6. Ray Tune demo (step 6, trends only)

A full sweep was skipped (~25–35 L4 h; a gain would likely sit below seed noise, and test is already used).
Instead, a small demo: 8 trials, lr 0.003–0.03 × weight decay 1e-5–1e-3 (log-uniform, seeded random search),
trial 1 = defaults. Budget per trial: 2 epochs, 960×540, 3,000 train / 1,000 val images, 1 seed. One L4,
~13.4 min per trial (~1.8 h). Files: `reports/tune_demo_results.csv`, `reports/tune_demo_summary.json`.
These numbers are **not comparable** to the 6-epoch ablations.

| lr | weight decay | val mAP | val mAP_small |
|---|---|---|---|
| **0.010 (default)** | **1.0e-4** | **0.249** | 0.076 |
| 0.013 | 4.4e-4 | 0.247 | 0.085 |
| 0.018 | 7.5e-5 | 0.244 | 0.085 |
| 0.007 | 7.1e-4 | 0.243 | 0.080 |
| 0.017 | 3.7e-4 | 0.241 | 0.090 |
| 0.022 | 2.5e-4 | 0.239 | 0.093 |
| 0.004 | 8.0e-5 | 0.228 | 0.079 |
| 0.004 | 8.9e-4 | 0.227 | 0.082 |

Trends:
- The default (lr 0.01, wd 1e-4) was the best trial. No reason to change the recipe.
- Low lr (~0.004) is clearly worse (−0.02 mAP); lr 0.007–0.022 lies within ~0.01 of the default.
- Weight decay shows no clear pattern in this range.
- Higher lr gave slightly higher mAP_small, but this is 1 seed on 1,000 images: noise is likely.

## 7. Takeaways

1. Input resolution was the only lever that mattered at this budget: +0.018 test mAP, mainly from small objects.
2. Rare-class sampling and GIoU did not beat seed noise; both are kept in code (off by default) for later.
3. B2 is calibrated by Platt as well as B1 was; the refit parameters must ship with the B2 checkpoint.
4. The Ray Tune demo found no better lr / weight decay than the defaults.

`train_hours` in the summaries is MLflow start → end, so a resumed run (a1_size_s42: 14.2 h) includes idle time.
