# Phase 5 summary: tracking, ONNX, fp16 / INT8, end-to-end speed

Date: 2026-12-14. All numbers come from `reports/mot_data_summary.json`, `reports/mot_detections_summary.json`,
`experiments/track_tune.csv` / `track_best.json`, `reports/track_report.csv` / `track_report_ci.csv` /
`track_report.json` (tracking), `reports/build_table.csv` / `build_summary.json` (T4 builds),
`reports/cpu_build_table.csv` (laptop CPU) and `reports/end_to_end_table.csv` / `end_to_end_summary.json`
(end-to-end). The ONNX parity numbers are in DECISIONS "Phase 5 step 5 result". Agreed choices are in `DECISIONS.md`.
Model in every step: **D1 s42 + Platt (a = 0.951, b = −1.474)** (DECISIONS "Model to serve").
GPU work ran on Google Colab (T4). CPU-heavy work ran on the laptop (16 threads).

## 1. What was built

| Step | What | Where |
|---|---|---|
| 1 | BDD100K MOT 2020 val: 200 videos, 39,973 frames (5 fps), labels = MASA COCO copy; checks, leak check, split 50 tune / 150 report videos | `perception.track.mot_data` (laptop) |
| 2 | Detection cache: D1 + Platt + distances on every frame, one Parquet per video | `21_mot_detections` (T4) |
| 3 | Own ByteTrack (per class, Kalman, 2-stage matching) + IoU-only baseline + TrackEval wrapper (HOTA, MOTA, IDF1) | `perception.track.*` |
| 4 | Tune on 50 videos, report once on 150 | `scripts/track_local.py` (laptop) |
| 5 | ONNX export (detections + depth map) + parity vs PyTorch | `19_onnx_export` (T4) |
| 6 | Speed builds: PyTorch fp32 / fp16, ORT CUDA, TensorRT trunk fp16 / INT8; laptop CPU fp32 / INT8 | `20_builds` (T4), `scripts/cpu_builds_local.py` |
| 7 | End-to-end pipeline: JPEG → model → Platt + distances → ByteTrack, per-stage timing | `22_end_to_end` (T4) |

## 2. Tracking data and detections (steps 1–2)

| | Tune | Report |
|---|---|---|
| Videos | 50 (27 day, 18 night, 5 dawn/dusk) | 150 (81 day, 53 night, 15 dawn/dusk, 1 undefined) |
| Frames | 9,818 | 30,155 |
| Label boxes (our 7 classes) | 101,456 | 341,058 |
| Label tracks | 4,151 | 13,843 |

- All 200 videos are BDD official val. None is in our train or val split. 43 share a keyframe with our test split
  (keyframe only, no training leak).
- Thin classes (tracks, all 200 videos): motorcycle 44, rider 134, bus 196, bicycle 244. Their results have wide CIs.
- Detections: 1,437,536 boxes (raw score ≥ 0.05), 36 per frame (labels: 11). By Platt score: 383,948 ≥ 0.5.
  Median box distance 54 m.

## 3. Tracking (steps 3–4)

**Tune (50 videos, 80 settings per tracker, select by HOTA over all boxes):**

| Tracker | Best settings (score threshold / match IoU / buffer) | HOTA | IDF1 | ID switches |
|---|---|---|---|---|
| ByteTrack | 0.40 / 0.05 / 3 frames (0.6 s) | 0.547 | 0.633 | 3,979 |
| IoU-only | 0.40 / 0.10 / 3 frames | 0.532 | 0.609 | 5,138 |

The best values are at the low edge of the grid, but the curve is flat there (top 5 within 0.001 HOTA). Low match
IoU fits 5 fps video: objects move far between frames.

**Report, used once (150 videos; Δ = ByteTrack − IoU-only, 95% CI from a paired video bootstrap, 200 resamples):**

| Metric | ByteTrack | IoU-only | Δ [95% CI] |
|---|---|---|---|
| HOTA, all boxes | **0.514** | 0.502 | +0.012 [+0.009, +0.015] |
| IDF1, all boxes | **0.590** | 0.569 | +0.021 [+0.017, +0.025] |
| MOTA, all boxes | **0.530** | 0.521 | +0.009 [+0.006, +0.011] |
| HOTA, class mean | **0.376** | 0.359 | +0.017 [+0.011, +0.024] |
| IDF1, class mean | **0.440** | 0.420 | +0.020 [+0.011, +0.029] |

Per class and slice (HOTA, ByteTrack / IoU-only):

| Class | Label boxes | HOTA | IDF1 |
|---|---|---|---|
| car | 260,235 | 0.550 / 0.540 | 0.631 / 0.613 |
| bus | 6,584 | 0.485 / 0.472 | 0.558 / 0.536 |
| truck | 21,094 | 0.414 / 0.396 | 0.455 / 0.433 |
| motorcycle | 541 | 0.352 / 0.351 | 0.490 / 0.501 |
| pedestrian | 47,423 | 0.340 / 0.310 | 0.407 / 0.364 |
| bicycle | 3,397 | 0.261 / 0.226 | 0.281 / 0.249 |
| rider | 1,784 | 0.230 / 0.219 | 0.257 / 0.245 |

| Slice | HOTA all boxes | Δ HOTA [95% CI] | Δ MOTA [95% CI] |
|---|---|---|---|
| Day | 0.515 / 0.501 | +0.014 [+0.010, +0.017] | +0.011 [+0.007, +0.013] |
| Night | 0.513 / 0.504 | +0.008 [+0.005, +0.012] | +0.004 [−0.001, +0.009] |

- ByteTrack wins mostly on **identity** (IDF1 +0.021, 23% fewer ID switches on tune). Its second stage keeps tracks
  alive through low-score frames.
- Largest gains: pedestrian (+0.030 HOTA), bicycle (+0.035). Motorcycle: no gain (541 boxes, too few to tell).
- Night tracking is as good as day for all boxes. The gain is smaller at night, and night MOTA shows no clear effect.
- Report HOTA (0.514) is below tune HOTA (0.547): other videos, and the settings were picked on tune.

## 4. ONNX export (step 5)

TorchScript exporter, opset 17, one image in (3 × 720 × 1280), boxes / scores / labels / depth out; resize,
normalize and NMS are inside the graph. Parity vs PyTorch fp32 on 200 val images: boxes matched 100%,
max box diff 0.003 px, max score diff 1.8e-5, max depth diff 1e-5, mAP 0.4151 vs 0.4151. **All pass.**

## 5. Speed builds (step 6)

**T4, batch 1, 1280×720, model only, all 2,500 val images.** Pass rule: mAP loss ≤ 0.01 vs ORT CUDA fp32.
Target p50 < 40 ms (25 FPS).

| Build | mAP | Δ mAP | Depth δ1 / AbsRel vs fp32 | p50 ms | p95 ms | Speed-up | Pass |
|---|---|---|---|---|---|---|---|
| PyTorch fp32 | 0.3567 | 0.0000 | – | 172.0 | 176.3 | 1.02× | yes |
| PyTorch fp16 (autocast) | 0.3562 | −0.0005 | 1.000 / 0.001 | 76.7 | 79.6 | 2.29× | yes |
| ORT CUDA fp32 | 0.3567 | – | 1.000 / 0.000 | 175.7 | 179.0 | 1.00× | yes |
| **TensorRT trunk fp16** | **0.3560** | −0.0007 | 1.000 / 0.001 | **56.6** | **59.5** | **3.11×** | yes |
| TensorRT trunk INT8 | 0.3552 | −0.0015 | 0.997 / 0.026 | 53.4 | 56.3 | 3.29× | yes |

- **Full-graph TensorRT failed.** TensorRT's ONNX parser rejects the RPN / RoI head parts of Faster R-CNN, and the
  Colab process crashed. This happens on any GPU, so Modal would not help. Fallback: TensorRT runs the **trunk**
  (normalize, ResNet-50 + FPN, depth head), PyTorch fp16 runs the heads.
- **Build to serve = TensorRT trunk fp16.** INT8 is only 3 ms faster, needs a calibration file, and its depth error
  is 25× larger.
- No build meets the 40 ms target (section 6 shows why).

**Laptop CPU only (AMD Ryzen, Zen 3, 16 threads, ONNX Runtime 1.32), 500 val images:**

| Build | mAP | Δ mAP | p50 ms | p95 ms | Speed-up | Pass |
|---|---|---|---|---|---|---|
| ORT fp32 | 0.388 | – | 2,716 | 4,830 | 1.00× | – |
| ORT INT8, TensorRT style (int8 symmetric activations) | 0.365 | −0.023 | 2,549 | 2,720 | 1.07× | no |
| ORT INT8, CPU style (uint8 activations) | 0.379 | −0.008 | 1,383 | 1,495 | 1.96× | yes |

- CPU mAP is on 500 images: compare only within this table.
- On a CPU, use the CPU-style INT8 file. But even that is **0.7 FPS: CPU serving is not viable for live video.**
- INT8 loses more mAP on the CPU than on the T4. A likely reason: on the CPU the whole graph is INT8, heads included
  (not tested).

## 6. End-to-end pipeline (step 7)

T4, 10 tune videos (6 day, 4 night; 1,824 frames), one frame at a time. Pipeline: JPEG decode → TensorRT trunk
fp16 → PyTorch fp16 heads → Platt + distances → ByteTrack (step 4 settings), all in one process.

| Stage (ms) | Serial p50 | Serial p95 | Overlapped p50 | Overlapped p95 |
|---|---|---|---|---|
| JPEG decode (CPU) | 11.3 | 17.2 | 14.3 (2nd thread) | 31.1 |
| Trunk (TensorRT fp16) | 19.1 | 21.1 | 22.2 | 25.9 |
| Heads + postprocess (PyTorch fp16) | **36.7** | 40.4 | **40.0** | 42.9 |
| Platt + distances | 1.8 | 3.4 | 1.8 | 3.4 |
| ByteTrack | 1.9 | 3.2 | 1.8 | 3.3 |
| **Total per frame (main thread)** | **71.9** | 79.3 | **66.4** | 72.2 |
| **FPS (frames / wall time)** | **13.8** | | **14.9** | |

- **End-to-end: 14.9 FPS** (overlapped). This is about 3× the 5 fps of the BDD100K videos, but below the
  25 FPS target.
- **The heads are the bottleneck:** 37–40 ms, about 55% of a frame. The TensorRT trunk takes only 19–22 ms.
  Platt, distances and the tracker together take under 4 ms.
- Overlapping the decode saves 5.5 ms per frame, not the full 11 ms: the decode thread competes with the main thread
  for the CPU (trunk and heads get ~3 ms slower each).
- Day and night speed are the same (median 66 ms each, overlapped).

## 7. Takeaways

1. **Tracking:** ByteTrack beats IoU-only, clearly but by a small margin (HOTA +0.012, IDF1 +0.021), mostly by
   keeping identities. Pedestrians gain the most. Rider, bicycle and motorcycle stay weak (HOTA 0.23–0.35).
2. **Export:** the ONNX graph matches PyTorch exactly. Full-graph TensorRT does not work for this Faster R-CNN.
   TensorRT for the trunk does, and it gives 3.1× over fp32 at no measurable mAP cost.
3. **Serve (week 7):** D1 s42 + Platt, TensorRT trunk fp16 + PyTorch fp16 heads, ByteTrack (0.40 / 0.05 / 3)
   on a GPU, at ~15 FPS end to end on a T4. CPU serving only for single images or offline jobs.
4. **Next speed-up target: the heads, not INT8.** Options: fewer RPN proposals at test time (1000 → 300), or the
   RoI box head in TensorRT. INT8 on the trunk saves only 3 ms.
5. **Open limits:** 40 ms target not met (66 ms); thin classes have wide CIs; MOT labels are a third-party COCO copy
   (checked: 200 videos, 39,973 frames, checksum matches); depth still distilled from a teacher (Phase 4).
