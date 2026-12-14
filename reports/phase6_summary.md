# Phase 6 summary: serving, model registry, load test, CI/CD

Date: 2026-12-14. Numbers come from `reports/model_card.json` (registry), `reports/serve_check.json`
(Modal T4 check), `reports/load_test.json` + `reports/locust/` (Locust) and the GitHub Actions runs of
commit b0c0994 (CI/CD). Agreed choices are in `DECISIONS.md` ("Phase 6 ..." rows).
Served model: **D1 s42 + Platt (a = 0.951, b = −1.474)**, TensorRT trunk fp16 + PyTorch fp16 heads,
ByteTrack 0.40 / 0.05 / 3 (DECISIONS "Phase 5 serving stack").
Scope (DECISIONS "Phase 6 scope"): plan doc week 7 + MLflow model registry. Airflow and the promotion gate
(week 8) are Phase 7.

## 1. What was built

| Step | What | Where |
|---|---|---|
| 1 | Serving core: image bytes → objects `[track_id, class, bbox, confidence, est_distance_m]`; GPU backend (TensorRT trunk + PyTorch heads) and CPU backend (full-graph ONNX); one ByteTrack per stream | `src/perception/serve/{config,engine}.py`, `configs/serve/` |
| 2 | FastAPI app: `POST /predict`, `WS /stream`, `/health`, `/ready`, `/version`; model loads in the background; `Server-Timing` header | `src/perception/serve/app.py` |
| 3 | MLflow model registry: `perception-d1` v1, alias `production`; bundle (slim ckpt, trunk ONNX, full ONNX, model card) with sha256 checks | `src/perception/serve/registry.py`, `notebooks/23_register_model.ipynb` |
| 4 | Docker: CPU image (CI) and GPU image (CUDA 13, TensorRT); model mounted, never in the image; non-root | `deploy/docker/` |
| 5 | GPU service: Modal T4 web endpoint from the GPU image, proxy auth, TensorRT engine cache on a Modal Volume | `modal_app/serve.py` |
| 6 | Load test: Locust (headless, in a Modal CPU container) against the T4 endpoint | `deploy/load/locustfile.py`, `--step load` |
| 7 | CI/CD: ruff + pytest on every push; CPU image build, smoke test, golden-clip regression gate, push to GHCR | `.github/workflows/`, `src/perception/serve/golden.py` |

No Docker Desktop and no installs on the laptop (DECISIONS "Phase 6 platform"): the CPU image is built on
GitHub Actions, the GPU image on Modal.

## 2. Model registry (step 3)

| | |
|---|---|
| Registered model | `perception-d1` version 1, alias `production` (MLflow on Neon, files on Drive) |
| Run | `d1_s42_serving` (`a32219fe005548508aecb72f5f7ccc2e`), experiment `perception-detector` |
| Bundle | slim ckpt 179 MB (from 358 MB, same weights), trunk ONNX 113 MB, full ONNX 179 MB, `model_card.json` |
| Lineage in the card | training run, seed, git commit, DVC md5 of splits and hard cases, Platt fit, tracker tuning set |
| Metrics in the card | test mAP 0.359, ECE 0.005 (Platt), depth δ<1.25 0.945, HOTA 0.514, IDF1 0.590, 14.9 FPS (T4) |
| Licence label | non-commercial (depth head distilled from Depth Anything V2 Large, CC-BY-NC-4.0) |

Every consumer (Modal setup, CI) checks the sha256 of each file against the card.

## 3. Docker images (step 4)

| Image | Base | Backend | Size | Built on |
|---|---|---|---|---|
| CPU | `python:3.11-slim` + CPU torch + ONNX Runtime 1.32 | full-graph ONNX fp32 (1.4–2.7 s per frame) | 448 MB compressed / 2.0 GB | GitHub Actions |
| GPU | `python:3.11-slim` + torch cu130 + onnxruntime-gpu (CUDA 13) + TensorRT 10 | TensorRT trunk fp16 + PyTorch fp16 heads | – | Modal |

The GPU image is CUDA 13 throughout. ONNX Runtime 1.32 no longer names its CUDA version, so the Phase 5
notebooks had silently fallen back to TensorRT cu12 libraries.

## 4. GPU endpoint on a Modal T4 (step 5)

Golden clip `b1cac6a7-04e33135` (106 day frames, tune set), sent one frame at a time over the WebSocket.

| | p50 | p95 |
|---|---|---|
| Server time per frame (model + post + track) | **63.7 ms** | 86.8 ms |
| – model | 60.8 ms | 83.3 ms |
| – Platt + distances | 1.5 ms | 1.9 ms |
| – ByteTrack | 1.4 ms | 1.8 ms |
| JPEG decode | 15.2 ms | 16.4 ms |
| Client round trip (WebSocket) | 165 ms | 190 ms |

- Pass rule: server p50 ≤ 1.2 × notebook 22 (65.8 ms) = 79 ms. **Pass.**
- About 85 ms of each round trip is network and Modal's proxy (client in Modal's region).
- Cold start: the TensorRT engine builds once (168 s) into the Volume; after that the model loads in 19 s.
- Without a Modal proxy key: 401.

## 5. Load test (step 6)

Locust in a Modal CPU container, 1 T4 container, 2 min per level, **0 failures in every level**.

**WebSocket streams, each sending 5 FPS (the BDD camera rate):**

| Streams | Total frames/s | FPS per stream | Real time (≥ 4.75) | Client p50 / p95 | Server p50 |
|---|---|---|---|---|---|
| 1 | 5.0 | 4.97 | yes | 180 / 190 ms | 83 ms |
| 2 | 10.0 | 4.98 | yes | 170 / 200 ms | 67 ms |
| 4 | 13.8 | 3.45 | no | 290 / 290 ms | 160 ms |
| 8 | 13.9 | 1.74 | no | 570 / 590 ms | 460 ms |

**REST `/predict`, no wait between requests:**

| Users | Requests/s | Client p50 / p95 | Server p50 |
|---|---|---|---|
| 1 | 3.7 | 270 / 280 ms | 86 ms |
| 2 | 8.3 | 240 / 260 ms | 65 ms |
| 4 | 13.8 | 280 / 330 ms | 100 ms |
| 8 | 14.1 | 570 / 580 ms | 380 ms |

- One T4 tops out at **~14 frames/s**, the same as notebook 22 (14.9 FPS). The model is the limit, not the API.
- Capacity: **2 live 5 FPS cameras per T4.** A third would need 15 frames/s, at the limit.
- "Server" time includes the wait for the model lock, so it grows with load.

## 6. CI/CD (step 7)

| Workflow | When | Steps | Result (commit b0c0994) |
|---|---|---|---|
| `ci` | every push / PR | ruff 0.17.6 on every .py file (notebooks excluded); pytest on CPU | green; 219 pass, 1 skip (Ray) |
| `docker-cpu` | push / PR touching the image | build → smoke test (no model) → smoke test (model) → golden-clip gate → push to GHCR (`main` only) | green; pushed `ghcr.io/prathyush-sinha/perception-service-cpu:b0c0994592c0` + `:latest` |

**Golden-clip gate:** the CPU image runs the full-graph ONNX model on the first 10 frames of the golden clip and
compares with `tests/golden/expected_d1_v1.json` (162 `/predict` objects, 140 tracked objects, 15 track ids).
Objects match by class and IoU; tolerances: box IoU ≥ 0.98, confidence ± 0.01, distance ± 2% (or 0.5 m); objects
within 0.02 of a threshold may come and go; track ids must keep a one-to-one mapping. The model file must have the
registry v1 sha256. The image is pushed only after the gate passes.

**Public repo:** the model and the frames are never in git or on GitHub (licences: BDD100K, CC-BY-NC). CI
downloads them from the private Modal Volume with a Modal token in the repo's Actions secrets. Pull requests from
forks get no secrets and skip the model steps. A scan of all 60 commits found no secrets
(DECISIONS "Phase 6 step 7 change (public repo)").

Fixed on the way: ruff 0.17 findings in 55 older files; the TrackEval `np.bool` patch (it broke pandas later in
the same process); `importorskip("locust")` hung a full pytest run.

## 7. Limits

- **GPU only for live video.** The CPU image (1.4–2.7 s per frame) is for CI and checks.
- **2 live streams per T4.** More streams need more containers (`max_containers` is 1 now) or a faster model.
- **The heads are the bottleneck** (about 55% of model time, PyTorch fp16; TensorRT could not parse them).
- **Cold start:** 19 s model load when the container starts (it stops after 5 idle minutes).
- **Licences:** non-commercial use only (Depth Anything V2 Large teacher, BDD100K data).
- The golden gate checks that the outputs do not change. It does not measure accuracy.

## 8. Next (Phase 7 candidates, not agreed yet)

- Plan doc week 8: Airflow pipeline and a promotion gate (a new registry version must beat `production` on
  the agreed metrics before the alias moves).
- Speed work on the heads, cheapest first: fewer RPN proposals (1,000 → 300, check val mAP), CUDA graphs /
  `torch.compile` on the box head, box MLP in TensorRT, batching across streams.
