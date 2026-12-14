# Serving images (Phase 6, steps 4 and 7)

| Image | Dockerfile | Backend | Built and run on |
|---|---|---|---|
| CPU | `Dockerfile.cpu` | `onnx_cpu` (full-graph ONNX, ~1.4-2.7 s per frame) | GitHub Actions (`.github/workflows/docker-cpu.yml`) |
| GPU | `Dockerfile.gpu` | `trt_hybrid` (TensorRT trunk fp16 + PyTorch fp16 heads, ~15 FPS on a T4) | Modal (step 5) |

Build from the repo root (the `.dockerignore` keeps the context to `src/`, `configs/serve/`, `deploy/docker/`).

## Model files

Not in the image. Mount the registry bundle (`models:/perception-d1@production`, see
`src/perception/serve/registry.py`) at `/models/d1_s42`:

    best.ckpt  d1_s42_trunk_fp32.onnx  d1_s42_fp32.onnx  model_card.json

The CPU image needs only `d1_s42_fp32.onnx` (+ `model_card.json` for `/version`).
The GPU image also writes the TensorRT engine cache (`trt_cache/`) and the COCO weights
(`torch_home/`) there, so mount it writable on a volume.

## Run (CPU)

    docker run -p 8000:8000 -v /path/to/bundle:/models/d1_s42:ro perception-service:cpu
    curl localhost:8000/ready
    curl -H "Content-Type: image/jpeg" --data-binary @frame.jpg localhost:8000/predict

## Smoke test

    deploy/docker/smoke.sh perception-service:cpu                       # no model: /ready 503
    deploy/docker/smoke.sh perception-service:cpu /path/to/bundle a.jpg # model: /ready 200, /predict

Environment: `PERCEPTION_SERVE_CONFIG`, `PERCEPTION_MODEL_DIR`, `PERCEPTION_BACKEND`, `GIT_COMMIT`.

## CI and CD (step 7)

| Workflow | When | What |
|---|---|---|
| `ci.yml` | every push / PR | `ruff check .` (ruff 0.17.6, notebooks excluded), `pytest` on CPU (no model, no data) |
| `docker-cpu.yml` | push / PR touching the image | build, smoke test without and with the model, golden-clip gate; on `main`: push to `ghcr.io/<owner>/perception-service-cpu:<sha>` and `:latest` |

Golden-clip gate (`src/perception/serve/golden.py`): the CPU image runs the full-graph ONNX
model on the first 10 frames of the golden clip and compares `/predict` objects and stream
track ids with `tests/golden/expected_d1_v1.json` (class + IoU matching; tolerances in the file).

The model and the 10 frames are never in git or in this public repo (licences: BDD100K
images; depth head distilled from Depth Anything V2 Large, CC-BY-NC, so non-commercial use
only). They stay in the private Modal Volume `perception-serving`; CI downloads them with a
Modal token kept in the repo's Actions secrets (never shown in logs, not given to fork PRs:
there the model steps are skipped and nothing is pushed).

1. `modal run modal_app/serve.py --step golden` (CPU on Modal, a few minutes): writes
   `tests/golden/expected_d1_v1.json` and the Volume file `golden_ci/golden-ci-d1-v1.tar.gz`
   (`model/d1_s42_fp32.onnx`, `model/model_card.json`, `frames/*.jpg`; ~170 MB).
2. Modal: Settings > API Tokens > New token (name it e.g. `github-ci`). GitHub repo >
   Settings > Secrets and variables > Actions > New repository secret: `MODAL_TOKEN_ID`
   (the `ak-...` value) and `MODAL_TOKEN_SECRET` (the `as-...` value).
3. Commit `tests/golden/expected_d1_v1.json`. The next push runs the gate.

New model version (`perception-d1` v2): repeat with a new asset / expected file name and
update `GOLDEN_*` in `docker-cpu.yml` and `modal_app/serve.py`.

Run the gate by hand (model bundle + frames on disk):

    docker run --rm -v /path/model:/models/d1_s42:ro -v /path/frames:/golden:ro \
      -v $PWD/tests/golden:/expected:ro perception-service:cpu \
      python -m perception.serve.golden check --frames /golden --expected /expected/expected_d1_v1.json
