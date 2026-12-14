# Serving images (Phase 6, step 4)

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
