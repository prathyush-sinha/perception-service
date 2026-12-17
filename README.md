# perception-service

[![ci](https://github.com/prathyush-sinha/perception-service/actions/workflows/ci.yml/badge.svg)](https://github.com/prathyush-sinha/perception-service/actions/workflows/ci.yml)
[![docker-cpu](https://github.com/prathyush-sinha/perception-service/actions/workflows/docker-cpu.yml/badge.svg)](https://github.com/prathyush-sinha/perception-service/actions/workflows/docker-cpu.yml)

Driving-scene perception on BDD100K dashcam video. For every car, pedestrian and cyclist in a frame, the service
returns a **box, a class, a calibrated confidence, a track id and an estimated distance in metres**. It is an
end-to-end ML engineering and MLOps project: data pipeline, training with ablations, evaluation with confidence
intervals, a distilled depth head, tracking, model optimisation, a model registry, a GPU web service, a load test,
CI/CD and an Airflow retrain pipeline that ends in a promotion gate. Full write-up: [`reports/final_report.md`](reports/final_report.md).

```json
{"track_id": 7, "class": "car", "bbox": [612.0, 341.5, 701.2, 402.8], "confidence": 0.93, "est_distance_m": 24.1}
```
<img width="1362" height="806" alt="Screenshot 2026-12-16 012938" src="https://github.com/user-attachments/assets/de7caaac-5904-49e5-97e8-3995b6fba67c" />


## Results

| Area | Result (held-out test set unless noted) |
|---|---|
| Detection (Faster R-CNN v2, ResNet-50 FPN) | mAP **0.359** (COCO baseline 0.251); native 1280×720 input +0.018 mAP vs 960×540 |
| Calibration | Platt scaling: ECE 0.156 → **0.005** |
| Distance (depth head, one network with the detector) | δ<1.25 **0.945** vs the Depth Anything V2 Large teacher (separate small depth model: 0.751; at night 0.930 vs 0.471), +9 ms |
| Tracking (own ByteTrack, 150 BDD MOT videos) | HOTA **0.514**, IDF1 0.590 (IoU-only tracker: 0.502 / 0.569) |
| Speed (T4) | TensorRT fp16 trunk: model 57 ms → **14.9 FPS** end to end (PyTorch fp32: 172 ms) |
| Service (Modal T4) | server p50 **64 ms** per frame; ~14 frames/s per GPU = **2 live 5 FPS cameras**; 0 errors under load |
| Retrain pipeline (Airflow on Modal) | validate → train → evaluate → register → gate, 4 h 34 min end to end; a same-recipe retrain was correctly **rejected** (Δ mAP +0.003, within noise) |

Every comparison uses fixed splits, several seeds and paired bootstrap CIs (`experiments/protocol.md`).
Ablations that did not help are kept too (re-sampling rare classes, GIoU box loss: no clear effect).

## Examples

Red = prediction, green = ground truth. Photos are BDD100K validation frames.

| Right place, wrong class (detector errors) | Missed objects (detector errors) |
|---|---|
| ![Detector errors: right box, wrong class](reports/figures/b1_gallery_cls.png) | ![Detector errors: missed objects](reports/figures/b1_gallery_missed.png) |

| Distance per object: L = teacher (Large), D1 = our depth head, S = small depth model | Depth teacher check: Depth Anything V2 Large vs Small |
|---|---|
| ![Distance estimates per object, day and night](reports/figures/depth_gallery.png) | ![Depth teacher check, Large vs Small](reports/figures/teacher_check.png) |

## How it works

```mermaid
flowchart LR
    subgraph Data
        A[BDD100K on Drive] --> B[PySpark manifest<br/>Parquet]
        B --> C[(Neon Postgres<br/>slice queries)]
        B --> D[Pandera checks]
        D --> E[DVC splits +<br/>hard-case set]
    end
    subgraph Model
        E --> F[Lightning + Hydra training<br/>Colab / Modal GPUs]
        F --> G[MLflow tracking<br/>+ registry]
        H[Depth Anything V2 Large<br/>pseudo-labels] --> F
        G --> I[ONNX / TensorRT builds]
    end
    subgraph Serving
        I --> J[FastAPI: /predict, WS /stream<br/>Platt + distance + ByteTrack]
        J --> K[GPU image on Modal T4]
        J --> L[CPU image on GHCR]
    end
    subgraph Retrain
        N[Airflow DAG on Modal:<br/>validate, train, evaluate] --> O{Promotion gate}
        O -- promote --> P[registry alias<br/>production]
        O -- reject --> Q[stays candidate]
    end
    G --> N
    P --> K
    M[GitHub Actions: ruff, pytest,<br/>golden-clip gate] --> L
```

| Phase | What | Summary |
|---|---|---|
| 1 Data | PySpark manifest (80k images, 1.47M boxes), Neon, Pandera, DVC splits (15,020 / 2,500 / 2,480) + 3,157 hard cases | `DECISIONS.md` |
| 2 Baseline + eval rigor | COCO baseline, fine-tune, per-slice CIs, calibration, failure gallery, protocol | [`reports/phase2_summary.md`](reports/phase2_summary.md) |
| 3 Ablations | input size, rare-class re-sampling, GIoU loss, Ray Tune demo | [`reports/phase3_summary.md`](reports/phase3_summary.md) |
| 4 Distance | depth head distilled from Depth Anything V2 Large, joint vs separate model | [`reports/phase4_summary.md`](reports/phase4_summary.md) |
| 5 Tracking + speed | ByteTrack + TrackEval, ONNX, fp16 / INT8, TensorRT, end-to-end FPS | [`reports/phase5_summary.md`](reports/phase5_summary.md) |
| 6 Serving + MLOps | FastAPI, MLflow registry, Docker, Modal T4, Locust, CI/CD | [`reports/phase6_summary.md`](reports/phase6_summary.md) |
| 7 Retrain pipeline | Airflow 3.4.1 on Modal, promotion gate (val + hard cases, slices, depth, golden, speed) | [`reports/phase7_summary.md`](reports/phase7_summary.md) |

The whole project in one document: [`reports/final_report.md`](reports/final_report.md).

All choices and results, with dates, are in [`DECISIONS.md`](DECISIONS.md).

## API

| Endpoint | Use |
|---|---|
| `POST /predict` | one image (JPEG / PNG body or multipart `file`), `?min_confidence=0.5` → objects (no track id) |
| `WS /stream` | send JPEG frames in order → objects with track ids (one tracker per connection); text `reset` starts over |
| `GET /health`, `/ready` | process up; model loaded |
| `GET /version` | model name, registry version, git commit, model card |

## Run it

The model weights are not in this repo (see Licence). With a model bundle in `./bundle`:

    docker run -p 8000:8000 -v $PWD/bundle:/models/d1_s42:ro ghcr.io/prathyush-sinha/perception-service-cpu:latest
    curl -H "Content-Type: image/jpeg" --data-binary @frame.jpg localhost:8000/predict

The CPU image is for checks (1–3 s per frame). Live video uses the GPU image on a T4 (`modal_app/serve.py`).

Retrain pipeline (needs the Modal secret and the private data folder, see `modal_app/README.md` and
"Licence and data"): `modal run --detach modal_app/pipeline_airflow.py --step pipeline --seed 44`.

Tests: `pip install -e ".[dev,ml,export,track,serve]"` (CPU torch is enough), then `pytest`.

## Repository

| Path | Content |
|---|---|
| `src/perception/` | `data`, `train`, `eval`, `depth`, `track`, `export`, `serve`, `registry` (promotion gate), `pipeline` (DAG steps) |
| `airflow_dags/` | Airflow DAGs (`perception_pipeline`, smoke) |
| `configs/` | Hydra training configs, serving configs, gate rule (`gate.yaml`) |
| `notebooks/` | Colab runners, one per step (numbered) |
| `modal_app/` | Modal runners: ablations, T4 service, load test, Airflow pipeline |
| `deploy/` | Dockerfiles, smoke test, Locust file |
| `reports/`, `experiments/` | summaries, tables, the evaluation protocol |

## Licence and data

- Data: [BDD100K](https://bair.berkeley.edu/blog/2018/05/30/bdd) (its own licence). No images or labels are in
  this repo, apart from 4 figures with BDD100K photos in `reports/figures/` (shown under Examples), used for
  educational, non-commercial purposes under the [BDD100K License](https://doc.bdd100k.com/license.html).
  BDD100K images: Copyright ©2018. The Regents of the University of California (Regents). All Rights Reserved.
- The depth head is distilled from Depth Anything V2 Large (CC-BY-NC-4.0), so the trained model is for
  **non-commercial use only**. Weights are not published.
- Data files, the DVC cache, MLflow artifacts and training runs lived in a private Google Drive folder
  (`MyDrive/perception-service/`). They are not public, and most were removed after the project ended. Paths
  such as `/content/drive/MyDrive/perception-service/...` in the notebooks, `configs/train.yaml`, `params.yaml`
  and `.dvc/config` point to that folder. The results in `reports/` and `DECISIONS.md` are the record.
- To reproduce: download BDD100K into your own `MyDrive/perception-service/data/raw/`, then run the numbered
  notebooks in order on Colab (01–05 build the manifest, splits and image subset; `dvc repro` rebuilds the splits).
