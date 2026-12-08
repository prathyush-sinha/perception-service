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
- PySpark jobs and GPU training run on Colab Pro (Kaggle as backup). Colab clones the public GitHub repo `perception-service`.
- PostgreSQL is hosted on Neon. Connection string lives in `.env` (`NEON_DATABASE_URL`), never committed.
- Data lives on Google Drive. Never commit data, model weights or secrets.

## Current status
- Phase 1 (data foundation), steps 1-6 done: repo skeleton; BDD100K zips in `MyDrive/perception-service/data/raw/`; Parquet manifest (`images`, `objects`) in `MyDrive/perception-service/data/manifest/`, built by `notebooks/01_build_manifest.ipynb` on Colab.
- Step 4: manifest loaded into Neon (`images`, `objects`, view `objects_clean`) by `notebooks/02_load_neon.ipynb`; slice queries in `sql/02_slice_queries.sql`.
- Step 5: Pandera checks in `src/perception/data/` (`schemas.py`, `checks.py`), run by `notebooks/03_validate_manifest.ipynb`; all 5 check groups pass on the real manifest (0 out-of-bounds boxes, 0 images without boxes; rare classes: rider 0.35%, motor 0.23%, train 0.01%). Note: `image_name` has no `.jpg` extension.
- Step 6: splits + hard-case set built by the DVC stage `make_splits` (`dvc.yaml`, `params.yaml`, code in `src/perception/data/`), run by `notebooks/04_make_splits.ipynb` on Colab; outputs `data/splits/splits.parquet` (train 15,020 / val 2,500 / test 2,480) and `data/hard_cases/hard_cases.parquet` (3,157 eval-only images); DVC remote `MyDrive/perception-service/dvc-store/`; metrics in `reports/step6_summary.json`.
- Phase 1 complete. Next: Phase 2 (baseline and training pipeline), to be split into steps together.

## Phase 1 plan
1. Repo skeleton (done)
2. Register at BDD100K and download into Drive (done)
3. PySpark job on Colab: label JSON -> Parquet manifest with slice attributes (time of day, weather, object size) (done)
4. Neon: schema, load the manifest, slice queries in SQL (done)
5. Pandera data-quality checks (done)
6. Train/val/test splits + hard-case set, versioned with DVC on Drive (done)
