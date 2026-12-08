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
