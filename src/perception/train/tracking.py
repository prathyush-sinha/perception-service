"""MLflow setup (Phase 2, step 4; DECISIONS.md "Experiment tracking").

Run metadata lives in the Neon `mlflow` database; artifacts in a Drive folder.
A run's MLflow id is stored in its run folder, so a resumed training run
keeps logging to the same MLflow run after a Colab disconnect.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow

RUN_ID_FILE = "mlflow_run_id.txt"


def sqlalchemy_uri(uri: str) -> str:
    """Neon gives `postgresql://...`; MLflow (SQLAlchemy) needs the psycopg 3 driver named."""
    for prefix in ("postgresql://", "postgres://"):
        if uri.startswith(prefix):
            return "postgresql+psycopg://" + uri[len(prefix):]
    return uri


def get_or_create_experiment(uri: str, name: str, artifact_root: str | None) -> str:
    mlflow.set_tracking_uri(sqlalchemy_uri(uri))
    exp = mlflow.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    location = Path(artifact_root).absolute().as_uri() if artifact_root else None
    return mlflow.create_experiment(name, artifact_location=location)


def saved_run_id(run_dir: str | Path) -> str | None:
    p = Path(run_dir) / RUN_ID_FILE
    return p.read_text().strip() if p.exists() else None


def save_run_id(run_dir: str | Path, run_id: str) -> None:
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / RUN_ID_FILE).write_text(run_id + "\n")


def _flat(prefix: str, d: dict) -> dict[str, float]:
    return {f"{prefix}/{k}": float(v) for k, v in d.items()
            if isinstance(v, (int, float)) and v is not None}


def log_b0_run(uri: str, experiment: str, artifact_root: str | None, summary_path: str | Path,
               extra_artifacts: list[str | Path] = ()) -> str:
    """Log the B0 baseline (no training) as its own MLflow run, once. Returns the run id."""
    exp_id = get_or_create_experiment(uri, experiment, artifact_root)
    found = mlflow.search_runs([exp_id], filter_string="tags.mlflow.runName = 'b0'",
                               output_format="list")
    if found:
        return found[0].info.run_id
    s = json.loads(Path(summary_path).read_text())
    with mlflow.start_run(experiment_id=exp_id, run_name="b0") as run:
        mlflow.set_tags({"baseline": "B0", "trained": "false"})
        mlflow.log_params({"model": s["model"], "input_size": s["input_size"],
                           "score_thresh": s["score_thresh"], "max_dets": s["max_dets"]})
        mlflow.log_metrics({**_flat("val", s["val"]), **_flat("hard", s["hard"]),
                            **_flat("val_slice_mAP", s["val_slices_mAP"])})
        mlflow.log_metric("val/rider_as_person_hits", s["rider_as_person_val"]["rider_as_person_hits"])
        mlflow.log_artifact(str(summary_path))
        for a in extra_artifacts:
            if Path(a).exists():
                mlflow.log_artifact(str(a))
        return run.info.run_id
