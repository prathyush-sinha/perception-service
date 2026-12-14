"""Score a trained run's checkpoint on val or the hard-case set (Phase 2, step 5).

    python -m perception.eval.run_eval experiment=b1 eval_set=hard
    python -m perception.eval.run_eval experiment=b1 eval_set=test +allow_test=true

Test is used once, at the end of Phase 2 (DECISIONS.md "Test-set use"), so it
needs the explicit `+allow_test=true`.

Uses ${paths.run_dir}/ckpts/best.ckpt (else last.ckpt). Writes
preds_<set>.parquet and slices_<set>.csv to the run folder and, if the run
has an MLflow id, logs `<set>/...` metrics and the slice table to that run.
Re-running reuses saved predictions unless `+rerun=true`.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import mlflow
import pandas as pd
from omegaconf import DictConfig

from perception.data.dataset import BDDDetection, load_boxes, load_hard_case_names, load_split_names
from perception.eval.coco import load_eval_boxes
from perception.eval.inference import predict
from perception.eval.predictions import load_predictions, save_predictions
from perception.eval.slices import evaluate_slices
from perception.train.module import DetectorModule
from perception.train.run import CONFIG_DIR
from perception.train.tracking import saved_run_id, sqlalchemy_uri

SUMMARY_KEYS = ["mAP", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large", "AR100"]


def checkpoint_path(run_dir: Path) -> Path:
    for name in ["best.ckpt", "last.ckpt"]:
        p = run_dir / "ckpts" / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no checkpoint in {run_dir / 'ckpts'}")


def evaluate_run(cfg: DictConfig, rerun: bool = False, allow_test: bool = False) -> pd.DataFrame:
    eval_set = cfg.eval_set
    if eval_set not in ("val", "hard", "test"):
        raise ValueError(f"eval_set must be val, hard or test, got {eval_set!r}")
    if eval_set == "test" and not allow_test:
        raise PermissionError("test is evaluated once at the end of Phase 2: pass +allow_test=true")
    run_dir = Path(cfg.paths.run_dir)
    if eval_set in ("val", "test"):
        names, hard = load_split_names(cfg.paths.splits, eval_set), None
    else:
        names, hard = load_hard_case_names(cfg.paths.hard_cases), pd.read_parquet(cfg.paths.hard_cases)

    preds_path = run_dir / f"preds_{eval_set}.parquet"
    if preds_path.exists() and not rerun:
        preds = load_predictions(preds_path)
    else:
        ckpt = checkpoint_path(run_dir)
        print(f"Scoring {ckpt} on {eval_set} ({len(names):,} images)")
        model = DetectorModule.load_from_checkpoint(str(ckpt), map_location="cpu").model
        ds = BDDDetection(cfg.paths.images_dir, names, load_boxes(cfg.paths.manifest, names),
                          size=tuple(cfg.data.input_size))
        preds = predict(model, ds, batch_size=cfg.data.batch_size,
                        num_workers=cfg.data.num_workers)
        save_predictions(preds, preds_path)

    gt = load_eval_boxes(cfg.paths.manifest, names)
    images_meta = pd.read_parquet(Path(cfg.paths.manifest) / "images",
                                  columns=["image_name", "timeofday", "weather"])
    images_meta[["timeofday", "weather"]] = images_meta[["timeofday", "weather"]].astype(str)
    slices = evaluate_slices(gt, preds, names, images=images_meta, hard=hard)
    out_csv = run_dir / f"slices_{eval_set}.csv"
    slices.to_csv(out_csv)

    run_id = saved_run_id(run_dir)
    if cfg.tracking.enabled and cfg.tracking.uri and run_id:
        mlflow.set_tracking_uri(sqlalchemy_uri(cfg.tracking.uri))
        client = mlflow.MlflowClient()
        row = slices.loc["all"]
        for k in [*SUMMARY_KEYS, *[c for c in slices.columns if c.startswith("AP")]]:
            if pd.notna(row[k]):
                client.log_metric(run_id, f"{eval_set}/{k}", float(row[k]))
        client.log_artifact(run_id, str(out_csv))
    return slices


@hydra.main(config_path=CONFIG_DIR, config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    slices = evaluate_run(cfg, rerun=bool(cfg.get("rerun", False)),
                          allow_test=bool(cfg.get("allow_test", False)))
    print(slices[["images", "gt_boxes", *SUMMARY_KEYS[:3]]].to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()
