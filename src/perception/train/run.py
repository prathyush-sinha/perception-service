"""Training entry point (Phase 2, step 4).

    python -m perception.train.run experiment=smoke
    python -m perception.train.run experiment=b1 train.epochs=12

Outputs in ${paths.run_dir}: ckpts/{last,best}.ckpt, config.yaml,
preds_val.parquet, slices_val.csv, mlflow_run_id.txt. Re-running the same
command resumes from ckpts/last.ckpt and the same MLflow run.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import lightning as L
import pandas as pd
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, OmegaConf
from perception.eval.inference import predict
from perception.eval.predictions import save_predictions
from perception.eval.slices import evaluate_slices

from perception.train.datamodule import BDDDataModule
from perception.train.module import DetectorModule
from perception.train.tracking import (
    get_or_create_experiment,
    save_run_id,
    saved_run_id,
    sqlalchemy_uri,
)

CONFIG_DIR = str(Path(__file__).resolve().parents[3] / "configs")


def _logger(cfg: DictConfig, run_dir: Path):
    """MLflow logger, reusing the run in `run_dir` if there is one. Returns (logger, resumed)."""
    if not cfg.tracking.enabled or not cfg.tracking.uri:
        print("MLflow tracking off (tracking.enabled=false or no MLFLOW_TRACKING_URI)")
        return None, False
    get_or_create_experiment(cfg.tracking.uri, cfg.tracking.experiment, cfg.tracking.artifact_root)
    previous = saved_run_id(run_dir)
    logger = MLFlowLogger(experiment_name=cfg.tracking.experiment, run_name=cfg.run_name,
                          tracking_uri=sqlalchemy_uri(cfg.tracking.uri),
                          run_id=previous, log_model=False)
    save_run_id(run_dir, logger.run_id)
    return logger, previous is not None


def _gpu_name() -> str:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def train(cfg: DictConfig) -> dict:
    L.seed_everything(cfg.seed, workers=True)
    run_dir = Path(cfg.paths.run_dir)
    ckpt_dir = run_dir / "ckpts"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))

    dm = BDDDataModule(cfg.data, cfg.paths, seed=cfg.seed)
    module = DetectorModule(OmegaConf.to_container(cfg.model), OmegaConf.to_container(cfg.train),
                            tuple(cfg.data.input_size))
    logger, resumed = _logger(cfg, run_dir)
    if logger is not None:
        if resumed:
            # MLflow params can't change; a resume may extend epochs, so the
            # resumed config goes in as an artifact (config.yaml) instead.
            n = int(logger.experiment.get_run(logger.run_id).data.tags.get("resumes", "0")) + 1
            logger.experiment.set_tag(logger.run_id, "resumes", str(n))
        else:
            logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
        logger.experiment.log_artifact(logger.run_id, str(run_dir / "config.yaml"))
        # Protocol tags (experiments/protocol.md): what changed vs B1, seed, GPU of the last start.
        tags = {"change": cfg.get("change", "none"), "seed": cfg.seed, "gpu": _gpu_name()}
        for k, v in tags.items():
            logger.experiment.set_tag(logger.run_id, k, str(v))

    best = ModelCheckpoint(dirpath=ckpt_dir, filename="best", monitor="val/mAP", mode="max",
                           save_top_k=1, save_last=True, enable_version_counter=False)
    safety = ModelCheckpoint(dirpath=ckpt_dir, filename="last", save_top_k=0, save_last=True,
                             every_n_train_steps=cfg.train.last_ckpt_every_n_steps,
                             enable_version_counter=False)
    callbacks = [best, safety]
    if logger is not None:
        callbacks.append(LearningRateMonitor(logging_interval="step"))
    trainer = L.Trainer(
        max_epochs=cfg.train.epochs, accelerator=cfg.train.accelerator, devices=1,
        precision=cfg.train.precision, logger=logger or False, callbacks=callbacks,
        check_val_every_n_epoch=cfg.train.val_every_n_epochs, num_sanity_val_steps=0,
        log_every_n_steps=10, default_root_dir=str(run_dir), enable_progress_bar=True,
    )
    last = ckpt_dir / "last.ckpt"
    trainer.fit(module, datamodule=dm, ckpt_path=str(last) if last.exists() else None)

    # Final: best checkpoint -> val predictions + slice table, logged to MLflow.
    best_path = best.best_model_path or str(last)
    final = DetectorModule.load_from_checkpoint(best_path, map_location="cpu")
    preds = predict(final.model, dm.val_ds, batch_size=cfg.data.batch_size,
                    num_workers=cfg.data.num_workers)
    save_predictions(preds, run_dir / "preds_val.parquet")
    images_meta = pd.read_parquet(Path(cfg.paths.manifest) / "images",
                                  columns=["image_name", "timeofday", "weather"])
    images_meta[["timeofday", "weather"]] = images_meta[["timeofday", "weather"]].astype(str)
    slices = evaluate_slices(dm.val_gt, preds, dm.val_ds.names, images=images_meta)
    slices.to_csv(run_dir / "slices_val.csv")
    if logger is not None:
        client, rid = logger.experiment, logger.run_id
        client.log_artifact(rid, str(run_dir / "slices_val.csv"))
        client.set_tag(rid, "best_ckpt", best_path)
        for k in ["mAP", "mAP50", "mAP_small"]:
            client.log_metric(rid, f"best_val/{k}", float(slices.loc["all", k]))
    return {"best_ckpt": best_path, "val_mAP": float(slices.loc["all", "mAP"]),
            "run_id": logger.run_id if logger else None}


@hydra.main(config_path=CONFIG_DIR, config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    result = train(cfg)
    print(result)


if __name__ == "__main__":
    main()
