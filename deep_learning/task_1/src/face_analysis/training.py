import shutil
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from face_analysis import celeba, config, plots
from face_analysis.classifier import AttributeClassifier


def checkpoint_path(run_name: str) -> Path:
    return config.CHECKPOINTS_DIR / f"{run_name}.ckpt"


def metrics_path(run_name: str) -> Path:
    return config.LOGS_DIR / run_name / "metrics.csv"


def fit(module: L.LightningModule, train_loader: DataLoader, valid_loader: DataLoader, run_name: str,
        monitor: str = "val_loss", mode: str = "min") -> Path:
    shutil.rmtree(config.LOGS_DIR / run_name, ignore_errors=True)
    checkpoint = ModelCheckpoint(
        dirpath=config.CHECKPOINTS_DIR,
        filename=run_name,
        monitor=monitor,
        mode=mode,
        enable_version_counter=False,
    )
    early_stopping = EarlyStopping(monitor=monitor, mode=mode, patience=config.EARLY_STOPPING_PATIENCE)
    trainer = L.Trainer(
        max_epochs=config.MAX_EPOCHS,
        accelerator="auto",
        callbacks=[early_stopping, checkpoint],
        logger=CSVLogger(config.ARTIFACTS_DIR, name="logs", version=run_name),
    )
    trainer.fit(module, train_loader, valid_loader)
    return Path(checkpoint.best_model_path)


def train_attribute_model(name: str) -> None:
    spec = config.ATTRIBUTE_MODELS[name]
    L.seed_everything(config.SEED)
    train_set = celeba.load_split("train", spec, celeba.train_transform(spec), config.TRAIN_LIMIT)
    valid_set = celeba.load_split("valid", spec, celeba.eval_transform(spec), config.VALID_LIMIT)
    pos_weight = celeba.positive_class_weight(celeba.attribute_labels(train_set))
    train_loader = celeba.make_loader(train_set, shuffle=True)
    valid_loader = celeba.make_loader(valid_set, shuffle=False)

    if spec.fine_tune_learning_rate is None:
        model = AttributeClassifier(spec.architecture, spec.learning_rate, pos_weight)
        fit(model, train_loader, valid_loader, name)
        runs, stages = [name], ["training"]
    else:
        transfer = AttributeClassifier(spec.architecture, spec.learning_rate, pos_weight, frozen_backbone=True)
        transfer_checkpoint = fit(transfer, train_loader, valid_loader, f"{name}_transfer")
        fine_tune = AttributeClassifier.load_from_checkpoint(
            transfer_checkpoint,
            learning_rate=spec.fine_tune_learning_rate,
            frozen_backbone=False,
        )
        fit(fine_tune, train_loader, valid_loader, name)
        runs, stages = [f"{name}_transfer", name], ["transfer learning", "fine tuning"]

    plots.loss_curves([metrics_path(run) for run in runs], stages, config.FIGURES_DIR / f"{name}_loss.png")
