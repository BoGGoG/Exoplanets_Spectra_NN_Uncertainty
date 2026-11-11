"""
Helpers shared by the config-driven training scripts (hpopt.py, continue.py,
train_ensemble.py).
"""

import configparser
import os

import lightning as L
import numpy as np
import optuna
import torch
from lightning.pytorch.callbacks import (
    EarlyStopping,
    GradientAccumulationScheduler,
    LearningRateMonitor,
    ModelCheckpoint,
    StochasticWeightAveraging,
)
from optuna.integration import PyTorchLightningPruningCallback

from source.models.registry import get_lit_class
from source.training.optimizers import cosine_decay_scheduler

torch.set_float32_matmul_precision("highest")

VAL_LOSS = "losses/val_loss"


def lit_class_from_config(config: configparser.ConfigParser):
    """Lightning wrapper for ``[MODEL] model_class`` (override with ``[MODEL] lit_class``)."""
    return get_lit_class(
        config.get("MODEL", "model_class"),
        config.get("MODEL", "lit_class", fallback=None),
    )


def optuna_storage(config: configparser.ConfigParser) -> tuple[str, str]:
    """(db file path, sqlite storage URL) of the optuna study of this run."""
    model_class = config.get("MODEL", "model_class")
    db_file = os.path.join(
        config.get("DIRECTORIES", "rundir"),
        "out",
        "final",
        "optuna",
        f"{model_class}.db",
    )
    return db_file, f"sqlite:///{db_file}"


def get_best_model_from_trials(study_name="", storage="", q=0.03):
    """
    Pick a checkpoint from a finished optuna study:
      1. take the 20 best completed trials,
      2. keep those with loss <= q-quantile of these 20,
      3. of those, take the one with the LARGEST number of parameters.

    (Step 3 used to say "lowest" in the printout, but the code has always picked
    trials[-1] after sorting by num_params ascending, i.e. the largest model.)
    """
    study = optuna.load_study(study_name=study_name, storage=storage)
    trials = [
        t for t in study.get_trials() if t.state == optuna.trial.TrialState.COMPLETE
    ]
    trials = sorted(trials, key=lambda t: t.value)[:20]
    print("20 best trials:")
    for t in trials:
        print(
            "Trial number: {}, Loss: {:.8f}, Num params: {}".format(
                t.number, t.value, t.user_attrs["num_params"]
            )
        )
    quantile = np.quantile([t.value for t in trials], q)
    trials = [t for t in trials if t.value <= quantile]
    trials = sorted(trials, key=lambda t: t.user_attrs["num_params"])
    best_trial = trials[-1]
    print("Choosing best model according to the following criteria:")
    print("Loss in best {}% quantile: {}".format(q * 100, quantile))
    print(
        "Largest number of parameters: {}".format(best_trial.user_attrs["num_params"])
    )
    print("Best hyperparameters:")
    for key, value in best_trial.user_attrs["hparams"].items():
        print("{}: {}".format(key, value))
    return best_trial.user_attrs["model_path"]


def resolve_start_checkpoint(config: configparser.ConfigParser, section: str) -> str:
    """``[section] use_pretrained`` if set, else the best checkpoint of the optuna study."""
    pretrained = config.get(section, "use_pretrained", fallback="false")
    if pretrained.lower() != "false":
        print(f"Using pretrained model from {pretrained}")
        return pretrained
    print("Using best model from hyperopt")
    _, storage = optuna_storage(config)
    return get_best_model_from_trials(
        study_name=config.get("MODEL", "model_class"),
        storage=storage,
        q=config.getfloat("MODEL", "q"),
    )


def gradient_accumulation_for_batch_size(batch_size: int, default_batch_size: int):
    """
    Convention from the configs: batch_size == 1 means "use the model's batch size
    with a decreasing gradient-accumulation schedule". Returns (batch_size, callback|None).
    """
    if batch_size == 1:
        accumulator = GradientAccumulationScheduler(
            scheduling={0: 64, 5: 32, 10: 16, 15: 8, 20: 4, 25: 2, 30: 1}
        )
        return default_batch_size, accumulator
    return batch_size, None


def attach_external_optimizer(model: L.LightningModule, lr: float, swa_start: int):
    """
    AdamW (weight decay 0.01) + cosine decay with warm restarts (per epoch) until
    ``swa_start``. Picked up by the Lit module's configure_optimizers.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    for param_group in optimizer.param_groups:
        param_group["initial_lr"] = lr
    scheduler = cosine_decay_scheduler(
        optimizer,
        warmup_steps=3,
        total_steps=swa_start,
        steps_per_cycle=15,
        decay_factor=0.6,
        cycle_stretch=1.5,
    )
    model.external_optimizer = optimizer
    model.external_scheduler = scheduler
    return optimizer, scheduler


def make_val_checkpoint() -> ModelCheckpoint:
    """Keep the best checkpoint by validation loss; val loss appears in the file name."""
    # BUGFIX (2026-11): filenames used "{val_loss}" / "{val}" which are not logged
    # metric names, so the file name always showed 0.00000.
    return ModelCheckpoint(
        filename="epoch={epoch}-step={step}-val_loss={losses/val_loss:.5f}",
        auto_insert_metric_name=False,
        monitor=VAL_LOSS,
        mode="min",
        save_top_k=1,
    )


def standard_callbacks(swa_lr: float, swa_start: int, patience: int = 100):
    """(checkpoint callback, [checkpoint, lr monitor, early stopping, SWA])."""
    val_checkpoint = make_val_checkpoint()
    callbacks = [
        val_checkpoint,
        LearningRateMonitor(logging_interval="step"),
        EarlyStopping(monitor=VAL_LOSS, patience=patience),
        StochasticWeightAveraging(swa_lrs=swa_lr, swa_epoch_start=swa_start),
    ]
    return val_checkpoint, callbacks


class OptunaPruningCB(PyTorchLightningPruningCallback, L.pytorch.Callback):
    """
    Fix for the `import lightning.pytorch` vs `import pytorch_lightning` mismatch.
    From https://github.com/optuna/optuna/issues/4689
    """
