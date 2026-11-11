"""
Continue training the best model from hyperparameter optimization (or a given
checkpoint), possibly with more data and epochs.

Usage:
    python -m source.training.continue --config runs/<run>/config.ini

Relevant config keys:
    [GENERAL]     accelerator, precision
    [DIRECTORIES] rundir
    [MODEL]       model_class, [lit_class], use_pretrained, q, n_events, epochs, lr,
                  alpha, swa_start, swa_lr, compile, [batch_size_cont]
"""

import argparse
import configparser
import os
import shutil
from datetime import date

import lightning as L
import torch
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.utilities.model_summary import ModelSummary

from source.IO import read_config
from source.training.common import (
    attach_external_optimizer,
    gradient_accumulation_for_batch_size,
    lit_class_from_config,
    resolve_start_checkpoint,
    standard_callbacks,
)


def _cont_logdir(config) -> str:
    return os.path.join(
        config.get("DIRECTORIES", "rundir"),
        "out",
        "final",
        "lightning_logs",
        f"cont_{config.get('MODEL', 'model_class')}_{date.today().strftime('%Y-%m-%d')}",
    )


def continue_training_best_model(best_model_path, config: configparser.ConfigParser):
    """
    Load ``best_model_path`` and continue training it with the settings in [MODEL].
    Returns (path of the best new checkpoint, test loss).
    """
    model_class = config.get("MODEL", "model_class")
    run_dir = config.get("DIRECTORIES", "rundir")
    lit_class = lit_class_from_config(config)
    model = lit_class.load_from_checkpoint(best_model_path)
    print("loaded model")

    n_events = config.getint("MODEL", "n_events")
    model.hparams["n_load_train"] = n_events if n_events > 0 else None  # None = all
    batch_size, accumulator = gradient_accumulation_for_batch_size(
        config.getint("MODEL", "batch_size_cont", fallback=model.hparams["batch_size"]),
        model.hparams["batch_size"],
    )
    model.hparams["batch_size"] = batch_size
    model.hparams["epochs"] = config.getint("MODEL", "epochs")
    model.verbose = True
    lr = config.getfloat("MODEL", "lr")
    model.hparams["alpha"] = config.getfloat("MODEL", "alpha")
    model.alpha = model.hparams["alpha"]
    model.criterion.alpha = model.hparams["alpha"]

    swa_lr = config.getfloat("MODEL", "swa_lr")
    swa_start = config.getint("MODEL", "swa_start")
    model.hparams["swa_lr"] = swa_lr
    model.hparams["swa_start"] = swa_start
    print(
        f"Modified hparams: n_events: {n_events}, lr: {lr}, swa_start: {swa_start}, swa_lr: {swa_lr}"
    )

    attach_external_optimizer(model, lr=lr, swa_start=swa_start)
    print("Using cosine annealing with hard restarts schedule with warmup")
    print(ModelSummary(model, max_depth=-1))
    print("hparams:", model.hparams)

    logger = TensorBoardLogger(
        _cont_logdir(config), name=model_class, default_hp_metric=False, log_graph=True
    )
    val_checkpoint, callbacks = standard_callbacks(swa_lr, swa_start, patience=100)
    model.hparams["patience"] = 100
    if accumulator is not None:
        callbacks.append(accumulator)
        print("Using gradient accumulation")

    trainer = L.Trainer(
        accelerator=config.get("GENERAL", "accelerator"),
        max_epochs=config.getint("MODEL", "epochs"),
        logger=logger,
        default_root_dir=os.path.join(run_dir, "out", "final", "models", model_class),
        callbacks=callbacks,
        gradient_clip_val=model.hparams.get("max_norm_clip", 1.0),
        precision=config.get("GENERAL", "precision"),
    )
    if config.getboolean("MODEL", "compile", fallback=False):
        model.model = torch.compile(model.model)
    trainer.fit(model)
    # fall back to the start checkpoint if no epoch was trained
    trainer.test(model, ckpt_path=val_checkpoint.best_model_path or best_model_path)

    if val_checkpoint.best_model_score is not None:
        print(f"Best validation loss: {val_checkpoint.best_model_score.item()}")
    else:
        print("No best val loss available")
    test_loss = trainer.callback_metrics["test_loss"]
    print(f"Test loss: {test_loss}")
    return val_checkpoint.best_model_path, test_loss


def main():
    parser = argparse.ArgumentParser(
        description="Continue training best Exoplanets model"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the config file"
    )
    args = parser.parse_args()
    config = read_config(args.config)
    model_class = config["MODEL"]["model_class"]
    run_dir = config["DIRECTORIES"]["rundir"]

    best_model_path = resolve_start_checkpoint(config, "MODEL")
    retrained_path, test_loss = continue_training_best_model(best_model_path, config)

    out_dir = os.path.join(run_dir, "out", "final", "models", model_class)
    os.makedirs(out_dir, exist_ok=True)
    path_pt = os.path.join(out_dir, f"best_model_retrained_loss_{test_loss:.8f}.pt")
    path_ckpt = os.path.join(out_dir, f"best_model_retrained_loss_{test_loss:.8f}.ckpt")

    model = lit_class_from_config(config).load_from_checkpoint(retrained_path)
    shutil.copy(retrained_path, path_ckpt)
    model.eval()
    torch.save(model.model, path_pt)

    print(f"Best model (pytorch) saved to: {path_pt}")
    print(f"Best model (lightning) saved to: {path_ckpt}")
    print(f"Lightning (Tensorboard) logs in: {_cont_logdir(config)}")


if __name__ == "__main__":
    main()
