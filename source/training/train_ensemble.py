"""
Train a deep ensemble: the best model architecture (from hpopt or a given
checkpoint) is re-initialized with different seeds and trained n times.

Usage:
    python -m source.training.train_ensemble --config runs/<run>/config.ini

Relevant config keys:
    [GENERAL]     accelerator, precision
    [DIRECTORIES] rundir
    [MODEL]       model_class, [lit_class], q, alpha, [input_noise]
    [ENSEMBLE]    use_pretrained, ensemble_savedir, n_ensemble_models, n_events, epochs,
                  lr, swa_start, swa_lr, [batch_size]

Outputs (in ensemble_savedir): lightning_logs/, models/ckpt/*.ckpt, models/pt/*.pt
"""

import argparse
import configparser
import os
import shutil

import lightning as L
import torch
from lightning.pytorch.loggers import TensorBoardLogger

from source.IO import read_config
from source.training.common import (
    attach_external_optimizer,
    gradient_accumulation_for_batch_size,
    lit_class_from_config,
    resolve_start_checkpoint,
    standard_callbacks,
)

ENSEMBLE_BASE_SEED = 1234


def _ensemble_dir(config) -> str:
    return config.get("ENSEMBLE", "ensemble_savedir") or os.path.join(
        config.get("DIRECTORIES", "rundir"), "out", "ensemble"
    )


def train_ensemble_of_models(best_model_path, config: configparser.ConfigParser):
    """
    For i in range(n_ensemble_models): load ``best_model_path``, re-initialize all
    weights with seed 1234 + i (model must implement ``reset_weights``) and train.
    Returns (models, best checkpoint paths, test losses).
    """
    model_class = config.get("MODEL", "model_class")
    run_dir = config.get("DIRECTORIES", "rundir")
    n_models = config.getint("ENSEMBLE", "n_ensemble_models")
    lit_class = lit_class_from_config(config)

    lit_logdir_base = _ensemble_dir(config)
    if os.path.exists(lit_logdir_base):
        answer = input(f"Lit_logdir {lit_logdir_base} exists. Delete it? (y/n) ")
        if answer.lower() != "y":
            raise ValueError("Lit_logdir exists. Exiting.")
        shutil.rmtree(lit_logdir_base)

    ensemble, test_losses, ckpt_paths = [], [], []
    print(f"\nSTARTING TRAINING OF ENSEMBLE OF {n_models} MODELS\n\n")
    for i in range(n_models):
        print(f"Model {i + 1}/{n_models} training started.")
        model = lit_class.load_from_checkpoint(best_model_path)

        # independent member: re-initialize from scratch with its own seed
        seed = ENSEMBLE_BASE_SEED + i
        generator = torch.Generator(device=model.device).manual_seed(seed)
        torch.manual_seed(seed)
        model.model.reset_weights(generator=generator)

        n_events = config.getint("ENSEMBLE", "n_events")
        model.hparams["n_load_train"] = n_events if n_events > 0 else None  # None = all
        batch_size, accumulator = gradient_accumulation_for_batch_size(
            config.getint(
                "ENSEMBLE", "batch_size", fallback=model.hparams["batch_size"]
            ),
            model.hparams["batch_size"],
        )
        model.hparams["batch_size"] = batch_size
        model.hparams["epochs"] = config.getint("ENSEMBLE", "epochs")
        model.verbose = True
        lr = config.getfloat("ENSEMBLE", "lr")
        model.hparams["alpha"] = config.getfloat("MODEL", "alpha")
        model.alpha = model.hparams["alpha"]
        model.criterion.alpha = model.hparams["alpha"]
        input_noise = config.getfloat("MODEL", "input_noise", fallback=None)
        if input_noise:
            model.hparams["input_noise"] = input_noise
            model.model.input_noise = input_noise

        swa_lr = config.getfloat("ENSEMBLE", "swa_lr")
        swa_start = config.getint("ENSEMBLE", "swa_start")
        model.hparams["swa_lr"] = swa_lr
        model.hparams["swa_start"] = swa_start
        attach_external_optimizer(model, lr=lr, swa_start=swa_start)

        logger = TensorBoardLogger(
            os.path.join(
                lit_logdir_base, "lightning_logs", f"ensemble_{model_class}_{i}"
            ),
            name=model_class,
            default_hp_metric=False,
            log_graph=True,
        )
        val_checkpoint, callbacks = standard_callbacks(swa_lr, swa_start, patience=100)
        model.hparams["patience"] = 100
        if accumulator is not None:
            callbacks.append(accumulator)
            print("Using gradient accumulation")

        trainer = L.Trainer(
            accelerator=config.get("GENERAL", "accelerator"),
            max_epochs=config.getint("ENSEMBLE", "epochs"),
            logger=logger,
            default_root_dir=os.path.join(
                run_dir, "out", "final", "models", model_class
            ),
            callbacks=callbacks,
            gradient_clip_val=model.hparams["max_norm_clip"],
            precision=config.get("GENERAL", "precision"),
        )
        trainer.fit(model)
        trainer.test(model, ckpt_path=val_checkpoint.best_model_path)

        test_loss = trainer.callback_metrics["test_loss"]
        print(f"Test loss {i}: {test_loss}")
        model.to("cpu")
        ensemble.append(model)
        test_losses.append(test_loss.item())
        ckpt_paths.append(val_checkpoint.best_model_path)

    return ensemble, ckpt_paths, test_losses


def main():
    parser = argparse.ArgumentParser(
        description="Train an ensemble of models with the best hyperparameters found by hyperopt"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the config file"
    )
    args = parser.parse_args()
    config = read_config(args.config)
    model_class = config["MODEL"]["model_class"]

    best_model_path = resolve_start_checkpoint(config, "ENSEMBLE")
    models, ckpts, losses = train_ensemble_of_models(best_model_path, config)

    print("Ensemble training complete.")
    print("Test losses of individual models in ensemble:")
    print(losses)

    models_save_dir = os.path.join(_ensemble_dir(config), "models")
    os.makedirs(os.path.join(models_save_dir, "pt"), exist_ok=True)
    os.makedirs(os.path.join(models_save_dir, "ckpt"), exist_ok=True)

    paths_pt, paths_ckpt = [], []
    for i, model in enumerate(models):
        path_pt = os.path.join(models_save_dir, "pt", f"{model_class}_{i}.pt")
        path_ckpt = os.path.join(models_save_dir, "ckpt", f"{model_class}_{i}.ckpt")
        model.eval()
        torch.save(model.model, path_pt)
        shutil.copy(ckpts[i], path_ckpt)
        paths_pt.append(path_pt)
        paths_ckpt.append(path_ckpt)

    print("Ensemble models saved to disk:")
    print(*paths_pt, sep="\n")
    print(*paths_ckpt, sep="\n")


if __name__ == "__main__":
    main()
