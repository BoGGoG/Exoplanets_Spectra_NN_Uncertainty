"""
Hyperparameter optimization with optuna.

Usage:
    python -m source.training.hpopt --config runs/<run>/config.ini

Relevant config keys:
    [GENERAL]     accelerator, precision
    [DIRECTORIES] rundir
    [MODEL]       model_class, [lit_class], n_events_hpopt, epochs_hpopt, n_trials_hpopt,
                  timeout_hpopt, swa_start_hpopt, max_norm_clip, alpha

Results: optuna sqlite DB in <rundir>/out/final/optuna/<model_class>.db and
lightning logs/checkpoints in <rundir>/out/final/lightning_logs.

Trials are ranked by the best VALIDATION loss. (Until 2026-11 the objective returned
the TEST loss, i.e. model selection happened on the test set. Studies created before
that are therefore not directly comparable.)
"""

import argparse
import configparser
import os
from datetime import datetime
from pathlib import Path

import lightning as L
import optuna
import torch
from lightning.pytorch.loggers import TensorBoardLogger

from source.IO import read_config
from source.training.common import (
    VAL_LOSS,
    OptunaPruningCB,
    lit_class_from_config,
    optuna_storage,
    standard_callbacks,
)

DATA_DIR = Path("data") / "cleaned_up_version" / "train_test_split"
IN_LENGTH = 51


# ----------------------------------------------------------------------------
# Search spaces
# ----------------------------------------------------------------------------
def _common_hparams(
    trial: optuna.trial.Trial, config: configparser.ConfigParser
) -> dict:
    """Batch size (lr scaled with it), dropout, SWA and clipping: shared by all models."""
    k_batchsize = trial.suggest_int("k_batchsize", 3, 6)
    dropout_val = trial.suggest_categorical("dropout_val", [0.1, 0.3, 0.5])
    return {
        "model_class": config.get("MODEL", "model_class"),
        "data_dir": DATA_DIR,
        "n_load_train": config.getint("MODEL", "n_events_hpopt"),
        "batch_size": 2**k_batchsize,
        "lr": 1e-3 * (2**k_batchsize) / 32,  # scale lr with batch size
        "in_length": IN_LENGTH,
        "n_out_features": 6,
        "alpha": config.getfloat("MODEL", "alpha"),
        "dropout": dropout_val,
        "swa_lrs": 1e-5,
        "swa_start": config.getint("MODEL", "swa_start_hpopt"),
        "max_norm_clip": config.getfloat("MODEL", "max_norm_clip"),
    }


def _suggest_dims(trial, prefix_n, prefix_dim, n_range, dim_range, step=None):
    n = trial.suggest_int(prefix_n, *n_range)
    kwargs = {"step": step} if step else {}
    return [
        trial.suggest_int(f"{prefix_dim}_{i}", *dim_range, **kwargs) for i in range(n)
    ]


def _qnn_full_spectrum_space(trial, config) -> dict:
    hp = _common_hparams(trial, config)
    n_q_out = trial.suggest_int("n_q_out", 8, 52, step=4)
    use_linear_encoder = trial.suggest_categorical("use_linear_encoder", [True, False])
    linear_dims = _suggest_dims(
        trial, "n_linear_dims", "linear_dim", (1, 3), (50, 500), 50
    )
    feature_heads_dims = _suggest_dims(
        trial, "feature_head_n_layers", "feature_heads_dim", (1, 3), (50, 500), 50
    )
    encoding_dim = trial.suggest_int("encoding_dim", 52, 128, step=8)
    hp.update(
        val_batch_size=128,
        linear_dims=linear_dims,
        encoding_dim=encoding_dim,
        feature_heads_dims=feature_heads_dims,
        use_linear_encoder=use_linear_encoder,
        n_qubits=8,
    )
    return hp, n_q_out


def setup_QNN_02_hparams(trial, config) -> dict:
    hp, n_q_out = _qnn_full_spectrum_space(trial, config)
    hp["n_q_out"] = n_q_out
    return hp


def setup_QNN_03_hparams(trial, config) -> dict:
    # n_q_out is suggested (same search space as QNN_02) but not used by QNN_03
    hp, _ = _qnn_full_spectrum_space(trial, config)
    return hp


def setup_Model_03_hparams(trial, config) -> dict:
    hp = _common_hparams(trial, config)
    fc_enc_hidden_dims = _suggest_dims(
        trial, "fc_enc_n_layers", "fc_enc_hidden_dim", (1, 4), (50, 500)
    )
    y_predictor_hidden_dims = _suggest_dims(
        trial, "y_predictor_n_layers", "y_predictor_hidden_dim", (1, 4), (20, 500)
    )
    sigma_predictor_hidden_dims = _suggest_dims(
        trial,
        "sigma_predictor_n_layers",
        "sigma_predictor_hidden_dim",
        (1, 4),
        (20, 500),
    )
    activation = trial.suggest_categorical(
        "activation", ["relu", "leaky_relu", "elu", "gelu", "silu"]
    )
    hp.update(
        val_batch_size=512,
        in_channels=1,
        fc_enc_hidden_dims=fc_enc_hidden_dims,
        y_predictor_hidden_dims=y_predictor_hidden_dims,
        sigma_predictor_hidden_dims=sigma_predictor_hidden_dims,
        activation=activation,
    )
    return hp


def setup_CNNTimeSeriesRegressor_hparams(trial, config) -> dict:
    hp = _common_hparams(trial, config)
    cnn_channels = trial.suggest_categorical("cnn_channels", [16, 32, 64])
    cnn_enc_kernel_size = trial.suggest_int("cnn_enc_kernel_size", 3, 7, step=2)
    cnn_enc_stride = trial.suggest_int("cnn_enc_stride", 1, 5)
    cnn_num_blocks = trial.suggest_int("cnn_num_blocks", 2, 5)
    fc_enc_hidden_dims = _suggest_dims(
        trial, "fc_enc_n_layers", "fc_enc_hidden_dim", (1, 3), (50, 500), 50
    )
    feature_heads_dims = _suggest_dims(
        trial, "feature_head_n_layers", "feature_heads_dim", (1, 3), (50, 500), 50
    )
    hp.update(
        val_batch_size=512,
        in_channels=1,
        num_blocks=cnn_num_blocks,
        base_channels=cnn_channels,
        cnn_enc_kernel_size=cnn_enc_kernel_size,
        cnn_enc_stride=cnn_enc_stride,
        fc_enc_hidden_dims=fc_enc_hidden_dims,
        feature_heads_dims=feature_heads_dims,
    )
    return hp


def setup_CNNTimeSeriesRegressorT_hparams(trial, config) -> dict:
    hp = setup_CNNTimeSeriesRegressor_hparams(trial, config)
    hp["n_out_features"] = 1
    hp["noise"] = 0.0
    return hp


model_hparams_registry = {
    "CNNTimeSeriesRegressor": setup_CNNTimeSeriesRegressor_hparams,
    "CNNTimeSeriesRegressorT": setup_CNNTimeSeriesRegressorT_hparams,
    "Model_03": setup_Model_03_hparams,
    "QNN_02": setup_QNN_02_hparams,
    "QNN_03": setup_QNN_03_hparams,
}


def setup_hparams(trial: optuna.trial.Trial, config: configparser.ConfigParser) -> dict:
    model_class = config["MODEL"]["model_class"]
    if model_class not in model_hparams_registry:
        raise KeyError(
            f"Model class {model_class} not in model_hparams_registry. "
            "Add a search-space function for it in source/training/hpopt.py."
        )
    return model_hparams_registry[model_class](trial, config)


# ----------------------------------------------------------------------------
# Objective
# ----------------------------------------------------------------------------
class Objective:
    def __init__(self, config):
        self.config = config

    def __call__(self, trial: optuna.trial.Trial) -> float:
        return objective_(trial, self.config)


def objective_(trial: optuna.trial.Trial, config) -> float:
    """Train one model with the trial's hyperparameters; return its best validation loss."""
    model_class = config.get("MODEL", "model_class")
    rundir = config.get("DIRECTORIES", "rundir")
    hparams = setup_hparams(trial, config)
    print(f"Running trial {trial.number} with hparams: {hparams}")
    model = lit_class_from_config(config)(hparams, verbose=True)
    logger = TensorBoardLogger(
        os.path.join(rundir, "out", "final", "lightning_logs"),
        name=model_class,
        default_hp_metric=False,
        log_graph=True,
    )
    val_checkpoint, callbacks = standard_callbacks(
        hparams["swa_lrs"], hparams["swa_start"], patience=100
    )
    callbacks.append(OptunaPruningCB(trial, monitor=VAL_LOSS))
    trainer = L.Trainer(
        accelerator=config.get("GENERAL", "accelerator"),
        max_epochs=config.getint("MODEL", "epochs_hpopt"),
        max_steps=-1,
        logger=logger,
        default_root_dir=os.path.join(rundir, "out", "final", "models", model_class),
        callbacks=callbacks,
        gradient_clip_val=hparams["max_norm_clip"],
        precision=config.get("GENERAL", "precision"),
    )
    trainer.fit(model)
    best_model_path = val_checkpoint.best_model_path
    best_val_loss = val_checkpoint.best_model_score.item()

    trial.set_user_attr("model_path", best_model_path)
    trial.set_user_attr("best_val_loss", best_val_loss)
    trial.set_user_attr("Model type", model_class)
    hparams_save = {**hparams, "data_dir": str(hparams["data_dir"])}  # Path is not JSON
    trial.set_user_attr("hparams", hparams_save)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trial.set_user_attr("num_params", num_params)

    # The test loss is only recorded for information; it must not drive model selection.
    trainer.test(model, ckpt_path=best_model_path)
    test_loss = trainer.callback_metrics.get(
        "test_loss", torch.tensor(float("nan"))
    ).item()
    trial.set_user_attr("test_loss", test_loss)
    model.model_history.append(
        f"{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}: HPOpt, trial number: "
        f"{trial.number}, val loss: {best_val_loss}, test loss: {test_loss}\n"
    )
    model.hparams["model_history"] = model.model_history
    logger.log_hyperparams(
        hparams_save,
        {"losses/best_val_loss": best_val_loss, "losses/test_loss": test_loss},
    )
    return best_val_loss


def do_hp_optimization(config: configparser.ConfigParser) -> optuna.study.Study:
    db_file, storage = optuna_storage(config)
    os.makedirs(os.path.dirname(db_file), exist_ok=True)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=10, n_warmup_steps=5, interval_steps=1
    )
    study = optuna.create_study(
        direction="minimize",
        study_name=config["MODEL"]["model_class"],
        storage=storage,
        load_if_exists=True,
        pruner=pruner,
    )
    study.optimize(
        Objective(config),
        n_trials=config.getint("MODEL", "n_trials_hpopt"),
        timeout=config.getint("MODEL", "timeout_hpopt"),
        catch=[],
        show_progress_bar=True,
    )
    return study


def main():
    parser = argparse.ArgumentParser(
        description="Hyperparameter optimization for Exoplanets model"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the config file"
    )
    args = parser.parse_args()
    do_hp_optimization(read_config(args.config))


if __name__ == "__main__":
    main()
