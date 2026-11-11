import os
from collections import namedtuple
from pathlib import Path

import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import torch
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    StochasticWeightAveraging,
)
from lightning.pytorch.loggers import TensorBoardLogger

from source.models.Model01 import Model_with_Uncertainty_Lit, NLLLossMultivariate
from source.models.normalizers import MeanStdNormalizer
from source.models.QGRU import QGRU
from source.models.QNN import QNN_05, QNN_07_NoQ

# model output as named tuple instead of dict, because of some logging issues with dicts
# I think if one has self.example_input_array and wants to log the graph, it needs to be a tuple and not a dict
ModelOutput = namedtuple("ModelOutput", ["mus", "sigmas2"])
torch.set_float32_matmul_precision("highest")  # or "high"

if __name__ == "__main__":
    data_dir = Path("data") / "cleaned_up_version"
    n_load = 5_000

    hparams = {
        "model_class": QNN_07_NoQ,
        "data_dir": data_dir / "train_test_split",
        "n_load_train": n_load,
        "batch_size": 32,
        "val_batch_size": 128,
        "in_length": 51,
        "n_out_features": 6,
        "qgru_hidden_size": 32,
        "encoding_dim": 32,
        "linear_dims": [300, 300],
        "feature_heads_dims": [300, 300],
        "attention_dim": 8,
        # "n_q_out": 32,
        "alpha": 1.0,
        "dropout": 0.1,
        "n_qubits": 6,
        "lr": 1e-3,
        "q_noise_std": 0.01,
    }

    lit_logdir = Path("runs") / "2025_10_02_QRNNComp" / hparams["model_class"].__name__
    os.makedirs(lit_logdir, exist_ok=True)
    logger = TensorBoardLogger(
        lit_logdir,
        name=hparams["model_class"].__name__,
        default_hp_metric=False,
        log_graph=True,
    )
    model = Model_with_Uncertainty_Lit(
        hparams
    )  # first need to load Model_Lit. Not loaded usually because of circular imports
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {n_params}")
    # number of parameters in model.model.qlayer
    qlayer_params = sum(
        p.numel() for p in model.model.gru.parameters() if p.requires_grad
    )
    print(f"Number of trainable parameters in gru: {qlayer_params}")
    callbacks = [LearningRateMonitor(logging_interval="step")]
    trainer = L.Trainer(
        max_epochs=100,
        accelerator="gpu",
        # accelerator="cpu",
        devices=1,
        logger=logger,
        callbacks=callbacks,
    )
    trainer.fit(model)
    trainer.test(model)

# qlayer = make_time_series_quantum_layer_01(n_qubits=8, input_length=51)
