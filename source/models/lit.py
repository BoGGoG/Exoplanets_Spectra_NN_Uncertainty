"""
LightningModule wrappers.

- Model_with_Uncertainty_Lit: models returning ModelOutput(mus, sigmas2), trained with
  the Gaussian NLL (NLLLossMultivariate). Used for nearly all experiments.
- Model_without_Uncertainty_Lit: models returning only mus, trained with RMSE.
- ModelT_Lit: temperature-only variant; normalizes each wavelength bin with
  training-set mean/var (stored as buffers) instead of per-spectrum normalization.

Targets are standardized with a StandardScaler fitted on the training labels;
its mean/var are stored in hparams ("scaler_mean", "scaler_var") and restored
when loading from a checkpoint.

hparams["model_class"] may be a class or a registry name (see source.models.registry).
"""

import numpy as np
import lightning as L
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from source import data as D
from source.models.common import ModelOutput, NLLLossMultivariate
from source.models.registry import register_legacy_main_aliases, resolve_model_class
from source.plotting import (
    plot_errors_means_and_stds,
    plot_indiv_losses_hists,
    plot_indiv_losses_hists_per_variable,
    plot_indiv_values,
    plot_std_vs_pred_std,
    plot_true_vs_pred,
)


class _SpectraLitBase(L.LightningModule):
    """Shared data handling, optimizer setup and scaling for all Lit wrappers."""

    label_columns = slice(None)  # which label columns to predict
    plateau_patience = 3  # ReduceLROnPlateau patience of the default optimizer
    lr_fallback = (
        None  # used if hparams["lr"] is falsy (None -> hparams["lr"] required)
    )

    def __init__(self, hparams, verbose=False):
        super().__init__()
        model_class = resolve_model_class(hparams["model_class"])
        self.model = model_class(hparams, verbose=verbose)
        self.alpha = hparams["alpha"]
        self.save_hyperparameters(hparams)
        self.verbose = verbose
        self.setup_performed_train = False
        self.setup_performed_test = False
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.scaler = StandardScaler()
        self.scaler_mean = None
        self.scaler_var = None
        self.test_step_outputs = []
        self.labels_names = None
        self.model_history = []
        self._restore_scaler()

    @classmethod
    def load_from_checkpoint(cls, *args, **kwargs):
        register_legacy_main_aliases()  # for checkpoints that pickled __main__.<ModelClass>
        return super().load_from_checkpoint(*args, **kwargs)

    # ------------------------------------------------------------------ scaling
    def _restore_scaler(self):
        """Restore the label scaler from hparams (present in checkpoints after training)."""
        mean, var = self.hparams.get("scaler_mean"), self.hparams.get("scaler_var")
        if mean is None or var is None:
            return
        self.scaler_mean = np.asarray(mean, dtype=np.float64)
        self.scaler_var = np.asarray(var, dtype=np.float64)
        self.scaler.mean_ = self.scaler_mean
        self.scaler.var_ = self.scaler_var
        self.scaler.scale_ = np.sqrt(self.scaler_var)
        self.scaler.n_features_in_ = len(self.scaler_mean)
        self.scaler.n_samples_seen_ = 0  # unknown; needed so that a later re-fit can reset it

    def _scale_back(self, x_device, mus, sigmas2=None):
        """Undo label standardization (no-op if the scaler is unknown)."""
        if self.scaler_mean is None or self.scaler_var is None:
            return mus, sigmas2
        mean = torch.tensor(self.scaler_mean, dtype=torch.float32, device=x_device)
        var = torch.tensor(self.scaler_var, dtype=torch.float32, device=x_device)
        mus = mus * torch.sqrt(var) + mean
        if sigmas2 is not None:
            sigmas2 = sigmas2 * var
        return mus, sigmas2

    # --------------------------------------------------------------------- data
    def _on_train_spectra_loaded(self, spectra_train: torch.Tensor):
        """Hook for subclasses (e.g. input normalization statistics)."""

    def _preprocess(self, x):
        """Hook for subclasses: input transform applied before the model."""
        return x

    def setup(self, stage=None):
        hparams = self.hparams
        data_dir = hparams["data_dir"]
        nrows = hparams["n_load_train"]

        if (stage == "fit" or stage is None) and not self.setup_performed_train:
            spectra_train, labels_train = D.read_split(
                data_dir, "train", nrows, self.label_columns
            )
            self.labels_names = labels_train.columns.tolist()
            labels_train = self.scaler.fit_transform(labels_train.values)
            self.scaler_mean = self.scaler.mean_
            self.scaler_var = self.scaler.var_
            print(f"Loaded training spectra with shape: {spectra_train.shape}")
            print(f"Loaded training labels with shape: {labels_train.shape}")
            print(f"{self.scaler_mean=}, {self.scaler_var=}")
            # store in hparams so they end up in the checkpoint
            self.hparams["scaler_mean"] = self.scaler_mean
            self.hparams["scaler_var"] = self.scaler_var

            spectra_train = D.to_tensor(spectra_train)
            self._on_train_spectra_loaded(spectra_train)
            train_ds, val_ds = D.train_val_split(
                torch.utils.data.TensorDataset(spectra_train, D.to_tensor(labels_train))
            )
            self.train_loader = D.make_loader(
                train_ds, hparams["batch_size"], shuffle=True
            )
            self.val_loader = D.make_loader(
                val_ds, hparams["val_batch_size"], shuffle=False
            )
            self.setup_performed_train = True

        if stage == "test" and not self.setup_performed_test:
            # NOTE: uses n_load_train also for the test set
            spectra_test, labels_test = D.read_split(
                data_dir, "test", nrows, self.label_columns
            )
            labels_test = self.scaler.transform(labels_test.values)
            test_ds = D.tensor_dataset(spectra_test, labels_test)
            self.test_loader = D.make_loader(
                test_ds, hparams["val_batch_size"], shuffle=False
            )
            self.setup_performed_test = True

    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return self.val_loader

    def test_dataloader(self):
        return self.test_loader

    def forward(self, x):
        return self.model(self._preprocess(x))

    # ---------------------------------------------------------------- optimizer
    def configure_optimizers(self):
        """
        Default: Adam + ReduceLROnPlateau. Training scripts can override by setting
        ``self.external_optimizer`` and ``self.external_scheduler`` (see
        source.training.common.attach_external_optimizer).
        """
        if hasattr(self, "external_optimizer") and hasattr(self, "external_scheduler"):
            if self.verbose:
                print(
                    "Using external optimizer and scheduler: "
                    f"{self.external_optimizer}, {self.external_scheduler}"
                )
            return {
                "optimizer": self.external_optimizer,
                "lr_scheduler": {
                    "scheduler": self.external_scheduler,
                    "monitor": "losses/val_loss",
                    "frequency": 1,
                },
            }
        lr = self.hparams["lr"]
        if self.lr_fallback is not None:
            lr = lr or self.lr_fallback
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=self.plateau_patience
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "losses/val_loss",
                "frequency": 1,
            },
        }

    def _log_epoch(self, name, value, prog_bar=True):
        self.log(
            name, value, on_step=False, on_epoch=True, prog_bar=prog_bar, logger=True
        )

    def _gather_test_outputs(self, key):
        return torch.cat([o[key] for o in self.test_step_outputs], dim=0).detach().cpu()


class Model_with_Uncertainty_Lit(_SpectraLitBase):
    """Models predicting (mu, sigma^2) per target; Gaussian NLL loss."""

    def __init__(self, hparams, verbose=False):
        super().__init__(hparams, verbose)
        self.criterion = NLLLossMultivariate(reduction="mean", alpha=self.alpha)
        self.pred_criterion = nn.MSELoss(reduction="mean")

    def training_step(self, batch, batch_idx):
        x, y = batch
        out = self(x)
        loss = self.criterion(out.mus, out.sigmas2, y)
        self._log_epoch("losses/train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        out = self(x)
        loss = self.criterion(out.mus, out.sigmas2, y)
        self._log_epoch("losses/val_loss", loss)
        self._log_epoch(
            "losses/val_pred_loss", self.pred_criterion(out.mus, y), prog_bar=False
        )
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        """Returns ModelOutput in ORIGINAL label units (if the scaler is known)."""
        x, _ = batch
        out = self(x)
        mus, sigmas2 = self._scale_back(x.device, out.mus, out.sigmas2)
        return ModelOutput(mus=mus, sigmas2=sigmas2)

    def test_step(self, batch, batch_idx):
        x, y = batch
        out = self(x)
        loss = self.criterion(out.mus, out.sigmas2, y)
        self._log_epoch("test_loss", loss)
        self._log_epoch("test_pred_loss", self.pred_criterion(out.mus, y))
        self.test_step_outputs.append(
            {"x": x, "y": y, "y_pred": out.mus, "sigmas2_pred": out.sigmas2}
        )
        return loss

    def _test_plots(
        self,
        y,
        y_pred,
        sigmas2_pred,
        indiv_rmse,
        indiv_rmse_per_var,
        indiv_nll,
        indiv_nll_per_var,
    ):
        plot_indiv_losses_hists(self, indiv_rmse, lossname="RMSE")
        plot_indiv_losses_hists(
            self, indiv_rmse, lossname="RMSE", y_scale="log", x_scale="log"
        )
        plot_indiv_losses_hists_per_variable(self, indiv_rmse_per_var, lossname="RMSE")
        plot_indiv_losses_hists_per_variable(
            self, indiv_rmse_per_var, lossname="RMSE", y_scale="log", x_scale="log"
        )
        plot_indiv_losses_hists(self, indiv_nll, lossname="NLL")
        plot_indiv_losses_hists_per_variable(self, indiv_nll_per_var, lossname="NLL")
        plot_std_vs_pred_std(self, y, y_pred, sigmas2_pred)
        plot_indiv_values(self, y)
        plot_errors_means_and_stds(self, y, y_pred, sigmas2_pred)
        plot_true_vs_pred(self, y, y_pred, sigmas2_pred)

    def on_test_epoch_end(self):
        y = self._gather_test_outputs("y")
        y_pred = self._gather_test_outputs("y_pred")
        sigmas2_pred = self._gather_test_outputs("sigmas2_pred")

        # back to original units
        y_pred = torch.tensor(self.scaler.inverse_transform(y_pred))
        y = torch.tensor(self.scaler.inverse_transform(y))
        sigmas2_pred = sigmas2_pred * (torch.tensor(self.scaler.scale_) ** 2)

        nll_per_var = NLLLossMultivariate(reduction=None, alpha=self.alpha)(
            y_pred, sigmas2_pred, y
        )
        indiv_nll = nll_per_var.mean(dim=1).numpy()
        mse_per_var = torch.nn.MSELoss(reduction="none")(y, y_pred)
        indiv_rmse = torch.sqrt(mse_per_var.mean(dim=1)).numpy()
        indiv_rmse_per_var = torch.sqrt(mse_per_var).numpy()
        self._test_plots(
            y,
            y_pred,
            sigmas2_pred,
            indiv_rmse,
            indiv_rmse_per_var,
            indiv_nll,
            nll_per_var.numpy(),
        )
        self.test_step_outputs.clear()


class Model_without_Uncertainty_Lit(_SpectraLitBase):
    """Models predicting only mu; trained with RMSE (sqrt of MSE)."""

    def __init__(self, hparams, verbose=False):
        super().__init__(hparams, verbose)
        self.criterion = nn.MSELoss(reduction="mean")

    def _rmse(self, y_pred, y):
        return torch.sqrt(self.criterion(y_pred, y))

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = self._rmse(self(x), y)
        self._log_epoch("losses/train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        loss = self._rmse(self(x), y)
        self._log_epoch("losses/val_loss", loss)
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, _ = batch
        mus, _ = self._scale_back(x.device, self(x))
        return mus

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        loss = self._rmse(y_pred, y)
        self._log_epoch("test_loss", loss)
        self.test_step_outputs.append({"x": x, "y": y, "y_pred": y_pred})
        return loss

    def on_test_epoch_end(self):
        y = torch.tensor(self.scaler.inverse_transform(self._gather_test_outputs("y")))
        y_pred = torch.tensor(
            self.scaler.inverse_transform(self._gather_test_outputs("y_pred"))
        )
        mse_per_var = torch.nn.MSELoss(reduction="none")(y, y_pred)
        indiv_rmse = torch.sqrt(mse_per_var.mean(dim=1)).numpy()
        indiv_rmse_per_var = torch.sqrt(mse_per_var).numpy()
        plot_indiv_losses_hists(self, indiv_rmse, lossname="RMSE")
        plot_indiv_losses_hists(
            self, indiv_rmse, lossname="RMSE", y_scale="log", x_scale="log"
        )
        plot_indiv_losses_hists_per_variable(self, indiv_rmse_per_var, lossname="RMSE")
        plot_indiv_losses_hists_per_variable(
            self, indiv_rmse_per_var, lossname="RMSE", y_scale="log", x_scale="log"
        )
        plot_true_vs_pred(self, y, y_pred, None)
        self.test_step_outputs.clear()


class ModelT_Lit(Model_with_Uncertainty_Lit):
    """
    Temperature-only model. Inputs are normalized per wavelength bin with the
    training-set mean/var (buffers x_mean/x_var, saved in the checkpoint).
    """

    label_columns = slice(0, 1)  # only planet_temp
    plateau_patience = 5
    lr_fallback = 1e-3

    def __init__(self, hparams, verbose=False):
        super().__init__(hparams, verbose)
        self.register_buffer("x_mean", torch.zeros(hparams["in_length"]))
        self.register_buffer("x_var", torch.zeros(hparams["in_length"]))

    def normalize(self, x):
        return (x - self.x_mean) / torch.sqrt(self.x_var.clamp(1e-6))

    def _preprocess(self, x):
        return self.normalize(x)

    def _on_train_spectra_loaded(self, spectra_train):
        spectra_means = spectra_train.mean(dim=0)
        spectra_vars = spectra_train.var(dim=0)
        self.x_mean.copy_(spectra_means)
        self.x_var.copy_(spectra_vars)

    def _test_plots(
        self,
        y,
        y_pred,
        sigmas2_pred,
        indiv_rmse,
        indiv_rmse_per_var,
        indiv_nll,
        indiv_nll_per_var,
    ):
        plot_indiv_losses_hists(self, indiv_rmse, lossname="RMSE")
        plot_indiv_losses_hists(
            self, indiv_rmse, lossname="RMSE", y_scale="log", x_scale="log"
        )
        plot_indiv_losses_hists(
            self, indiv_rmse, lossname="RMSE", y_scale="log", x_scale="linear"
        )


# Backwards-compatible alias (used in older notebooks)
Model_Lit = Model_with_Uncertainty_Lit
