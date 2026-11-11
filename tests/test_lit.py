import numpy as np
import torch

from source.models.lit import Model_with_Uncertainty_Lit
from tests.conftest import SMALL_HPARAMS


def _hp(**kw):
    return {**SMALL_HPARAMS, "model_class": "CNNTimeSeriesRegressor", "alpha": 1.0,
            "lr": 1e-3, "data_dir": "unused", "n_load_train": 10, "batch_size": 4,
            "val_batch_size": 4, **kw}


def test_scaler_restored_from_hparams(spectra):
    mean, var = np.arange(6.0), np.arange(1.0, 7.0)
    lit = Model_with_Uncertainty_Lit(_hp(scaler_mean=mean, scaler_var=var)).eval()
    out = lit.predict_step((spectra, None), 0)
    raw = lit(spectra)
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    assert torch.allclose(out.mus, raw.mus * torch.sqrt(t(var)) + t(mean), atol=1e-5)
    assert torch.allclose(out.sigmas2, raw.sigmas2 * t(var), atol=1e-5)
    # the sklearn scaler is usable (needed for trainer.test on a loaded checkpoint)
    assert np.allclose(lit.scaler.inverse_transform(np.zeros((1, 6))), mean)
    # ...and can still be re-fitted (setup("fit") on a loaded checkpoint)
    lit.scaler.fit(np.random.rand(5, 6))


def test_no_scaler_means_identity(spectra):
    lit = Model_with_Uncertainty_Lit(_hp()).eval()
    assert torch.allclose(lit.predict_step((spectra, None), 0).mus, lit(spectra).mus)
