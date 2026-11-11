import pytest
import torch

from source.models.common import ModelOutput, NLLLossMultivariate
from source.models.registry import available_models, get_model_class
from tests.conftest import OVERRIDES, SMALL_HPARAMS

SLOW = {"QNN_03"}  # 13-layer circuit evaluated per sample


@pytest.mark.parametrize("name", available_models())
def test_forward_shapes(name, spectra):
    hp = {**SMALL_HPARAMS, **OVERRIDES.get(name, {})}
    torch.manual_seed(0)
    model = get_model_class(name)(hp).eval()
    with torch.no_grad():
        out = model(spectra)
    n_out = hp["n_out_features"]
    if isinstance(out, ModelOutput):
        assert out.mus.shape == out.sigmas2.shape == (3, n_out)
        assert (out.sigmas2 >= 0).all()
    else:  # *_NoSigma models
        assert out.shape == (3, n_out)


@pytest.mark.parametrize("name", ["CNNTimeSeriesRegressor", "QNN_01", "Model_03"])
def test_reset_weights_is_seeded(name, spectra):
    hp = {**SMALL_HPARAMS, **OVERRIDES.get(name, {})}
    a, b = get_model_class(name)(hp).eval(), get_model_class(name)(hp).eval()
    a.reset_weights(torch.Generator().manual_seed(1))
    b.reset_weights(torch.Generator().manual_seed(1))
    for (ka, va), (_, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        if "qlayer" not in ka:  # quantum weights are not reset
            assert torch.equal(va, vb), ka


def test_nll_loss_values():
    y = torch.tensor([[1.0, 2.0]])
    mu = torch.tensor([[1.0, 3.0]])
    s2 = torch.tensor([[1.0, 4.0]])
    per_elem = NLLLossMultivariate(reduction=None)(mu, s2, y)
    expected = torch.tensor([[0.0, 0.5 * torch.log(torch.tensor(4.0)) + 0.5 * 1 / 4]])
    assert torch.allclose(per_elem, expected, atol=1e-6)
    assert torch.isclose(NLLLossMultivariate()(mu, s2, y), expected.sum())
