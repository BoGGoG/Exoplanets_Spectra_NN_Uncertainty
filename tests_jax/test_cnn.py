"""Equinox CNNRegressor vs PyTorch CNNTimeSeriesRegressor (weights, BatchNorm, gradients, NLL)."""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from source.models.classical import CNNTimeSeriesRegressor
from source.models.common import NLLLossMultivariate
from source_jax.losses import gaussian_nll
from source_jax.models.cnn import CNNConfig, CNNRegressor, n_params
from source_jax.torch_compat import load_state_dict, load_torch_cnn

CKPT = Path("runs/2025_09_10/out/ensemble/ensemble_2/models/ckpt/CNNTimeSeriesRegressor_0.ckpt")
TEST_SPECTRA = Path("data/cleaned_up_version/train_test_split/spectra_test.csv")

SMALL = dict(
    in_length=51, n_out_features=6, in_channels=1, num_blocks=3, base_channels=8,
    cnn_enc_kernel_size=7, cnn_enc_stride=2, fc_enc_hidden_dims=[20],
    feature_heads_dims=[12, 10], dropout=0.0,
)


def _torch_and_jax(hp, seed=0):
    torch.manual_seed(seed)
    tm = CNNTimeSeriesRegressor(hp)
    tm.reset_weights(torch.Generator().manual_seed(seed))
    # non-trivial BN affine params / running stats
    with torch.no_grad():
        for m in tm.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.2, 0.2)
                m.running_mean.uniform_(-0.5, 0.5)
                m.running_var.uniform_(0.5, 2.0)
    sd = {k: v.detach().numpy() for k, v in tm.state_dict().items()}  # views; loader must copy
    jm, st = eqx.nn.make_with_state(CNNRegressor)(CNNConfig.from_dict(hp), key=jax.random.PRNGKey(0))
    jm, st = load_state_dict(jm, st, sd)
    return tm, jm, st


def _spectra(n=64, seed=0):
    rng = np.random.default_rng(seed)
    return (1.0 + 0.3 * rng.standard_normal((n, 51))).astype(np.float32)


def test_param_count_matches_torch():
    hp = dict(SMALL, base_channels=64, fc_enc_hidden_dims=[450], feature_heads_dims=[300, 500, 400])
    tm = CNNTimeSeriesRegressor(hp)
    jm, _ = eqx.nn.make_with_state(CNNRegressor)(CNNConfig.from_dict(hp), key=jax.random.PRNGKey(0))
    assert n_params(jm) == sum(p.numel() for p in tm.parameters())


def test_init_statistics_match_reset_weights():
    """Xavier/Kaiming bounds: compare std of init weights with the PyTorch reset (loose)."""
    hp = dict(SMALL, base_channels=64, fc_enc_hidden_dims=[450], feature_heads_dims=[300, 500, 400])
    tm = CNNTimeSeriesRegressor(hp)
    tm.reset_weights(torch.Generator().manual_seed(0))
    jm, _ = eqx.nn.make_with_state(CNNRegressor)(CNNConfig.from_dict(hp), key=jax.random.PRNGKey(1))
    pairs = [
        (tm.cnn_encoder[1][0].weight, jm.convs[1].weight),
        (tm.fc_encoder.fc_0.weight, jm.fc_encoder[0].weight),
        (tm.feature_heads[2].feature_head_2_fc_1.weight, jm.heads[2][1].weight),
    ]
    for t, j in pairs:
        assert t.shape == j.shape
        np.testing.assert_allclose(float(t.std()), float(jnp.std(j)), rtol=0.03)
        assert float(jnp.abs(j).max()) <= float(t.abs().max()) * 1.01 + 1e-6
    assert float(jnp.abs(jm.fc_encoder[0].bias).max()) == 0.0


def test_inference_matches_torch():
    tm, jm, st = _torch_and_jax(SMALL)
    x = _spectra()
    tm.eval()
    with torch.no_grad():
        out = tm(torch.tensor(x))
    (mu, s2), _ = jm(jnp.asarray(x), st, inference=True)
    np.testing.assert_allclose(np.asarray(mu), out.mus.numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(s2), out.sigmas2.numpy(), atol=1e-5, rtol=1e-5)


def test_loader_does_not_alias_torch_memory():
    """Regression: on the CPU backend, jnp.asarray could alias torch buffers updated in place by torch."""
    tm, jm, st = _torch_and_jax(SMALL)
    before = np.asarray(st.get(jm.bns[0].state_index)[0]).copy()
    with torch.no_grad():
        tm.cnn_encoder[0][1].running_mean.add_(1.0)
        tm.cnn_encoder[0][0].weight.mul_(2.0)
    np.testing.assert_array_equal(np.asarray(st.get(jm.bns[0].state_index)[0]), before)
    assert not np.allclose(np.asarray(jm.convs[0].weight), tm.cnn_encoder[0][0].weight.detach().numpy())


def test_train_mode_batchnorm_matches_torch():
    """Training forward (dropout 0): outputs and updated running stats equal PyTorch's."""
    tm, jm, st = _torch_and_jax(SMALL)
    x = _spectra(seed=1)
    tm.train()
    out = tm(torch.tensor(x))
    (mu, s2), st2 = jm(jnp.asarray(x), st, key=jax.random.PRNGKey(0), inference=False)
    np.testing.assert_allclose(np.asarray(mu), out.mus.detach().numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(s2), out.sigmas2.detach().numpy(), atol=1e-5, rtol=1e-5)
    for i, bn in enumerate(jm.bns):
        rm, rv = st2.get(bn.state_index)
        tbn = tm.cnn_encoder[i][1]
        np.testing.assert_allclose(np.asarray(rm), tbn.running_mean.numpy(), atol=1e-6)
        np.testing.assert_allclose(np.asarray(rv), tbn.running_var.numpy(), atol=1e-5, rtol=1e-5)


def test_gradients_match_torch():
    tm, jm, st = _torch_and_jax(SMALL)
    x, y = _spectra(seed=2), np.random.default_rng(3).standard_normal((64, 6)).astype(np.float32)
    tm.train()
    out = tm(torch.tensor(x))
    NLLLossMultivariate()(out.mus, out.sigmas2, torch.tensor(y)).backward()

    def loss(m):
        (mu, s2), _ = m(jnp.asarray(x), st, key=jax.random.PRNGKey(0), inference=False)
        return gaussian_nll(mu, s2, jnp.asarray(y))

    g = eqx.filter_grad(loss)(jm)
    pairs = [
        (tm.cnn_encoder[0][0].weight.grad, g.convs[0].weight),
        (tm.cnn_encoder[2][1].weight.grad, g.bns[2].weight),
        (tm.fc_encoder.fc_0.weight.grad, g.fc_encoder[0].weight),
        (tm.feature_heads[5].feature_head_5_fc_last.bias.grad, g.heads[5][-1].bias),
    ]
    for t, j in pairs:
        np.testing.assert_allclose(np.asarray(j), t.numpy(), atol=1e-5, rtol=1e-4)


def _clone(state):
    leaves, treedef = jax.tree_util.tree_flatten(state)
    return jax.tree_util.tree_unflatten(treedef, leaves)


def test_dropout_active_only_in_training():
    jm, st = eqx.nn.make_with_state(CNNRegressor)(
        CNNConfig.from_dict(dict(SMALL, dropout=0.5)), key=jax.random.PRNGKey(0)
    )
    x = jnp.asarray(_spectra())
    (a, _), _ = jm(x, _clone(st), key=jax.random.PRNGKey(1))
    (b, _), _ = jm(x, _clone(st), key=jax.random.PRNGKey(2))
    (c, _), _ = jm(x, st, inference=True)
    (d, _), _ = jm(x, st, inference=True)
    assert not np.allclose(a, b)
    np.testing.assert_array_equal(c, d)


def test_nll_matches_torch():
    rng = np.random.default_rng(0)
    mu, y = rng.standard_normal((2, 10, 6)).astype(np.float32)
    s2 = rng.uniform(0.01, 2, (10, 6)).astype(np.float32)
    t = NLLLossMultivariate()(torch.tensor(mu), torch.tensor(s2), torch.tensor(y)).item()
    np.testing.assert_allclose(float(gaussian_nll(mu, s2, y)), t, rtol=1e-6)


@pytest.mark.skipif(not (CKPT.exists() and TEST_SPECTRA.exists()), reason="checkpoint/data missing")
def test_checkpoint_equivalence_on_test_spectra():
    """
    The baseline checkpoint gives the same outputs in JAX and PyTorch (inference mode).

    Compared in float64 on both sides: in float32 the two frameworks round differently, and the trained
    network amplifies this (some test spectra are nearly flat, std/mean ~1e-4, so the per-spectrum
    normalization is ill-conditioned). Float32 differences are up to ~3e-3 on such spectra and ~1e-4 on
    typical ones; both frameworks are equally far from the float64 result. In float64 the port must agree
    to ~1e-9, which rules out any real implementation difference.
    """
    from source_jax.data import read_split

    x64 = read_split("test")[0][:2048]
    tm = CNNTimeSeriesRegressor(load_torch_cnn(CKPT)[3])
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    tm.load_state_dict({k.removeprefix("model."): v for k, v in ck["state_dict"].items()})
    tm.eval().double()
    with torch.no_grad():
        out64 = tm(torch.tensor(x64))
        out32 = tm.float()(torch.tensor(x64, dtype=torch.float32))

    with jax.enable_x64(True):
        model, state, _, _ = load_torch_cnn(CKPT, dtype=jnp.float64)
        assert model.convs[0].weight.dtype == jnp.float64
        (mu, s2), _ = model(jnp.asarray(x64), state, inference=True)
        mu, s2 = np.asarray(mu), np.asarray(s2)
    assert mu.dtype == np.float64
    np.testing.assert_allclose(mu, out64.mus.numpy(), atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(s2, out64.sigmas2.numpy(), atol=1e-9, rtol=1e-9)

    # float32 JAX vs float64: not worse than float32 PyTorch vs float64
    model, state, _, _ = load_torch_cnn(CKPT)
    (mu32, _), _ = jax.jit(lambda m, s, x: m(x, s, inference=True))(
        model, state, jnp.asarray(x64, dtype=jnp.float32)
    )
    err_jax = np.abs(np.asarray(mu32) - out64.mus.numpy()).max()
    err_torch = np.abs(out32.mus.numpy() - out64.mus.numpy()).max()
    assert err_jax <= 2 * err_torch + 1e-6, (err_jax, err_torch)
