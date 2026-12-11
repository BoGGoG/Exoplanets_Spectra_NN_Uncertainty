"""Slice 012: input normalization options and the new encoders (residual Deep Sets, multi pooling, Set Transformer, GRU / LSTM)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from source_jax.atmo import generator as G
from source_jax.atmo.train import AtmoTrainConfig, atmo_set_config, simulate_layouts, train
from source_jax.binning.layouts import pad, random_layout
from source_jax.binning.model import LOGC_CENTRE, LOGC_SCALE, LOGS_SCALE, DeepSetsGaussian, SetConfig, tokens

SMALL = dict(n_freq=4, phi_width=16, phi_depth=1, code_dim=8, rho_width=16, rho_depth=1, precision_feats=True, d_model=16, n_heads=2,
             n_layers=1, n_seeds=2)
NORM = dict(c_weighted=True, amp_norm=True, snr_sigma=True)
VARIANTS = {
    "norm": NORM,
    "res_multi": dict(NORM, resnet=True, pooling="multi"),
    "settransformer": dict(NORM, encoder="settransformer"),
    "gru": dict(NORM, encoder="gru"),
    "lstm": dict(NORM, encoder="lstm"),
}


def _model(**kw):
    return DeepSetsGaussian(atmo_set_config(SetConfig(**{**SMALL, **kw})), key=jax.random.PRNGKey(0))


def _spectrum(seed=0, n_pad=None):
    rng = np.random.default_rng(seed)
    lay = random_layout(rng, r_range=(5.0, 50.0), lam_range=(G.LAM_MIN, G.LAM_MAX))
    d = simulate_layouts(G.make(), [lay], jax.random.PRNGKey(seed))
    if n_pad is not None:
        LO, HI, M = pad([lay], n_pad=n_pad)
        n = lay[0].size
        y = np.zeros((1, n_pad)); s = np.ones((1, n_pad))
        y[:, :n], s[:, :n] = d["y"][:, :n], d["sigma"][:, :n]
        d = dict(LO=LO, HI=HI, M=M, y=y, sigma=s)
    return [jnp.asarray(d[k][0], jnp.float32) for k in ("LO", "HI", "y", "sigma")] + [jnp.asarray(d["M"][0])]


def test_default_summary_is_the_011_formula():
    """Default options: slog(sum phi(tokens(y / c, sigma / c))) and the standardized log c, exactly (same ops as the 011 code)."""
    model = _model()
    lo, hi, y, s, m = _spectrum()
    c = jnp.sum(jnp.where(m, y, 0.0)) / jnp.maximum(jnp.sum(m), 1)
    cfg = model.cfg
    t = tokens(lo, hi, y / c, s / c, cfg.n_freq, False, True, relative=True, lam_min=cfg.lam_min, lam_max=cfg.lam_max)
    sm = jnp.sum(jnp.where(m[:, None], jax.vmap(model.phi)(t), 0.0), axis=0)
    ref = jnp.concatenate([jnp.sign(sm) * jnp.log1p(jnp.abs(sm)), ((jnp.log(c) - LOGC_CENTRE) / LOGC_SCALE)[None]])
    np.testing.assert_array_equal(np.asarray(model.summary(lo, hi, y, s, m)), np.asarray(ref))
    assert model.enc is None and len(jax.tree_util.tree_leaves(model)) == len(jax.tree_util.tree_leaves((model.phi, model.rho)))


@pytest.mark.parametrize("name", list(VARIANTS))
def test_variants_ignore_padding_and_bin_order(name):
    model = _model(**VARIANTS[name])
    lo, hi, y, s, m = _spectrum(1)
    mu, L = model(lo, hi, y, s, m)
    assert mu.shape == (6,) and L.shape == (6, 6) and np.all(np.isfinite(np.asarray(L)))
    mu_p, L_p = model(*_spectrum(1, n_pad=lo.size + 13))
    np.testing.assert_allclose(np.asarray(mu_p), np.asarray(mu), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.asarray(L_p), np.asarray(L), rtol=1e-4, atol=1e-5)
    perm = np.random.default_rng(0).permutation(lo.size)
    mu_q, _ = model(lo[perm], hi[perm], y[perm], s[perm], m[perm])
    np.testing.assert_allclose(np.asarray(mu_q), np.asarray(mu), rtol=1e-4, atol=1e-5)


def test_amplitude_normalization_moves_scale_into_log_s():
    """With amp_norm, scaling the relative features y / c - 1 by k changes only log s (sigma scaled along, so the SNR is unchanged)."""
    model = _model(**NORM)
    lo, hi, y, s, m = _spectrum(2)
    c = jnp.sum(jnp.where(m, jnp.log(hi / lo) * y, 0.0)) / jnp.sum(jnp.where(m, jnp.log(hi / lo), 0.0))
    k = 2.5
    y2, s2 = c * (1 + k * (y / c - 1)), k * s
    h1, h2 = np.asarray(model.summary(lo, hi, y, s, m)), np.asarray(model.summary(lo, hi, y2, s2, m))
    np.testing.assert_allclose(h1[:-1], h2[:-1], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(h2[-1] - h1[-1], np.log(k) / LOGS_SCALE, rtol=1e-3)


def test_weighted_c_ignores_how_densely_a_region_is_binned():
    """A flat spectrum split into unequal bins: weighted c is the level; tokens of a constant spectrum are 0 for y."""
    model = _model(**NORM)
    lo = jnp.asarray([0.5, 0.6, 0.7, 1.0], jnp.float32); hi = jnp.asarray([0.6, 0.7, 1.0, 7.8], jnp.float32)
    y = jnp.asarray([0.02, 0.02, 0.01, 0.01], jnp.float32); s = jnp.full(4, 1e-4, jnp.float32); m = jnp.ones(4, bool)
    t, extra = model._tokens_v2(lo, hi, y, s, m)
    w = np.log(np.asarray(hi) / np.asarray(lo))
    c = float(np.sum(w * np.asarray(y)) / w.sum())
    np.testing.assert_allclose(float(extra[0][0]), (np.log(c) - LOGC_CENTRE) / LOGC_SCALE, rtol=1e-5)
    assert c < 0.0125  # the narrow bins at 0.02 hardly count (plain mean: 0.015)


def test_settransformer_and_gru_differ_from_deep_sets_and_count_parameters():
    n = {k: sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(_model(**v), eqx.is_array))) for k, v in VARIANTS.items()}
    assert len(set(n.values())) == len(n)


def test_snr_sigma_needs_amp_norm():
    with pytest.raises(ValueError):
        _model(c_weighted=True, snr_sigma=True)


@pytest.mark.parametrize("name", ["res_multi", "settransformer", "gru"])
def test_training_smoke(tmp_path, name):
    tcfg = AtmoTrainConfig(n_members=2, steps=4, batch_size=8, grad_accum=2, pool_size=64, eval_every=2, n_val=32, warmup=1)
    ens = train(SetConfig(**{**SMALL, **VARIANTS[name]}), tcfg, tmp_path, log=lambda *_: None)
    assert ens is not None and (tmp_path / "meta.json").exists()
