"""Slice 014, step 4: integrated gradients (source_jax/atmo/attribution.py) and the fixed-normalization hook of the set model."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from source_jax.atmo import generator as G
from source_jax.atmo.attribution import attribute, integrated_gradients
from source_jax.atmo.train import atmo_set_config, simulate_layouts
from source_jax.binning.layouts import pad, random_layout
from source_jax.binning.model import DeepSetsGaussian, SetConfig

SMALL = dict(n_freq=4, phi_width=16, phi_depth=1, code_dim=8, rho_width=16, rho_depth=1, precision_feats=True, d_model=16, n_heads=2,
             n_layers=1, n_seeds=2, c_weighted=True, amp_norm=True, snr_sigma=True, encoder="settransformer", head="bounded")


def test_linear_ig_is_exact():
    """f(x) = A x: IG_ki = A_ki (x_i - x0_i) for any number of steps."""
    rng = np.random.default_rng(0)
    A, x, x0 = (jnp.asarray(v, jnp.float32) for v in (rng.normal(size=(3, 7)), rng.normal(size=7), rng.normal(size=7)))
    ig, fx, f0 = integrated_gradients(lambda v: A @ v, x, x0, n_steps=4)
    np.testing.assert_allclose(np.asarray(ig), np.asarray(A * (x - x0)[None]), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(ig.sum(1)), np.asarray(fx - f0), rtol=1e-5, atol=1e-5)


def test_quadratic_ig_is_exact_with_trapezoid():
    """f(x) = sum x^2: the integrand is linear in a, so the trapezoid rule is exact: IG_i = x_i^2 - x0_i^2."""
    x, x0 = jnp.array([1.0, -2.0, 0.5]), jnp.array([0.3, 0.1, -1.0])
    ig, _, _ = integrated_gradients(lambda v: jnp.sum(v**2)[None], x, x0, n_steps=3)
    np.testing.assert_allclose(np.asarray(ig[0]), np.asarray(x**2 - x0**2), rtol=1e-5)


def _batch(n=3):
    rng = np.random.default_rng(1)
    lays = [random_layout(rng, r_range=(2.0, 10.0), lam_range=(G.LAM_MIN, G.LAM_MAX)) for _ in range(n)]
    n_pad = max(lay[0].size for lay in lays) + 8  # every spectrum has padded bins
    d = simulate_layouts(G.make(), lays, jax.random.PRNGKey(1))
    LO, HI, M = pad(lays, n_pad=n_pad)
    Y, S = np.zeros((n, n_pad)), np.ones((n, n_pad))
    for i, lay in enumerate(lays):
        k = lay[0].size
        Y[i, :k], S[i, :k] = d["y"][i, :k], d["sigma"][i, :k]
    return LO, HI, Y, S, M


def _ensemble(n_members=2):
    cfg = atmo_set_config(SetConfig(**SMALL))
    return eqx.filter_vmap(lambda k: DeepSetsGaussian(cfg, key=k))(jax.random.split(jax.random.PRNGKey(0), n_members))


def test_norm_hook_default_unchanged():
    """norm = the model's own (c, s) gives the same output as norm = None."""
    model = DeepSetsGaussian(atmo_set_config(SetConfig(**SMALL)), key=jax.random.PRNGKey(0))
    LO, HI, Y, S, M = (jnp.asarray(a[0]) for a in _batch(1))
    LO, HI, Y, S = (a.astype(jnp.float32) for a in (LO, HI, Y, S))
    mu0, L0 = model(LO, HI, Y, S, M)
    mu1, L1 = model(LO, HI, Y, S, M, norm=model.spectrum_norm(LO, HI, Y, M))
    np.testing.assert_array_equal(np.asarray(mu0), np.asarray(mu1))
    np.testing.assert_array_equal(np.asarray(L0), np.asarray(L1))


def test_completeness_and_padding_on_the_model():
    models = _ensemble()
    LO, HI, Y, S, M = _batch()
    for mode, n_steps in (("frozen", 64), ("free", 256)):
        r = attribute(models, LO, HI, Y, S, M, n_steps=n_steps, mode=mode, chunk=2)
        scale = np.maximum(np.abs(r["f"] - r["f0"]), 0.1)
        assert np.all(np.abs(r["err"]) <= 0.02 * scale), (mode, np.abs(r["err"]).max())
        assert np.all(r["ig"][~np.broadcast_to(M[:, None, :], r["ig"].shape)] == 0.0)


def test_sigma_attribution_completeness_and_baselines():
    """wrt = "log_sigma": completeness for both baselines, padded bins 0, y-attribution unchanged by the new arguments."""
    from source_jax.atmo.attribution import sigma_baseline_log

    ls, m = jnp.log(jnp.array([1.0, 2.0, 4.0, 1.0])), jnp.array([True, True, True, False])
    np.testing.assert_allclose(np.asarray(sigma_baseline_log(ls, m, "scaled", 4.0)), np.log([0.25, 0.5, 1.0, 1.0]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(sigma_baseline_log(ls, m, "flat")), [np.log(2.0)] * 3 + [0.0], rtol=1e-6, atol=1e-7)
    models = _ensemble()
    LO, HI, Y, S, M = _batch()
    for base in ("scaled", "flat"):
        r = attribute(models, LO, HI, Y, S, M, n_steps=64, chunk=2, wrt="log_sigma", sigma_base=base)
        scale = np.maximum(np.abs(r["f"] - r["f0"]), 0.1)
        assert np.all(np.abs(r["err"]) <= 0.02 * scale), (base, np.abs(r["err"]).max())
        assert np.all(r["ig"][~np.broadcast_to(M[:, None, :], r["ig"].shape)] == 0.0)
    a = attribute(models, LO, HI, Y, S, M, n_steps=8, chunk=2)
    b = attribute(models, LO, HI, Y, S, M, n_steps=8, chunk=2, wrt="y", sigma_base="flat")
    np.testing.assert_array_equal(a["ig"], b["ig"])


def test_signed_normalization():
    """Slice 020: spectrum_norm of a signed_norm network is (c, A); passing it back changes nothing, and the attributions are complete."""
    from . import nine
    from source_jax.platon_sim import train as T

    cfg = nine.model_config("settransformer")
    models = T.init_ensemble(cfg, 2, jax.random.PRNGKey(0))
    LO, HI, Y, S, M = _batch()
    LO, HI, Y, S = (jnp.asarray(a, jnp.float32) for a in (LO, HI, Y, S))
    model = DeepSetsGaussian(cfg, key=jax.random.PRNGKey(0))
    norm = model.spectrum_norm(LO[0], HI[0], Y[0], M[0])
    for a, b in zip(model(LO[0], HI[0], Y[0], S[0], M[0]), model(LO[0], HI[0], Y[0], S[0], M[0], norm=norm)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    r = attribute(models, LO, HI, Y, S, M, n_steps=64, mode="frozen", chunk=2)
    assert np.all(np.abs(r["err"]) <= 0.02 * np.maximum(np.abs(r["f"] - r["f0"]), 0.1))
