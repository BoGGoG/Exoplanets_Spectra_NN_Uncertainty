"""Slice 012 step 5b: the "flat" model (bin values only, fixed Ariel binning)."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from source_jax.atmo import evaluate as E
from source_jax.atmo import generator as G
from source_jax.atmo.train import AtmoTrainConfig, atmo_set_config, simulate_layouts, train
from source_jax.binning.layouts import pad
from source_jax.binning.model import DeepSetsGaussian, SetConfig

SMALL = dict(phi_depth=1, rho_width=16, rho_depth=1, d_model=8)


def _model(**kw):
    return DeepSetsGaussian(atmo_set_config(SetConfig(**{**SMALL, "encoder": "flat", **kw})), key=jax.random.PRNGKey(0))


def _ariel(n_pad=64, seed=0):
    """One Ariel spectrum padded to n_pad bins (as in the training pool: real bins first, padding at the end)."""
    lay = G.ariel_layout()
    d = simulate_layouts(G.make(), [lay], jax.random.PRNGKey(seed))
    LO, HI, M = pad([lay], n_pad=n_pad)
    y, s = np.zeros((1, n_pad)), np.ones((1, n_pad))
    y[:, :52], s[:, :52] = d["y"][:, :52], d["sigma"][:, :52]
    return [jnp.asarray(a[0], jnp.float32) for a in (LO, HI, y, s)] + [jnp.asarray(M[0])]


def test_flat_sees_only_the_bin_values():
    m = _model()
    lo, hi, y, s, mask = _ariel()
    mu, L = m(lo, hi, y, s, mask)
    assert mu.shape == (6,) and L.shape == (6, 6) and np.all(np.isfinite(np.asarray(mu)))
    # other wavelengths / widths, sigma, padding values, mask: same output
    mu2, L2 = m(lo * 1.3, hi * 1.7, y.at[52:].set(5.0), s * 3.0, jnp.ones_like(mask))
    np.testing.assert_array_equal(np.asarray(mu), np.asarray(mu2))
    np.testing.assert_array_equal(np.asarray(L), np.asarray(L2))
    # the bin values matter
    mu3, _ = m(lo, hi, y.at[10].mul(1.1), s, mask)
    assert not np.allclose(np.asarray(mu), np.asarray(mu3))


def test_flat_sigma_uses_sigma_and_sizes():
    lo, hi, y, s, mask = _ariel()
    m = _model(flat_sigma=True)
    assert not np.allclose(np.asarray(m(lo, hi, y, s, mask)[0]), np.asarray(m(lo, hi, y, s * 2.0, mask)[0]))
    assert m.cfg.rho_in == 8 and _model().enc.layers[0].weight.shape[1] == 52 and m.enc.layers[0].weight.shape[1] == 104


def test_flat_rejects_fewer_bins_and_random_layouts(tmp_path):
    lo, hi, y, s, mask = _ariel(n_pad=64)
    with pytest.raises(ValueError):
        _model()(lo[:30], hi[:30], y[:30], s[:30], mask[:30])
    with pytest.raises(ValueError):
        train(SetConfig(**SMALL, encoder="flat"), AtmoTrainConfig(steps=2), tmp_path, log=lambda *_: None)


def test_default_config_has_no_flat_leaves():
    m = DeepSetsGaussian(atmo_set_config(SetConfig()), key=jax.random.PRNGKey(0))
    assert m.enc is None and m.cfg.rho_in == SetConfig().code_dim + 1


@pytest.mark.parametrize("flat_sigma", [False, True])
def test_flat_training_and_evaluation_smoke(tmp_path, flat_sigma):
    tcfg = AtmoTrainConfig(n_members=2, steps=4, batch_size=8, grad_accum=2, pool_size=64, eval_every=2, n_val=32, warmup=1,
                           layout_set="ariel")
    ens = train(SetConfig(**SMALL, encoder="flat", flat_sigma=flat_sigma), tcfg, tmp_path, log=lambda *_: None)
    assert ens is not None and (tmp_path / "meta.json").exists()
    summ = E.evaluate(tmp_path, small=True, log=lambda *_: None)
    assert list(summ["sets"]) == ["ariel"]
    assert np.all(np.isfinite(summ["sets"]["ariel"]["rmse_rel_prior"]))
    assert json.loads((tmp_path / "eval" / "summary_small.json").read_text())["sets"].keys() == {"ariel"}


def _inputs(m, spectra):
    """The flat encoder's input vectors (encoder replaced by the identity)."""
    import equinox as eqx
    mi = eqx.tree_at(lambda t: t.enc, m, eqx.nn.Identity())
    return np.stack([np.asarray(mi.summary(*sp)) for sp in spectra])


def _ariels(n, n_pad=64):
    lay = G.ariel_layout()
    d = simulate_layouts(G.make(), [lay] * n, jax.random.PRNGKey(7))
    LO, HI, M = pad([lay] * n, n_pad=n_pad)
    y, s = np.zeros((n, n_pad)), np.ones((n, n_pad))
    y[:, :52], s[:, :52] = d["y"][:, :52], d["sigma"][:, :52]
    return [[jnp.asarray(a[i], jnp.float32) for a in (LO, HI, y, s)] + [jnp.asarray(M[i])] for i in range(n)]


def test_flat_sigma_own_scale_is_standardized_and_default_reproduces_the_old_run():
    sp = _ariels(200)
    x = _inputs(_model(flat_sigma=True, flat_sigma_scale="own"), sp)[:, 52:]
    assert abs(x.mean()) < 0.25 and 0.75 < x.std() < 1.25
    xd = _inputs(_model(flat_sigma=True), sp)[:, 52:]   # default "depth" = the 2026-12-13 scaling (out_flatsig_s0)
    np.testing.assert_allclose(xd, (np.log(np.stack([np.asarray(p[3][:52]) for p in sp])) + 6.0) / 1.35, rtol=1e-5, atol=1e-5)
    # the depth block is the same in both
    np.testing.assert_array_equal(_inputs(_model(flat_sigma=True, flat_sigma_scale="own"), sp[:3])[:, :52],
                                  _inputs(_model(flat_sigma=True), sp[:3])[:, :52])
    with pytest.raises(ValueError):
        _model(flat_sigma=True, flat_sigma_scale="bogus")


def test_flat_norm_inputs():
    sp = _ariels(200)
    m = _model(flat_norm=True)
    assert m.enc.layers[0].weight.shape[1] == 54 and m.cfg.rho_in == 8
    x = _inputs(m, sp)
    r = x[:, :52]
    w = np.log(np.asarray(sp[0][1][:52]) / np.asarray(sp[0][0][:52]))   # c and s are weighted by bin width in log lambda
    np.testing.assert_allclose(r @ w / w.sum(), 0.0, atol=1e-3)                      # shape block: weighted mean 0 ...
    v = (r * r) @ w / w.sum()                     # ... and weighted variance 1 per spectrum, below 1 only where s hits S_FLOOR (flat spectra)
    assert np.all(v < 1.0 + 1e-3) and np.mean(v > 0.98) > 0.9
    assert np.all(np.abs(x[:, 52:].mean(0)) < 1.0) and np.all(x[:, 52:].std(0) < 2.0)   # ln c, ln s: order 1
    # scaling all depths changes only ln c; padding, sigma and the mask do not matter
    lo, hi, y, s, mask = sp[0]
    x2 = _inputs(m, [[lo, hi, y * 2.0, s * 3.0, jnp.ones_like(mask)]])[0]
    np.testing.assert_allclose(x2[:52], x[0, :52], atol=1e-4)
    np.testing.assert_allclose(x2[52], x[0, 52] + np.log(2.0) / 1.35, atol=1e-4)
    with pytest.raises(ValueError):
        _model(flat_norm=True, flat_sigma=True)


def test_flat_norm_training_smoke(tmp_path):
    tcfg = AtmoTrainConfig(n_members=2, steps=4, batch_size=8, grad_accum=2, pool_size=64, eval_every=2, n_val=32, warmup=1,
                           layout_set="ariel")
    assert train(SetConfig(**SMALL, encoder="flat", flat_norm=True), tcfg, tmp_path, log=lambda *_: None) is not None
