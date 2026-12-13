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
