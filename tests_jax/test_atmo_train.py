"""Slice 011, step 3: Deep Sets on the ballpark generator (relative-depth model option, training pipeline, evaluation helpers)."""

import json

import jax
import jax.numpy as jnp
import numpy as np

from source_jax.atmo import generator as G
from source_jax.atmo.evaluate import merge_set, metrics
from source_jax.atmo.train import AtmoPool, AtmoTrainConfig, atmo_set_config, load, predict_z, prior_moments_f32, simulate_layouts, train
from source_jax.binning.layouts import pad, random_layout
from source_jax.binning.model import LOGC_SCALE, DeepSetsGaussian, SetConfig

SMALL = dict(n_freq=4, phi_width=16, phi_depth=1, code_dim=8, rho_width=16, rho_depth=1, precision_feats=True)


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


def test_relative_mode_depends_on_depth_level_only_through_log_c():
    model = DeepSetsGaussian(atmo_set_config(SetConfig(**SMALL)), key=jax.random.PRNGKey(0))
    lo, hi, y, s, m = _spectrum()
    h1 = np.asarray(model.summary(lo, hi, y, s, m))
    h2 = np.asarray(model.summary(lo, hi, 3.0 * y, 3.0 * s, m))
    np.testing.assert_allclose(h1[:-1], h2[:-1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(h2[-1] - h1[-1], np.log(3.0) / LOGC_SCALE, rtol=1e-4)
    assert h1.shape == (SMALL["code_dim"] + 1,)


def test_relative_mode_ignores_padded_bins():
    model = DeepSetsGaussian(atmo_set_config(SetConfig(**SMALL)), key=jax.random.PRNGKey(1))
    a = _spectrum(2, n_pad=128)
    b = _spectrum(2, n_pad=160)
    for x, z in zip(model(*a), model(*b)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(z), rtol=1e-5, atol=1e-6)


def test_default_config_is_the_toy_model():
    cfg = SetConfig()
    assert cfg.y_mode == "toy" and cfg.rho_in == cfg.code_dim and (cfg.lam_min, cfg.lam_max) == (0.5, 9.5)


def test_pool_batches_and_specialist_layout():
    gen = G.make()
    m0, s0 = (jnp.asarray(a) for a in prior_moments_f32())
    pool = AtmoPool.build(np.random.default_rng(0), 200, r_range=(0.5, 100.0))
    rng = np.random.default_rng(1)
    LO, HI, Y, S, M, Z = pool.batch(gen, pool.choose(rng), jax.random.PRNGKey(0), 64, m0, s0)
    assert Z.shape == (64, 6) and LO.shape == M.shape and bool(jnp.all(jnp.isfinite(Y)))
    assert bool(jnp.all(jnp.where(M, Y > 0, True)))
    sp = AtmoPool.build(np.random.default_rng(0), 200, r_range=(0.5, 100.0), layout_set="ariel")
    assert len(sp.groups) == 1 and sp.groups[0]["lo"].shape == (1, 64) and int(sp.groups[0]["n"][0]) == 52


def test_merge_set_is_the_binned_merged_spectrum():
    """Merging the noise-free Ariel spectrum in pairs = binning the spectrum on the merged layout (top-hat averages add by width)."""
    gen, key = G.make(), jax.random.PRNGKey(5)
    d = simulate_layouts(gen, [G.ariel_layout()] * 4, key)
    m = merge_set(dict(d, y=d["mu"]))
    n2 = int(m["M"][0].sum())
    lay2 = (m["LO"][0, :n2], m["HI"][0, :n2])
    d2 = simulate_layouts(gen, [lay2] * 4, key)  # same key and batch size: same theta and nuisance
    np.testing.assert_allclose(d2["theta"], d["theta"])
    np.testing.assert_allclose(m["y"][:, :n2], d2["mu"][:, :n2], rtol=2e-5)


def test_merge_set_shapes_and_noise():
    d = simulate_layouts(G.make(), [G.ariel_layout()] * 4, jax.random.PRNGKey(0))
    m = merge_set(d)
    n2 = int(m["M"][0].sum())
    assert 26 <= n2 < 52
    # merged noise is smaller than the larger of the two merged bins' noise
    assert np.all(m["sigma"][:, :n2] <= d["sigma"][:, :52].max(1, keepdims=True))
    # mean depth is preserved (width-weighted)
    lo, hi = G.ariel_layout()
    w = hi - lo
    w2 = m["HI"][0, :n2] - m["LO"][0, :n2]
    np.testing.assert_allclose((d["y"][:, :52] * w).sum(1), (m["y"][:, :n2] * w2).sum(1), rtol=1e-6)


def test_metrics_on_a_calibrated_gaussian():
    rng = np.random.default_rng(0)
    b, d, M = 20000, 6, 5
    L = np.broadcast_to(0.5 * np.eye(d), (M, b, d, d)).copy()
    mu = np.zeros((M, b, d))
    z = 0.5 * rng.standard_normal((b, d))
    theta = z * 1.0
    s, _ = metrics(dict(mu=mu, L=L, z=z, theta=theta, n_bins=np.full(b, 10)), flag=1.0)
    np.testing.assert_allclose(s["cov68"], 0.683, atol=0.01)
    np.testing.assert_allclose(s["cov95"], 0.95, atol=0.006)
    np.testing.assert_allclose(s["chi2_cov"]["68.3"], 0.683, atol=0.01)
    np.testing.assert_allclose(s["rmse_rel_prior"], 0.5, atol=0.01)
    assert s["D_median"] == 0.0


def test_tiny_training_run(tmp_path):
    tcfg = AtmoTrainConfig(n_members=2, steps=4, batch_size=8, grad_accum=2, pool_size=40, warmup=1, eval_every=2, n_val=16,
                           keep_best=True, ema_decay=0.9)
    train(SetConfig(**SMALL), tcfg, tmp_path, log=lambda *_: None)
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["set_config"]["d_out"] == 6 and meta["set_config"]["y_mode"] == "relative"
    models, scfg, _ = load(tmp_path)
    d = simulate_layouts(G.make(), [G.ariel_layout()] * 3, jax.random.PRNGKey(3))
    mu, L = predict_z(models, d["LO"], d["HI"], d["y"], d["sigma"], d["M"])
    assert mu.shape == (2, 3, 6) and L.shape == (2, 3, 6, 6) and np.all(np.isfinite(mu))
    hist = [json.loads(l) for l in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert [h["step"] for h in hist] == [2, 4] and np.isfinite(hist[-1]["nll_ensemble"])
