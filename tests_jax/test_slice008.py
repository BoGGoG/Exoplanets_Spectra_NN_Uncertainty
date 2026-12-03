"""Slice 008: per-spectrum kernel, unlabeled repulsion points, bootstrap, random prior networks."""

import dataclasses
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from source_jax.models.cnn import CNNConfig, PriorNet, trainable_filter
from source_jax.repulsion import median_bandwidth, pairwise_sq_dists, per_spectrum_repulsion, per_target_repulsion
from source_jax.train import (
    TrainConfig,
    _ckpt_cfg,
    bootstrap_weights,
    ensemble_forward,
    gradient_norms,
    init_ensemble,
    load_ensemble,
    loss_fn,
    member_nll,
    repulsion_value,
    save_ensemble,
    train,
    unlabeled_indices,
)
from tests_jax.test_train import SMALL, _batch, _toy_dataset

REPO = Path(__file__).resolve().parents[1]


def _same(a, b) -> bool:
    """All array leaves bitwise equal."""
    la = [x for x in jax.tree_util.tree_leaves(a) if eqx.is_array(x)]
    lb = [x for x in jax.tree_util.tree_leaves(b) if eqx.is_array(x)]
    return len(la) == len(lb) and all(np.array_equal(np.asarray(u), np.asarray(v)) for u, v in zip(la, lb))


def _with_ood(data, n=200, seed=5):
    """Toy dataset plus unlabeled spectra that look different from the training spectra."""
    rng = np.random.default_rng(seed)
    x = (1.5 + 0.2 * rng.standard_normal((n, data.x_train.shape[1]))).astype(np.float32)
    y = rng.standard_normal((n, 6)).astype(np.float32)
    return dataclasses.replace(data, x_ood_val=x, y_ood_val=y, x_ood_test=x[:50], y_ood_test=y[:50])


# ----------------------------------------------------------------------------- kernel
def _mus(m=5, b=4, t=6, seed=0):
    return jnp.asarray(np.random.default_rng(seed).standard_normal((m, b, t)).astype(np.float32))


def test_per_spectrum_equals_loop_over_spectra():
    mus = _mus()
    for h in (0.7, "median"):
        val, hm = per_spectrum_repulsion(mus, h)
        vals, hs = [], []
        for b in range(mus.shape[1]):
            f = mus[:, b]
            d2 = pairwise_sq_dists(f, f)
            hb = median_bandwidth(d2) if h == "median" else h
            vals.append(jnp.sum(jax.nn.logsumexp(-d2 / hb, axis=1)))
            hs.append(hb)
        np.testing.assert_allclose(val, np.mean(vals), rtol=1e-6)
        np.testing.assert_allclose(hm, np.mean(hs), rtol=1e-6)


def test_per_spectrum_gradient_against_finite_differences():
    """Gradient w.r.t. mu_i with the sg'd copies held fixed (the KDE/WGD force), by central differences in float64."""
    mus = np.asarray(_mus(m=4, b=3, t=6, seed=1), dtype=np.float64)
    h = 1.3

    def f_np(mu, fixed):
        d2 = ((mu[:, None] - fixed[None]) ** 2).sum(-1)  # [M, M, B]
        a = -d2 / h
        amax = a.max(1, keepdims=True)
        lse = amax[:, 0] + np.log(np.exp(a - amax).sum(1))  # [M, B]
        return lse.sum(0).mean()

    g = np.asarray(jax.grad(lambda m: per_spectrum_repulsion(m, h)[0])(jnp.asarray(mus, dtype=jnp.float32)))
    eps = 1e-5
    fd = np.zeros_like(mus)
    for idx in np.ndindex(mus.shape):
        up, dn = mus.copy(), mus.copy()
        up[idx] += eps
        dn[idx] -= eps
        fd[idx] = (f_np(up, mus) - f_np(dn, mus)) / (2 * eps)
    np.testing.assert_allclose(g, fd, rtol=1e-3, atol=1e-5)


def test_per_spectrum_pushes_apart_and_fades_with_bandwidth():
    mus = _mus(m=4, b=2, seed=2) * 0.1
    g_small = jax.grad(lambda m: per_spectrum_repulsion(m, 1e-2)[0])(mus)
    # gradient descent on R moves members apart
    spread = lambda m: jnp.std(m, axis=0).mean()  # noqa: E731
    assert spread(mus - 1e-3 * g_small) > spread(mus)
    # far apart compared with the bandwidth: almost no force
    g_far = jax.grad(lambda m: per_spectrum_repulsion(m, 1e-2)[0])(mus * 100)
    assert float(jnp.abs(g_far).max()) < 1e-6


def test_per_target_one_target_equals_per_spectrum():
    mus = _mus(m=5, b=4, t=1, seed=3)
    for h in (0.3, 2.0):
        np.testing.assert_allclose(per_target_repulsion(mus, h)[0], per_spectrum_repulsion(mus, h)[0], rtol=1e-6)
        np.testing.assert_allclose(per_target_repulsion(mus, [h])[0], per_spectrum_repulsion(mus, h)[0], rtol=1e-6)


def test_per_target_is_sum_of_one_dimensional_kernels():
    mus = _mus(m=4, b=3, t=6, seed=4)
    hs = [0.1, 0.2, 0.5, 1.0, 2.0, 4.0]
    val, hm = per_target_repulsion(mus, hs)
    parts = [per_spectrum_repulsion(mus[..., d : d + 1], hs[d])[0] for d in range(6)]
    np.testing.assert_allclose(val, np.sum(parts), rtol=1e-5)
    np.testing.assert_allclose(hm, np.mean(hs), rtol=1e-6)


def test_per_target_scale_free_per_target():
    """Rescaling target d by c and h_d by c^2 leaves the value unchanged: each target gets its own push, whatever its spread."""
    mus = _mus(m=4, b=3, t=3, seed=5)
    c = jnp.array([1.0, 10.0, 0.1])
    hs = jnp.array([0.3, 0.3, 0.3])
    np.testing.assert_allclose(per_target_repulsion(mus * c, hs * c**2)[0], per_target_repulsion(mus, hs)[0], rtol=1e-5)


def test_per_target_gradient_against_finite_differences():
    mus = np.asarray(_mus(m=4, b=3, t=3, seed=6), dtype=np.float64)
    hs = np.array([0.5, 1.3, 2.0])

    def f_np(mu, fixed):
        d2 = (mu[:, None] - fixed[None]) ** 2  # [M, M, B, T]
        a = -d2 / hs
        amax = a.max(1, keepdims=True)
        lse = amax[:, 0] + np.log(np.exp(a - amax).sum(1))  # [M, B, T]
        return lse.sum((0, 2)).mean()

    g = np.asarray(jax.grad(lambda m: per_target_repulsion(m, list(hs))[0])(jnp.asarray(mus, dtype=jnp.float32)))
    eps = 1e-5
    fd = np.zeros_like(mus)
    for idx in np.ndindex(mus.shape):
        up, dn = mus.copy(), mus.copy()
        up[idx] += eps
        dn[idx] -= eps
        fd[idx] = (f_np(up, mus) - f_np(dn, mus)) / (2 * eps)
    np.testing.assert_allclose(g, fd, rtol=1e-3, atol=1e-5)


# ----------------------------------------------------------------------------- loss with unlabeled points
def _setup(cfg, model_cfg=SMALL, m=3):
    models, states = init_ensemble(model_cfg, m, jax.random.PRNGKey(0))
    params, static = eqx.partition(models, trainable_filter(models))
    x, y = _batch()
    keys = jax.random.split(jax.random.PRNGKey(1), m)
    return models, states, params, static, x, y, keys


def test_unlabeled_repulsion_uses_only_x_rep():
    cfg = TrainConfig(n_members=3, beta=1e3, repulsion_kernel="per_spectrum", repulsion_points="unlabeled", bandwidth=0.5)
    models, states, params, static, x, y, keys = _setup(cfg)
    x_rep = _batch(seed=7)[0] * 1.3
    r1 = repulsion_value(models, states, x, y, None, None, cfg, x_rep)
    r2 = repulsion_value(models, states, x * 0.5 + 1, y, None, None, cfg, x_rep)  # other training batch: same value
    np.testing.assert_array_equal(r1[0], r2[0])
    mu_r, _, _ = ensemble_forward(models, states, x_rep, inference=True)
    np.testing.assert_allclose(r1[0], per_spectrum_repulsion(mu_r, 0.5)[0], rtol=1e-6)
    # the inference-mode pass does not touch the BatchNorm running statistics
    _, aux = loss_fn(params, static, states, x, y, keys, cfg, 100, x_rep)
    _, aux0 = loss_fn(params, static, states, x, y, keys, dataclasses.replace(cfg, beta=0.0), 100, x_rep)
    assert _same(aux["states"], aux0["states"])


def test_unlabeled_indices_in_range_and_deterministic():
    cfg = TrainConfig(seed=3)
    a = np.asarray(unlabeled_indices(cfg, 4, 1000, 37))
    assert a.shape == (1000,) and a.min() >= 0 and a.max() < 37
    np.testing.assert_array_equal(a, unlabeled_indices(cfg, 4, 1000, 37))
    assert not np.array_equal(a, unlabeled_indices(cfg, 5, 1000, 37))


def test_new_options_inert_at_beta_zero():
    """beta = 0 with the slice 008 repulsion options set: bitwise the same training as the defaults (own RNG stream)."""
    data = _with_ood(_toy_dataset())
    base = TrainConfig(n_members=2, epochs=3, batch_size=32, warmup_epochs=1)
    r0 = train(data, SMALL, base, verbose=False)
    r1 = train(data, SMALL, dataclasses.replace(base, repulsion_kernel="per_spectrum", repulsion_points="unlabeled",
                                                bandwidth=0.3), verbose=False)
    assert _same((r0.models, r0.states), (r1.models, r1.states))


def test_config_checks():
    data = _with_ood(_toy_dataset())
    for kw in (dict(repulsion_kernel="foo"), dict(repulsion_points="bar"), dict(bandwidth="mean"),
               dict(repulsion_points="unlabeled", repulsion_space="loglik"),
               dict(repulsion_kernel="per_spectrum", repulsion_space="mu_logs2"),
               dict(repulsion_kernel="per_target"), dict(repulsion_kernel="per_target", repulsion_space="mu_logs2", bandwidth=0.1),
               dict(repulsion_kernel="per_spectrum", bandwidth=[0.1, 0.1]), dict(repulsion_kernel="per_target", bandwidth=[0.1, -1.0]),
               dict(repulsion_kernel="per_target", bandwidth=[0.1, 0.2, 0.3])):  # 3 entries, the model has 6 targets
        with pytest.raises(ValueError):
            train(data, SMALL, TrainConfig(n_members=2, epochs=1, beta=1.0, **kw), verbose=False)
    with pytest.raises(ValueError, match="holdout"):
        train(_toy_dataset(), SMALL, TrainConfig(n_members=2, epochs=1, beta=1.0, repulsion_points="unlabeled",
                                                 repulsion_kernel="per_spectrum"), verbose=False)


def test_gradient_norms_and_rep_changes_training():
    cfg = TrainConfig(n_members=3, beta=1e3, repulsion_kernel="per_spectrum", repulsion_points="unlabeled", bandwidth=0.5)
    models, states, params, static, x, y, keys = _setup(cfg)
    x_rep = _batch(seed=7)[0]
    g_nll, g_rep = gradient_norms(params, static, states, x, y, keys, cfg, x_rep)
    assert g_nll.shape == (3,) and g_rep.shape == (3,)
    assert np.all(np.isfinite(g_nll)) and np.all(np.asarray(g_rep) > 0)


@pytest.mark.parametrize("points", ["unlabeled", "batch"])
def test_tiny_runs_with_per_spectrum_repulsion(points, tmp_path):
    data = _with_ood(_toy_dataset())
    cfg = TrainConfig(n_members=3, epochs=4, batch_size=32, warmup_epochs=1, beta=1e3, repulsion_kernel="per_spectrum",
                      repulsion_points=points, bandwidth=0.1)
    res = train(data, SMALL, cfg, verbose=False, log_path=tmp_path / "h.jsonl")
    assert np.mean(res.history[-1]["val_nll"]) < np.mean(res.history[0]["val_nll"])
    rec = json.loads((tmp_path / "h.jsonl").read_text().splitlines()[-1])
    assert rec["sigma_stat_rep"] > 0 and abs(rec["h"] - 0.1) < 1e-6
    b0 = train(data, SMALL, dataclasses.replace(cfg, beta=0.0), verbose=False)
    assert not _same(res.models, b0.models)


def test_tiny_run_with_per_target_repulsion(tmp_path):
    data = _with_ood(_toy_dataset())
    n_t = data.y_train.shape[1]
    hs = [0.05 * (d + 1) for d in range(n_t)]
    cfg = TrainConfig(n_members=3, epochs=3, batch_size=32, warmup_epochs=1, beta=1e3, repulsion_kernel="per_target",
                      repulsion_points="unlabeled", bandwidth=hs)
    res = train(data, SMALL, cfg, verbose=False, log_path=tmp_path / "h.jsonl")
    rec = json.loads((tmp_path / "h.jsonl").read_text().splitlines()[-1])
    assert rec["rep"] > 0 and abs(rec["h"] - np.mean(hs)) < 1e-6
    b0 = train(data, SMALL, dataclasses.replace(cfg, beta=0.0), verbose=False)
    assert not _same(res.models, b0.models)


def test_checkpoint_resume_with_unlabeled_points(tmp_path):
    data = _with_ood(_toy_dataset())
    cfg = TrainConfig(n_members=2, epochs=4, batch_size=32, warmup_epochs=1, beta=1e3, repulsion_kernel="per_spectrum",
                      repulsion_points="unlabeled", bandwidth=0.1, bootstrap=True, checkpoint_every=2)
    full = train(data, SMALL, cfg, verbose=False)
    train(data, SMALL, cfg, verbose=False, ckpt_dir=tmp_path / "ck", stop_after=2)
    resumed = train(data, SMALL, cfg, verbose=False, ckpt_dir=tmp_path / "ck")
    assert _same((full.models, full.states), (resumed.models, resumed.states))


# ----------------------------------------------------------------------------- bootstrap
def test_bootstrap_weights():
    w = bootstrap_weights(TrainConfig(n_members=4, seed=0), 20000)
    assert w.shape == (4, 20000) and w.min() >= 0 and abs(w.mean() - 1) < 0.02 and abs(w.var() - 1) < 0.05
    np.testing.assert_array_equal(w, bootstrap_weights(TrainConfig(n_members=4, seed=0), 20000))
    assert not np.array_equal(w[0], w[1])
    assert not np.array_equal(w, bootstrap_weights(TrainConfig(n_members=4, seed=1), 20000))
    assert 0.33 < (w == 0).mean() < 0.40  # e^-1


def test_bootstrap_nll_weighting():
    cfg = TrainConfig(n_members=3)
    mu, s2 = _mus(m=3, b=16), jnp.abs(_mus(m=3, b=16, seed=4)) + 0.1
    y = _batch()[1]
    np.testing.assert_allclose(member_nll(mu, s2, y, cfg, jnp.ones((3, 16))), member_nll(mu, s2, y, cfg), rtol=1e-6)
    w = jnp.zeros((3, 16)).at[:, :4].set(4.0)
    np.testing.assert_allclose(member_nll(mu, s2, y, cfg, w), member_nll(mu[:, :4], s2[:, :4], y[:4], cfg), rtol=1e-5)


def test_tiny_bootstrap_run():
    data = _toy_dataset()
    cfg = TrainConfig(n_members=2, epochs=3, batch_size=32, warmup_epochs=1, bootstrap=True)
    res = train(data, SMALL, cfg, verbose=False)
    plain = train(data, SMALL, dataclasses.replace(cfg, bootstrap=False), verbose=False)
    assert not _same(res.models, plain.models)
    assert np.mean(res.history[-1]["val_nll"]) < np.mean(res.history[0]["val_nll"])


# ----------------------------------------------------------------------------- random prior
PRIOR = dataclasses.replace(SMALL, prior_scale=2.0)


def test_prior_gets_no_gradient_and_stays_frozen(tmp_path):
    data = _toy_dataset()
    cfg = TrainConfig(n_members=2, epochs=3, batch_size=32, warmup_epochs=1)
    models, _ = init_ensemble(PRIOR, 2, jax.random.PRNGKey(0))
    assert isinstance(models, PriorNet)
    params, _ = eqx.partition(models, trainable_filter(models))
    assert all(leaf is None for leaf in jax.tree_util.tree_leaves(params.prior, is_leaf=lambda a: a is None))
    assert params.prior_mean is None and params.net is not None
    res = train(data, PRIOR, cfg, verbose=False)
    # the prior is still the one of the init (with the standardization set from the training spectra)
    init_prior = init_ensemble(PRIOR, 2, jax.random.split(jax.random.PRNGKey(cfg.seed))[0])[0].prior
    assert _same(eqx.filter(res.models.prior, eqx.is_array), eqx.filter(init_prior, eqx.is_array))
    # standardized on the training spectra: the scaled prior part has mean 0 and std s there
    p = eqx.filter_vmap(lambda m, s: m.prior_raw(jnp.asarray(data.x_train[:4096]), s))(res.models, res.states)
    z = (p - res.models.prior_mean[:, None]) / res.models.prior_std[:, None]
    np.testing.assert_allclose(z.mean(1), 0, atol=1e-4)
    np.testing.assert_allclose(z.std(1), 1, atol=1e-3)
    # the net part is the same init as without prior
    plain, _ = init_ensemble(SMALL, 2, jax.random.PRNGKey(0))
    assert _same(eqx.filter(models.net, eqx.is_array), eqx.filter(plain, eqx.is_array))
    # save / load round trip predicts the same
    save_ensemble(tmp_path, res, PRIOR, cfg)
    lm, ls, meta = load_ensemble(tmp_path)
    assert meta["model_cfg"]["prior_scale"] == 2.0
    from source_jax.train import predict

    np.testing.assert_array_equal(predict(lm, ls, data.x_val)[0], predict(res.models, res.states, data.x_val)[0])


def test_prior_shifts_mu_by_scale():
    models, states = init_ensemble(PRIOR, 2, jax.random.PRNGKey(0))
    x = _batch()[0]
    mu, s2, _ = ensemble_forward(models, states, x, inference=True)
    mu_net, s2_net, _ = ensemble_forward(models.net, states, x, inference=True)
    p = eqx.filter_vmap(lambda m, s: m.prior_raw(x, s))(models, states)
    np.testing.assert_allclose(mu, mu_net + 2.0 * p, rtol=1e-5, atol=1e-5)  # mean 0 / std 1 before standardization
    np.testing.assert_array_equal(s2, s2_net)


# ----------------------------------------------------------------------------- compatibility
def test_ckpt_cfg_leaves_new_defaults_out():
    d = _ckpt_cfg(TrainConfig())
    assert not {"repulsion_kernel", "repulsion_points", "bandwidth", "bootstrap"} & set(d)
    d = _ckpt_cfg(TrainConfig(repulsion_kernel="per_spectrum", bandwidth=0.5, bootstrap=True))
    assert d["repulsion_kernel"] == "per_spectrum" and d["bandwidth"] == 0.5 and d["bootstrap"]


def test_old_meta_without_prior_scale_loads(tmp_path):
    data = _toy_dataset()
    cfg = TrainConfig(n_members=2, epochs=1, batch_size=32, warmup_epochs=1)
    res = train(data, SMALL, cfg, verbose=False)
    save_ensemble(tmp_path, res, SMALL, cfg)
    meta = json.loads((tmp_path / "meta.json").read_text())
    for k in ("prior_scale",):
        meta["model_cfg"].pop(k)
    for k in ("repulsion_kernel", "repulsion_points", "bandwidth", "bootstrap"):
        meta["train_cfg"].pop(k)
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    models, states, _ = load_ensemble(tmp_path)
    assert _same(models, res.models)


def test_slice006_ensemble_still_loads():
    path = REPO / "runs/2026_11_26_hold_out/out/hot_b0_seed0"
    if not (path / "ensemble.eqx").exists():
        pytest.skip("slice 006 run not present")
    models, states, meta = load_ensemble(path)
    assert "prior_scale" not in meta["model_cfg"]
    assert jax.tree_util.tree_leaves(models)[0].shape[0] == meta["train_cfg"]["n_members"]
    assert isinstance(CNNConfig.from_dict(meta["model_cfg"]), CNNConfig)
