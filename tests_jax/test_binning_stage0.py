"""Tests for source_jax.binning (slice 007, Stage 0a)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from source_jax.binning import layouts as L
from source_jax.binning.gauss import coverage, kl_gauss, mixture_moments
from source_jax.binning.model import DeepSetsGaussian, SetConfig, gaussian_nll
from source_jax.binning.operator import bin_average, check_inside, cumulative_integral, overlap_matrix
from source_jax.binning.toy import PRIOR_MEAN, PRIOR_SD, Toy, exact_posterior, noise_sd, simulate_np

GRID = np.linspace(0.5, 9.5, 901)


def test_constant_and_linear_spectra_are_exact():
    lo = np.array([0.5, 0.731, 2.0, 9.0]); hi = np.array([0.6, 3.3, 2.0004, 9.5])
    for vals, expect in [(np.full_like(GRID, 2.5), np.full(4, 2.5)), (3.0 * GRID - 1.0, 3.0 * 0.5 * (lo + hi) - 1.0)]:
        got = bin_average(GRID, vals, cumulative_integral(GRID, vals), lo, hi)
        np.testing.assert_allclose(got, expect, rtol=0, atol=1e-11)


def test_bin_average_matches_fine_quadrature_and_jax():
    toy = Toy.make()
    lo, hi = L.from_edges(L.FIG1_FINE)
    got = toy.fbar(lo, hi)
    for a, b, g in zip(lo, hi, got):  # independent check: trapezoid on a 10x finer sampling of the same interpolant
        x = np.linspace(a, b, 20001)
        ref = np.trapezoid(np.interp(x, toy.grid, toy.f), x) / (b - a)
        assert abs(g - ref) < 1e-7
    arrs = tuple(jnp.asarray(v, jnp.float32) for v in (toy.grid, toy.f, toy.cum))
    got_j = toy.fbar(jnp.asarray(lo, jnp.float32), jnp.asarray(hi, jnp.float32), xp=jnp, arrays=arrs)
    np.testing.assert_allclose(np.asarray(got_j), got, atol=2e-4)


def test_bins_outside_range_rejected():
    with pytest.raises(ValueError):
        check_inside(np.array([0.4]), np.array([1.0]), GRID)
    with pytest.raises(ValueError):
        check_inside(np.array([2.0]), np.array([2.0]), GRID)


def test_overlap_matrix_rows_and_cells():
    cells = np.linspace(0, 10, 11)
    A = overlap_matrix(cells, np.array([0.0, 2.5]), np.array([1.0, 4.0]))
    np.testing.assert_allclose(A.sum(1), 1.0)
    np.testing.assert_allclose(A[1, 2:4], [0.5 / 1.5, 1 / 1.5])


def test_merge_pairs_is_width_weighted_and_noise_propagates():
    lo, hi = L.from_edges([1.0, 1.5, 2.5, 3.0, 4.0])
    lo2, hi2, B = L.merge_pairs(lo, hi)
    np.testing.assert_allclose(lo2, [1.0, 2.5]); np.testing.assert_allclose(hi2, [2.5, 4.0])
    toy = Toy.make()
    # merging exact bin averages = bin average over the merged bin
    np.testing.assert_allclose(B @ toy.fbar(lo, hi), toy.fbar(lo2, hi2), atol=1e-12)
    # photon-noise model: merged sigma from B C B^T equals the sigma model of the merged width
    s = noise_sd(hi - lo, 1.0)
    np.testing.assert_allclose(np.sqrt(B**2 @ s**2), noise_sd(hi2 - lo2, 1.0), rtol=1e-12)


def test_random_layouts_valid():
    rng = np.random.default_rng(0)
    for i in range(3000):  # includes R < 1 (attempt 2b): jitter must not cross the range ends
        lo, hi = L.random_layout(rng, r_range=(0.5, 100.0) if i % 2 else (1.0, 100.0))
        assert lo.size >= 1 and np.all(hi > lo) and lo[0] >= 0.5 - 1e-12 and hi[-1] <= 9.5 + 1e-12
        assert np.all(lo[1:] >= hi[:-1] - 1e-12)  # sorted, non-overlapping


def test_exact_posterior_matches_dense_formula():
    toy = Toy.make()
    rng = np.random.default_rng(1)
    LO, HI, M = L.pad([L.from_edges(L.FIG1_COARSE), L.from_edges(L.FIG1_FINE)])
    sim = simulate_np(toy, LO, HI, M, rng)
    mean, cov = exact_posterior(sim["fbar"], sim["y"], sim["sigma"], M)
    for b in range(2):
        m = M[b]
        H = np.column_stack([np.ones(m.sum()), sim["fbar"][b, m]])
        Ci = np.diag(1 / sim["sigma"][b, m] ** 2)
        Si = np.diag(1 / PRIOR_SD**2)
        P = np.linalg.inv(Si + H.T @ Ci @ H)
        np.testing.assert_allclose(cov[b], P, rtol=1e-10)
        np.testing.assert_allclose(mean[b], P @ (Si @ PRIOR_MEAN + H.T @ Ci @ sim["y"][b, m]), rtol=1e-10)


def test_exact_posterior_is_calibrated():
    toy = Toy.make()
    rng = np.random.default_rng(2)
    lays = [L.random_layout(rng) for _ in range(4000)]
    LO, HI, M = L.pad(lays)
    sim = simulate_np(toy, LO, HI, M, rng)
    mean, cov = exact_posterior(sim["fbar"], sim["y"], sim["sigma"], M)
    cov_ = coverage(sim["theta"], mean, cov)
    for v in cov_.values():
        assert abs(v["frac"] - v["nominal"]) < 4 * v["se"]


def test_kl_and_mixture():
    m = np.array([[0.0, 1.0]]); c = np.array([[[1.0, 0.3], [0.3, 2.0]]])
    assert abs(kl_gauss(m, c, m, c)[0]) < 1e-12
    # 1-D sanity in 2-D: KL(N(0,1)||N(1,4)) per dim
    kl = kl_gauss(np.zeros((1, 2)), np.eye(2)[None], np.ones((1, 2)), 4 * np.eye(2)[None])
    assert abs(kl[0] - 2 * (np.log(2) + (1 + 1) / 8 - 0.5)) < 1e-12
    mm, mc = mixture_moments(np.array([[[0.0, 0.0]], [[2.0, 0.0]]]), np.array([np.eye(2)[None]] * 2))
    np.testing.assert_allclose(mm, [[1.0, 0.0]]); np.testing.assert_allclose(mc[0], [[2.0, 0.0], [0.0, 1.0]])


def _model_inputs(n_pad):
    toy = Toy.make()
    rng = np.random.default_rng(3)
    lo, hi = L.random_layout(rng)
    LO, HI, M = L.pad([(lo, hi)], n_pad=n_pad)
    sim = simulate_np(toy, LO, HI, M, rng)
    return [jnp.asarray(a[0], jnp.float32) for a in (LO, HI, sim["y"], sim["sigma"])] + [jnp.asarray(M[0])], lo.size


def test_model_ignores_padding_and_order():
    model = DeepSetsGaussian(SetConfig(), key=jax.random.PRNGKey(0))
    (lo, hi, y, s, m), n = _model_inputs(64)
    mu1, L1 = model(lo, hi, y, s, m)
    (lo2, hi2, y2, s2, m2), _ = _model_inputs(128)
    mu2, L2 = model(lo2, hi2, y2, s2, m2)
    np.testing.assert_allclose(mu1, mu2, atol=1e-5); np.testing.assert_allclose(L1, L2, atol=1e-5)
    perm = jnp.asarray(np.random.default_rng(4).permutation(64))
    mu3, L3 = model(lo[perm], hi[perm], y[perm], s[perm], m[perm])
    np.testing.assert_allclose(mu1, mu3, atol=1e-5); np.testing.assert_allclose(L1, L3, atol=1e-5)
    assert np.all(np.diag(np.asarray(L1)) > 0)


def test_gaussian_nll_matches_scipy():
    from scipy.stats import multivariate_normal
    Lm = jnp.array([[0.7, 0.0], [-0.4, 1.3]]); mu = jnp.array([0.2, -0.1]); z = jnp.array([1.0, 0.5])
    ref = -multivariate_normal(np.asarray(mu), np.asarray(Lm @ Lm.T)).logpdf(np.asarray(z)) - np.log(2 * np.pi)
    assert abs(float(gaussian_nll(mu, Lm, z)) - ref) < 1e-5


def test_training_smoke(tmp_path):
    from source_jax.binning.train0a import TrainConfig, load, train
    tcfg = TrainConfig(n_members=2, steps=30, batch_size=16, warmup=5, eval_every=30, n_val=32, bucket_batches=4)
    scfg = SetConfig(phi_width=32, code_dim=16, rho_width=32)
    train(scfg, tcfg, tmp_path, log=lambda *a: None)
    models, s2, t2 = load(tmp_path)
    assert s2 == scfg and t2 == tcfg
    assert (tmp_path / "history.jsonl").read_text().count("\n") == 1


def _random_layout_loop_merges(rng, r_range=(1.0, 100.0)):
    """random_layout with the original (quadratic) merge loop, for the equivalence test of the vectorized merges (2026-12-08)."""
    import inspect
    src = inspect.getsource(L.random_layout)
    new = "        ends = np.concatenate([starts[1:], [True]])"
    assert new in src
    old = ("        idx = np.cumsum(starts) - 1\n"
           "        lo = np.array([lo[idx == k][0] for k in range(idx[-1] + 1)])\n"
           "        hi = np.array([hi[idx == k][-1] for k in range(idx[-1] + 1)])\n")
    lines = src.splitlines(keepends=True)
    i = next(k for k, l in enumerate(lines) if l.startswith(new))
    src = "".join(lines[:i]) + old + "".join(lines[i + 2:])
    ns = dict(vars(L))
    exec(src, ns)
    return ns["random_layout"](rng, r_range=r_range)


def test_vectorized_merges_match_loop():
    for seed, rr in [(101, (1.0, 100.0)), (103, (150.0, 300.0)), (7, (0.5, 300.0))]:
        r1, r2 = np.random.default_rng(seed), np.random.default_rng(seed)
        for _ in range(400):
            a, b = L.random_layout(r1, r_range=rr), _random_layout_loop_merges(r2, r_range=rr)
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def _leaves(models):
    import equinox as eqx
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(eqx.filter(models, eqx.is_inexact_array))]


def test_training_resume_is_bitwise(tmp_path):
    import shutil
    from source_jax.binning.train0a import TrainConfig, train
    tcfg = TrainConfig(n_members=2, steps=12, batch_size=8, warmup=2, eval_every=4, n_val=16, bucket_batches=4,
                       grad_clip=1.0, ema_decay=0.9, checkpoint_every=4, keep_best=True)
    scfg = SetConfig(phi_width=16, code_dim=8, rho_width=16)
    a = train(scfg, tcfg, tmp_path / "a", log=lambda *x: None)
    shutil.copytree(tmp_path / "a", tmp_path / "b")  # the last checkpoint is after step 8: resuming redoes steps 9-12
    import json
    assert json.loads((tmp_path / "b" / "ckpt" / "state.json").read_text())["step"] == 8
    b = train(scfg, tcfg, tmp_path / "b", log=lambda *x: None, resume=True)
    for x, y in zip(_leaves(a), _leaves(b)):
        assert np.array_equal(x, y)
    ha, hb = ((tmp_path / d / "history.jsonl").read_text().splitlines() for d in "ab")
    assert len(ha) == len(hb) == 3
    strip = lambda l: {k: v for k, v in json.loads(l).items() if k != "time_s"}
    assert [strip(l) for l in ha] == [strip(l) for l in hb]
    meta = json.loads((tmp_path / "a" / "meta.json").read_text())
    assert meta["selected"]["variant"] in ("raw", "ema") and (tmp_path / "a" / "ensemble_last.eqx").exists()
    assert "ema" in json.loads(ha[-1]) and json.loads(ha[0])["frac_clipped"] >= 0.0


def test_new_step_without_clip_and_ema_matches_old(tmp_path):
    from source_jax.binning.train0a import TrainConfig, train
    scfg = SetConfig(phi_width=16, code_dim=8, rho_width=16)
    base = dict(n_members=2, steps=10, batch_size=8, warmup=2, eval_every=10, n_val=16, bucket_batches=5)
    old = train(scfg, TrainConfig(**base), tmp_path / "old", log=lambda *x: None)
    new = train(scfg, TrainConfig(**base, checkpoint_every=5), tmp_path / "new", log=lambda *x: None)  # v2 step, no clip, no EMA
    for x, y in zip(_leaves(old), _leaves(new)):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)


def test_gradient_clipping_clips():
    import equinox as eqx
    import optax
    from source_jax.binning.train0a import batch_arrays, init_ensemble, make_step_v2, member_grad_norm
    toy = Toy.make(); rng = np.random.default_rng(0)
    scfg = SetConfig(phi_width=16, code_dim=8, rho_width=16)
    models = init_ensemble(scfg, 2, jax.random.PRNGKey(0))
    _, arrs = batch_arrays(toy, *L.pad([L.random_layout(rng) for _ in range(8)]), rng)
    opt = optax.sgd(1.0)
    st = opt.init(eqx.filter(models, eqx.is_inexact_array))
    new, *_ , gnorm = make_step_v2(opt, grad_clip=1e-3, ema_decay=0.0)(models, st, None, *arrs)
    assert np.all(np.asarray(gnorm) > 1e-3)
    delta = jax.tree_util.tree_map(lambda a, b: a - b, eqx.filter(new, eqx.is_inexact_array), eqx.filter(models, eqx.is_inexact_array))
    np.testing.assert_allclose(np.asarray(member_grad_norm(delta)), 1e-3, rtol=1e-4)  # sgd(1): the step is the clipped gradient


def test_schedule_without_restarts_is_the_old_cosine():
    import optax

    from source_jax.binning.train0a import TrainConfig, make_schedule
    cfg = TrainConfig(steps=9000, warmup=500, lr=2e-3, lr_final=1e-5)
    old = optax.join_schedules([optax.linear_schedule(0.0, cfg.lr, cfg.warmup),
                                optax.cosine_decay_schedule(cfg.lr, cfg.steps - cfg.warmup, alpha=cfg.lr_final / cfg.lr)], [cfg.warmup])
    new = make_schedule(cfg)
    steps = np.arange(0, cfg.steps + 1, 37)
    np.testing.assert_array_equal([float(new(s)) for s in steps], [float(old(s)) for s in steps])


def test_schedule_restarts_peaks_decay_exponentially():
    from source_jax.binning.train0a import TrainConfig, make_schedule
    cfg = TrainConfig(steps=9000, warmup=500, lr=2e-3, lr_final=1e-5, restarts=2, restart_decay=0.5)
    f = lambda s: float(make_schedule(cfg)(s))  # noqa: E731
    assert f(0) == 0.0 and f(250) == pytest.approx(1e-3, rel=1e-6) and f(500) == pytest.approx(2e-3, rel=1e-6)
    for k, b in enumerate((3000, 6000)):          # cycle boundaries: lr_final just before, the decayed peak at the boundary
        assert f(b - 1) == pytest.approx(1e-5, rel=1e-3, abs=1e-8)
        assert f(b) == pytest.approx(2e-3 * 0.5 ** (k + 1), rel=1e-6)
    assert f(9000) == pytest.approx(1e-5, rel=1e-6)
    vals = [f(s) for s in range(500, 3000, 50)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))   # monotone within a cycle
    with pytest.raises(ValueError):
        make_schedule(TrainConfig(steps=1000, warmup=500, restarts=3))


def test_oracle_fbar_matches_float64_bin_average():
    """Slice 009 step 1: the in-model bin average (float32, jit) agrees with the float64 toy (largest error 1.3e-5 at R <= 100)."""
    from source_jax.binning.model import exact_fbar
    toy, rng = Toy.make(), np.random.default_rng(7)
    lays = [L.random_layout(rng, r_range=(0.5, 100.0)) for _ in range(50)]
    lo, hi = np.concatenate([l[0] for l in lays]), np.concatenate([l[1] for l in lays])
    got = np.asarray(jax.jit(exact_fbar)(jnp.asarray(lo, jnp.float32), jnp.asarray(hi, jnp.float32)))
    np.testing.assert_allclose(got, toy.fbar(lo, hi), atol=5e-5)


def test_oracle_model_has_25_features_and_ignores_padding():
    """oracle_fbar adds one token feature; padding and order still do not matter; the default model is unchanged (24 features)."""
    assert DeepSetsGaussian(SetConfig(), key=jax.random.PRNGKey(0)).phi.in_size == 24
    model = DeepSetsGaussian(SetConfig(oracle_fbar=True), key=jax.random.PRNGKey(0))
    assert model.phi.in_size == 25
    (lo, hi, y, s, m), _ = _model_inputs(64)
    mu1, L1 = model(lo, hi, y, s, m)
    (lo2, hi2, y2, s2, m2), _ = _model_inputs(128)
    mu2, L2 = model(lo2, hi2, y2, s2, m2)
    np.testing.assert_allclose(mu1, mu2, atol=1e-5); np.testing.assert_allclose(L1, L2, atol=1e-5)
    import equinox as eqx
    grads = eqx.filter_grad(lambda mdl: mdl(lo2, hi2, y2, s2, m2)[0].sum())(model)  # padded bins give no NaN in the gradient
    assert all(np.all(np.isfinite(np.asarray(g))) for g in jax.tree_util.tree_leaves(grads))


def test_oracle_training_smoke(tmp_path):
    from source_jax.binning.train0a import TrainConfig, load, train
    tcfg = TrainConfig(n_members=2, steps=20, batch_size=16, warmup=5, eval_every=20, n_val=32, bucket_batches=4, grad_clip=100.0)
    scfg = SetConfig(phi_width=16, code_dim=8, rho_width=16, oracle_fbar=True)
    train(scfg, tcfg, tmp_path, log=lambda *a: None)
    models, s2, _ = load(tmp_path)
    assert s2.oracle_fbar and models.phi.in_size == 25


def test_grad_accum_step_matches_one_big_batch():
    """Slice 009 step 2: averaging the gradients of two micro-batches of 8 and clipping once = one step on the batch of 16 (with clipping active)."""
    import equinox as eqx
    import optax
    from source_jax.binning.train0a import batch_arrays, init_ensemble, make_accum_steps, make_step_v2
    toy, rng = Toy.make(), np.random.default_rng(11)
    scfg = SetConfig(phi_width=16, code_dim=8, rho_width=16)
    models = init_ensemble(scfg, 2, jax.random.PRNGKey(0))
    opt = optax.adamw(1e-3, weight_decay=1e-4)
    st = opt.init(eqx.filter(models, eqx.is_inexact_array))
    LO, HI, M = L.pad([L.random_layout(rng) for _ in range(16)], n_pad=320)
    _, big = batch_arrays(toy, LO, HI, M, rng)
    halves = [tuple(a[k * 8:(k + 1) * 8] for a in big) for k in range(2)]
    clip = 0.5  # small, so that clipping acts
    m1, _, _, pm1, g1 = make_step_v2(opt, clip, 0.0)(models, st, None, *big)
    grad_fn, apply_fn = make_accum_steps(opt, clip, 0.0)
    gs, pms = zip(*(grad_fn(models, *h) for h in halves))
    grads = jax.tree_util.tree_map(lambda a, b: (a + b) / 2, *gs)
    m2, _, _, g2 = apply_fn(models, st, None, grads)
    assert np.all(np.asarray(g1) > clip)
    np.testing.assert_allclose(np.asarray(g2), np.asarray(g1), rtol=1e-5)
    np.testing.assert_allclose(np.asarray((pms[0] + pms[1]) / 2), np.asarray(pm1), rtol=1e-5)
    for a, b in zip(jax.tree_util.tree_leaves(eqx.filter(m1, eqx.is_inexact_array)), jax.tree_util.tree_leaves(eqx.filter(m2, eqx.is_inexact_array))):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6)


def test_grad_accum_training_smoke(tmp_path):
    import json
    from source_jax.binning.train0a import TrainConfig, load, train
    tcfg = TrainConfig(n_members=2, steps=20, batch_size=8, warmup=5, eval_every=20, n_val=32, bucket_batches=4, grad_clip=100.0, grad_accum=3)
    scfg = SetConfig(phi_width=16, code_dim=8, rho_width=16)
    train(scfg, tcfg, tmp_path, log=lambda *a: None)
    _, _, t2 = load(tmp_path)
    assert t2.grad_accum == 3
    rec = json.loads((tmp_path / "history.jsonl").read_text())
    assert all(np.isfinite(rec["train_nll_members"]))


def test_pool_batches_are_pool_layouts_with_fresh_simulation():
    """Slice 009 option (a): pool rows keep their layouts and exact fbar; theta, exposure and noise follow the formulas of simulate_np."""
    from source_jax.binning.pool import LayoutPool
    toy = Toy.make()
    pool = LayoutPool.build(toy, np.random.default_rng(3), 300, r_range=(0.5, 100.0))
    assert sum(g["lo"].shape[0] for g in pool.groups) == 300 and np.isclose(pool.p.sum(), 1.0)
    g = int(np.argmax(pool.p))
    LO, HI, Y, S, M, Z = (np.asarray(a, np.float64) if a.dtype != bool else np.asarray(a) for a in pool.batch(g, jax.random.PRNGKey(0), 4000))
    assert M.shape == LO.shape and M.any(1).all() and (Y[~M] == 0).all()
    lo_s, hi_s = np.where(M, LO, 0.5), np.where(M, HI, 1.5)
    fb = np.where(M, toy.fbar(lo_s, hi_s), 0.0)
    theta = PRIOR_MEAN + PRIOR_SD * Z
    expo = S / noise_sd(hi_s - lo_s, 1.0)  # constant along each row = the exposure factor
    e = np.where(M, expo, np.nan)
    assert np.allclose(np.nanmax(e, 1), np.nanmin(e, 1), rtol=1e-4)
    assert (np.nanmin(e, 1) > 0.5 - 1e-4).all() and (np.nanmax(e, 1) < 2.0 + 1e-4).all()
    eps = ((Y - theta[:, :1] - theta[:, 1:] * fb) / S)[M]
    assert abs(eps.mean()) < 0.02 and abs(eps.std() - 1) < 0.02
    assert np.allclose(Z.mean(0), 0, atol=0.06) and np.allclose(Z.std(0), 1, atol=0.05)
    assert len({tuple(r) for r in LO}) <= pool.groups[g]["lo"].shape[0]  # rows come from the pool


def test_precision_features_and_pool_training_smoke(tmp_path):
    from source_jax.binning.model import tokens
    from source_jax.binning.toy import SIGMA_REF
    lo, hi = jnp.array([[0.5, 1.0]]), jnp.array([[1.0, 2.0]])
    y, s = jnp.array([[1.0, 2.0]]), jnp.array([[0.15, 0.075]])
    t = np.asarray(tokens(lo, hi, y, s, 10, precision_feats=True))
    assert t.shape == (1, 2, 26)
    assert np.allclose(t[0, :, -2], (SIGMA_REF / np.asarray(s[0])) ** 2) and np.allclose(t[0, :, -1], t[0, :, -2] * (np.asarray(y[0]) - 1.5) / 0.5)
    from source_jax.binning.train0a import TrainConfig, load, train
    tcfg = TrainConfig(n_members=2, steps=20, batch_size=16, warmup=5, eval_every=10, n_val=32, grad_clip=100.0, pool_size=200,
                       checkpoint_every=10)
    scfg = SetConfig(phi_width=16, code_dim=8, rho_width=16, precision_feats=True)
    train(scfg, tcfg, tmp_path, log=lambda *a: None)
    models, s2, t2 = load(tmp_path)
    assert s2.precision_feats and t2.pool_size == 200 and models.phi.in_size == 26


def test_pool_training_resume_is_bitwise(tmp_path):
    """The pool is rebuilt from its seed and the device key is folded with the batch number: resuming gives the same weights."""
    import shutil
    from source_jax.binning.train0a import TrainConfig, train
    tcfg = TrainConfig(n_members=2, steps=12, batch_size=8, warmup=2, eval_every=4, n_val=16, grad_clip=1.0, checkpoint_every=4,
                       pool_size=100, grad_accum=2)
    scfg = SetConfig(phi_width=16, code_dim=8, rho_width=16)
    a = train(scfg, tcfg, tmp_path / "a", log=lambda *x: None)
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    b = train(scfg, tcfg, tmp_path / "b", log=lambda *x: None, resume=True)
    for x, y in zip(_leaves(a), _leaves(b)):
        assert np.array_equal(x, y)
