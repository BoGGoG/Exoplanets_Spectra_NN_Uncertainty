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
