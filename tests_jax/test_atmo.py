"""Tests for source_jax.atmo (slice 011: the ballpark spectrum generator)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from source_jax.atmo import bands as BD
from source_jax.atmo import generator as G
from source_jax.binning.layouts import log_edges
from source_jax.binning.operator import bin_average, cumulative_integral


@pytest.fixture
def x64():
    """float64 for this test only (jax config is global)."""
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)


def _theta(T, logx):
    return jnp.asarray([[T, *logx]], dtype=jnp.float64)


def _planet(r0_rj=1.0, g=10.0, rstar_rs=1.0):
    f = lambda v: jnp.asarray([v], dtype=jnp.float64)  # noqa: E731
    return dict(r0=f(r0_rj * G.R_JUP), g=f(g), rstar=f(rstar_rs * G.R_SUN), exposure=f(1.0))


def _only(g, **arrays):
    """A copy of the generator with some arrays replaced (e.g. bands switched off)."""
    return g._replace(**{k: jnp.asarray(v, dtype=g.lam.dtype) for k, v in arrays.items()})


def test_grey_opacity_gives_flat_spectrum_with_the_formula_value(x64, monkeypatch):
    monkeypatch.setattr(BD, "RIPPLE_AMP", 0.0)
    g = G.make(dtype=jnp.float64)
    g = _only(g, amp=np.zeros(g.amp.shape), rayleigh=np.zeros(g.lam.shape), cia=np.zeros(g.lam.shape))
    theta, nuis = _theta(1200.0, [-4.0, -6.0, -7.0, -5.0, -8.0]), _planet()
    d = np.asarray(G.depth_fine(g, theta, nuis))[0]
    assert np.ptp(d) / d.mean() < 1e-12
    # formula by hand
    x = 10.0 ** np.array([-4.0, -6.0, -7.0, -5.0, -8.0])
    x_h2 = (1 - x.sum()) / (1 + G.HE_H2)
    mu = x_h2 * (G.M_H2 + G.HE_H2 * G.M_HE) + x @ G.MOL_MASS
    lnc, amp, wid, floor, scale, phase = BD.band_arrays()
    kappa = (x * scale * floor).sum() / (mu * G.M_U)
    H = G.K_B * 1200.0 / (mu * G.M_U * 10.0)
    r0 = G.R_JUP
    R = r0 + H * (G.EULER_GAMMA + np.log(G.P0 * kappa / 10.0 * np.sqrt(2 * np.pi * r0 / H)))
    np.testing.assert_allclose(d.mean(), (R / G.R_SUN) ** 2, rtol=1e-10)


def test_rayleigh_slope_is_minus_four_scale_heights(x64):
    g = G.make(dtype=jnp.float64)
    g = _only(g, amp=np.zeros(g.amp.shape), floor=np.zeros(g.floor.shape), cia=np.zeros(g.lam.shape))
    theta, nuis = _theta(1000.0, [-9.0, -9.0, -9.0, -6.0, -9.0]), _planet()
    L, h, base = G.radius_terms(g, theta, nuis)
    L, lnl = np.asarray(L)[0], np.asarray(g.lnl)
    # lambda > 1.5 um: the lambda^-6, ^-8 terms are below 1 %; L > 0.2: above the opaque floor at P0 (L is clipped at 0)
    sel = (np.asarray(g.lam) > 1.5) & (L > 0.2)
    assert sel.sum() > 300
    slope = np.gradient(L, lnl)[sel][1:-1]
    np.testing.assert_allclose(slope, -4.0, atol=0.03)


def test_saturated_band_lifts_radius_by_ln10_scale_heights(x64):
    g = G.make(dtype=jnp.float64)
    nuis = _planet()
    lam = np.asarray(g.lam)
    i = np.argmin(np.abs(lam - 4.3))  # CO2 band centre, CO2 dominates
    Ls = [np.asarray(G.radius_terms(g, _theta(1000.0, [-9.0, x, -9.0, -6.0, -9.0]), nuis)[0])[0, i] for x in (-6.0, -5.0)]
    assert abs((Ls[1] - Ls[0]) - np.log(10.0)) < 0.01


def test_bin_rows_matches_the_numpy_operator_and_is_exact_for_lines(x64):
    lam = G.fine_grid()
    rng = np.random.default_rng(0)
    vals = np.stack([np.sin(3 * lam) + 2, 3.0 * lam - 1.0, np.full_like(lam, 2.5)])
    e = log_edges(0.5, 7.8, 37)
    e[1:-1] *= 1 + rng.uniform(-0.1, 0.1, e.size - 2) / 37
    lo, hi = np.tile(e[:-1], (3, 1)), np.tile(e[1:], (3, 1))
    got = np.asarray(G.bin_rows(jnp.asarray(lam), jnp.asarray(vals), jnp.asarray(lo), jnp.asarray(hi)))
    for r in range(3):
        np.testing.assert_allclose(got[r], bin_average(lam, vals[r], cumulative_integral(lam, vals[r]), lo[r], hi[r]), rtol=0, atol=1e-12)
    np.testing.assert_allclose(got[1], 3.0 * 0.5 * (lo[1] + hi[1]) - 1.0, atol=1e-11)
    np.testing.assert_allclose(got[2], 2.5, atol=1e-12)


def test_fine_grid_is_converged_and_float32_is_accurate(x64):
    """Binned depths at R = 100 and 300 change by < 3 % of sigma when the fine step is halved; float32 within 1 % of sigma (2026-12-09:
    0.011 / 0.020 sigma vs a grid 8x finer, float32 0.002 sigma)."""
    b = 300
    ref = G.make(G.DLNL / 2, jnp.float64)
    g64, g32 = G.make(G.DLNL, jnp.float64), G.make(G.DLNL, jnp.float32)
    theta = G.sample_theta(jax.random.PRNGKey(1), ref, b)
    nuis = G.sample_nuisance(jax.random.PRNGKey(2), theta, ref)
    f32 = lambda a: jnp.asarray(a, jnp.float32)  # noqa: E731
    for R in (100, 300):
        e = log_edges(0.5, 7.8, R)
        lo, hi = jnp.asarray(np.tile(e[:-1], (b, 1))), jnp.asarray(np.tile(e[1:], (b, 1)))
        sig = np.asarray(G.noise_sd(theta, nuis, lo, hi))
        m_ref = np.asarray(G.binned_depth(ref, theta, nuis, lo, hi))
        m64 = np.asarray(G.binned_depth(g64, theta, nuis, lo, hi))
        m32 = np.asarray(G.binned_depth(g32, f32(theta), {k: f32(v) for k, v in nuis.items()}, f32(lo), f32(hi)))
        assert (np.abs(m64 - m_ref) / sig).max() < 0.03
        assert (np.abs(m32 - m64) / sig).max() < 0.01


def test_prior_draws_are_inside_the_abc_ranges():
    g = G.make()
    th = np.asarray(G.sample_theta(jax.random.PRNGKey(0), g, 20000))
    t_q = np.load(G.T_QUANTILE_FILE)
    assert th[:, 0].min() >= t_q[0] - 1e-3 and th[:, 0].max() <= t_q[-1] + 1e-1
    lo, hi = G.LOGX_RANGES[:, 0], G.LOGX_RANGES[:, 1]
    assert np.all(th[:, 1:] >= lo) and np.all(th[:, 1:] <= hi)
    np.testing.assert_allclose(np.median(th[:, 0]), np.median(t_q), rtol=0.03)
    mean, sd = G.prior_moments()
    assert np.all(np.abs(th.mean(0) - mean) < 0.05 * sd)
    np.testing.assert_allclose(th.std(0), sd, rtol=0.03)


def test_nuisance_keeps_scale_height_small():
    g = G.make()
    th = G.sample_theta(jax.random.PRNGKey(0), g, 20000)
    nu = G.sample_nuisance(jax.random.PRNGKey(1), th, g)
    H = G.K_B * th[:, 0] / (G.mean_molecular_weight(th) * G.M_U * nu["g"])
    assert float(jnp.max(H / nu["r0"])) <= G.H_MAX_FRAC * (1 + 1e-5)
    assert bool(jnp.all(jnp.isfinite(nu["g"]))) and float(jnp.min(nu["g"])) > 0


def test_simulate_shapes_mask_and_noise():
    g = G.make()
    b, n = 4000, 64
    e = log_edges(0.5, 7.8, 8)  # 23 bins, padded to 64
    k = e.size - 1
    lo = np.full((b, n), 0.5); hi = np.full((b, n), 1.5)
    lo[:, :k], hi[:, :k] = e[:-1], e[1:]
    mask = np.arange(n)[None, :] < k
    out = G.simulate(jax.random.PRNGKey(3), g, jnp.asarray(lo, jnp.float32), jnp.asarray(hi, jnp.float32), jnp.asarray(np.broadcast_to(mask, (b, n))))
    y, mu, s = (np.asarray(out[v]) for v in ("y", "mu", "sigma"))
    assert out["theta"].shape == (b, 6) and y.shape == (b, n)
    assert np.all(np.isfinite(y)) and np.all(y[:, k:] == 0) and np.all(s[:, k:] == 1)
    z = ((y - mu) / s)[:, :k]
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1) < 0.01
    out2 = G.simulate(jax.random.PRNGKey(3), g, jnp.asarray(lo, jnp.float32), jnp.asarray(hi, jnp.float32), jnp.asarray(np.broadcast_to(mask, (b, n))))
    np.testing.assert_array_equal(np.asarray(out2["y"]), y)


def test_ariel_layout_matches_our_bin_centres():
    lo, hi = G.ariel_layout()
    assert lo.size == 52 and np.all(hi > lo) and np.all(lo[1:] >= hi[:-1] - 1e-12)
    assert lo[0] >= G.LAM_MIN and hi[-1] <= G.LAM_MAX
    centres = np.load("data/cleaned_up_version/wavelengths.npy") if __import__("os").path.exists("data/cleaned_up_version/wavelengths.npy") else None
    if centres is not None:
        np.testing.assert_allclose(0.5 * (lo + hi), centres, rtol=0.02)


def test_radius_ratio_follows_the_table_of_its_t_decile():
    g = G.make()
    tab = np.load(G.K_TABLE_FILE)
    edges, kq = tab["t_edges"], tab["k_q"]
    for i in (0, 5, 9):  # T at the middle of decile i
        T = jnp.full((20000,), 0.5 * (edges[i] + edges[i + 1]), jnp.float32)
        k = np.asarray(G.sample_ratio(jax.random.PRNGKey(i), g, T))
        assert k.min() >= kq[i, 0] * (1 - 1e-6) and k.max() <= kq[i, -1] * (1 + 1e-6)
        np.testing.assert_allclose(np.median(k), kq[i, 50], rtol=0.03)
    th = G.sample_theta(jax.random.PRNGKey(0), g, 20000)
    nu = G.sample_nuisance(jax.random.PRNGKey(1), th, g)
    rp = np.asarray(nu["r0"]) / G.R_JUP
    assert np.mean((rp >= G.RP_RANGE[0] * 0.999) & (rp <= G.RP_RANGE[1] * 1.001)) > 0.99


# ------------------------------------------------------------------------------------------------- noise = "independent" (slice 015)

def _layouts(b=4000, n=20):
    edges = np.exp(np.linspace(np.log(0.6), np.log(7.0), n + 1))
    lo = jnp.asarray(np.tile(edges[:-1], (b, 1)), jnp.float32)
    hi = jnp.asarray(np.tile(edges[1:], (b, 1)), jnp.float32)
    return lo, hi, jnp.ones((b, n), bool)


def test_default_noise_is_unchanged_by_the_option():
    g = G.make()
    lo, hi, m = _layouts(64)
    key = jax.random.PRNGKey(3)
    a, b = G.simulate(key, g, lo, hi, m), G.simulate(key, g, lo, hi, m, noise="scale_height")
    for k in ("theta", "y", "sigma", "mu"):
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))
    # the formula outside jit (float32 rounding differs at 1e-7)
    np.testing.assert_allclose(np.asarray(a["sigma"]), np.asarray(G.noise_sd(a["theta"], a, lo, hi)), rtol=1e-5)
    with pytest.raises(ValueError):
        G.simulate(key, g, lo, hi, m, noise="nope")


def test_independent_noise_is_independent_of_the_planet():
    g = G.make()
    lo, hi, m = _layouts()
    d = G.simulate(jax.random.PRNGKey(5), g, lo, hi, m, noise="independent")
    # theta and planet are the same draws as with the default noise (same key): only sigma and y change
    d0 = G.simulate(jax.random.PRNGKey(5), g, lo, hi, m)
    np.testing.assert_array_equal(np.asarray(d["theta"]), np.asarray(d0["theta"]))
    np.testing.assert_array_equal(np.asarray(d["mu"]), np.asarray(d0["mu"]))
    level = np.log(np.median(np.asarray(d["sigma"]), axis=1))
    w = np.log(np.asarray(hi / lo))
    c0 = (w * np.asarray(d["mu"])).sum(1) / w.sum(1)
    sref = np.asarray(d["sigma_ref"])
    assert sref.max() <= G.SIGMA_REF_RANGE[1] * 1.001 and np.all(sref <= G.SIGMA_REF_MAX_C * c0 * 1.001)
    # the cap depends on the planet only through c0 (seen by the model): given c0, the level is independent of the planet.
    # Test on the spectra the cap does not touch (c0 * MAX_C above the range): there the level must be independent of everything.
    free = G.SIGMA_REF_MAX_C * c0 > G.SIGMA_REF_RANGE[1]
    assert free.sum() > 500   # ≈ 20 % of the spectra (deep transits)
    planet = {"T": np.asarray(d["theta"][:, 0]), "r0": np.log(np.asarray(d["r0"])), "rstar": np.log(np.asarray(d["rstar"])),
              "g": np.log(np.asarray(d["g"])), "c0": np.log(c0)}
    for name, v in planet.items():
        assert abs(np.corrcoef(level[free], v[free])[0, 1]) < 4 / np.sqrt(free.sum()), name   # |r| < 4 sd of r under independence
    # the default noise is tied to T (the slice 014 problem); the test above would catch it
    assert abs(np.corrcoef(np.log(np.median(np.asarray(d0["sigma"]), axis=1)), planet["T"])[0, 1]) > 0.2


def test_independent_noise_formula_and_bin_width_scaling():
    g = G.make()
    lo, hi, _ = _layouts(8)
    c0 = jnp.full((8,), 1.0)   # deep enough: the cap never binds
    sigma, ex = G.noise_sd_independent(jax.random.PRNGKey(2), g, lo, hi, c0)
    lam = 0.5 * (lo + hi)
    smooth = ex["sigma_ref"][:, None] * G.noise_shape(g, ex["noise_shape_index"], lam) * jnp.sqrt(G.WIDTH_REF / (hi - lo))
    jit = np.log10(np.asarray(sigma / smooth))
    assert 0.025 < jit.std() < 0.1   # the per-bin jitter, JITTER_DEX = 0.05
    # same draws, every bin 4x wider: sigma halves (photon noise) up to the change of the shape at the new centre
    sigma4, _ = G.noise_sd_independent(jax.random.PRNGKey(2), g, lo, lo + 4 * (hi - lo), c0)
    lam4 = lo + 2 * (hi - lo)
    ratio = sigma4 / sigma * 2.0 / (G.noise_shape(g, ex["noise_shape_index"], lam4) / G.noise_shape(g, ex["noise_shape_index"], lam))
    np.testing.assert_allclose(np.asarray(ratio), 1.0, rtol=1e-4)
    # the shapes: 1 at LAM_REF, the table's values at the ABC bin centres, constant beyond them
    j = jnp.arange(3)
    np.testing.assert_allclose(np.asarray(G.noise_shape(g, j, jnp.full((3, 1), G.LAM_REF))), 1.0, atol=0.06)  # nearest ABC bin 1.55 um
    centres = jnp.exp(jnp.tile(g.shape_lnl, (3, 1)))
    np.testing.assert_allclose(np.asarray(G.noise_shape(g, j, centres)), np.exp(np.asarray(g.shape_log[:3])), rtol=1e-4)
    np.testing.assert_allclose(np.asarray(G.noise_shape(g, j, jnp.full((3, 1), 7.8))[:, 0]), np.exp(np.asarray(g.shape_log[:3, -1])), rtol=1e-5)


# ------------------------------------------------------------------------------------------------- noise = "broad" (slice 015)

def test_broad_noise_is_independent_of_the_planet_and_keeps_theta():
    g = G.make()
    lo, hi, m = _layouts()
    d = G.simulate(jax.random.PRNGKey(5), g, lo, hi, m, noise="broad")
    d0 = G.simulate(jax.random.PRNGKey(5), g, lo, hi, m)
    np.testing.assert_array_equal(np.asarray(d["theta"]), np.asarray(d0["theta"]))
    np.testing.assert_array_equal(np.asarray(d["mu"]), np.asarray(d0["mu"]))
    w = np.log(np.asarray(hi / lo))
    c0 = (w * np.asarray(d["mu"])).sum(1) / w.sum(1)
    assert np.all(np.asarray(d["sigma_ref"]) <= G.SIGMA_REF_MAX_C * c0 * 1.001)
    free = G.SIGMA_REF_MAX_C * c0 > G.SIGMA_REF_RANGE[1]
    assert free.sum() > 500
    lsig = np.log(np.asarray(d["sigma"]))
    feats = {"level": np.median(lsig, axis=1), "tilt": lsig[:, -5:].mean(1) - lsig[:, :5].mean(1)}
    planet = {"T": np.asarray(d["theta"][:, 0]), "r0": np.log(np.asarray(d["r0"])), "rstar": np.log(np.asarray(d["rstar"])),
              "g": np.log(np.asarray(d["g"])), "c0": np.log(c0)}
    for fn, f in feats.items():
        for name, v in planet.items():
            assert abs(np.corrcoef(f[free], v[free])[0, 1]) < 4 / np.sqrt(free.sum()), (fn, name)
    # independent mode unchanged by the new option (same key, same draws)
    d1 = G.simulate(jax.random.PRNGKey(5), g, lo, hi, m, noise="independent")
    s1, _ = G.noise_sd_independent(jax.random.fold_in(jax.random.split(jax.random.PRNGKey(5), 3)[2], 1), g, lo, hi,
                                   jnp.asarray(c0, jnp.float32))
    np.testing.assert_allclose(np.asarray(d1["sigma"]), np.asarray(s1), rtol=1e-4)


def test_broad_tilt_and_jitter():
    from numpy.polynomial import legendre as L
    u = jnp.linspace(-1, 1, 7)
    np.testing.assert_allclose(np.asarray(G.legendre(u, 4)), np.stack([L.legval(np.asarray(u), np.eye(5)[k]) for k in range(1, 5)], -1),
                               atol=1e-6)
    lam = jnp.tile(jnp.asarray([0.3, 0.5, G.LAM_REF, 5.0, 12.0, 20.0]), (3, 1))
    a = jnp.asarray([[0.0, 0, 0, 0], [0.5, -0.3, 0.2, 0.1], [10.0, 0, 0, 0]])
    t = np.asarray(G.broad_tilt(a, lam))
    np.testing.assert_allclose(t[0], 0.0, atol=1e-7)
    np.testing.assert_allclose(t[:, 2], 0.0, atol=1e-6)            # 1 at LAM_REF
    np.testing.assert_allclose(t[:, 0], t[:, 1], atol=1e-6)         # constant beyond the range
    np.testing.assert_allclose(t[:, 4], t[:, 5], atol=1e-6)
    assert np.abs(t).max() <= G.BROAD_TILT_MAX + 1e-6 and t[2, 4] == pytest.approx(G.BROAD_TILT_MAX)
    # per-spectrum jitter level within BROAD_JITTER_DEX; sigma = smooth part * jitter
    g = G.make()
    lo, hi, _ = _layouts(2000, 40)
    sigma, ex = G.noise_sd_broad(jax.random.PRNGKey(2), g, lo, hi, jnp.ones((2000,)))
    jd = np.asarray(ex["noise_jitter_dex"])
    assert G.BROAD_JITTER_DEX[0] <= jd.min() and jd.max() <= G.BROAD_JITTER_DEX[1]
    lam = 0.5 * (lo + hi)
    smooth = (ex["sigma_ref"][:, None] * G.noise_shape(g, ex["noise_shape_index"], lam) * jnp.exp(G.broad_tilt(ex["noise_tilt"], lam))
              * jnp.sqrt(G.WIDTH_REF / (hi - lo)))
    sd = np.log10(np.asarray(sigma / smooth)).std(axis=1)
    assert np.corrcoef(sd, jd)[0, 1] > 0.9
    tau = np.asarray(ex["noise_tau"])
    assert 0 <= tau.min() and tau.max() <= G.BROAD_TAU_MAX


def test_broad_noise_cap_per_bin():
    g = G.make()
    lo, hi, _ = _layouts(2000, 40)
    c0 = jnp.full((2000,), 2e-4)   # shallow transit: the per-bin cap binds often
    sigma, ex = G.noise_sd_broad(jax.random.PRNGKey(4), g, lo, hi, c0)
    jitter_max = np.exp(G.BROAD_JITTER_DEX[1] * np.log(10.0) * 6)   # 6 sd of the largest jitter
    smooth_max = np.asarray(sigma / jnp.sqrt(G.WIDTH_REF / (hi - lo))).max()
    assert smooth_max <= G.BROAD_BIN_MAX_C * 2e-4 * jitter_max
    assert np.asarray(ex["sigma_ref"]).max() <= G.SIGMA_REF_MAX_C * 2e-4 * 1.001
