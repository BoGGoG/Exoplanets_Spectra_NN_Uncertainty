"""Evaluation metrics on synthetic Gaussians where the truth is known."""

import numpy as np

from source_jax.eval.metrics import calibration_error, combine, coverage, sliced, summary


def _synthetic(m=8, n=200_000, d=2, sig_syst=0.5, sig_stat=0.2, scale_s2=1.0, seed=0):
    """y ~ N(mu_true, sig_syst^2); members mu_i = mu_true + N(0, sig_stat^2) (shared offset 0)."""
    rng = np.random.default_rng(seed)
    mu_true = rng.standard_normal((n, d))
    y = mu_true + sig_syst * rng.standard_normal((n, d))
    mus = mu_true[None] + sig_stat * rng.standard_normal((m, n, d))
    # calibrated predictive for the ensemble mean: Var(mu_bar - y) = syst^2 + stat^2 / m
    s2 = np.full((m, n, d), scale_s2 * sig_syst**2)
    return np.stack([mus, s2], -1), y


def test_combine_shapes_and_values():
    pred, _ = _synthetic(n=1000)
    c = combine(pred)
    assert c["mu"].shape == (1000, 2)
    np.testing.assert_allclose(c["s2_syst"], 0.25)
    np.testing.assert_allclose(c["s2_stat"], pred[..., 0].var(0))


def test_calibrated_coverage_and_pulls():
    pred, y = _synthetic(sig_stat=0.0)
    s = summary(pred, y, names=["a", "b"])
    for name in ("a", "b"):
        assert abs(s["cov0.683"][name] - 0.683) < 0.005
        assert abs(s["cov0.954"][name] - 0.954) < 0.003
        assert abs(s["pull_tot_std"][name] - 1.0) < 0.01
        assert abs(s["pull_tot_mean"][name]) < 0.01
        assert s["cal_err"][name] < 0.005


def test_overestimated_sigma_gives_overcoverage():
    pred, y = _synthetic(sig_stat=0.0, scale_s2=4.0)
    c = combine(pred)
    cov = coverage(c["mu"], c["s2_tot"], y)[0.683]
    np.testing.assert_allclose(cov, 0.954, atol=0.005)  # 2 sigma interval effectively
    assert (calibration_error(c["mu"], c["s2_tot"], y) > 0.1).all()


def test_stat_pulls_when_members_scatter_around_truth():
    """Members mu_i ~ N(y, s^2): stat pulls (Eqs. 36, 39) ~ unit width (heavy-ish tails for small M)."""
    rng = np.random.default_rng(1)
    m, n = 20, 50_000
    y = rng.standard_normal((n, 1))
    mus = y[None] + 0.3 * rng.standard_normal((m, n, 1))
    pred = np.stack([mus, np.ones_like(mus)], -1)
    s = summary(pred, y, names=["a"])
    assert abs(s["pull_stat_std"]["a"] - 1.0) < 0.1
    assert abs(s["pull_statM_std"]["a"] - 1.0) < 0.1


def test_sigma_ratio():
    pred, y = _synthetic(m=5, n=50_000)
    s = summary(pred, y, names=["a", "b"])
    np.testing.assert_allclose(s["sig_stat/sig_syst"]["a"], 0.2 / 0.5 * np.sqrt(4 / 5), rtol=0.02)


def test_sliced():
    pred, y = _synthetic(sig_stat=0.0, n=20_000)
    rows = sliced(pred, y, target=0, bins=np.linspace(-2, 2, 5), slice_on=1)
    assert len(rows) == 4
    for r in rows:
        assert abs(r["cov68"] - 0.683) < 0.05


def test_ivw_equals_mean_for_equal_variances():
    pred, _ = _synthetic(n=1000)
    a, b = combine(pred, "mean"), combine(pred, "ivw")
    np.testing.assert_allclose(a["mu"], b["mu"])
    np.testing.assert_allclose(b["s2_syst"], a["s2_syst"] / pred.shape[0])


def test_ivw_weights_by_precision():
    mus = np.array([[[0.0]], [[1.0]]])  # [M=2, N=1, D=1]
    s2 = np.array([[[1.0]], [[3.0]]])
    c = combine(np.stack([mus, s2], -1), "ivw")
    np.testing.assert_allclose(c["mu"], [[0.25]])
    np.testing.assert_allclose(c["s2_syst"], [[0.75]])


def test_variance_scale_recovers_calibration():
    from source_jax.eval.metrics import fit_variance_scale

    pred, y = _synthetic(sig_stat=0.0, scale_s2=4.0)
    k = fit_variance_scale(pred, y)
    np.testing.assert_allclose(k, 0.25, rtol=0.02)
    s = summary(pred, y, names=["a", "b"], var_scale=k)
    assert abs(s["pull_tot_std"]["a"] - 1.0) < 0.01


def _heteroscedastic(n=200_000, seed=0):
    """One target whose noise sigma varies per spectrum (log-uniform over a factor 10)."""
    rng = np.random.default_rng(seed)
    sig = np.exp(rng.uniform(np.log(0.1), np.log(1.0), n))
    mu = rng.standard_normal(n)
    return mu, sig**2, mu + sig * rng.standard_normal(n)


def test_reliability_calibrated_and_constant_sigma():
    from source_jax.eval.metrics import reliability

    mu, s2, y = _heteroscedastic()
    r = reliability(mu, s2, y, n_bins=10)
    assert len(r["rmv"]) == 10 and r["n"].sum() == len(y)
    np.testing.assert_allclose(r["rmse"], r["rmv"], rtol=0.03)
    assert r["ence"] < 0.02
    # right sigmas, assigned to the wrong spectra: the global calibration curve is still perfect, ENCE is large
    s2_shuffled = np.random.default_rng(1).permutation(s2)
    assert reliability(mu, s2_shuffled, y, n_bins=10)["ence"] > 0.3
    # a constant sigma gives a single bin (the diagram cannot rank spectra), ENCE = 0 if right on average
    s2_const = np.full_like(s2, np.mean((y - mu) ** 2))
    r = reliability(mu, s2_const, y, n_bins=10)
    assert len(r["rmv"]) == 1 and r["ence"] < 1e-6
    # sigma 2x too large everywhere: ENCE = 1 - 1/2
    assert abs(reliability(mu, 4 * s2, y)["ence"] - 0.5) < 0.02


def test_pit_uniform_when_calibrated():
    from source_jax.eval.metrics import pit

    mu, s2, y = _heteroscedastic()
    h, _ = np.histogram(pit(mu, s2, y), bins=10, range=(0, 1), density=True)
    np.testing.assert_allclose(h, 1.0, atol=0.03)


def test_quantile_edges_include_max():
    from source_jax.eval.metrics import quantile_edges

    v = np.arange(100.0)
    e = quantile_edges(v, 4)
    assert len(e) == 5 and e[0] == 0 and e[-1] > 99
    assert np.histogram(v, e)[0].sum() == 100


def test_sliced_on_values_matches_slice_on():
    pred, y = _synthetic(sig_stat=0.0, n=20_000)
    bins = np.linspace(-2, 2, 5)
    a = sliced(pred, y, target=0, bins=bins, slice_on=1)
    b = sliced(pred, y, target=0, bins=bins, values=y[:, 1], combined=combine(pred))
    assert a == b
    for r in a:
        assert abs(r["bias"]) < 0.05 and abs(r["cov95"] - 0.954) < 0.03


def test_report_variants_unchanged_by_refactor():
    from source_jax.eval.metrics import fit_variance_scale
    from source_jax.eval.report import variant_kwargs, variants

    class _F(dict):
        files = property(lambda self: list(self))

    pv, yv = _synthetic(n=5000, seed=1)
    pt, yt = _synthetic(n=5000, seed=2)
    val = _F(predictions=pv, labels=yv, sigma2_global=np.full(yv.shape, 0.3))
    test = _F(predictions=pt, labels=yt, sigma2_global=np.full(yt.shape, 0.3))
    names = [n for n, _ in variant_kwargs(val, test)]
    assert names == ["a mean", "b ivw", "a+d scaled", "c global head", "c+d"]
    got = dict(variants(val, test))
    k = fit_variance_scale(pv, yv, s2_syst_global=val["sigma2_global"])
    assert got["c+d"] == summary(pt, yt, s2_syst_global=test["sigma2_global"], var_scale=k)
