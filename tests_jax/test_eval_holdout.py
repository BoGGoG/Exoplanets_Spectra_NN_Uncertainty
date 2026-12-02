"""source_jax.eval.holdout on synthetic ensembles with known answers."""

import numpy as np

from source_jax.eval.holdout import binned, ensemble_stats, growth_ratio, growth_ratio_robust, nn_distance, val_factor_transfer


def _ens(n, err_sd, sig, m=5, spread=0.0, seed=0):
    """Ensemble whose members share mu = y + N(0, err_sd) (+ member spread) and claim sigma = sig."""
    rng = np.random.default_rng(seed)
    y = rng.standard_normal((n, 2))
    mu = y + err_sd * rng.standard_normal((n, 2)) + spread * rng.standard_normal((m, n, 2))
    pred = np.stack([mu, np.full((m, n, 2), sig**2)], -1)
    return pred, y


def test_ensemble_stats_calibrated_and_growth_ratio():
    pv, yv = _ens(20000, 1.0, 1.0)
    s = ensemble_stats(pv, yv)
    np.testing.assert_allclose(s["rmse"], 1.0, rtol=0.03)
    np.testing.assert_allclose(s["pull_tot_std"], 1.0, rtol=0.03)
    np.testing.assert_allclose(s["cov68"], 0.683, atol=0.01)
    np.testing.assert_allclose(s["sig_stat"], 0.0, atol=1e-12)
    np.testing.assert_allclose(s["pull_tot_mean"], 0.0, atol=0.03)
    shifted = pv.copy()
    shifted[..., 0] += 2.0  # a bias shared by all members: the spread does not see it, the pull mean does
    sb = ensemble_stats(shifted, yv)
    np.testing.assert_allclose(sb["pull_tot_mean"], 2.0, atol=0.05)
    np.testing.assert_allclose(sb["pull_tot_std"], 1.0, rtol=0.03)
    np.testing.assert_allclose(sb["pull_tot_rms"], np.sqrt(5.0), rtol=0.03)
    np.testing.assert_allclose(sb["bias"], 2.0, atol=0.05)
    # off the data the errors triple but the claimed sigma stays: over-confident, r = 3
    po, yo = _ens(20000, 3.0, 1.0, seed=1)
    np.testing.assert_allclose(growth_ratio(ensemble_stats(po, yo), s), 3.0, rtol=0.05)
    np.testing.assert_allclose(growth_ratio_robust(ensemble_stats(po, yo), s), 3.0, rtol=0.05)
    # error bars that grow with the errors: r = 1
    po, yo = _ens(20000, 3.0, 3.0, seed=1)
    np.testing.assert_allclose(growth_ratio(ensemble_stats(po, yo), s), 1.0, rtol=0.05)


def test_val_factor_transfer():
    pv, yv = _ens(20000, 2.0, 1.0)  # sigma too small by 2 on val
    po, yo = _ens(20000, 4.0, 1.0, seed=1)  # and by 4 off the data
    t = val_factor_transfer(pv, yv, po, yo)
    np.testing.assert_allclose(t["k"], 4.0, rtol=0.05)
    np.testing.assert_allclose(t["pull_std_val"], 1.0, rtol=0.03)
    np.testing.assert_allclose(t["pull_std_ood"], 2.0, rtol=0.05)


def test_binned_and_nn_distance():
    pv, yv = _ens(5000, 1.0, 1.0, spread=0.5)
    rows = binned(pv, yv, 0, [-10, 0, 10])
    assert [r["n"] for r in rows] == [int((yv[:, 0] <= 0).sum()), int((yv[:, 0] > 0).sum())]
    assert all(r["sig_stat"][0] > 0.3 for r in rows)
    x = np.random.default_rng(0).standard_normal((100, 52)) + 5
    d = nn_distance(x, np.concatenate([x[:3], 3 * x[:3]]))  # same shapes: distance 0 (scale and offset removed)
    np.testing.assert_allclose(d, 0, atol=1e-6)


def test_against_full_data():
    from source_jax.eval.holdout import against_full_data, region_rows

    pf, y = _ens(20000, 1.0, 1.0)
    po, _ = _ens(20000, 4.0, 2.0, seed=1)
    po[..., 0] = po[..., 0] - _ens(20000, 4.0, 2.0, seed=1)[1][None] + y[None]  # same truths as the full-data ensemble
    out = against_full_data(po, y, ensemble_stats(pf, y))
    np.testing.assert_allclose(out["error_growth"], 4.0, rtol=0.05)
    np.testing.assert_allclose(out["errorbar_growth"], 2.0, rtol=0.01)
    np.testing.assert_allclose(out["keep_pace"], 2.0, rtol=0.05)
    yy = np.zeros((3, 6)); yy[:, 0] = [500, 1100, 2500]
    np.testing.assert_array_equal(region_rows(yy, {"label": "planet_temp", "low": 1000, "high": 1200}), [False, True, False])


# ----------------------------------------------------------------------------- slice 008
def test_typical_factor_honest_and_too_small():
    from source_jax.eval.holdout import typical_factor

    rng = np.random.default_rng(0)
    n, sig = 200000, 0.5
    y = rng.standard_normal((n, 2))
    mu = y + sig * rng.standard_normal((n, 2))
    # one member, sigma^2 honest for target 0 and half the right sigma for target 1
    s2 = np.stack([np.full(n, sig**2), np.full(n, (sig / 2) ** 2)], 1)
    pred = np.stack([mu, s2], -1)[None]
    w = typical_factor(pred, y)
    np.testing.assert_allclose(w, [1.0, 2.0], rtol=0.01)


def test_rules_v_and_p():
    from source_jax.eval.holdout import help_rules, validation_rules

    v = validation_rules(-27.3, -27.5, np.array([1.1, 1.0]), np.array([1.0, 1.0]), np.array([[1.5, 1.0]]), np.array([1.0, 1.0]))
    assert v["V1"] and v["V2"] and v["V3"] and v["V"]
    v = validation_rules(-27.1, -27.5, np.array([1.2, 1.0]), np.array([1.0, 1.0]), np.array([[2.5, 1.0]]), np.array([1.0, 1.0]))
    assert not (v["V1"] or v["V2"] or v["V3"])
    ones = np.ones(6)
    p = help_rules("band", sig_stat=2 * ones, sig_stat_ref=ones, sig_stat_ref_range=0.5 * ones, w=1.4 * ones, w_ref=3.8 * ones,
                   rmse=1.1 * ones, rmse_ref=ones, v_ok=True)
    assert p["P1"] and p["P2"] and p["P3"] and p["helps"]
    # hot: P2 needs more than half of the six targets (4 of 6), and w < 1 counts by |log w|
    w = np.array([1.2, 1.2, 1.2, 0.7, 2.0, 2.0])
    p = help_rules("hot", 2 * ones, ones, 0.5 * ones, w, 2 * ones, ones, ones, True)
    assert p["n_p2"] == 4 and p["P2"]
    p = help_rules("hot", 2 * ones, ones, 0.5 * ones, w, 2 * ones, 1.3 * ones, ones, True)
    assert not p["P3"] and not p["helps"]
