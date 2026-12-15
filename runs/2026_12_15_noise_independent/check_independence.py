"""
Slice 015, step 2: model-free check of the generator's noise = "independent" vs the default, on the Ariel layout and on random layouts.
How much does the noise level tell about T? R^2 of T on ln(median sigma / c) and on (ln sigma_ref, ln c) (linear), and the same with a small
nonlinear fit (gradient boosting, 5-fold CV) on [ln median sigma / c, ln c, ln of the sigma at 3 wavelengths / c]. Also the SNR distribution.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_15_noise_independent/check_independence.py
"""

import jax
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score

from source_jax.atmo import generator as G
from source_jax.atmo.train import LAM_RANGE, simulate_layouts
from source_jax.binning.layouts import random_layout

N = 20000


def features(d):
    M, lo, hi = d["M"], d["LO"], d["HI"]
    w = np.where(M, np.log(hi / lo), 0.0)
    c = (w * np.where(M, d["mu"], 0.0)).sum(1) / w.sum(1)
    sig = np.where(M, d["sigma"], np.nan)
    med = np.nanmedian(sig, 1)
    lam = np.where(M, 0.5 * (lo + hi), np.nan)
    at = [np.log(np.array([sig[i, np.nanargmin(np.abs(lam[i] - l))] for i in range(len(c))]) / c) for l in (0.7, 2.0, 5.0)]
    snr = np.nanmedian(np.where(M, (d["mu"] - c[:, None]) / d["sigma"], np.nan) ** 2, 1) ** 0.5
    return np.log(med / c), np.log(c), np.c_[np.log(med / c), np.log(c), *at], snr


def main():
    gen = G.make()
    rng = np.random.default_rng(1)
    sets = {"ariel": [G.ariel_layout()] * N, "random": [random_layout(rng, r_range=(0.5, 100.0), lam_range=LAM_RANGE) for _ in range(N)]}
    for name, lays in sets.items():
        for noise in G.NOISE_MODES:
            d = simulate_layouts(gen, lays, jax.random.PRNGKey(11), noise=noise)
            T = d["theta"][:, 0]
            x1, lc, X, snr = features(d)
            lin = lambda X_: 1 - np.sum((T - X_ @ np.linalg.lstsq(X_, T, rcond=None)[0]) ** 2) / np.sum((T - T.mean()) ** 2)  # noqa: E731
            r_lin = lin(np.c_[np.ones(N), x1])
            r_lin_c = lin(np.c_[np.ones(N), lc])
            r_gb = cross_val_score(HistGradientBoostingRegressor(max_iter=200), X, T, cv=5, scoring="r2").mean()
            r_gb_c = cross_val_score(HistGradientBoostingRegressor(max_iter=200), lc[:, None], T, cv=5, scoring="r2").mean()
            print(f"{name:6s} {noise:12s}: R^2 of T: linear on ln(med sigma / c) {r_lin:.3f}; nonlinear on the sigma features + ln c {r_gb:.3f} "
                  f"(ln c alone {r_gb_c:.3f}, linear {r_lin_c:.3f}); rms feature / sigma: median {np.median(snr):.2f}, 5-95 % "
                  f"{np.quantile(snr, 0.05):.2f}-{np.quantile(snr, 0.95):.2f}")


if __name__ == "__main__":
    main()
