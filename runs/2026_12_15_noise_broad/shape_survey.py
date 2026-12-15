"""Noise shapes of real JWST WASP-39b spectra vs the ABC shape table (slice 015, prep of the broad-shape run).
Shape s(lambda) = sigma_depth * sqrt(dlambda / WIDTH_REF). Per spectrum: local log-slope d ln s / d ln lambda (least squares) and a quadratic
fit in x = ln(lambda / LAM_REF); same for the ABC shapes restricted to the same lambda range.
Run: JAX_PLATFORMS=cpu $JPY runs/2026_12_15_noise_broad/shape_survey.py"""
from pathlib import Path

import numpy as np

from source_jax.atmo import generator as G

D = Path("data/wasp39b_jwst")
spectra = {}
w = np.load(D / "wasp39b_with_errors.npz")
for inst in np.unique(w["instrument"]):
    m = w["instrument"] == inst
    spectra[f"wasp39b {inst}"] = (w["lam"][m], w["hi"][m] - w["lo"][m], w["sigma"][m])
for d in sorted((D / "carter2024/Fit_LimbDarkening").glob("*/R100.csv")):
    a = np.genfromtxt(d, delimiter=",", skip_header=1)
    lam, lo, hi, r, el, eh = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6]
    spectra[f"carter {d.parent.name}"] = (lam, hi - lo, 2 * r * 0.5 * (el + eh))

tab = np.load(G.NOISE_SHAPE_FILE)
lnl_abc, s_abc = tab["shape_lnl"], tab["shape_log"]


def fit(x, y, deg):
    return np.polyfit(x, y, deg)


print(f"{'spectrum':32s} {'lam range':>12s} {'n':>4s} {'slope':>6s} {'ABC slope 5/50/95% (same range)':>32s} {'resid sd':>8s}")
for name, (lam, dl, sig) in spectra.items():
    ok = np.isfinite(sig) & (sig > 0)
    lam, dl, sig = lam[ok], dl[ok], sig[ok]
    x = np.log(lam / G.LAM_REF)
    ls = np.log(sig * np.sqrt(dl / G.WIDTH_REF))
    p = fit(x, ls, 1)
    resid = ls - np.polyval(fit(x, ls, 2), x)
    inside = (lnl_abc >= np.log(lam.min())) & (lnl_abc <= np.log(lam.max()))
    if inside.sum() >= 3:
        sl = np.array([np.polyfit(lnl_abc[inside], s, 1)[0] for s in s_abc[:, inside]])
        q = np.percentile(sl, [5, 50, 95])
        qs = f"{q[0]:6.2f} {q[1]:6.2f} {q[2]:6.2f}"
    else:
        qs = "(outside ABC)"
    print(f"{name:32s} {lam.min():5.2f}-{lam.max():5.2f} {len(lam):4d} {p[0]:6.2f} {qs:>32s} {resid.std():8.3f}")

# whole-range quadratic of the ABC shapes and of WASP-39b PRISM+MIRI (normalized at LAM_REF)
x_abc = lnl_abc - np.log(G.LAM_REF)
c = np.array([np.polyfit(x_abc, s, 2) for s in s_abc])
print("\nABC quadratic fit ln S = b x^2 + a x (+0), x = ln(lam/1.5): a 5/50/95%", np.round(np.percentile(c[:, 1], [5, 50, 95]), 2),
      " b", np.round(np.percentile(c[:, 0], [5, 50, 95]), 2))
lam, dl, sig = w["lam"], w["hi"] - w["lo"], w["sigma"]
x = np.log(lam / G.LAM_REF)
pw = np.polyfit(x, np.log(sig * np.sqrt(dl / G.WIDTH_REF)), 2)
print("WASP-39b PRISM+MIRI quadratic: a", round(pw[1], 2), " b", round(pw[0], 2))
xp = np.log(G.photon_shape(np.exp(x_abc + np.log(G.LAM_REF))))
print("old photon shape quadratic:", np.round(np.polyfit(x_abc, np.asarray(xp), 2)[:2], 2))
