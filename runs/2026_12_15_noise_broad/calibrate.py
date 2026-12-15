"""Calibrate BROAD_TAU_MAX: for the noise = "broad" shapes, the fraction of real JWST local log-slopes (instrument windows) inside the 5-95 %
range of the generated ones, and the pointwise coverage of the WASP-39b PRISM shape (normalized at LAM_REF) by the 5-95 % band.
Run: PYTHONPATH=. JAX_PLATFORMS=cpu $JPY runs/2026_12_15_noise_broad/calibrate.py"""
from pathlib import Path

import jax
import numpy as np

from source_jax.atmo import generator as G

D = Path("data/wasp39b_jwst")
w = np.load(D / "wasp39b_with_errors.npz")
real = {}
for inst in np.unique(w["instrument"]):
    m = w["instrument"] == inst
    real[f"wasp39b {inst}"] = (w["lam"][m], w["hi"][m] - w["lo"][m], w["sigma"][m])
for d in sorted((D / "carter2024/Fit_LimbDarkening").glob("*/R100.csv")):
    a = np.genfromtxt(d, delimiter=",", skip_header=1)
    real[f"carter {d.parent.name}"] = (a[:, 1], a[:, 3] - a[:, 2], 2 * a[:, 4] * 0.5 * (a[:, 5] + a[:, 6]))

g = G.make()
n = 4000
lam_grid = np.exp(np.linspace(np.log(0.5), np.log(12.0), 200)).astype(np.float32)


def shapes(tau_max, key=jax.random.PRNGKey(0)):
    """ln S (tilt + ABC shape, no jitter) [n, 200] on lam_grid."""
    k1, k2, k3 = jax.random.split(key, 3)
    j = jax.random.randint(k1, (n,), 0, g.shape_log.shape[0])
    tau = tau_max * jax.random.uniform(k2, (n,))
    coef = tau[:, None] * jax.random.normal(k3, (n, G.BROAD_DEG))
    lam = np.broadcast_to(lam_grid, (n, lam_grid.size))
    return np.log(np.asarray(G.noise_shape(g, j, lam))) + np.asarray(G.broad_tilt(coef, lam))


x = np.log(lam_grid)
pr = real["wasp39b 0"]
pr_ln = np.log(pr[2] * np.sqrt(pr[1] / G.WIDTH_REF))
pr_ln = pr_ln - np.interp(np.log(G.LAM_REF), np.log(pr[0]), pr_ln)
print(f"{'tau_max':>7s} {'slopes inside':>13s} {'PRISM bins in band':>18s}  {'5-95 % ratio S(7 um)':>22s}  per-window slope 5/95 %")
for tau_max in (0.0, 1.0, 1.5, 2.0, 3.0):
    ls = shapes(tau_max)
    inside, txt = 0, []
    for name, (lam, dl, sig) in real.items():
        win = (x >= np.log(lam.min())) & (x <= np.log(lam.max()))
        sl_real = np.polyfit(np.log(lam), np.log(sig * np.sqrt(dl / G.WIDTH_REF)), 1)[0]
        sl = np.polyfit(x[win], ls[:, win].T, 1)[0]
        q = np.percentile(sl, [5, 95])
        inside += q[0] <= sl_real <= q[1]
        txt.append(f"{name.split()[-1][:10]} {sl_real:+.1f} in [{q[0]:+.1f},{q[1]:+.1f}]")
    band = np.percentile(ls, [5, 95], axis=0)
    xi = np.log(pr[0])
    cov = np.mean((pr_ln >= np.interp(xi, x, band[0])) & (pr_ln <= np.interp(xi, x, band[1])))
    i7 = np.argmin(abs(lam_grid - 7.0))
    r7 = np.exp(np.percentile(ls[:, i7], [5, 95]))
    print(f"{tau_max:7.1f} {inside:6d} / {len(real)} {cov:18.2f}  {r7[0]:9.2f} - {r7[1]:9.1f}   " + "; ".join(txt))
