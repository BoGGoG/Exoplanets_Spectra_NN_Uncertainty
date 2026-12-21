"""Scores of compare.npz by the reading rules of docs/slices/017-platon.md (numpy only)."""
from pathlib import Path
import numpy as np
GASES = ("H2O", "CO2", "CH4", "CO", "NH3")


def load(path=Path(__file__).parent / "out" / "compare.npz"):
    return dict(np.load(path))


def wmean(x, n):
    return (x / n**2).sum(1, keepdims=True) / (1 / n**2).sum(1, keepdims=True)


def shape(a, b, n):                      # a - b without its constant offset
    return a - b - wmean(a - b, n)


def rms_sigma(a, b, n):
    return np.sqrt((shape(a, b, n) ** 2 / n**2).mean(1))


def slope(a, b, n):
    x, y = b - wmean(b, n), a - wmean(a, n)
    return (x * y / n**2).sum(1) / (x * x / n**2).sum(1)


def depth_of_one_h(c):                   # 2 R_p H / R_star^2
    x = 10.0 ** c["theta"][:, 1:]; h2 = (1 - x.sum(1)) / 1.17
    mu = h2 * (2.0158 + 0.17 * 4.0026) + x @ np.array([18.0152, 44.01, 16.0423, 28.01, 17.031])
    r = c["rp"] * 7.1492e7; g = 6.674e-11 * c["mp"] * 1.89813e27 / r**2
    return 2 * r * 1.380649e-23 * c["theta"][:, 0] / (mu * 1.66053907e-27 * g) / (c["rs"] * 6.957e8) ** 2


if __name__ == "__main__":
    c = load(); ok = np.isfinite(c["platon"]).all(1); c = {k: (v[ok] if v.shape[:1] == ok.shape else v) for k, v in c.items()}
    n, abc, p, dh = c["noise"], c["abc"], c["platon"], depth_of_one_h(c)
    mat = np.stack([rms_sigma(c[f"no_{g}"], p, n) > 1 for g in GASES], 1)
    print("planets", len(p), "| gas matters in", dict(zip(GASES, mat.sum(0).tolist())))
    for k in ["platon", "star_weighted", "ref_1bar", "no_He", "T_1.05"] + [f"no_{g}" for g in GASES]:
        m = np.isfinite(c[k]).all(1); r = np.where(m, rms_sigma(c[k], abc, n), np.nan)
        print(f"{k:14s} rms/sigma {np.nanmedian(r):5.2f} (5-95% {np.nanquantile(r, .05):.2f}-{np.nanquantile(r, .95):.2f}) slope {np.nanmedian(slope(c[k], abc, n)):.3f} "
              f"offset/H {np.nanmedian(wmean(c[k] - abc, n)[:, 0] / dh):+.2f} | per gas", np.round([np.nanmedian(r[mat[:, j]]) for j in range(5)], 2))
    r = rms_sigma(p, abc, n); t = c["theta"][:, 0]; q = np.quantile(t, np.linspace(0, 1, 6))
    for a, b in zip(q[:-1], q[1:]):
        m = (t >= a) & (t <= b); print(f"T {a:5.0f}-{b:5.0f}: rms/sigma {np.median(r[m]):.2f} slope {np.median(slope(p, abc, n)[m]):.3f} offset/H {np.median((wmean(p - abc, n)[:, 0] / dh)[m]):+.2f}")
    d = shape(p, abc, n) / n
    print("median shape difference per bin (sigma):"); print(" ".join(f"{l:.2f}:{x:+.2f}" for l, x in zip(c["lam"], np.median(d, 0))))
    print("median |diff| per bin (sigma):"); print(" ".join(f"{l:.2f}:{x:.2f}" for l, x in zip(c["lam"], np.median(abs(d), 0))))
