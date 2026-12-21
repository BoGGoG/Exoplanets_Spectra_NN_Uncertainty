"""Output of his notebook (out/gaurav_nb, R = 1000) binned to the 52 ABC bins in several plausible ways; which one gives his platon7_binned_spec.npy?"""
from pathlib import Path; import numpy as np
D = Path(__file__).parent / "out"; nb = D / "gaurav_nb"; G = Path("/home/bigbogo/Documents/Projects/Exoplanets/Exoplanets_Marco/data/Gaurav")
s = np.load(nb / "platon7_spectra.npy", mmap_mode="r"); wl = np.load(nb / "platon7_wavelengths_m.npy") * 1e6; valid = np.load(nb / "platon7_valid.npy")
g = np.load(G / "platon7_binned_spec.npy"); z = np.load(D / "ours.npz"); lam, w = z["lam"], z["width"]; lo, hi = lam - w / 2, lam + w / 2
print("NaN rows: his file", np.isnan(g).any(1).sum(), " notebook invalid", (~valid).sum(), " same rows:", np.array_equal(np.isnan(g).any(1), ~valid))
print("params identical to the file he sent:", np.array_equal(np.load(nb / "platon7_params.npy"), np.load(G / "platon7_params.npy")))
rng = np.random.default_rng(0); i = np.sort(rng.choice(np.where(valid)[0], 5000, replace=False)); S, Gi = np.asarray(s[i], float), g[i]
N = int(np.ceil(np.log(10 / 0.4) / np.log(1 + 1 / 1000))) + 1; e = np.geomspace(0.4, 10, N)   # his cell edges, um
def exact(S):  # average of the piecewise-constant spectrum over [lo, hi] (our store.rebin)
    cum = np.concatenate([np.zeros((len(S), 1)), np.cumsum(S * np.diff(e), 1)], 1)
    P = lambda x: (lambda j: cum[:, j] + S[:, j] * (x - e[j]))(np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 2))  # noqa: E731
    return (P(hi) - P(lo)) / (hi - lo)
def inside(S, closed="left"):
    m = (wl[None] >= lo[:, None]) & ((wl[None] < hi[:, None]) if closed == "left" else (wl[None] <= hi[:, None]))
    return (S @ m.T) / m.sum(1)
def weighted_inside(S):  # mean weighted by cell width (dlambda)
    m = ((wl[None] >= lo[:, None]) & (wl[None] < hi[:, None])) * np.diff(e)[None]
    return (S @ m.T) / m.sum(1)
cands = {"exact average over [lo, hi]": exact(S), "mean of points in [lo, hi)": inside(S), "mean of points in [lo, hi]": inside(S, "both"),
         "dlambda-weighted mean in [lo, hi)": weighted_inside(S), "interp at bin centre": np.array([np.interp(lam, wl, x) for x in S]),
         "nearest point": S[:, np.abs(wl[:, None] - lam[None]).argmin(0)]}
for nm, B in cands.items():
    r = np.abs(B / Gi - 1); print(f"{nm:36s} median |rel| {np.median(r):.1e}  max {r.max():.1e}  exact matches {(r < 1e-6).mean():.1%}")
