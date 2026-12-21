"""Which 52-bin edges did he use? Average of his R = 1000 notebook output over candidate edges, against his platon7_binned_spec.npy."""
from pathlib import Path; import numpy as np
D = Path(__file__).parent / "out"; nb = D / "gaurav_nb"; G = Path("/home/bigbogo/Documents/Projects/Exoplanets/Exoplanets_Marco/data/Gaurav")
g = np.load(G / "platon7_binned_spec.npy"); valid = np.load(nb / "platon7_valid.npy")
s = np.load(nb / "platon7_spectra.npy", mmap_mode="r"); wl = np.load(nb / "platon7_wavelengths_m.npy") * 1e6
z = np.load(D / "ours.npz"); lam, w = z["lam"], z["width"]
e = np.geomspace(0.4, 10, int(np.ceil(np.log(25) / np.log(1.001))) + 1)
i = np.where(valid)[0][::10]; S = np.asarray(s[i], float); Gi = g[i]
def exact(lo, hi):
    cum = np.concatenate([np.zeros((len(S), 1)), np.cumsum(S * np.diff(e), 1)], 1)
    P = lambda x: (lambda j: cum[:, j] + S[:, j] * (x - e[j]))(np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 2))  # noqa: E731
    return (P(hi) - P(lo)) / (hi - lo)
def points(lo, hi):
    m = (wl[None] >= lo[:, None]) & (wl[None] < hi[:, None]); return (S @ m.T) / np.maximum(m.sum(1), 1)
def mids(kind):
    c = np.sqrt(lam[1:] * lam[:-1]) if kind == "geo" else (lam[1:] + lam[:-1]) / 2
    ed = np.concatenate([[lam[0] - (c[0] - lam[0])], c, [lam[-1] + (lam[-1] - c[-1])]]); return ed[:-1], ed[1:]
cands = {"ABC centre +- width/2": (lam - w / 2, lam + w / 2), "arith. midpoints of centres": mids("ari"), "geom. midpoints of centres": mids("geo")}
for nm, (lo, hi) in cands.items():
    for fn in (exact, points):
        r = np.abs(fn(lo, hi) / Gi - 1); pb = np.median(r, 0)
        print(f"{nm:30s} {fn.__name__:6s}  median {np.median(r):.1e}  99 % {np.quantile(r, .99):.1e}  max {r.max():.1e}  worst bin {pb.argmax()} ({pb.max():.1e})")
