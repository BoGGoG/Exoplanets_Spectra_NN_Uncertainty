"""Slice 019: scales of the Set Transformer's inputs on PLATON validation spectra with random layouts, and the length of the layouts. CPU only.
Normalization of slice 012: c = width-weighted mean depth, s = weighted sd of y / c - 1 (floor 1e-3), sigma / (c s). Noise: test-set rule, L log-uniform 10-100 ppm.
Two candidates for the floor are looked at: today's 1e-3 (relative to c) and the noise itself."""
import json
from pathlib import Path

import numpy as np

from source_jax.platon_sim import generate, loader, testsets

HERE = Path(__file__).parent
d, meta = generate.load(HERE.parent / "2026_12_21_nine_gas_database/out/val", unpack=False)
print({k: getattr(v, "shape", None) for k, v in d.items()})
edges = np.array(meta["edges_um"])
N = 8000
rng = np.random.default_rng(1)
lay = testsets.random_layouts(N, seed=77019)
n = np.array([len(a) for a, _ in lay])
print("bins per layout: quantiles 5 25 50 75 90 95 99 100 %:", np.quantile(n, [.05, .25, .5, .75, .9, .95, .99, 1]).astype(int).tolist())
for m in (128, 256, 512, 1024):
    print(f"  > {m} bins: {(n > m).mean():.3f} of the layouts, {(n[n > m].astype(float)**2).sum() / (n.astype(float)**2).sum():.3f} of the n^2 cost")
print("  <= 3 bins:", (n <= 3).mean())
npad = n.max()
ia, ib = np.zeros((N, npad), np.int32), np.ones((N, npad), np.int32)
for i, (lo, hi) in enumerate(lay):
    a, b = loader.snap(edges, lo, hi)
    ia[i, :len(a)], ib[i, :len(a)] = a, b
pk = next(k for k in d if d[k].dtype == np.uint16)
y = loader.bin_cpu(d[pk], d["offset"], d["step"], np.arange(N), edges, ia, ib, n).astype(float)
M = np.arange(npad)[None] < n[:, None]
lo, hi = edges[ia], edges[ib]
L = 10 ** rng.uniform(1, 2, N)
sig = testsets.sigma(lo, hi, 1.0) * L[:, None]
yn = y + sig * rng.standard_normal(y.shape)
w = np.where(M, np.log(hi / lo), 0)
def ms(v):
    c = (w * v).sum(1) / w.sum(1)
    r = np.where(M, v / c[:, None] - 1, 0)
    return c, np.sqrt((w * r * r).sum(1) / w.sum(1))
q = [0, .01, .05, .25, .5, .75, .95, .99, 1]
def show(name, v): print(f"{name:34s} mean {v.mean():8.3f} sd {v.std():7.3f}  q", np.round(np.quantile(v, q), 3).tolist())
print("quantiles", q)
c, s0 = ms(yn); cc, sc = ms(y)
print("noisy mean depth <= 0:", (c <= 0).sum())
ok = c > 0
s = np.sqrt(s0**2 + 1e-6)
show("ln c", np.log(c[ok])); show("ln s (floor 1e-3)", np.log(s[ok])); show("ln s noise-free, no floor", np.log(np.maximum(sc, 1e-9)))
r = ((yn / c[:, None] - 1) / s[:, None])[M & ok[:, None]]
show("(y/c-1)/s", r)
sn = (sig / (c * s)[:, None])[M & ok[:, None]]
show("ln sigma/(c s)", np.log(sn))
show("ln R_bin", np.log(((lo + hi) / 2 / (hi - lo))[M]))
show("ln n_bins", np.log(n))
wt = np.where(M, sig**-2.0, 0); mu = (wt * y).sum(1) / wt.sum(1)
chi = np.sqrt((wt * (y - mu[:, None])**2).sum(1))
show("feature S/N (offset removed)", chi)
for t in (1, 3, 10): print(f"  S/N < {t}: {(chi < t).mean():.3f}")
