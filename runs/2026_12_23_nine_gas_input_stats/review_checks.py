"""Slice 019, plan review (2026-12-23): checks with the decided noise recipe on validation planets. CPU, < 1 min.
1. how informative are the training spectra, 2. how often is the mean depth <= 0, input constants, 3. are combined instruments in the training layouts,
4. coverage a perfect Gaussian head would have, from the 018 retrievals.   JAX_PLATFORMS=cpu PYTHONPATH=. $JPY <this file>"""
import json
from pathlib import Path

import numpy as np

from source_jax.binning import instruments
from source_jax.platon_sim import generate, loader, testsets

RUNS = Path(__file__).resolve().parents[1]
d, meta = generate.load(RUNS / "2026_12_21_nine_gas_database/out/val", unpack=False)
edges, N, rng = np.array(meta["edges_um"]), 10000, np.random.default_rng(1)
lay = testsets.random_layouts(N, seed=77019)
sn, c, s, tilted, L = np.zeros(N), np.zeros(N), np.zeros(N), rng.random(N) < 0.5, 10 ** rng.uniform(np.log10(5), np.log10(500), N)
emin = np.zeros(N)
for i, (a, b) in enumerate(lay):
    ia, ib = loader.snap(edges, a, b)
    lo, hi = edges[ia], edges[ib]
    y = loader.bin_cpu(d["depth"], d["offset"], d["step"], np.array([i]), edges, ia[None], ib[None], np.array([len(ia)]))[0].astype(float)
    w, sg = np.log(hi / lo), testsets.sigma(lo, hi, L[i])
    if tilted[i]:
        u = 2 * np.log((lo + hi) / 2 / 0.2) / np.log(29.01 / 0.2) - 1
        g = np.polynomial.legendre.legvander(u, 4)[:, 1:] @ (rng.uniform(0, 1) * rng.standard_normal(4))
        g = np.clip(g - (w * g).sum() / w.sum(), -np.log(10), np.log(10))
        sg = sg * np.exp(g) * 10 ** (10 ** rng.uniform(np.log10(0.02), np.log10(0.15)) * rng.standard_normal(len(w)))
    p = sg ** -2
    sn[i] = np.sqrt((p * (y - (p * y).sum() / p.sum()) ** 2).sum())
    yn = y + sg * rng.standard_normal(len(y))
    c[i] = (w * yn).sum() / w.sum()
    s[i] = np.sqrt((w * (yn / c[i] - 1) ** 2).sum() / w.sum() + 1e-6)
    emin[i] = (sg / (c[i] * s[i])).min()
print("1. share of training-like spectra with feature S/N <1, <3, <10, >1000:", *(f"{(sn < t).mean():.3f}" for t in (1, 3, 10)), f"{(sn > 1000).mean():.3f}")
ok = c > 0
print(f"2. mean depth <= 0: {(~ok).sum()} of {N}; ln c {np.log(c[ok]).mean():.2f} +- {np.log(c[ok]).std():.2f}; ln s {np.log(s[ok]).mean():.2f} +- {np.log(s[ok]).std():.2f}, max {np.log(s[ok]).max():.1f}; "
      f"smallest e: 0.1 % quantile {np.quantile(emin[ok], 0.001):.1e}")
print("3. instruments drawn one at a time:", instruments.NAMES)
for name, names in testsets.instrument_sets().items():
    if len(names) > 1:
        lo, hi = testsets.instrument_bins(names)
        R = (lo + hi) / 2 / (hi - lo)
        print(f"   {name}: {len(lo)} bins, R {R.min():.0f}-{R.max():.0f}, overlapping neighbours {(lo[1:] < hi[:-1] - 1e-9).sum()}")
r = np.concatenate([[(((b - a)[1:] / (a + b)[1:]) / ((b - a)[:-1] / (a + b)[:-1]))] for a, b in lay[:0]] or [[0]])
ov = np.mean([(a[1:] < b[:-1] - 1e-9).any() for a, b in lay if len(a) > 1])
print(f"   random training layouts with overlapping bins: {ov:.4f}")
print("4. coverage of the truth, T and nine gases, 100 planets each; sd of one entry about +-0.05")
low, high = np.array([300.0, *[-9.0] * 9]), np.array([3000.0, *[-3.0] * 9])
for name in ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs"):
    q, z, rel = [], [], []
    for i in range(100):
        f = np.load(RUNS / f"2026_12_22_nine_gas_retrievals/out/{name}/planet{i}_live250_seed0.npz")
        x, w = (f["samples"][:, :10] - low) / (high - low), f["weights"]
        m = w @ x; sd = np.sqrt(w @ (x - m) ** 2)
        q.append(f["quantile_of_truth"][:10]); z.append(((f["truth"][:10] - low) / (high - low) - m) / sd); rel.append(sd * np.sqrt(12))
    q, z, rel = map(np.array, (q, z, rel))
    for lab, sel in (("undetected (posterior sd > 0.8 prior sd)", rel > 0.8), ("detected (sd < 0.3 prior sd)", rel < 0.3), ("all", rel > 0)):
        print(f"   {name:17s} {lab:42s} n {sel.sum():4d}  68 / 90 %: retrieval {(abs(q[sel] - .5) < .34).mean():.2f} / {(abs(q[sel] - .5) < .45).mean():.2f}   best Gaussian {(abs(z[sel]) < 1).mean():.2f} / {(abs(z[sel]) < 1.645).mean():.2f}")
print("5. head floor: smallest diagonal of the Cholesky factor of the retrieval covariance (T, gases; in prior sd), 30 ppm; NLL lost if the diagonal cannot go below the floor")
for name in ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs"):
    dg = []
    for i in range(100):
        f = np.load(RUNS / f"2026_12_22_nine_gas_retrievals/out/{name}/planet{i}_live250_seed0.npz")
        x, w = (f["samples"][:, :10] - low) / (high - low) * np.sqrt(12), f["weights"]
        x = x - w @ x
        dg.append(np.diag(np.linalg.cholesky((x * w[:, None]).T @ x)))
    dg = np.array(dg)
    out = []
    for fl in (0.01, 0.003, 0.001):
        q = np.minimum(dg / fl, 1)
        loss = (-np.log(q) + 0.5 * (q ** 2 - 1)).sum(1)          # KL of the same Gaussian with the diagonal raised to the floor
        out.append(f"{fl}: {(dg.min(1) < fl).mean():.0%} of planets, mean loss {loss.mean():.2f} nats, max {loss.max():.1f}")
    print(f"   {name:17s} smallest {dg.min():.1e};  " + ";  ".join(out))
