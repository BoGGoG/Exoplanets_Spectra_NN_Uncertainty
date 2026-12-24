"""Slice 020, before any run: why is the network less precise than the retrieval? Reads saved predictions (predict.py, 019's dev.npz / diag_val.npz); CPU, seconds.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY <this file>

Cases of tests 1-2 as in 019's gap.py: visible retrieval planets (S/N > 10), parameters with retrieval sd < 0.3 prior sd; unit = retrieval sd. Robust sd = median |x| / 0.6745.
+- = planets (tests 1-2) or spectra (tests 3-4) redrawn 300 times."""
from pathlib import Path

import numpy as np

from source_jax.platon_sim import density

HERE = Path(__file__).resolve().parent
OUT, RUNS = HERE / "out", HERE.parent / "2026_12_23_nine_gas_training/out"
SETS, NETS = ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs"), ("gauss_n300k_s0", "gauss_n300k_s1", "gauss_n75k_s0")
CLASSES = ((10, 1000), (10, 30), (30, 100), (100, 300), (300, 1000), (1000, np.inf))
rng = np.random.default_rng(0)
rsd = lambda x: np.median(np.abs(x), 0) / 0.6745  # noqa: E731
dev = {n: np.load(RUNS / n / "dev.npz") for n in NETS}


def boot(f, groups, B=300):
    ids = np.unique(groups)
    at = {g: np.flatnonzero(groups == g) for g in ids}
    return np.std([f(np.concatenate([at[g] for g in rng.choice(ids, len(ids))])) for _ in range(B)], 0)


rows = {k: [] for k in ("planet", "sn", "set", *(f"{a}{m}" for a in ("width", "scatter", "fixed", "off") for m in range(3)))}
for j, s in enumerate(SETS):
    q, d0 = np.load(OUT / f"noise_{s}.npz"), dev[NETS[0]]
    rs, rm, z = d0[s + "_r_sd"], d0[s + "_r_mean"], d0[s + "_z"]
    i, k = np.nonzero((rs < 0.3) & d0[s + "_visible"][:, None])
    r = rs[i, k]
    rows["planet"].append(i); rows["sn"].append(d0[s + "_sn"][i]); rows["set"].append(np.full(len(i), j))
    for m, n in enumerate(NETS):
        mu = q[n + "_mu"][:, i, k]
        m0, sd0 = density.moments(dev[n][s + "_mu"], dev[n][s + "_L"])
        rows[f"width{m}"].append(sd0[i, k] / r)
        rows[f"scatter{m}"].append(mu.std(0, ddof=1) / r)                       # how much the answer moves with the noise
        rows[f"fixed{m}"].append((mu.mean(0) - z[i, k]) / r)                    # what stays wrong after averaging 24 noise draws
        rows[f"off{m}"].append((m0[i, k] - rm[i, k]) / r)                       # distance to the retrieval on its own spectrum
c = {k: np.concatenate(v) for k, v in rows.items()}

print("TEST 1. Error that moves with the noise against error that stays (300k seed 0 | seed 1 | 75k), unit: retrieval sd; a perfect posterior: scatter^2 + fixed^2 = 1")
for lo, hi in CLASSES:
    t = (c["sn"] >= lo) & (c["sn"] < hi)
    line = []
    for m in range(3):
        f = lambda a, m=m: np.array([np.median(c[f"width{m}"][t][a]), np.median(c[f"scatter{m}"][t][a]), rsd(c[f"fixed{m}"][t][a])])  # noqa: E731
        v, e = f(slice(None)), boot(f, c["planet"][t])
        line.append(f"width {v[0]:.2f} scatter {v[1]:.2f}+-{e[1]:.2f} fixed {v[2]:.2f}+-{e[2]:.2f}")
    print(f"  S/N {lo:>4}-{hi:<5} n={t.sum():4d}: " + " | ".join(line))

ret = np.concatenate([((d["r"] - d["z"]) / d["s"])[d["i"], d["k"]] for d in [dict(r=dev[NETS[0]][s + "_r_mean"], z=dev[NETS[0]][s + "_z"], s=dev[NETS[0]][s + "_r_sd"], i=i, k=k)
                       for s in SETS for i, k in [np.nonzero((dev[NETS[0]][s + "_r_sd"] < 0.3) & dev[NETS[0]][s + "_visible"][:, None])]]])
print("  the retrieval's own error on its one noise draw (a perfect one: 1):", "; ".join(f"S/N {lo}-{hi}: {rsd(ret[t]):.2f}+-{boot(lambda a: rsd(ret[t][a]), c['planet'][t]):.2f}" for lo, hi in CLASSES for t in [(c["sn"] >= lo) & (c["sn"] < hi)]))

print("\nTEST 2. Distance to the retrieval: shared by two networks, or each network's own? (robust sd of half the sum / half the difference; independent errors: equal)")
for a, b, name in ((0, 1, "300k s0, s1"), (0, 2, "300k s0, 75k s0")):
    for lo, hi in CLASSES:
        t = (c["sn"] >= lo) & (c["sn"] < hi)
        def f(x, t=t, a=a, b=b):
            p, q = c[f"off{a}"][t][x], c[f"off{b}"][t][x]
            u, v = rsd((p + q) / 2), rsd((p - q) / 2)
            shared = np.sqrt(max(u**2 - v**2, 0))
            return np.array([u, v, shared, shared**2 / (u**2 + v**2)])
        v, e = f(slice(None)), boot(f, c["planet"][t])
        print(f"  {name:16s} S/N {lo:>4}-{hi:<5}: half sum {v[0]:.2f}, half difference {v[1]:.2f}; shared error {v[2]:.2f}+-{e[2]:.2f} = {v[3]:.0%}+-{e[3]:.0%} of one network's error^2")

t0 = (c["sn"] >= 10) & (c["sn"] < 1000)
def parts(t):
    u, v = rsd((c["off0"] + c["off1"])[t] / 2), rsd((c["off0"] - c["off1"])[t] / 2)
    return max(u**2 - v**2, 0), 2 * v**2                                         # shared, own (variances)
sh, own2 = parts(t0)
print("  expected median center (S/N 10-1000) for M networks averaged:", ", ".join(f"{M}: {0.6745 * np.sqrt(sh + own2 / M):.2f}" for M in (1, 2, 5, 10, 1000)), "(019 measured: 1: 0.48, 2: 0.42)")
names = dev[NETS[0]]["names"]
par = np.concatenate([np.nonzero((dev[NETS[0]][s + "_r_sd"] < 0.3) & dev[NETS[0]][s + "_visible"][:, None])[1] for s in SETS])
for title, x, labels in (("set", c["set"], SETS), ("parameter", par, names)):
    print(f"  by {title} (S/N 10-1000): " + "; ".join(f"{n}: width {np.median(c['width0'][t]):.2f}, shared {np.sqrt(parts(t)[0]):.2f}, own {np.sqrt(parts(t)[1]):.2f} (n={t.sum()})" for j, n in enumerate(labels) for t in [t0 & (x == j)] if t.sum() > 15))

print("\nTEST 3a. Seen against unseen planets, same layouts and noise draws: mean nll by S/N of the noisy spectrum")
S = {k: np.load(OUT / f"seen_{k}.npz") for k in ("0", "100000", "val")}
print("  check, seen:val against dev.npz:", [f"{S['val'][n].mean():+.4f} / {dev[n]['val_nll'].mean():+.4f}" for n in NETS])
bins = ((0, np.inf), (0, 3), (3, 10), (10, 30), (30, 100), (100, 300), (300, 1000), (1000, np.inf))
for lo, hi in bins:
    g = {k: {n: v[n][(v["sn_noisy"] >= lo) & (v["sn_noisy"] < hi)] for n in NETS} for k, v in S.items()}
    ens = {k: (v[NETS[0]] + v[NETS[1]]) / 2 for k, v in g.items()}
    d = {k: v[NETS[2]] - ens[k] for k, v in g.items()}                          # 75k minus 300k (mean of two seeds), per spectrum: removes how hard a planet is
    mem75 = d["100000"].mean() - d["0"].mean(), np.hypot(*(d[k].std() / np.sqrt(len(d[k])) for k in ("100000", "0")))
    mem300 = d["100000"].mean() - d["val"].mean(), np.hypot(*(d[k].std() / np.sqrt(len(d[k])) for k in ("100000", "val")))
    print(f"  S/N {lo:>4}-{hi:<5} n={len(d['val']):5d}: 75k - 300k on planets 0+ {d['0'].mean():+.3f}, 100k+ {d['100000'].mean():+.3f}, val {d['val'].mean():+.3f}  ->  "
          f"cost of unseen planets: 75k {mem75[0]:+.3f}+-{mem75[1]:.3f}, 300k {mem300[0]:+.3f}+-{mem300[1]:.3f}; rest of the 75k - 300k gain {d['0'].mean():+.3f}")

print("\nTEST 3b. Validation, detected parameters: how far two 300k networks are apart, sd((mu0 - mu1) / sqrt 2) / network sd (robust), and 68 % coverage of seed 0")
v = np.load(RUNS / NETS[0] / "diag_val.npz")
m0, s0 = density.moments(dev[NETS[0]]["val_mu"], dev[NETS[0]]["val_L"])
m1, s1 = density.moments(dev[NETS[1]]["val_mu"], dev[NETS[1]]["val_L"])
z, nb = dev[NETS[0]]["val_z"], dev[NETS[0]]["val_bins"]
sig = np.sqrt((s0**2 + s1**2) / 2)
det = (sig < 0.3)
own, hit = (m0 - m1) / np.sqrt(2) / sig, np.abs(z - m0) < s0
gain = dev[NETS[2]]["val_nll"] - (dev[NETS[0]]["val_nll"] + dev[NETS[1]]["val_nll"]) / 2
for name, x, cuts in (("S/N", v["sn"], (3, 10, 30, 100, 300, 1000, np.inf)), ("bins", nb, (1, 10, 30, 100, 300, 2000)), ("bins, S/N 30-300", np.where((v["sn"] > 30) & (v["sn"] < 300), nb, -1), (1, 10, 30, 100, 300, 2000)),
                      ("span ln(max/min)", v["span"], (0, 0.5, 1, 2, 3, 6)), ("span, S/N 30-300", np.where((v["sn"] > 30) & (v["sn"] < 300), v["span"], -1), (0, 0.5, 1, 2, 3, 6))):
    print(f"  {name}: " + "; ".join(f"{a:g}-{b:g}: {rsd(own[t][det[t]]):.2f}, {hit[t][det[t]].mean():.0%}, 75k-300k {gain[t].mean():+.2f} (n={t.sum()})" for a, b in zip(cuts, cuts[1:]) for t in [(x >= a) & (x < b)] if t.sum() > 20))

print("\nTEST 4. Share of a training step by S/N (512 spectra), now and with other noise levels (S/N scales as 1 / L)")
u, lv = np.random.default_rng(1).random((2, len(v["sn"]))), v["level"]
unit = v["sn"] * lv                                                              # S/N at L = 1 ppm; the level is in ppm
now = np.exp(np.log(5) + u[0] * np.log(100))
low = np.exp(np.log(5) + u[0] * np.log(10))
for name, L in (("as drawn in validation", lv), ("L 5-500", now), ("A: half from 5-50", np.where(u[1] < 0.5, low, now)), ("all from 5-50", low)):
    sn = unit / L
    print(f"  {name:24s} " + "  ".join(f"{a:g}-{b:g}: {((sn >= a) & (sn < b)).mean():.1%}" for a, b in ((0, 3), (3, 10), (10, 30), (30, 100), (100, 300), (300, 1000), (1000, np.inf))))
print("  level of the validation spectra, quantiles 5 / 50 / 95 %:", np.quantile(lv, (0.05, 0.5, 0.95)))
