"""Slice 018, step 5: checks of the pilot (CPU, seconds). Writes out/check_pilot.txt and out/examples.png."""
from pathlib import Path
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kstest
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from source_jax.binning import instruments as I
from source_jax.platon_sim import generate as G, store
d, meta = G.load(HERE / "out/data", unpack=False); cfg = G.Config(**meta["config"]); e = np.array(meta["edges_um"]); n = len(d["theta"]); out = []
def say(*a): out.append(" ".join(map(str, a))); print(out[-1])
depth = store.unpack(d["depth"], d["offset"], d["step"]) * 1e6
rej = sum(meta["rejected"].values()); say(f"{n} spectra, {depth.shape[1]} cells, {e[0]:.3f}-{e[-1]:.3f} um, R = {1 / np.log(e[2:] / e[1:-1]).mean():.0f}; rejected {rej} = {rej / (n + rej):.2%} of the draws; {sum(meta['seconds'].values()):.0f} s")
say(f"replaced as deeper than max_depth = {cfg.max_depth}: {sum(meta.get('too_deep', {}).values())} | largest depth kept: {depth.max() / 1e6:.3f} (fraction of the star)")
say("finite:", all(np.isfinite(d[k]).all() for k in d), "| positive:", (depth > 0).all(), "| distinct planets:", len(np.unique(d["planet"])), "| distinct spectra:", len(np.unique(d["offset"])))
say(f"rounding (half a step), ppm: median {np.median(d['step']) * 5e5:.4f}, max {d['step'].max() * 5e5:.3f}")
cols = {k: d["theta"][:, i] for i, k in enumerate(meta["param_names"])} | {k: d[k] for k in ("rp", "mp", "rs")}
lim = {"T": cfg.planet_ranges["T"], **{f"log_{g}": r for g, r in cfg.log_x.items()}, **{k: cfg.planet_ranges[k] for k in ("rp", "mp", "rs")}}
say("parameter: min, mean, max | allowed | p-value against uniform (T, rp, mp: small is expected, unbound planets are removed)")
for k, v in cols.items():
    lo, hi = lim[k]; assert lo <= v.min() and v.max() <= hi, k
    say(f"{k:9s} {v.min():8.3f} {v.mean():8.3f} {v.max():8.3f} | {lo:g} {hi:g} | {kstest(v, 'uniform', args=(lo, hi - lo)).pvalue:.3f}")
c = np.abs(np.corrcoef(np.array(list(cols.values()))) - np.eye(len(cols))); i, j = np.unravel_index(c.argmax(), c.shape); names = list(cols); say(f"largest correlation: {c.max():.3f} ({names[i]}, {names[j]}); expected by chance about {3 / np.sqrt(n):.3f}")
b0, b1 = I.layout("ariel"); y = store.rebin(e, depth, b0, b1); amp = np.ptp(y, axis=1); dens = 1.326 * d["mp"] / d["rp"] ** 3
say("mean depth, ppm, 5/50/95 %:", np.quantile(y.mean(1), [.05, .5, .95]).round(0)); say("feature size (max - min of the 52 Ariel bins), ppm, 5/25/50/75/95 %:", np.quantile(amp, [.05, .25, .5, .75, .95]).round(1))
say(f"feature size < 30 ppm: {(amp < 30).mean():.1%}; denser than 25 g/cm3: {(dens > 25).mean():.1%}, of these < 30 ppm: {(amp[dens > 25] < 30).mean():.1%}")
base = (cols["rp"] * 7.1492e7 / (cols["rs"] * 6.957e8)) ** 2 * 1e6; say("min depth / (Rp/Rs)^2, min and max over all planets:", (depth.min(1) / base).min().round(3), (depth.min(1) / base).max().round(3))
fig, ax = plt.subplots(5, 2, figsize=(14, 14), sharex=True); q = np.argsort(amp)[(np.linspace(.05, .95, 10) * n).astype(int)]; mid = np.sqrt(e[1:] * e[:-1])
for a, i in zip(ax.T.ravel(), q):
    a.plot(mid, depth[i], lw=.3, color="#9db7d5"); a.plot((b0 + b1) / 2, y[i], ".", ms=4, color="#b3341f"); a.set_xscale("log")
    top = np.argsort(-d["theta"][i, 1:])[:3]
    a.set_title(f"T {cols['T'][i]:.0f} K, Rp {d['rp'][i]:.2f}, Mp {d['mp'][i]:.2f} (Jupiter); " + ", ".join(f"{meta['param_names'][1 + t][4:]} {d['theta'][i, 1 + t]:.1f}" for t in top), fontsize=9); a.set_ylabel("depth (ppm)")
for a in ax[-1]: a.set_xlabel("wavelength (µm)"); a.set_xticks([.2, .5, 1, 2, 5, 10, 20], [".2", ".5", "1", "2", "5", "10", "20"])
fig.suptitle("Pilot: ten planets, from small to large features. Blue: stored (R = 5,000), red: Ariel bins. Titles: the three most abundant gases (log X)"); fig.tight_layout(); fig.savefig(HERE / "out/examples.png", dpi=90)
(HERE / "out/check_pilot.txt").write_text("\n".join(out) + "\n")
