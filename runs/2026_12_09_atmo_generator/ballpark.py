"""Slice 011, step 2: ballpark check of the generator against our 105,887 (ABC) spectra on the Ariel-like 52 bins.

    PYTHONPATH=. JAX_PLATFORMS=cpu $JPY runs/2026_12_09_atmo_generator/ballpark.py [--n 20000] [--png out/ballpark.png]

Noise-free binned depths of n prior draws vs our noise-free data. Statistics:
- mean depth and feature size (max - min) / mean depth per spectrum (quantiles);
- shape s = (d - min) / (max - min) per spectrum; the signature of a molecule = mean s of the spectra with log X in the top fifth of its
  prior range minus mean s of the bottom fifth (per bin); for T: hottest fifth minus coolest fifth (by quantile).
Prints a compact table and writes a diagnostic figure (matplotlib, for tuning; the notebook draws its own charts).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from source_jax.atmo import generator as G

DATA = Path("data/cleaned_up_version/cache")
NAMES = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]


def generated(n: int, seed: int = 0):
    g = G.make()
    lo, hi = G.ariel_layout()
    LO = jnp.asarray(np.tile(lo, (n, 1)), jnp.float32)
    HI = jnp.asarray(np.tile(hi, (n, 1)), jnp.float32)
    out = G.simulate(jax.random.PRNGKey(seed), g, LO, HI, jnp.ones_like(LO, bool))
    return np.asarray(out["mu"], np.float64), np.asarray(out["theta"], np.float64)


def data():
    return np.load(DATA / "spectra.npy"), np.load(DATA / "labels.npy")


def stats(d, th):
    mean = d.mean(1)
    amp = d.max(1) - d.min(1)
    s = (d - d.min(1, keepdims=True)) / amp[:, None]
    sig = {}
    for j, name in enumerate(NAMES):
        x = th[:, j]
        if j == 0:
            a, b = np.quantile(x, [0.2, 0.8])
        else:
            lo, hi = G.LOGX_RANGES[j - 1]
            a, b = lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo)
        sig[name] = s[x >= b].mean(0) - s[x <= a].mean(0)
    return dict(mean=mean, rel=amp / mean, s=s, sig=sig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--png", default="runs/2026_12_09_atmo_generator/out/ballpark.png")
    a = ap.parse_args(argv)
    lo, hi = G.ariel_layout()
    lam = 0.5 * (lo + hi)
    dg, tg = generated(a.n)
    dd, td = data()
    sg, sd = stats(dg, tg), stats(dd, td)
    q = [5, 25, 50, 75, 95]
    fmt = lambda v: " ".join(f"{x:9.3g}" for x in np.percentile(v, q))  # noqa: E731
    print(f"{'':18s} {'p5':>9s} {'p25':>9s} {'p50':>9s} {'p75':>9s} {'p95':>9s}")
    for k, lab in (("mean", "mean depth"), ("rel", "feature / depth")):
        print(f"{lab + ' gen':18s} {fmt(sg[k])}\n{lab + ' data':18s} {fmt(sd[k])}")
    print("\nsignature (top fifth - bottom fifth of mean shape s): largest bins, gen vs data")
    for name in NAMES:
        g_, d_ = sg["sig"][name], sd["sig"][name]
        ig, idd = np.argsort(-g_)[:3], np.argsort(-d_)[:3]
        corr = np.corrcoef(g_, d_)[0, 1]
        print(f"{name:4s} gen max {g_.max():5.2f} at {np.round(lam[ig], 2)}   data max {d_.max():5.2f} at {np.round(lam[idd], 2)}   corr {corr:5.2f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 3, figsize=(15, 11))
    ax = ax.ravel()
    bins = np.logspace(-5, -0.5, 60)
    ax[0].hist(sd["mean"], bins, density=True, histtype="step", label="data", color="k")
    ax[0].hist(sg["mean"], bins, density=True, histtype="step", label="gen", color="C1")
    ax[0].set_xscale("log"); ax[0].set_title("mean depth"); ax[0].legend()
    bins = np.logspace(-3, 1, 60)
    ax[1].hist(sd["rel"], bins, density=True, histtype="step", color="k")
    ax[1].hist(sg["rel"], bins, density=True, histtype="step", color="C1")
    ax[1].set_xscale("log"); ax[1].set_title("feature size / mean depth")
    ax[2].fill_between(lam, *np.percentile(sd["s"], [25, 75], axis=0), color="k", alpha=0.2)
    ax[2].plot(lam, np.median(sd["s"], 0), "k", label="data")
    ax[2].fill_between(lam, *np.percentile(sg["s"], [25, 75], axis=0), color="C1", alpha=0.2)
    ax[2].plot(lam, np.median(sg["s"], 0), "C1", label="gen")
    ax[2].set_xscale("log"); ax[2].set_title("shape s, median and 25-75 %")
    for i, name in enumerate(NAMES):
        ax[3 + i].plot(lam, sd["sig"][name], "k.-", label="data")
        ax[3 + i].plot(lam, sg["sig"][name], ".-", color="C1", label="gen")
        ax[3 + i].axhline(0, color="0.7", lw=0.8)
        ax[3 + i].set_xscale("log"); ax[3 + i].set_title(f"signature {name} (high - low)")
    for x in ax[2:]:
        x.set_xticks([0.5, 1, 2, 3, 4, 5, 7]); x.set_xticklabels(["0.5", "1", "2", "3", "4", "5", "7"])
    fig.tight_layout()
    Path(a.png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.png, dpi=70)
    print("wrote", a.png)


if __name__ == "__main__":
    main()
