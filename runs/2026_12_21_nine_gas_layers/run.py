"""Slice 018: the supervisor's check of the top pressure. 10 bar to 1e-6 bar with 100 layers, to 1e-9 bar with 100 and with 143 layers (143 = the layer
thickness of the first case, 0.07 dex), plus 1e-6 bar with 143 layers and 1e-9 bar with 286 layers as controls. GPU, < 1 min.
Planets: the 150 of notebooks/slice_018_top_pressure.py (seed 1), and its three examples. Ariel bins, assumed noise 30 ppm per bin of R = 100."""
import json, sys, tomllib
from dataclasses import replace
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from source_jax.binning import instruments as I
from source_jax.binning.layouts import log_edges
from source_jax.platon_sim import forward as F, generate as G, store
OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
CASES = {"1e-6 bar, 100": (1e-1, 100), "1e-9 bar, 100": (1e-4, 100), "1e-9 bar, 143": (1e-4, 143), "1e-6 bar, 143": (1e-1, 143), "1e-9 bar, 286": (1e-4, 286)}
cfg = G.Config(**tomllib.loads((ROOT / "runs/2026_12_21_nine_gas_database/config.toml").read_text()))
N = 150; rng = np.random.default_rng(1)
T, rp, mp, rs = rng.uniform([300, 0.1, 0.01, 0.5], [3000, 2, 5, 2], (N, 4)).T; logx = rng.uniform(-9, -3, (N, 9))
calc = F.range_calculator(0.45, 8.0, tuple(cfg.log_x), ref_pressure=cfg.p_bottom)
spec, ok = {}, np.ones(N, bool)
for c, (top, n) in CASES.items():
    m = F.unbinned(F.make(calc=calc, atm=replace(cfg, p_top=top, n_layers=n).atmosphere()), calc)
    o = [F.depths(m, T[s], logx[s], rp[s], mp[s], rs[s], cfg.t_star) for s in np.array_split(np.arange(N), 6)]
    spec[c] = np.concatenate([np.asarray(a, float) for a, _ in o]) * 1e6; ok &= ~np.concatenate([np.asarray(u) for _, u in o])
edges = store.coarse_edges(m.lam, 1); lo, hi = I.layout("ariel"); s = 30 * np.sqrt((lo + hi) / 2 / (hi - lo) / 100)
B = {c: store.rebin(edges, v, lo, hi) for c, v in spec.items()}
worst = np.where(ok, np.abs((B["1e-9 bar, 143"] - B["1e-6 bar, 100"]) / s).max(1), np.nan)
order = np.where(ok)[0][np.argsort(worst[ok])]; ex = [int(order[int(q * (len(order) - 1))]) for q in (.5, .85, .95)]
PAIRS = [("1e-9 bar, 100", "1e-6 bar, 100"), ("1e-9 bar, 143", "1e-6 bar, 100"), ("1e-9 bar, 143", "1e-9 bar, 100"), ("1e-6 bar, 143", "1e-6 bar, 100"), ("1e-9 bar, 143", "1e-9 bar, 286")]
print(ok.sum(), "of", N, "planets accepted in all cases; examples", ex)
res = dict(accepted=int(ok.sum()), examples=[dict(index=i, T=T[i], rp=rp[i], mp=mp[i], rs=rs[i]) for i in ex], pairs={})
print("Ariel bins: difference a - b; per example mean / largest |.| (ppm), largest (sigma) || all: largest |ppm| median, 95 % ; planets > 1 sigma in a bin")
for a, b in PAIRS:
    d = B[a] - B[b]; mx = np.abs(d).max(1)[ok]; z = np.abs(d / s).max(1)[ok]
    e = [(d[i].mean(), np.abs(d[i]).max(), np.abs(d[i] / s).max()) for i in ex]
    # the same after removing the best constant offset (a constant is absorbed by the planet radius)
    d0 = d - (d / s**2).sum(1, keepdims=True) / (1 / s**2).sum(); z0 = np.abs(d0 / s).max(1)[ok]
    res["pairs"][f"{a} - {b}"] = dict(examples=e, max_ppm=[*np.quantile(mx, [.5, .95])], over_1sigma=float((z > 1).mean()), over_1sigma_no_offset=float((z0 > 1).mean()))
    print(f"{a} - {b}: " + " ; ".join(f"{u:.2f}/{v:.2f} ppm {w:.2f}s" for u, v, w in e) + f" || {np.median(mx):.2f}, {np.quantile(mx, .95):.1f} ppm; {(z > 1).mean():.0%}, offset removed {(z0 > 1).mean():.0%}")
# independent estimate for the examples: optical depth along the limb at 1e-6 bar, tau = k sqrt(2 pi R H), from the opacity files alone (they store k = sigma n at unit abundance)
import platon; data = Path(platon.__file__).parent / "data"
Tg, Pg, lam = (np.load(data / f"{k}.npy") for k in ("temperatures", "pressures", "wavelengths")); w = (lam > .5e-6) & (lam < 7.8e-6); kB = 1.380649e-23
for i, e in zip(ex, res["examples"]):
    mu = 2.3 * 1.66054e-27; g = 6.674e-11 * mp[i] * 1.898e27 / (rp[i] * 7.1492e7) ** 2; H = kB * T[i] / mu / g
    it, ip = np.abs(Tg - T[i]).argmin(), int(np.where(np.isclose(Pg, .1))[0][0])
    sig = sum(10 ** logx[i, k] * np.load(data / f"Absorption/absorb_coeffs_{n}.npy", mmap_mode="r")[it, ip][w] for k, n in enumerate(cfg.log_x))
    tau = sig * np.sqrt(2 * np.pi * rp[i] * 7.1492e7 * H)
    e.update(H_km=H / 1e3, H_ppm=2e6 * rp[i] * 7.1492e7 * H / (rs[i] * 6.957e8) ** 2, tau_max=tau.max(), share_tau_over_1=float((tau > 1).mean()), share_tau_over_01=float((tau > .1).mean()))
    print("example", {k: float(f"{v:.3g}") for k, v in e.items()}, "logx", dict(zip(cfg.log_x, logx[i].round(1))))
(OUT / "result.json").write_text(json.dumps(res, indent=1, default=float))

COL = {"1e-6 bar, 100": "#f47230", "1e-9 bar, 100": "#257de0", "1e-9 bar, 143": "#191919"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "grid.color": "#e7e7e7"})
fe = log_edges(.51, 7.8, 200); x = np.sqrt(fe[1:] * fe[:-1]); fine = {c: store.rebin(edges, spec[c][ex], fe[:-1], fe[1:]) for c in COL}; c0 = (lo + hi) / 2
fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True, layout="constrained", width_ratios=[1.4, 1])
for j, (row, i, q) in enumerate(zip(axes, ex, (50, 85, 95))):
    for c, ls, lw in (("1e-6 bar, 100", "-", 1.5), ("1e-9 bar, 100", "-", 2.6), ("1e-9 bar, 143", "--", 1)):
        row[0].plot(x, fine[c][j], color=COL[c], ls=ls, lw=lw, label=f"top {c} layers")
    row[0].set_title(f"{T[i]:.0f} K, {rp[i]:.2f} R_J, {mp[i]:.2f} M_J, star {rs[i]:.2f} R_sun  (effect larger than for {q} % of the planets)", loc="left", fontsize=9); row[0].set_ylabel("transit depth (ppm), R = 200")
    row[1].fill_between(c0, -s, s, color="#dddddd", lw=0, label="assumed noise ±1σ")
    row[1].plot(c0, (B["1e-9 bar, 143"] - B["1e-6 bar, 100"])[i], "o", ms=5, color="#f47230", label="top: 1e-9 (143) − 1e-6 bar (100), equal layer thickness")
    row[1].plot(c0, (B["1e-9 bar, 143"] - B["1e-9 bar, 100"])[i], "x", ms=5, color="#257de0", label="layers: 143 − 100, both 1e-9 bar"); row[1].set_ylabel("difference (ppm), Ariel bins")
    for ax in row: ax.set_xscale("log"); ax.set_xticks([.5, 1, 2, 3, 5, 7], [.5, 1, 2, 3, 5, 7]); ax.minorticks_off(); ax.grid(axis="y")
axes[0, 0].legend(fontsize=8); axes[0, 1].legend(fontsize=8)
for ax in axes[-1]: ax.set_xlabel("wavelength (µm)")
fig.savefig(OUT / "layers.png", dpi=130)
