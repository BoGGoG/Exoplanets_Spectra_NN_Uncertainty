"""Side-by-side spectra PLATON / ABC. Planets are chosen by rule (rank of the rms difference), not by hand. Writes out/figures/*.png."""
import sys; from pathlib import Path; import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import score as C
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
OUT = Path(__file__).parent / "out" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
BLUE, INK, MUTED, GRID = "#257de0", "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "text.color": INK})
c = C.load(); ok = np.isfinite(c["platon"]).all(1); c = {k: (v[ok] if v.shape[:1] == ok.shape else v) for k, v in c.items()}
n, abc, p, th, lam = c["noise"], c["abc"], c["platon"], c["theta"], c["lam"]; r = C.rms_sigma(p, abc, n); d = C.shape(p, abc, n) / n


def xaxis(ax):
    ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator([.5, .7, 1, 1.5, 2, 3, 4, 5, 7])); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)


def sheet(name, title, picks):
    fig = plt.figure(figsize=(16, 4.3 * ((len(picks) + 2) // 3) + .7), layout="constrained"); fig.suptitle(title, fontsize=13, x=.01, ha="left")
    for sf, (lab, i) in zip(fig.subfigures((len(picks) + 2) // 3, 3).ravel(), picks):
        a, b = sf.subplots(2, 1, sharex=True, height_ratios=[3, 1.2])
        a.errorbar(lam, 1e6 * abc[i], 1e6 * n[i], fmt="o", ms=4, color=INK, elinewidth=1, label="ABC (TauREx) ± noise")
        a.plot(lam, 1e6 * p[i], "-", color=BLUE, lw=2, label="PLATON"); a.set_ylabel("transit depth (ppm)"); a.legend(frameon=False, fontsize=8)
        x = "  ".join(f"{g} {v:.1f}" for g, v in zip(C.GASES, th[i, 1:]))
        a.set_title(f"{lab}: typical difference {r[i]:.2f} σ, T = {th[i, 0]:.0f} K\nlog X:  {x}", fontsize=9, loc="left")
        b.axhspan(-1, 1, color=GRID, alpha=.6, lw=0); b.axhline(0, color=MUTED, lw=.8); b.plot(lam, d[i], "o-", ms=3, lw=1, color=BLUE)
        m = max(3, 1.1 * abs(d[i]).max()); b.set_ylim(-m, m); b.set_ylabel("difference (σ)"); b.set_xlabel("wavelength (µm)"); xaxis(a); xaxis(b); a.tick_params(labelbottom=False)
    fig.savefig(OUT / f"{name}.png", dpi=110); plt.close(fig)


o = np.argsort(r); at = lambda s: s[np.argsort(r[s])][len(s) // 2]  # noqa: E731  (median-rms planet of a set)
sheet("1_best_to_worst", "From best to worst agreement", [(l, o[int(q * (len(o) - 1))]) for l, q in
      (("best", 0), ("better than 75 %", .25), ("median planet", .5), ("worse than 75 %", .75), ("worse than 95 %", .95), ("worst of all", 1))])
q = np.quantile(th[:, 0], np.linspace(0, 1, 7))
sheet("2_cold_to_hot", "From cold to hot (the median planet of each temperature group)", [(f"{a:.0f}–{b:.0f} K", at(np.where((th[:, 0] >= a) & (th[:, 0] <= b))[0])) for a, b in zip(q[:-1], q[1:])])
gs = []
for g in C.GASES:  # each planet only once
    top = np.argsort(-C.rms_sigma(c[f"no_{g}"], p, n))[:30]; gs.append((f"{g} strong", at(np.setdiff1d(top, [i for _, i in gs]))))
sheet("3_each_gas", "One planet per gas (the median planet of the 30 where that gas matters most)", gs)
fig, ax = plt.subplots(figsize=(11, 4.2), layout="constrained"); lo, me, hi = np.quantile(d, [.05, .5, .95], axis=0)
ax.axhline(0, color=MUTED, lw=.8); ax.fill_between(lam, lo, hi, color=BLUE, alpha=.18, lw=0, label="90 % of the planets"); ax.plot(lam, me, "o-", ms=4, lw=2, color=BLUE, label="median planet")
ax.annotate("CH4", (lam[2], lo[2]), xytext=(8, 0), textcoords="offset points"); k = np.argmin(abs(lam - 4.31)); ax.annotate("CO2", (lam[k], lo[k]), xytext=(8, -4), textcoords="offset points")
xaxis(ax); ax.set_xlabel("wavelength (µm)"); ax.set_ylabel("PLATON − ABC (σ)"); ax.legend(frameon=False); ax.set_title(f"Where PLATON and ABC differ ({len(p)} planets)", loc="left"); fig.savefig(OUT / "4_where.png", dpi=110)
good = r <= .5; print("rms <= 0.5:", good.mean().round(3), "| > 1.5:", (r > 1.5).mean().round(3), [(l, int(c['idx'][i]), r[i].round(2)) for l, i in gs])
