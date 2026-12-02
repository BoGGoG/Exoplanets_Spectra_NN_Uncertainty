"""
Figures of docs/notes/repulsive_ensembles.tex that are not shared with the slides -> docs/notes/figures/*.png, numbers.json.
(The toy and cartoon figures intro_*.png come from docs/slides/repulsive_ensembles/make_intro_figures.py.)
Run from the repo root:
    JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python docs/notes/make_note_figures.py
"""

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import norm

from source_jax.eval.metrics import calibration_curve, combine, fit_variance_scale, reliability

OUT = Path(__file__).parent / "figures"
DROP, ND = Path("runs/2026_11_11_jax_ensemble/out"), Path("runs/2026_11_24_nodropout/out")
TORCH = Path("runs/2025_09_10/out/ensemble/ensemble_2/test_predictions/jax_repredict")
TARGETS = ["T", "H$_2$O", "CO$_2$", "CH$_4$", "CO", "NH$_3$"]
X6 = np.arange(6)
BLUE, PINK, GREEN, GRAY, ORANGE, PURPLE = "#2a6fb0", "#c2185b", "#1baf7a", "#7a7a7a", "#d9780f", "#6f42a8"
NUM = {}
plt.rcParams.update({
    "font.family": "Carlito", "font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16, "legend.fontsize": 13,
    "mathtext.fontset": "custom", "mathtext.rm": "Carlito", "mathtext.it": "Carlito:italic", "mathtext.bf": "Carlito:bold",
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 6, "ytick.major.size": 6, "legend.frameon": False, "axes.linewidth": 1.0, "lines.linewidth": 2, "savefig.dpi": 200,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def panels(*axs):
    """Panel letters (bold, above the left corner)."""
    for a, l in zip(axs, "ABCDEF"):
        a.text(0, 1.02, l, transform=a.transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")


def target_axis(ax):
    ax.set_xticks(X6, TARGETS); ax.tick_params(axis="x", top=False, bottom=False); ax.set_xlim(-0.6, 5.6)
    for k in range(5):
        ax.axvline(k + 0.5, color="0.9", lw=1, zorder=0)


def pull_zones(ax, top=1.75, x=0.02):
    """Pull width axis: 1 is right, below = error bars too wide, above = too narrow."""
    ax.axhspan(0, 1, color=BLUE, alpha=0.06, lw=0); ax.axhspan(1, top, color=PINK, alpha=0.06, lw=0); ax.axhline(1, color="k", ls="--", lw=1.2)
    ax.text(x, 0.05, "error bars too wide", color=BLUE, fontsize=13, transform=ax.get_yaxis_transform()); ax.set_ylim(0, top)
    ax.text(x, 1.13, "error bars too narrow", color=PINK, fontsize=13, transform=ax.get_yaxis_transform())


def load(d, split="test"):
    z = np.load(d / f"predictions_{split}.npz")
    return {k: z[k].astype(np.float64) for k in z.files}


rng = lambda a: [float(np.min(a)), float(np.max(a))]  # noqa: E731

# ================= illustrations =================
r = np.random.default_rng(11)

# ---- pull ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.7), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.15, 1]))
s = np.array([0.5, 0.9, 0.4, 1.1, 0.6, 0.8, 0.45, 1.0]); t = np.array([0.6, -0.8, -1.7, 0.2, 1.1, -0.3, 2.3, -0.9])
for k in range(8):
    col = "k" if abs(t[k]) <= 1 else (ORANGE if abs(t[k]) <= 2 else PINK)
    a1.errorbar(k, t[k] * s[k], yerr=s[k], fmt="o", color=col, ms=8, capsize=5, lw=1.8)
    a1.text(k, -2.5, f"{t[k]:+.1f}".replace("-", "−"), ha="center", color=col, fontsize=15)
a1.axhline(0, color=GREEN, lw=2); a1.text(7.5, 0.05, "truth", color=GREEN, ha="right", va="bottom")
a1.text(-0.5, -2.2, "pull = distance to the truth in units of the point's own error bar:", fontsize=13)
a1.set(xlim=(-0.6, 7.6), ylim=(-2.7, 1.9), ylabel=r"prediction $-$ truth", xlabel="eight different spectra", xticks=[])
b = np.linspace(-5, 5, 101); z = r.standard_normal(40000)
for f, col, lb in ((2.5, BLUE, "width 0.4:  error bars too wide"), (1, "k", "width 1:  right"), (0.5, PINK, "width 2:  error bars too narrow")):
    a2.hist(z / f, bins=b, density=True, histtype="step", color=col, lw=2)
    a2.plot([], [], color=col, label=lb)
a2.set(xlim=(-5, 5), ylim=(0, 1.45), xlabel="pull, many spectra", ylabel="density"); a2.legend(loc="upper right")
panels(a1, a2); save(fig, "check_pull")

# ---- coverage ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.7), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.15, 1]))
tt = r.permutation(norm.ppf((np.arange(40) + 0.5) / 40)); hit = np.abs(tt) <= 1
for k in range(40):
    a1.errorbar(k, tt[k], yerr=1, fmt="o", ms=4, color="k" if hit[k] else PINK, lw=1.4)
a1.axhline(0, color=GREEN, lw=2)
a1.text(0.5, 0.97, f"bars that contain the truth (black): {hit.sum()} of 40 = {100 * hit.mean():.0f} %", transform=a1.transAxes, ha="center", va="top")
a1.set(ylim=(-3.5, 4.3), xlim=(-1, 40), xlabel="40 different spectra", ylabel=r"(prediction $-$ truth) / $\sigma$", xticks=[])
NUM["cov_example"] = [int(hit.sum()), 40]
gam = np.linspace(0, 0.9995, 400)
for f, col in ((2.5, BLUE), (1, "k"), (0.5, PINK)):
    a2.plot(gam, 2 * norm.cdf(norm.ppf((1 + gam) / 2) * f) - 1, color=col)
    c_ = 2 * norm.cdf(f) - 1
    a2.plot(0.683, c_, "o", ms=9, color=col); a2.text(0.71, c_ - 0.015, f"{100 * c_:.0f} %", color=col, va="top")
a2.axvline(0.683, color="0.5", ls=":", lw=1.3); a2.text(0.67, 0.03, r"$\pm1\sigma$: should be 68 %", ha="right", color="0.3")
a2.text(0.21, 0.80, "error bars too wide", color=BLUE, ha="center"); a2.text(0.36, 0.06 + 0.06, "too narrow", color=PINK, ha="left")
a2.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="claimed coverage (nominal)", ylabel="measured coverage")
panels(a1, a2); save(fig, "check_coverage")

# ---- ENCE ----
n = 6000
strue = np.exp(r.normal(-0.3, 0.75, n)); e = strue * r.standard_normal(n)
bad = strue**0.4; bad *= np.sqrt(np.mean((e / bad) ** 2))
fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)
edges = lambda q, m: np.quantile(q, np.linspace(0, 1, m + 1))  # noqa: E731
ed = edges(strue, 8)
for k in range(8):
    w = (strue >= ed[k]) & (strue <= ed[k + 1])
    axs[0].plot(strue[w], np.abs(e[w]), ".", ms=2.5, color=plt.cm.viridis(k / 8), rasterized=True)
axs[0].set(xscale="log", yscale="log", xlim=(0.08, 10), ylim=(1e-3, 30), xlabel=r"claimed $\sigma$ of each spectrum", ylabel="|error| of each spectrum", title="1. sort by claimed σ, cut into bins")
for ax, q, ti in ((axs[1], strue, "2. good: follows the diagonal"), (axs[2], bad, "3. bad, although the pull width is 1")):
    ed = edges(q, 8); x_, y_ = [], []
    for k in range(8):
        w = (q >= ed[k]) & (q <= ed[k + 1]); x_.append(np.sqrt((q[w] ** 2).mean())); y_.append(np.sqrt((e[w] ** 2).mean()))
    x_, y_ = np.array(x_), np.array(y_)
    ax.plot((0.1, 8), (0.1, 8), "k--", lw=1.2)
    for k in range(8):
        ax.plot([x_[k]] * 2, [x_[k], y_[k]], color=PINK, lw=2.5, zorder=1); ax.plot(x_[k], y_[k], "o", ms=10, color=plt.cm.viridis(k / 8), zorder=2)
    en = np.mean(np.abs(x_ - y_) / x_); pw = np.std(e / q)
    NUM[ti] = dict(ence=float(en), pull=float(pw))
    ax.text(0.05, 0.95, f"pull width {pw:.2f}\nENCE {en:.2f}", transform=ax.transAxes, va="top")
    ax.set(xscale="log", yscale="log", xlim=(0.1, 8), ylim=(0.1, 8), xlabel=r"claimed $\sigma$ in the bin", ylabel="actual rms error in the bin", title=ti)
for a in axs:
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g")); a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
axs[2].text(1.25, 0.28, "pink: distance to the\ndiagonal. ENCE = mean\nof pink / claimed σ", fontsize=13, color=PINK, va="center")
save(fig, "check_ence")

# ---- forces on a cloud (1D) ----
fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True, sharey=True)
th = np.linspace(-4, 4, 400)
for ax, sc, ti in zip(axs, (0.4, 1.0, 2.0), ("cloud too narrow: push wins, it spreads", "cloud = posterior: forces cancel", "cloud too wide: pull wins, it shrinks")):
    ax.plot(th, norm.pdf(th), "k--", lw=1.8, label="posterior $p$" if sc == 0.4 else None)
    ax.fill_between(th, norm.pdf(th, scale=sc), color=GRAY, alpha=0.35, lw=0, label="cloud of networks $q$" if sc == 0.4 else None)
    x0 = 1.0 * sc if sc != 1 else 1.0
    for sg in (-1, 1):
        for yy, v, col in ((-0.10, -x0, ORANGE), (-0.20, x0 / sc**2, BLUE)):
            L = np.clip(v, -1.9, 1.9) * 0.9
            ax.add_patch(FancyArrowPatch((sg * x0, yy), (sg * (x0 + L), yy), arrowstyle="-|>", mutation_scale=17, color=col, lw=2.6, clip_on=False))
        ax.plot([sg * x0] * 2, [-0.23, norm.pdf(x0, scale=sc)], color="0.6", lw=1, ls=":")
        ax.plot(sg * x0, 0, "o", color="k", ms=8, zorder=4)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlim=(-4, 4), ylim=(-0.28, 1.05), xlabel=r"weight $\theta$", title=ti, yticks=[])
axs[0].set_ylabel("density"); axs[0].legend(loc="upper right")
axs[1].plot([], [], color=ORANGE, lw=2.6, label="pull towards good fits"); axs[1].plot([], [], color=BLUE, lw=2.6, label="push away from the crowd"); axs[1].legend(loc="upper center")
save(fig, "forces_1d")

# ================= our networks =================
d0, d0v = load(DROP / "beta0_seed0"), load(DROP / "beta0_seed0", "val")
nd, ndv = [load(ND / f"beta0_seed{i}") for i in range(3)], [load(ND / f"beta0_seed{i}", "val") for i in range(3)]
pull_m = lambda z: (z["predictions"][..., 0] - z["labels"]) / np.sqrt(z["predictions"][..., 1])  # noqa: E731


def pull_e(z, **kw):
    c = combine(z["predictions"], **kw)
    return (c["mu"] - z["labels"]) / np.sqrt(c["s2_tot"])


k_nd = [fit_variance_scale(v["predictions"], v["labels"]) for v in ndv]
k_d = fit_variance_scale(d0v["predictions"], d0v["labels"])

# ---- calibration without dropout ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.8, 5.0), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.15, 1]))
pull_zones(a1, 1.6)
for k, (lab, col, mk, v) in enumerate((("single networks", BLUE, "o", [pull_m(z).std((0, 1)) for z in nd]), ("plain ensemble", GRAY, "s", [pull_e(z).std(0) for z in nd]),
                                       ("ensemble, one factor per target", ORANGE, "D", [pull_e(z, var_scale=q).std(0) for z, q in zip(nd, k_nd)]))):
    for i in range(3):
        a1.plot(X6 + 0.22 * (k - 1) + 0.05 * (i - 1), v[i], mk, ms=8, color=col, label=lab if i == 0 else None)
    NUM[f"pull {lab}"] = rng(v)
a1.set_ylabel("pull width (test set)"); target_axis(a1); a1.legend(loc="upper right")
for lab, col, kws, zs, xy in (("plain ensemble", GRAY, [{}] * 3, nd, (0.30, 0.72)), ("one factor per target", ORANGE, [dict(var_scale=q) for q in k_nd], nd, (0.52, 0.36))):
    em = np.mean([calibration_curve((c := combine(z["predictions"], **kw))["mu"], c["s2_tot"], z["labels"], 101)[1] for z, kw in zip(zs, kws)], 0)
    g_ = np.linspace(0, 1, 101); g_ = calibration_curve(c["mu"], c["s2_tot"], zs[-1]["labels"], 101)[0]
    a2.fill_between(g_, em.min(1), em.max(1), color=col, alpha=0.3, lw=0); a2.plot(g_, em.mean(1), color=col)
    a2.text(*xy, lab, color=col, ha="right" if col == GRAY else "left")
a2.plot([0, 1], [0, 1], "k--", lw=1); a2.axvline(0.683, color="0.5", ls=":", lw=1.3); a2.text(0.70, 0.04, r"$\pm1\sigma$")
a2.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="claimed coverage", ylabel="measured coverage"); panels(a1, a2); save(fig, "res_calibration")

# ---- why the ensemble is too wide: correlation ----
PAIRS = list(itertools.combinations(range(10), 2))
rho = lambda q: np.array([np.mean([np.corrcoef(q[a, :, j], q[b, :, j])[0, 1] for a, b in PAIRS]) for j in X6])  # noqa: E731
fig, axs = plt.subplots(1, 3, figsize=(15.8, 4.9), constrained_layout=True)
for ax, z, col, ti, xl in ((axs[0], d0, GRAY, "with dropout", 1.5), (axs[1], nd[0], BLUE, "without dropout", 4)):
    q = pull_m(z); rr = rho(q); NUM[f"rho_pull {ti}"] = rr.tolist()
    ax.plot(q[0, ::5, 2], q[1, ::5, 2], ".", ms=3, color=col, alpha=0.5, rasterized=True); ax.plot([-9, 9], [-9, 9], "k--", lw=1)
    ax.set(xlim=(-xl, xl), ylim=(-xl, xl), aspect="equal", xlabel="pull of network 1", ylabel="pull of network 2", title=f"{ti} (CO$_2$): $\\rho$ = {rr[2]:.2f}")
    if z is nd[0]:
        s2 = q.var((0, 1)); pred = np.sqrt(s2 * (rr + (1 - rr) / 10) / (1 + s2 * (1 - rr) * 0.9)); meas = pull_e(z).std(0)
        NUM["corr_formula"], NUM["corr_measured"] = pred.tolist(), meas.tolist()
pull_zones(axs[2], 1.25)
axs[2].bar(X6 - 0.18, pred, 0.34, color=ORANGE, label="computed from the correlation"); axs[2].bar(X6 + 0.18, meas, 0.34, color=GRAY, label="measured")
axs[2].set(ylabel="pull width of the plain ensemble", title="without dropout: formula vs. data"); target_axis(axs[2]); axs[2].legend(loc="upper left", bbox_to_anchor=(0, 0.995), ncol=1, fontsize=12); axs[2].texts[0].set_visible(False); axs[2].texts[1].set_visible(False)
panels(*axs); save(fig, "res_correlation")

# ---- pull histograms ----
def grid(name, curves, ylim, log=False, lim=4.0, nb=81, dashed="perfect: N(0,1)"):
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.9), constrained_layout=True, sharex=True, sharey=True)
    b = np.linspace(-lim, lim, nb); pt = np.linspace(-lim, lim, 400)
    for j, ax in enumerate(axs.flat):
        for k, (lab, col, q) in enumerate(curves):
            v = q[..., j].ravel(); ax.stairs(np.histogram(v, b)[0] / (v.size * np.diff(b)), b, color=col, lw=2, label=lab if j == 0 else None)
            ax.text(0.97, 0.93 - 0.11 * k, f"mean {v.mean():+.2f}, width {v.std():.2f}".replace("-", "−"), transform=ax.transAxes, ha="right", va="top", color=col, fontsize=11.5)
        ax.plot(pt, norm.pdf(pt), "k--", lw=1.4, label=dashed if j == 0 else None); ax.axvline(0, color="0.75", lw=0.8, zorder=0)
        ax.text(0.04, 0.93, TARGETS[j], transform=ax.transAxes, va="top", fontsize=17)
        ax.set(xlim=(-lim, lim), ylim=ylim, yscale="log" if log else "linear")
        if j >= 3: ax.set_xlabel("pull (prediction too low  ←  0  →  too high)", fontsize=13)
        if j % 3 == 0: ax.set_ylabel("density")
    fig.legend(loc="outside upper center", ncols=len(curves) + 1, fontsize=14); save(fig, name)


grid("res_pulls", [("single networks", BLUE, pull_m(nd[0])), ("plain ensemble", GRAY, pull_e(nd[0]))], (0, 1.1))
g0, g0v = load(ND / "beta0_gsig_seed0"), load(ND / "beta0_gsig_seed0", "val")
kg = fit_variance_scale(g0v["predictions"], g0v["labels"], s2_syst_global=g0v["sigma2_global"])
grid("res_tails", [("ensemble, one factor per target", ORANGE, pull_e(nd[0], var_scale=k_nd[0])), ("ensemble with extra network and factor", PURPLE, pull_e(g0, s2_syst_global=g0["sigma2_global"], var_scale=kg))], (1e-4, 8), log=True, lim=6, nb=61)
dp = np.load(ND / "checks/dropout_pulls.npz")
grid("drop_pulls", [("dropout off (how we use it)", GRAY, dp["off"]), ("dropout on (how it was trained)", ORANGE, dp["on"])], (0, 1.8))

# ---- repulsion scan without dropout ----
nll = lambda run: float(np.mean(json.loads((run / "meta.json").read_text())["best_val_nll"][:10]))  # noqa: E731


def med_ratio(run):
    c = combine(load(run, "val")["predictions"]); return np.median(np.sqrt(c["s2_stat"] / c["s2_syst"]), 0)


b0 = np.array([nll(ND / f"beta0_seed{i}") for i in range(3)]); R0 = np.array([med_ratio(ND / f"beta0_seed{i}") for i in range(3)])
LL = [(1e2, "beta100_loglik_seed0"), (1e3, "beta1000_loglik_seed0"), (1e4, "beta1e4_loglik_seed0"), (3e4, "beta3e4_loglik_seed0"), (1e5, "beta1e5_loglik_seed0")]
MU = [(1e3, "beta1000_mu_seed0"), (1e4, "beta1e4_mu_seed0")]
NUM["med_ratio"] = {"beta0": rng(R0), **{q: med_ratio(ND / q).tolist() for _, q in LL + MU}}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)
a1.axhspan(*(np.array(rng(b0)) - b0.mean()), color=GRAY, alpha=0.35, lw=0); a1.text(1.7e5, -0.008, "no repulsion (3 seeds)", color="0.25", fontsize=13, va="center", ha="right")
for P, col, mk, lab in ((LL, PINK, "D", "compare log-likelihoods"), (MU, BLUE, "o", r"compare means $\mu$")):
    a1.plot([x for x, _ in P], [nll(ND / q) - b0.mean() for _, q in P], mk + "-", ms=10, lw=1.2, color=col, label=lab)
a1.set_xscale("log"); a1.set_yscale("symlog", linthresh=0.05, linscale=1.2); a1.set_yticks([-0.04, 0, 0.04, 0.1, 1], ["−0.04", "0", "0.04", "0.1", "1"]); a1.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator([]))
a1.set(xlim=(55, 2e5), ylim=(-0.06, 2.8), xlabel=r"repulsion strength $\beta$", ylabel="change of the validation loss", title="does the fit get better?"); a1.legend(loc="upper left")
a1.text(1.7e5, -0.051, "better ↓", ha="right"); a1.text(1.7e5, 0.12, "worse ↑", ha="right")
for j in X6:
    a2.fill_between([j - 0.4, j + 0.4], R0[:, j].min(), R0[:, j].max(), color=GRAY, alpha=0.45, lw=0)
for k, (q, lab, col, mk) in enumerate((("beta1e4_loglik_seed0", r"log-lik., $10^4$", ORANGE, "D"), ("beta3e4_loglik_seed0", r"log-lik., $3\cdot10^4$", PINK, "^"), ("beta1000_mu_seed0", r"$\mu$, $10^3$", BLUE, "o"), ("beta1e4_mu_seed0", r"$\mu$, $10^4$", GREEN, "v"))):
    a2.plot(X6 + 0.17 * (k - 1.5), med_ratio(ND / q), mk, ms=8, color=col, label=lab)
a2.fill_between([], [], color=GRAY, alpha=0.45, label="no repulsion, 3 seeds")
a2.set(ylim=(0.3, 1.0), ylabel=r"typical $\sigma_{stat}/\sigma_{syst}$ (median)", title="do the networks differ more?"); target_axis(a2); a2.legend(loc="upper left", ncol=2, fontsize=12)
panels(a1, a2); save(fig, "res_repulsion")

# ---- extra network ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)
pull_zones(a1, 1.75)
H = []
for i in range(3):
    z, zv = load(ND / f"beta0_gsig_seed{i}"), load(ND / f"beta0_gsig_seed{i}", "val")
    s_, sv = z["sigma2_global"], zv["sigma2_global"]
    H.append({"plain": {}, "factor": dict(var_scale=fit_variance_scale(zv["predictions"], zv["labels"])), "extra": dict(s2_syst_global=s_),
              "both": dict(s2_syst_global=s_, var_scale=fit_variance_scale(zv["predictions"], zv["labels"], s2_syst_global=sv))})
    for k, (v, lab, col, mk) in enumerate((("plain", "plain ensemble", GRAY, "o"), ("factor", "one factor per target", ORANGE, "s"), ("extra", "extra network", BLUE, "^"), ("both", "extra network + factor", PURPLE, "D"))):
        c = combine(z["predictions"], **H[i][v]); dx = 0.19 * (k - 1.5) + 0.04 * (i - 1)
        a1.plot(X6 + dx, ((c["mu"] - z["labels"]) / np.sqrt(c["s2_tot"])).std(0), mk, ms=7, color=col, label=lab if i == 0 else None)
        if v in ("factor", "both"):
            a2.plot(X6 + 0.24 * (0.5 if v == "both" else -0.5) + 0.06 * (i - 1), [reliability(c["mu"][:, j], c["s2_tot"][:, j], z["labels"][:, j])["ence"] for j in X6], mk, ms=9, color=col, label=lab if i == 0 else None)
a1.set_ylabel("pull width (test set)"); target_axis(a1); a1.legend(loc="upper right", ncol=2, columnspacing=0.8, fontsize=12)
a2.set(ylabel="ENCE (0 is perfect)", ylim=(0, 0.2)); target_axis(a2); a2.legend(loc="upper left"); a2.text(5.5, 0.004, "better ↓", ha="right")
a1.set_title("are the error bars right on average?"); a2.set_title("are they right for easy and hard spectra?"); panels(a1, a2); save(fig, "res_head")

# ---- extra network, what is new (0): the workflow before and with the extra network (schematic, no data) ----
LB = "#dce8f4"  # light blue
fig, ax = plt.subplots(figsize=(13.2, 7.9)); ax.set(xlim=(0, 20), ylim=(0, 12.9)); ax.axis("off")
spec = 0.35 + 0.03 * np.sin(np.linspace(0, 9, 51)) + 0.1 * np.exp(-((np.arange(51) - 25) / 3) ** 2) + 0.18 * np.exp(-((np.arange(51) - 43.5) / 1.0) ** 2)

def wbox(x, y, w, h, txt, fc="white", ec="k", fs=14, col="k", lw=1.3, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=col, **kw)

def warrow(a, b, col="k", ls="-", lw=1.6, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=col, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))

def wnets(y0, out_lines):
    # input spectrum
    xs = 0.3 + np.arange(51) / 50 * 2.1; ax.plot(xs, y0 + 1.6 + (spec - 0.3) * 7, color="k", lw=1.2)
    ax.text(1.35, y0 + 1.15, "spectrum $x$\n(51 bins)", ha="center", va="top", fontsize=13)
    # ten networks: stacked cards
    for k in range(3, 0, -1):
        ax.add_patch(FancyBboxPatch((3.6 + 0.16 * k, y0 + 1.3 + 0.16 * k), 2.7, 1.9, boxstyle="round,pad=0.02,rounding_size=0.18", fc="0.93", ec="0.55", lw=1))
    wbox(3.6, y0 + 1.3, 2.7, 1.9, "network $i$\n(CNN)", fs=15)
    ax.text(4.95, y0 + 0.95, "×10, different random start", ha="center", va="center", fontsize=12, color="0.3")
    warrow((2.6, y0 + 2.25), (3.55, y0 + 2.25))
    warrow((6.85, y0 + 2.45), (7.7, y0 + 2.45))
    for k, (t, c, strike) in enumerate(out_lines):
        tt = ax.text(7.8, y0 + 2.75 - 0.6 * k, t, ha="left", va="center", fontsize=16, color=c)
        if strike:
            ax.plot([7.75, 8.75], [y0 + 2.75 - 0.6 * k] * 2, color=c, lw=1.6)
    ax.text(7.75, y0 + 3.35, "(one per target)", ha="left", va="center", fontsize=11, color="0.3")

def wcombine(y0, lines, fac, col_out, lab_out):
    wbox(10.0, y0 + 1.25, 4.4, 2.0, "", fc="#f4f4f4", ec="0.4")
    for k, t in enumerate(lines):
        ax.text(10.2, y0 + 2.75 - 0.55 * k, t, ha="left", va="center", fontsize=14)
    warrow((9.0, y0 + 2.25), (9.95, y0 + 2.25))
    wbox(15.0, y0 + 1.45, 2.0, 1.6, fac, fc="white", ec="0.4", fs=13)
    warrow((14.45, y0 + 2.25), (14.95, y0 + 2.25))
    wbox(17.6, y0 + 1.6, 2.2, 1.3, lab_out, fc="white", ec=col_out, col=col_out, fs=16, lw=2.2)
    warrow((17.05, y0 + 2.25), (17.55, y0 + 2.25))

# A: before
yA, yB = 7.3, 1.6
ax.text(0.1, 12.75, "A", fontsize=18, fontweight="bold", va="top"); ax.text(0.6, 12.75, "before: each network brings its own error bar", fontsize=17, va="top")
wnets(yA, [(r"$\mu_i$", "k", False), (r"$\sigma_i^2$", "k", False)])
for _y in (yA, yB):
    ax.text(4.95, _y + 4.0, r"training: each network on its own loss $-\log\mathcal{N}(y\,|\,\mu_i,\sigma_i^2)$", ha="center", fontsize=13, color="0.25")
wcombine(yA, [r"$\bar\mu$ = mean of the $\mu_i$", r"$\sigma^2$ = mean of the $\sigma_i^2$", r"$\quad\ \ +$ spread$^2$ of the $\mu_i$"],
              "× factor\n(fitted on\nvalidation)", ORANGE, r"$\bar\mu\pm\sigma$  (a+d)")
ax.plot([0.1, 19.9], [6.9, 6.9], color="0.8", lw=1.2)
# B: new

ax.text(0.1, 6.7, "B", fontsize=18, fontweight="bold", va="top"); ax.text(0.6, 6.7, "new: an extra network learns the error of the mean (Bahl et al. 2026)", fontsize=17, va="top")
wnets(yB, [(r"$\mu_i$", "k", False), (r"$\sigma_i^2$", "0.6", True)])
ax.text(8.25, yB + 1.62, "not used", fontsize=11, color="0.5", va="center", ha="center")
# extra network
wbox(3.6, 0.15, 2.7, 1.25, "extra network\n(same CNN)", fc=LB, ec=BLUE, col=BLUE, fs=14, lw=1.8)
warrow((2.55, yB + 1.7), (3.55, 1.05))
warrow((6.35, 0.8), (7.7, 0.8), col=BLUE)
ax.text(7.8, 0.8, r"$\sigma_{head}^2$", fontsize=16, color=BLUE, va="center")
ax.text(7.75, 0.2, "(one per target)", ha="left", va="center", fontsize=11, color=BLUE)
warrow((8.9, 0.8), (11.0, yB + 1.2), col=BLUE, rad=0.25)
wcombine(yB, [r"$\bar\mu$ = mean of the $\mu_i$", r"$\sigma^2$ = $\sigma_{head}^2$", r"$\quad\ \ +$ spread$^2$ of the $\mu_i$"],
              "× factor\n(fitted on\nvalidation)", PURPLE, r"$\bar\mu\pm\sigma$  (c+d)")
ax.text(13.0, 0.75, "training, at the same time as the ten:\n" + r"$-\log\mathcal{N}(y\,|\,\bar\mu,\sigma_{head}^2)$, $\bar\mu$ held fixed", fontsize=13, color=BLUE, va="center", ha="left")
warrow((12.2, yB + 1.2), (12.9, 0.95), col=BLUE, ls="--", lw=1.3, rad=0.3)
save(fig, "head_workflow")

# ---- extra network, what is new (1): how the error bar is built, one spectrum ----
# seed 0, CO, the test spectrum at the median of the plain ensemble's sigma (chosen by rank, not by eye)
J = 4
z, zv = load(ND / "beta0_gsig_seed0"), load(ND / "beta0_gsig_seed0", "val")
ka = fit_variance_scale(zv["predictions"], zv["labels"]); kc = fit_variance_scale(zv["predictions"], zv["labels"], s2_syst_global=zv["sigma2_global"])
s_a = np.sqrt(combine(z["predictions"])["s2_tot"][:, J]); n_ex = int(np.argsort(s_a)[(len(s_a) - 1) // 2])
mus, sig = z["predictions"][:, n_ex, J, 0], np.sqrt(z["predictions"][:, n_ex, J, 1]); truth = z["labels"][n_ex, J]
m_, s2stat, s2syst, s2h = mus.mean(), mus.var(), (sig**2).mean(), z["sigma2_global"][n_ex, J]
fig, axs = plt.subplots(1, 2, figsize=(13.2, 5.6), constrained_layout=True, sharex=True)
rows = np.arange(10)[::-1] + 4
for ax, new in zip(axs, (False, True)):
    ax.axvline(truth, color="k", ls="--", lw=1.2)
    if new:
        ax.plot(mus, rows, "o", ms=6, color=GRAY)
        bars = [(2.6, np.sqrt(s2h), BLUE, "extra network: $\\sigma_{head}$", 1.6),
                (1.3, np.sqrt(s2h + s2stat), BLUE, r"$\sigma_{head}^2+\sigma_{stat}^2$  (c)", 2.6),
                (0.0, np.sqrt(kc[J] * (s2h + s2stat)), PURPLE, f"× factor {kc[J]:.2f}  (c+d)", 3.2)]
    else:
        ax.errorbar(mus, rows, xerr=sig, fmt="o", ms=6, color=GRAY, capsize=3, lw=1.3)
        bars = [(1.3, np.sqrt(s2syst + s2stat), GRAY, r"mean of $\sigma_i^2$ + $\sigma_{stat}^2$  (a)", 2.6),
                (0.0, np.sqrt(ka[J] * (s2syst + s2stat)), ORANGE, f"× factor {ka[J]:.2f}  (a+d)", 3.2)]
    for yy, w, col, lab, lw in bars:
        ax.errorbar([m_], [yy], xerr=[w], fmt="s", ms=8, color=col, capsize=5, lw=lw)
        ax.text(m_ + w + 0.0015, yy, " " + lab, va="center", color=col, fontsize=14)
    ax.set_yticks([*rows, *[b[0] for b in bars]], [f"network {i + 1}" for i in range(10)] + [""] * len(bars)); ax.tick_params(axis="y", left=False, right=False)
    ax.axhline(3.4, color="0.85", lw=1); ax.set(ylim=(-0.8, 14.8), xlabel="log CO abundance, one test spectrum")
    ax.text(truth + 0.0006, 14.3, "true value", ha="left", va="center", fontsize=13)
axs[0].set_title(r"before: each network brings its own $\sigma_i$"); axs[1].set_title(r"new: an extra network gives $\sigma$ of the mean")
axs[1].text(0.97, 0.96, r"members' $\sigma_i$ not used", transform=axs[1].transAxes, color=GRAY, fontsize=13, va="top", ha="right")
axs[1].text(m_ + np.sqrt(s2h) + 0.0015, 2.0, "  trained on the error of the mean", color=BLUE, fontsize=12, va="center")
w0 = np.sqrt(s2syst + s2stat); axs[0].set_xlim(m_ - 1.9 * w0, m_ + 3.4 * w0)
panels(*axs); save(fig, "head_idea")
NUM["head_idea"] = dict(seed=0, target="CO", spectrum=n_ex, truth=float(truth), mean=float(m_), sig_syst=float(np.sqrt(s2syst)), sig_stat=float(np.sqrt(s2stat)),
                        sig_head=float(np.sqrt(s2h)), ka=float(ka[J]), kc=float(kc[J]))

# ---- extra network, what is new (2): size of the parts, and easy vs. hard spectra (3 seeds, test set) ----
bud, tilt = [], {"a+d": [], "c+d": []}
for i in range(3):
    z, zv = load(ND / f"beta0_gsig_seed{i}"), load(ND / f"beta0_gsig_seed{i}", "val")
    ka = fit_variance_scale(zv["predictions"], zv["labels"]); kc = fit_variance_scale(zv["predictions"], zv["labels"], s2_syst_global=zv["sigma2_global"])
    ca = combine(z["predictions"]); nrm = ca["s2_tot"]  # per spectrum: everything relative to the plain ensemble's variance
    bud.append(dict(syst=(ca["s2_syst"] / nrm).mean(0), stat=(ca["s2_stat"] / nrm).mean(0), head=(z["sigma2_global"] / nrm).mean(0), ka=ka, kc=kc))
    for v, kw in (("a+d", dict(var_scale=ka)), ("c+d", dict(s2_syst_global=z["sigma2_global"], var_scale=kc))):
        c = combine(z["predictions"], **kw)
        tilt[v].append([(lambda q: q["rmse"] / q["rmv"])(reliability(c["mu"][:, j], c["s2_tot"][:, j], z["labels"][:, j])) for j in X6])
B = {k: np.mean([b[k] for b in bud], 0) for k in bud[0]}  # mean over seeds, per target
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.2]))
w = 0.36
for k, (lab, bot, cb) in enumerate(((r"before: mean of $\sigma_i^2$", B["syst"], GRAY), (r"new: $\sigma_{head}^2$", B["head"], BLUE))):
    x = X6 + w * (k - 0.5) * 1.1
    a1.bar(x, bot, w, color=cb, label=lab); a1.bar(x, B["stat"], w, bottom=bot, color=cb, alpha=0.35, label=r"light: $+\,\sigma_{stat}^2$ (spread)" if k == 0 else None)
for j in X6:
    a1.plot([j - 0.45, j + 0.45], [B["ka"][j]] * 2, color="k", lw=2.5, label="needed (from the factor)" if j == 0 else None)
a1.set(ylim=(0, 1.38), ylabel="variance, relative to before"); target_axis(a1); a1.legend(loc="upper left", ncol=2, fontsize=12, columnspacing=1.0)
a1.set_title("how big is each part of the error bar?")
xb = np.arange(1, 16)
for v, col, mk, lab in (("a+d", ORANGE, "s", "one factor per target (a+d)"), ("c+d", PURPLE, "D", "extra network + factor (c+d)")):
    t = np.array(tilt[v]).mean(0)  # targets x groups, mean over seeds
    a2.fill_between(xb, t.min(0), t.max(0), color=col, alpha=0.15, lw=0); a2.plot(xb, t.mean(0), mk + "-", ms=7, color=col, lw=1.5, label=lab)
a2.axhline(1, color="k", ls="--", lw=1.2)
a2.set(xlim=(0.5, 15.5), ylim=(0.75, 1.6), xlabel="spectra sorted by their error bar, 15 equal groups: easy → hard", ylabel="actual error / claimed error")
a2.text(1, 1.56, "error bars too narrow ↑", color=PINK, fontsize=13, va="top"); a2.text(1, 0.78, "too wide ↓", color=BLUE, fontsize=13)
a2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.9)); a2.set_title("right for easy and hard spectra?")
panels(a1, a2); save(fig, "head_budget")
NUM["head_budget"] = {k: v.tolist() for k, v in B.items()} | {f"tilt_{v}": np.array(t).mean((0, 1)).tolist() for v, t in tilt.items()}

# ---- dropout: the symptom ----
tz = load(TORCH)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.8, 5.0), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.15]))
c = combine(tz["predictions"]); g_, em = calibration_curve(c["mu"], c["s2_tot"], tz["labels"], 101)
a1.fill_between(g_, em.min(1), em.max(1), color=BLUE, alpha=0.25, lw=0); a1.plot(g_, em.mean(1), color=BLUE); a1.plot([0, 1], [0, 1], "k--", lw=1)
a1.axvline(0.683, color="0.5", ls=":", lw=1.3); a1.text(0.70, 0.04, r"$\pm1\sigma$"); a1.text(0.47, 0.40, "perfect", rotation=41, ha="center", va="top")
a1.text(0.33, 0.61, "our old\nnetworks", color=BLUE, ha="left", va="top"); a1.annotate("", (0.683, np.interp(0.683, g_, em.mean(1))), (0.683, 0.683), arrowprops=dict(arrowstyle="-|>", color=PINK, lw=2)); a1.text(0.72, 0.58, "far too many\ninside", color=PINK, va="center")
a1.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="claimed coverage", ylabel="measured coverage")
pull_zones(a2, 1.6)
for k, (lab, v, col, mk) in enumerate((("single networks", pull_m(d0).std((0, 1)), BLUE, "o"), ("plain ensemble", pull_e(d0).std(0), GRAY, "s"))):
    a2.plot(X6 + 0.24 * (k - 0.5), v, mk, ms=9, color=col, label=lab)
a2.set_ylabel("pull width (test set)"); target_axis(a2); a2.legend(loc="upper right"); panels(a1, a2); save(fig, "drop_symptom")

# ---- dropout on / off, and with / without ----
modes = [m for m in json.loads((ND / "checks/dropout_modes.json").read_text()) if m["split"] == "val"]
hist = lambda d: [json.loads(x) for x in (d / "history.jsonl").read_text().splitlines()]  # noqa: E731
rmse = lambda z: np.sqrt(((combine(z["predictions"])["mu"] - z["labels"]) ** 2).mean(0))  # noqa: E731
fig, axs = plt.subplots(1, 3, figsize=(16, 4.9), constrained_layout=True)
hh = hist(DROP / "beta0_seed0")
axs[0].plot([q["epoch"] for q in hh], [np.mean(q["val_nll"][:10]) for q in hh], color=GRAY, label="with dropout")
for i in range(3):
    hh = hist(ND / f"beta0_seed{i}"); axs[0].plot([q["epoch"] for q in hh], [np.mean(q["val_nll"][:10]) for q in hh], color=BLUE, lw=1, label="without (3 seeds)" if i == 0 else None)
axs[0].set(xlim=(0, 123), ylim=(-28, -8), xlabel="epoch", ylabel="validation loss", title="loss: lower is better"); axs[0].legend(loc="upper right")
pull_zones(axs[1], 1.6); axs[1].plot(X6 - 0.2, pull_m(d0).std((0, 1)), "o", ms=9, color=GRAY, label="with dropout")
for i in range(3):
    axs[1].plot(X6 + 0.1 + 0.08 * i, pull_m(nd[i]).std((0, 1)), "o", ms=7, color=BLUE, label="without (3 seeds)" if i == 0 else None)
axs[1].set(ylabel="pull width, single networks", title="error bars"); target_axis(axs[1]); axs[1].legend(loc="upper right")
gain = np.array([rmse(z) / rmse(d0) - 1 for z in nd]) * 100; NUM["rmse_change_pct"] = gain.tolist()
axs[2].bar(X6, gain.mean(0), 0.6, color=BLUE)
for j in X6:
    axs[2].text(j, gain[:, j].mean() - 1.5, f"{gain[:, j].mean():.0f} %".replace("-", "−"), ha="center", va="top", fontsize=14)
axs[2].axhline(0, color="k", lw=1); axs[2].set(ylim=(-72, 4), ylabel="change of the ensemble RMSE [%]", title="prediction error, without vs. with dropout"); target_axis(axs[2])
panels(*axs); save(fig, "drop_compare")

# ---- what the kernel saw ----
kern = json.loads((ND / "checks/kernel_spread.json").read_text())
kk = {(q["run"], q["mode"]): q for q in kern}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.8, 4.7), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.6, 1]))
for o, run, col, lab in ((-0.18, "dropout 0.1", PINK, "with dropout"), (0.18, "no dropout", BLUE, "without dropout")):
    tr, ev = kk[(run, "training mode")], kk[(run, "evaluation")]
    v = np.array(tr["median_std"]) / np.array(ev["median_std"]); w = [tr["h"][q] / ev["h"][q] for q in ("mu", "loglik")]
    a1.bar(X6 + o, v, 0.34, color=col, label=lab); a2.bar(np.arange(2) + o, w, 0.34, color=col); NUM[f"kernel {run}"] = dict(spread=rng(v), h=w)
    for k in range(2):
        a2.text(k + o, w[k] * 1.1, f"{w[k]:.1f}" if w[k] < 10 else f"{w[k]:.0f}", ha="center", fontsize=14)
for a in (a1, a2):
    a.axhline(1, color="k", ls="--", lw=1.2)
a1.set(ylim=(0, 10.8), ylabel="spread in training / spread in use", title="disagreement of the ten networks"); target_axis(a1); a1.legend(loc="upper right", ncol=2)
a2.set(yscale="log", ylim=(0.5, 500), ylabel="$h$ in training / $h$ in use", title="bandwidth of the kernel", xlim=(-0.6, 1.6)); a2.set_xticks([0, 1], ["means", "log-likelihoods"]); a2.tick_params(axis="x", top=False, bottom=False)
panels(a1, a2); save(fig, "drop_kernel")

# ---- scan with dropout ----
ref = nll(DROP / "beta0_seed0"); scan = json.loads(Path("docs/slides/repulsive_ensembles/assets/numbers.json").read_text())["scan"]
fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True); ax.axhline(0, color="k", ls="--", lw=1)
for lab, col, mk, pts in ((r"compare means $\mu$", BLUE, "o", [(1, "beta1_mu_seed0"), (1e2, "beta100_mu_seed0"), (1e3, "beta1000_mu_seed0"), (1e4, "beta1e4_mu_seed0"), (1e5, "beta1e5_mu_seed0")]),
                          (r"compare $(\mu,\log\sigma^2)$", GREEN, "s", [(1e3, "beta1000_mulogs2_seed0"), (1e4, "beta1e4_mulogs2_seed0"), (1e5, "beta1e5_mulogs2_seed0")]),
                          ("compare log-likelihoods", PINK, "D", [(1e3, "beta1000_loglik_seed0"), (1e4, "beta1e4_loglik_seed0"), (1e4, "beta1e4_loglik_seed1"), (1e4, "beta1e4_loglik_seed2"), (1e5, "beta1e5_loglik_seed0")])):
    xs = sorted({b for b, _ in pts}); ax.plot(xs, [np.mean([scan[q] for b, q in pts if b == x]) for x in xs], color=col, lw=1.3)
    ax.plot([b for b, _ in pts], [scan[q] for _, q in pts], mk, ms=9, color=col, label=lab)
ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.2, linscale=2.2); ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2, 1], ["−0.2", "−0.1", "0", "0.1", "0.2", "1"]); ax.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator([]))
ax.set(xlim=(0.6, 2e5), ylim=(-0.2, 5), xlabel=r"repulsion strength $\beta$", ylabel="change of the validation loss"); ax.legend(loc="upper left")
ax.text(0.8, 0.03, "worse ↑", fontsize=14); ax.text(0.8, -0.05, "better ↓", fontsize=14)
ax.annotate("the only gain\n(3 seeds)", (1e4, -0.14), (2e2, -0.13), arrowprops=dict(arrowstyle="->"), ha="center", va="center", fontsize=13); save(fig, "drop_scan")

# ---- easy from hard: reliability with and without dropout ----
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.9), constrained_layout=True)
for ax, j, u in zip(axs, (0, 5), ("K", "dex")):
    for z, q, col, lab in ((d0, k_d, GRAY, "with dropout"), (nd[0], k_nd[0], ORANGE, "without dropout")):
        c = combine(z["predictions"], var_scale=q); rel = reliability(c["mu"][:, j], c["s2_tot"][:, j], z["labels"][:, j])
        ax.loglog(rel["rmv"], rel["rmse"], "o-", ms=7, lw=1.2, color=col, label=f"{lab}: ENCE {rel['ence']:.2f}")
    li = ax.get_xlim(), ax.get_ylim(); lo, hi = min(li[0][0], li[1][0]), max(li[0][1], li[1][1]); ax.plot((lo, hi), (lo, hi), "k--", lw=1.1); ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=f"claimed $\\sigma$ in the bin [{u}]", ylabel=f"actual rms error in the bin [{u}]", title=TARGETS[j]); ax.legend(loc="upper left")
panels(*axs); save(fig, "drop_reliability")

# ---- fewer training spectra (N_train scan, grouped split; runs/2026_11_26_ntrain_scan, written by its checks/evaluate.py) ----
SCAN = Path("runs/2026_11_26_ntrain_scan/out")
S = json.loads((SCAN / "checks/scan_summary.json").read_text())
NS, NFULL = [1000, 3000, 10000, 30000], 67745
full = [S["full"][str(s)] for s in range(3)]
full_ratio = np.mean([f["ratio_val"] for f in full], 0)
ARMS = (("steps", "same number of steps (260k)", ORANGE, "s", 0.9), ("epochs", "same number of epochs (123)", BLUE, "o", 1.1))


def arm_vals(arm, key, f=lambda v: v):
    """[N, seed, ...] for beta = 0, plus the full-N point (shared by both arms)."""
    return [np.array([f(np.array(S[arm][f"{n}_{s}_0"][key])) for s in range(3)]) for n in NS]


fig, axs = plt.subplots(2, 2, figsize=(13.2, 9.6), constrained_layout=True)
a1, a2, a3, a4 = axs.flat
# A: validation loss during training at N = 1k, seed 0, against gradient steps (32 per epoch at N = 1k)
for arm, run, col in (("steps", "n1k_seed0", ORANGE), ("epochs", "e123_n1k_seed0", BLUE)):
    h = [json.loads(line) for line in (SCAN / run / "history.jsonl").read_text().splitlines()]
    st = np.array([(r["epoch"] + 1) * 32 for r in h]); v = np.array([np.mean(r["val_nll"][:10]) for r in h])
    a1.plot(st, v, "-", lw=1.6, color=col, label={a[0]: a[1] for a in ARMS}[arm])
    b = int(np.argmin(v)); a1.plot(st[b], v[b], "*", ms=16, color=col, mec="k", mew=0.8, zorder=5)
a1.set_xscale("log"); a1.set(ylim=(-12.5, 2), xlim=(30, 3e5), xlabel="gradient steps", ylabel="validation loss (mean of 10 networks)", title="1,000 spectra: when is the best network?")
a1.text(4e3, 0.8, "afterwards: up to +20,000", color=ORANGE, fontsize=13)  # legend: panel B
# B: member validation loss vs N
for arm, lab, col, mk, dx in ARMS:
    vals = arm_vals(arm, "member_val_nll")
    for n, v in zip(NS, vals):
        a2.plot([n * dx] * 3, v, mk, ms=8, color=col, alpha=0.85, label=lab if n == NS[0] else None)
a2.plot([NFULL] * 3, [f["member_val_nll"] for f in full], "D", ms=8, color="k", label="all 67,745 (3 seeds)")
a2.set_xscale("log"); a2.set(xlabel="training spectra", ylabel="validation loss (mean of 10 networks)", title="fit quality"); a2.legend(loc="upper right", fontsize=12)
# C: member pull width (validation): marker = mean over targets and seeds, bar = range
a3.axhspan(0.6, 1, color=BLUE, alpha=0.06, lw=0); a3.axhspan(1, 1.7, color=PINK, alpha=0.06, lw=0); a3.axhline(1, color="k", ls="--", lw=1.2)
a3.text(0.02, 0.63, "error bars too wide", color=BLUE, fontsize=13, transform=a3.get_yaxis_transform())
a3.text(0.02, 1.64, "error bars too narrow", color=PINK, fontsize=13, transform=a3.get_yaxis_transform()); a3.set_ylim(0.6, 1.7)
for arm, lab, col, mk, dx in ARMS:
    for n, v in zip(NS, arm_vals(arm, "pull_member_val")):
        a3.errorbar(n * dx, v.mean(), yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt=mk, ms=9, color=col, capsize=4, lw=1.4)
fv = np.array([f["pull_member_val"] for f in full]); a3.errorbar(NFULL, fv.mean(), yerr=[[fv.mean() - fv.min()], [fv.max() - fv.mean()]], fmt="D", ms=8, color="k", capsize=4, lw=1.4)
a3.set_xscale("log"); a3.set(xlabel="training spectra", ylabel="pull width of single networks", title="single networks: right error bars?")
# D: sigma_stat / sigma_syst relative to all data: marker = mean over targets and seeds, bar = range
a4.axhline(1, color="k", ls="--", lw=1.2); a4.axhline(1.5, color="0.5", ls=":", lw=1.2); a4.text(1.15e3, 1.53, "rule: 1.5", color="0.4", fontsize=12)
for arm, lab, col, mk, dx in ARMS:
    for n, v in zip(NS, arm_vals(arm, "ratio_val", lambda r: r / full_ratio)):
        a4.errorbar(n * dx, v.mean(), yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt=mk, ms=9, color=col, capsize=4, lw=1.4)
a4.set_xscale("log"); a4.set(ylim=(0, 3.5), xlabel="training spectra", ylabel=r"$\sigma_{stat}/\sigma_{syst}$, relative to all data", title="do the networks disagree more?")
for ax in (a2, a3, a4):
    ax.set_xlim(700, 1e5)
panels(*axs.flat); fig.savefig(OUT / "res_ntrain.png", bbox_inches="tight", pad_inches=0.04)
fig.set_size_inches(10.4, 7.6); save(fig, "res_ntrain_talk")  # same figure, relatively larger text, for the slides
NUM["ntrain"] = {arm: {str(n): dict(nll=rng(v)) for n, v in zip(NS, arm_vals(arm, "member_val_nll"))} for arm, *_ in ARMS}
json.dump(NUM, open(OUT / "numbers.json", "w"), indent=1)
print(json.dumps(NUM))

# ---- away from the training data: the hold-out test (slice 006; runs/2026_11_26_hold_out, evaluated by its checks/evaluate.py) ----
from source_jax.eval.holdout import binned as ho_binned  # noqa: E402

HO = Path("runs/2026_11_26_hold_out/out")
HO_EDGES = {"hot": np.r_[np.linspace(100, 2000, 11)[:-1], [2000, 2250, 2500, 2800, 3200, 3800, 5500]],
            "band": np.r_[np.linspace(500, 1000, 6)[:-1], [1000, 1050, 1100, 1150, 1200], np.linspace(1300, 1800, 6)]}
HO_SHADE = {"hot": (2000, 5500), "band": (1000, 1200)}


def ho_curve(region, variant):
    """Seed mean of median |error| and median sigma_tot for T in bins of the true T (validation + held-out validation spectra)."""
    rows = []
    for s in (0, 1, 2):
        d = HO / f"{region}_{variant}_seed{s}"
        (pv, yv), (po, yo) = ((z["predictions"], z["labels"]) for z in (load(d, "val"), load(d, "ood_val")))
        rows.append(ho_binned(np.concatenate([pv, po], 1), np.concatenate([yv, yo]), 0, HO_EDGES[region]))
    t = np.array([(r["lo"] + r["hi"]) / 2 for r in rows[0]])
    err = np.mean([[r["med_abs_err"][0] for r in rr] for rr in rows], 0)
    bar = np.mean([[r["sig_tot"][0] for r in rr] for rr in rows], 0)
    return t, err, bar


ho_json = json.loads((HO / "checks" / "hold_out.json").read_text())
fig, axs = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.25], wspace=0.32))
for ax, region in zip(axs[:2], ("hot", "band")):
    ax.axvspan(*HO_SHADE[region], color=PURPLE, alpha=0.10, lw=0)
    for variant, col, lab in (("b0", BLUE, "no repulsion"), ("loglik3e4", PINK, r"repulsion, $\beta=3\cdot10^4$")):
        t, err, bar = ho_curve(region, variant)
        ax.plot(t, err, "-o", color=col, ms=5, label=f"error, {lab}")
        ax.plot(t, bar, "--", color=col, label=f"error bar, {lab}")
    ax.set_yscale("log"); ax.set_xlabel("true $T$ [K]"); ax.set_ylabel(r"$T$: median |error|, median $\sigma_\mathrm{tot}$ [K]")
    ax.set_title({"hot": "held out: $T>2000$ K", "band": r"held out: $1000<T\leq1200$ K"}[region], fontsize=15)
axs[0].legend(loc="upper left", fontsize=11.5)
ax = axs[2]
for k, (region, col) in enumerate((("hot", ORANGE), ("band", PURPLE))):
    a = [ho_json["against_full_data"][f"{region}_b0_seed{s}"] for s in (0, 1, 2)]
    e, b = np.mean([x["error_growth"] for x in a], 0), np.mean([x["errorbar_growth"] for x in a], 0)
    x = X6 + (k - 0.5) * 0.3
    ax.vlines(x, b, e, color=col, lw=2.5)
    ax.plot(x, e, "o", color=col, ms=9, label=f"{region}: error")
    ax.plot(x, b, "v", color=col, ms=9, mfc="white", label=f"{region}: error bar")
    NUM.setdefault("holdout", {})[region] = dict(error_growth=e.round(2).tolist(), errorbar_growth=b.round(2).tolist())
ax.axhline(1, color="k", ls="--", lw=1); ax.set_yscale("log"); ax.set_ylim(0.8, 60); target_axis(ax)
ax.set_ylabel("growth (× all-data ensemble)"); ax.legend(loc="upper center", fontsize=11.5, ncol=2)
panels(*axs); save(fig, "res_holdout")
(OUT / "numbers.json").write_text(json.dumps(NUM, indent=1))
