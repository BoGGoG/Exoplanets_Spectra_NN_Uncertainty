"""
Figures, cartoons and equations for the intro part of repulsive_ensembles.pptx (assets/intro_*.png, assets/ieq_*.png).
Needs assets/toy.npz (toy_models.py) and runs/2026_11_24_nodropout/out/beta0_seed0. Updates assets/sizes.json and writes assets/intro_numbers.json.
Wobbly Comic Neue = cartoon; straight Carlito = computed. Colors: orange = aleatoric (syst), blue = epistemic (stat).
Run from the repo root:
    JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python docs/slides/repulsive_ensembles/make_intro_figures.py
"""

import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import norm, spearmanr

from source_jax.eval.metrics import calibration_curve, combine, fit_variance_scale

OUT = Path(__file__).parent / "assets"
BLUE, PINK, GREEN, GRAY, ORANGE, PURPLE = "#2a6fb0", "#c2185b", "#1baf7a", "#7a7a7a", "#d9780f", "#6f42a8"
TARGETS = ["T", "H$_2$O", "CO$_2$", "CH$_4$", "CO", "NH$_3$"]
NUM = {}
plt.rcParams.update({
    "font.family": "Carlito", "font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16, "legend.fontsize": 13,
    "mathtext.fontset": "custom", "mathtext.rm": "Carlito", "mathtext.it": "Carlito:italic", "mathtext.bf": "Carlito:bold",
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 6, "ytick.major.size": 6, "legend.frameon": False, "axes.linewidth": 1.0, "lines.linewidth": 2, "savefig.dpi": 220,
})


def save(fig, name):
    fig.patch.set_visible(False)  # in cartoon mode the frame of the figure would be drawn as a sketched line
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def cartoon():
    return plt.rc_context({"path.sketch": (1.2, 110, 2), "font.family": "Comic Neue", "font.size": 16, "xtick.top": False, "ytick.right": False})


Z = np.load(OUT / "toy.npz")
g, x, y = Z["grid"], Z["x"], Z["y"]
truth = lambda t: np.sin(1.6 * t) + 0.25 * t  # noqa: E731
noise = lambda t: 0.05 + 0.30 / (1 + np.exp(-2.5 * (t - 1.9)))  # noqa: E731
GAP = (-1.2, 0.8)


def base(ax, dots=True, ylab=True):
    if dots:
        ax.plot(x, y, ".", color="0.35", ms=5, zorder=3)
    ax.plot(g, truth(g), "k--", lw=1.1, zorder=2)
    ax.set(xlim=(-5, 5), ylim=(-3.2, 3.2), xlabel="x", ylabel="y" if ylab else None)


# ---- a network always answers ----
fig, ax = plt.subplots(figsize=(7.2, 4.7), constrained_layout=True)
base(ax)
ax.plot(g, Z["mse"][0, 0], color=PINK, label="one network (MSE)")
ax.plot([], [], ".", color="0.35", label="training data"); ax.plot([], [], "k--", lw=1.1, label="truth")
for xx, t in ((-4.3, "?"), (0.0, "?"), (4.4, "?")):
    ax.text(xx, 2.35, t, fontsize=30, ha="center", color=PINK)
ax.legend(loc="lower right")
save(fig, "intro_number")

# ---- the two kinds ----
mu, s2 = Z["nll"]
sy, st = np.sqrt(s2.mean(0)), mu.std(0, ddof=1)
fig, ax = plt.subplots(figsize=(9.6, 4.9), constrained_layout=True)
base(ax)
mb = mu.mean(0)
tot = np.sqrt(sy**2 + st**2)
ax.fill_between(g, mb - tot, mb + tot, color=BLUE, alpha=0.30, lw=0, label=r"epistemic added")
ax.fill_between(g, mb - sy, mb + sy, color=ORANGE, alpha=0.55, lw=0, label=r"aleatoric")
ax.plot(g, mb, color="k", lw=1.5)
kw = dict(fontsize=15, ha="center", arrowprops=dict(arrowstyle="->", lw=1.2))
ax.annotate("noisy data:\nwide, however much\ndata I take", (2.9, truth(2.9) + 0.35), (3.2, 2.1), color=ORANGE, **kw)
ax.annotate("no data here:\nthe networks disagree", (-0.2, mb[np.argmin(abs(g + 0.2))] - 0.25), (-0.1, -2.6), color=BLUE, **kw)
ax.annotate("clean data:\neverything fine", (-2.4, truth(-2.4) + 0.1), (-3.2, 2.2), color="0.2", **kw)
ax.legend(loc="lower right", bbox_to_anchor=(1, 0))
save(fig, "intro_two_kinds")

# ---- the same with the orange band only (divider of part 2) ----
fig, ax = plt.subplots(figsize=(9.6, 4.9), constrained_layout=True)
base(ax)
ax.fill_between(g, mb - sy, mb + sy, color=ORANGE, alpha=0.55, lw=0, label=r"aleatoric")
ax.plot(g, mb, color="k", lw=1.5)
ax.legend(loc="lower right", bbox_to_anchor=(1, 0))
save(fig, "intro_band_syst")

# ---- more data ----
sc = Z["scan"]
ns = np.unique(sc[:, 0])
m = lambda k: np.array([sc[sc[:, 0] == n, k].mean() for n in ns])  # noqa: E731
xe = np.concatenate([np.linspace(-3.5, -1.2, 100), np.linspace(0.8, 3.5, 117)])
true_noise = np.sqrt((noise(xe) ** 2).mean())
fig, ax = plt.subplots(figsize=(7, 4.7), constrained_layout=True)
ax.axhline(true_noise, color="k", ls="--", lw=1.2); ax.text(6800, true_noise * 1.06, "true noise", ha="right", fontsize=14)
for k, col, lab in ((2, ORANGE, r"$\sigma_{syst}$  (aleatoric)"), (1, BLUE, r"$\sigma_{stat}$  (epistemic)"), (3, GRAY, "actual error of the ensemble mean")):
    ax.plot(sc[:, 0], sc[:, k], "o", ms=4, color=col, alpha=0.5)
    ax.plot(ns, m(k), "-", color=col, label=lab)
i0 = 3
ax.plot(ns, m(1)[i0] * np.sqrt(ns[i0] / ns), ":", color=BLUE, lw=1.3, label=r"$\propto 1/\sqrt{N}$")
ax.set(xscale="log", yscale="log", xlabel="number of training points N", ylabel=r"$\sigma$ (rms over x, data region)")
ax.legend(loc="lower left")
save(fig, "intro_moredata")
NUM["scan_mean"] = {str(int(n)): [float(m(k)[i]) for k in (1, 2, 3)] for i, n in enumerate(ns)}
NUM["true_noise"] = float(true_noise)

# ---- the two terms of the NLL ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.4), constrained_layout=True)
s = np.linspace(0.12, 4, 600)
a1.plot(s, 0.5 / s**2, color=BLUE, label=r"$r^2/2\sigma^2$:  wants large $\sigma$")
a1.plot(s, np.log(s), color=ORANGE, label=r"$\log\sigma$:  wants small $\sigma$")
a1.plot(s, 0.5 / s**2 + np.log(s), "k", lw=2.5, label="sum")
a1.axvline(1, color="0.6", ls=":", lw=1.2); a1.plot(1, 0.5, "ko", ms=8)
a1.text(1.08, -1.5, r"best:  $\sigma=|r|$", fontsize=15)
a1.set(xlim=(0, 4), ylim=(-2, 4), xlabel=r"$\sigma\,/\,|r|$   with  $r=y-\mu$", ylabel="loss (one data point)"); a1.legend(loc="upper right")
for r, col in ((0.1, GREEN), (0.5, BLUE), (2, PINK)):
    a2.plot(s, 0.5 * r**2 / s**2 + np.log(s), color=col, label=f"|r| = {r}")
    if r > 0.12:
        a2.plot(r, 0.5 + np.log(r), "o", color=col, ms=8)
a2.set(xlim=(0, 4), ylim=(-2, 4), xlabel=r"$\sigma$", ylabel="loss (one data point)"); a2.legend(loc="upper right")
save(fig, "intro_nllterms")

# ---- MSE vs NLL ----
fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.4), constrained_layout=True, sharey=True)
rm = np.sqrt(((np.interp(x, g, Z["mse"][0, 0]) - y) ** 2).mean())
NUM["mse_sigma"] = float(rm)
for ax, (mm, ss, col, ti) in zip(axs, ((Z["mse"][0, 0], np.full(g.size, rm), PINK, "MSE: one error bar for everything"), (Z["nll"][0, 0], np.sqrt(Z["nll"][1, 0]), ORANGE, r"NLL: $\sigma(x)$ is learned"))):
    base(ax)
    ax.fill_between(g, mm - ss, mm + ss, color=col, alpha=0.4, lw=0); ax.plot(g, mm, color=col)
    ax.set_title(ti)
axs[1].set_ylabel("")
save(fig, "intro_msenll")

# ---- one NLL network is confident where it has never been ----
fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.4), constrained_layout=True, sharey=True)
for ax, idx, ti in zip(axs, ([0], range(10)), ("one network with $\\sigma(x)$", "ten networks: same data, different random start")):
    base(ax)
    cs = plt.cm.viridis(np.linspace(0, 0.9, 10))
    for i in idx:
        ax.plot(g, mu[i], color=ORANGE if len(idx) == 1 else cs[i], lw=2 if len(idx) == 1 else 1.4)
    if len(idx) == 1:
        ax.fill_between(g, mu[0] - np.sqrt(s2[0]), mu[0] + np.sqrt(s2[0]), color=ORANGE, alpha=0.4, lw=0)
    ax.axvspan(*GAP, color="0.93", zorder=0)
    ax.set_title(ti)
axs[1].set_ylabel("")
save(fig, "intro_ensemble")

# ---- repulsion in the toy ----
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True, sharey=True)
for ax, key, ti in zip(axs, ("nll", "rep", "repgap"), ("no repulsion", r"repulsion, compared at the data points", "repulsion, compared everywhere")):
    base(ax)
    for i in range(10):
        ax.plot(g, Z[key][0, i], color=plt.cm.viridis(i / 11), lw=1.2)
    ax.axvspan(*GAP, color="0.93", zorder=0); ax.set_title(ti); ax.set_ylabel("")
axs[0].set_ylabel("y")
save(fig, "intro_rep_toy")
# the same for the slides: shows where the networks are compared, and beta = 30
from toy_models import make_data  # noqa: E402

fig, axs = plt.subplots(1, 4, figsize=(17, 4.6), constrained_layout=True, sharey=True)
assert np.allclose(x, make_data(160, 1)[0])
xg = np.linspace(-3.5, 3.5, 60)  # xrep of "repgap" in toy_models.py
for ax, key, xr, ti in zip(axs, ("nll", "rep", "repgap", "rep30"), (None, x, xg, x),
                           ("1.  β = 0\nno repulsion", "2.  β = 1, compared at the\n160 training points", "3.  β = 1, compared at 60 points\non an even grid, also in the gap", "4.  β = 30, compared at the\n160 training points")):
    base(ax)
    for i in range(10):
        ax.plot(g, Z[key][0, i], color=plt.cm.viridis(i / 11), lw=1.2)
    ax.axvspan(*GAP, color="0.93", zorder=0); ax.set_title(ti, fontsize=15); ax.set(ylabel="", ylim=(-3.2, 3.2))
    if xr is not None:
        ax.plot(xr, np.full(len(xr), -2.85), "|", color=PINK, ms=13, mew=1.3)
    ax.text(0, -2.45 if xr is not None else -2.95, "compared here:" if xr is not None else "compared: nowhere", color=PINK, ha="center", fontsize=13, zorder=6, bbox=dict(fc="white", ec="none", pad=1, alpha=0.9))
axs[3].annotate("4 of 10 networks\nrun away", (2.75, 2.2), (-1.6, 2.35), fontsize=13, ha="center", va="center", arrowprops=dict(arrowstyle="->", lw=1.2))
axs[2].text(2.6, 2.6, "“no idea”", fontsize=13, ha="center")
axs[0].set_ylabel("y")
save(fig, "intro_rep_toy2")
ingap, indata = (g > GAP[0]) & (g < GAP[1]), ((g > -3.5) & (g < -1.2)) | ((g > 0.8) & (g < 3.5))
NUM["toy_spread"] = {k: [float(Z[k][0].std(0, ddof=1)[w].mean()) for w in (indata, ingap)] for k in ("nll", "rep", "rep30", "repgap")}
NUM["toy_spread_median"] = {k: float(np.median(Z[k][0].std(0, ddof=1)[indata])) for k in ("nll", "rep", "rep30", "repgap")}
away = np.abs(Z["rep30"][0] - truth(g))[:, indata].max(1) > 2
NUM["toy_rep30"] = dict(n_away=int(away.sum()), spread_rest=float(Z["rep30"][0][~away].std(0, ddof=1)[indata].mean()), x_away=float(g[indata][(np.abs(Z["rep30"][0] - truth(g))[:, indata].max(0) > 1)].min()))
assert away.sum() == 4  # written into the figure
right = indata & (g > 2.8)
NUM["toy_rep_right"] = {k: [float(Z[k][0].std(0, ddof=1)[w].mean()) for w in (indata & ~right, right)] for k in ("nll", "rep")}

# ---- particles in a 2D posterior, with and without repulsion ----
def logp(t):
    return -0.5 * ((t[..., 0] / 1.5) ** 2 + ((t[..., 1] - 0.35 * t[..., 0] ** 2 + 0.6) / 0.35) ** 2)


def grad(t):
    u = (t[..., 1] - 0.35 * t[..., 0] ** 2 + 0.6) / 0.35**2
    return np.stack([-t[..., 0] / 1.5**2 + u * 0.7 * t[..., 0], -u], -1)


def flow(t, rep, n=6000, lr=0.004):
    for _ in range(n):
        v = grad(t)
        if rep:
            d = t[:, None] - t[None]
            q = (d**2).sum(-1)
            h = np.median(q[np.triu_indices(len(t), 1)]) / np.log(len(t))
            k = np.exp(-q / h)
            v = v + (2 / h) * (d * k[..., None]).sum(1) / k.sum(1, keepdims=True)
        t = t + lr * v
    return t


r = np.random.default_rng(3)
t0 = r.uniform((-3, -1.5), (3, 3), (12, 2))
gx, gy = np.meshgrid(np.linspace(-3.6, 3.6, 300), np.linspace(-2, 4, 300))
den = np.exp(logp(np.stack([gx, gy], -1)))
fig, axs = plt.subplots(1, 3, figsize=(14, 4.3), constrained_layout=True, sharey=True)
for ax, t, ti in zip(axs, (t0, flow(t0, False), flow(t0, True)), ("random start", "gradient only: all end in the same spot", "gradient + repulsion: they cover the posterior")):
    ax.contourf(gx, gy, den, levels=np.linspace(0.02, 1, 12), cmap="Greys", alpha=0.75)
    ax.plot(*t.T, "o", ms=9, color=BLUE, mec="white", mew=1)
    ax.set(xlabel="weight 1", xlim=(-3.6, 3.6), ylim=(-2, 4), title=ti, xticks=[], yticks=[])
axs[0].set_ylabel("weight 2")
save(fig, "intro_particles")

# ---- from ten networks to a density and a push (1D) ----
r = np.random.default_rng(42)
pos = np.sort(r.normal(0, 1, 10)); t1 = np.linspace(-3.4, 3.4, 600)
h1 = np.median(((pos[:, None] - pos) ** 2)[np.triu_indices(10, 1)]) / np.log(10)
kk = np.exp(-((t1[:, None] - pos) ** 2) / h1) / np.sqrt(np.pi * h1) / 10
K = np.exp(-((pos[:, None] - pos) ** 2) / h1)
push = (2 / h1) * ((pos[:, None] - pos) * K).sum(1) / K.sum(1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.3), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.9, 1]))
a1.fill_between(t1, kk.sum(1), color=GRAY, alpha=0.3, lw=0, label="sum of the bumps = estimate of q")
for i in range(10):
    a1.plot(t1, kk[:, i], color="0.45", lw=1.1, label="one bump (kernel k) per network" if i == 0 else None)
    a1.annotate("", (pos[i] + 0.28 * push[i], -0.04 - 0.022 * (i % 3)), (pos[i], -0.04 - 0.022 * (i % 3)), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.4, mutation_scale=15, shrinkA=0, shrinkB=0))
a1.plot(pos, np.zeros(10), "o", ms=9, color="k", zorder=5, clip_on=False, label="the ten networks")
a1.plot([], [], color=BLUE, lw=2.4, label="push: down the slope of log q")
a1.axhline(0, color="k", lw=0.8)
a1.set(xlim=(-3.4, 3.4), ylim=(-0.13, 0.62), yticks=[], xlabel=r"weight $\theta$", ylabel="density"); a1.legend(loc="upper left", ncol=2)
d1 = np.linspace(0, 3.2, 300)
a2.plot(d1, d1 * np.exp(-(d1**2)), color=BLUE)
a2.set(xlim=(0, 3.2), ylim=(0, 0.5), yticks=[], xlabel=r"distance to the neighbour  $/\,\sqrt{h}$", ylabel="push from this neighbour")
a2.annotate("same place:\nno direction", (0.04, 0.03), (0.28, 0.06), fontsize=13, va="center"); a2.text(0.95, 0.43, "close: strongest", fontsize=13); a2.text(2.15, 0.06, "far: forgotten", fontsize=13)
save(fig, "intro_kde")

# ---- same function, different weights ----
with cartoon():
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9), constrained_layout=True)
    for ax, order, ti in zip(axs, ((0, 1, 2), (2, 0, 1)), ("network A", "network B: shuffled")):
        cols = [BLUE, ORANGE, GREEN]
        for k, c in enumerate(order):
            yy = 1 - k
            ax.plot([0, 1.5], [0, yy], color=cols[c], lw=2.5, zorder=1); ax.plot([1.5, 3], [yy, 0], color=cols[c], lw=2.5, zorder=1)
            ax.plot(1.5, yy, "o", ms=30, color=cols[c], zorder=2)
        ax.plot([0, 3], [0, 0], "o", ms=30, color="0.3", ls="", zorder=2)
        ax.text(0, -0.42, "x", ha="center", fontsize=20); ax.text(3, -0.42, "f(x)", ha="center", fontsize=20)
        ax.set_title(ti, fontsize=20); ax.set(xlim=(-0.4, 3.4), ylim=(-1.4, 1.4)); ax.axis("off")
    save(fig, "intro_permute")

# ---- what the network does (cartoon) ----
sp = pd.read_csv("data/cleaned_up_version/train_test_split/spectra_test.csv", nrows=400).to_numpy()
run = Path("runs/2026_11_24_nodropout/out/beta0_seed0")
zt, zv = np.load(run / "predictions_test.npz"), np.load(run / "predictions_val.npz")
p, lab = zt["predictions"].astype(float), zt["labels"].astype(float)
c = combine(p, var_scale=fit_variance_scale(zv["predictions"], zv["labels"]))
ex = int(np.argmin(np.abs(c["s2_tot"][:400, 4] - np.median(c["s2_tot"][:, 4]))))
NUM["example_row"] = ex
fig, axs = plt.subplots(1, 3, figsize=(14, 3.7), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.7, 1, 1]))
axs[0].plot(np.arange(1, 52), 100 * sp[ex], "o-", ms=4, color="k", lw=1)
axs[0].set(xlabel="wavelength bin", ylabel="transit depth [%]", title="in: one simulated test spectrum")
for ax, j, lb in zip(axs[1:], (0, 1), ("T [K]", r"log$_{10}$ X(H$_2$O)")):
    s_ = np.sqrt(c["s2_tot"][ex, j]); t = np.linspace(-5, 5, 300) * s_ + c["mu"][ex, j]
    ax.fill_between(t, norm.pdf(t, c["mu"][ex, j], s_), color=BLUE, alpha=0.35, lw=0)
    ax.axvline(lab[ex, j], color="k", ls="--"); ax.set(xlabel=lb, yticks=[], ylim=(0, None), title="out: a distribution")
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
axs[1].text(0.03, 0.9, "dashed: truth", transform=axs[1].transAxes, fontsize=13)
save(fig, "intro_spectrum")

# ---- real data: sigma depends on how much the spectrum knows ----
raw = combine(p)
fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)
for ax, (xv, j, xl, yl) in zip(axs, ((lab[:, 5], 5, r"true log$_{10}$ X(NH$_3$)", r"NH$_3$ [dex]"), (lab[:, 0], 0, "true T [K]", "T [K]"))):
    ed = np.quantile(xv, np.linspace(0, 1, 16)); mid = 0.5 * (ed[1:] + ed[:-1]); w = np.clip(np.digitize(xv, ed) - 1, 0, 14)
    med = lambda a: np.array([np.median(a[w == k]) for k in range(15)])  # noqa: E731
    e_ = np.abs(raw["mu"][:, j] - lab[:, j])
    ax.plot(mid, med(np.sqrt(raw["s2_syst"][:, j])), "o-", color=ORANGE, label=r"$\sigma_{syst}$")
    ax.plot(mid, med(np.sqrt(raw["s2_stat"][:, j])), "s-", color=BLUE, label=r"$\sigma_{stat}$")
    ax.plot(mid, med(e_) / 0.6745, "--", color="k", lw=1.3, label="actual error (median / 0.67)")
    ax.set(yscale="log", xlabel=xl, ylabel=yl); ax.legend(loc="best")
    NUM[f"info_{j}"] = dict(mid=mid.tolist(), syst=med(np.sqrt(raw["s2_syst"][:, j])).tolist(), stat=med(np.sqrt(raw["s2_stat"][:, j])).tolist(), err=(med(e_) / 0.6745).tolist())
save(fig, "intro_info")

# the same for the slides: says where the sigmas come from, and how many training planets there are
from source_jax.data import load_dataset  # noqa: E402

ds = load_dataset()
ytr = ds.scaler.inverse_mu(ds.y_train.astype(float))
fig, axs = plt.subplots(2, 2, figsize=(13, 5.5), constrained_layout=True, sharex="col", gridspec_kw=dict(height_ratios=[1, 2.5]))
for (at, ax), (j, xl, yl, hb, ul) in zip(axs.T, ((5, r"true log$_{10}$ X(NH$_3$)", r"NH$_3$ [dex]", np.arange(-9, -3.9, 0.25), "0.25 dex"), (0, "true T [K]", "T [K]", np.arange(100, 5700, 200), "200 K"))):
    q = NUM[f"info_{j}"]
    at.hist(ytr[:, j], bins=hb, color="0.75", edgecolor="white", lw=0.6)
    at.set(ylabel="training\nplanets"); at.text(0.98, 0.86 if j == 0 else 0.1, f"per {ul}", transform=at.transAxes, ha="right", va="top" if j == 0 else "bottom", fontsize=13, color="0.25")
    h0, h1_, h2 = [], [], []
    l1, = ax.plot(q["mid"], q["syst"], "o-", color=ORANGE); l2, = ax.plot(q["mid"], q["stat"], "s-", color=BLUE); l3, = ax.plot(q["mid"], q["err"], "--", color="k", lw=1.3)
    ax.set(yscale="log", xlabel=xl, ylabel=yl)
axs[0, 1].axvspan(2000, 5700, color=PINK, alpha=0.08, lw=0); axs[1, 1].axvspan(2000, 5700, color=PINK, alpha=0.08, lw=0)
axs[0, 1].text(2100, 0.55 * axs[0, 1].get_ylim()[1], "only 10 % of the planets", color=PINK, fontsize=14)
axs[0, 1].set_xlim(100, 4100); axs[0, 0].set_xlim(-9.05, -3.95)
fig.legend([l1, l2, l3], [r"$\sigma_{syst}$: learned with the NLL loss" + "\n(mean of the ten networks' $\\sigma_i^2$)", r"$\sigma_{stat}$: spread of the ensemble" + "\n(variance of the ten networks' $\\mu_i$)", "actual error of the ensemble mean\n(median |error| / 0.67)"], loc="outside upper center", ncols=3, fontsize=14)
save(fig, "intro_info2")
NUM["frac_T_gt2000"] = float((ytr[:, 0] > 2000).mean())

# ---- averaging correlated errors ----
rho = np.linspace(0, 1, 200)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.4), constrained_layout=True)
Ms = np.arange(1, 31)
for q, col in ((0.0, GREEN), (0.5, BLUE), (0.95, PINK)):
    a1.plot(Ms, np.sqrt(q + (1 - q) / Ms), "o-", ms=4, color=col, label=rf"$\rho$ = {q:g}")
a1.set(xlabel="number of networks M", ylabel="error of the mean / error of one", ylim=(0, 1.05)); a1.legend(loc="upper right", bbox_to_anchor=(1, 0.93))
pw = lambda q: np.sqrt((q + (1 - q) / 10) / (1 + (1 - q) * 0.9))  # noqa: E731
a2.plot(rho, pw(rho), color="k"); a2.axhline(1, color="0.5", ls="--", lw=1)
a2.axvspan(0.45, 0.68, color=BLUE, alpha=0.25, lw=0); a2.axvspan(0.85, 0.95, color=GRAY, alpha=0.35, lw=0)
a2.text(0.565, 0.12, "our networks\nno dropout", ha="center", color=BLUE, fontsize=13); a2.text(0.90, 0.12, "with\ndropout", ha="center", color="0.3", fontsize=13)
a2.set(xlabel=r"correlation of the networks' pulls  $\rho$", ylabel="expected pull width of the ensemble", xlim=(0, 1), ylim=(0, 1.1))
save(fig, "intro_corr")

# ---- dropout (cartoon) ----
with cartoon():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True)
    r = np.random.default_rng(5)
    for ax, drop, ti in zip(axs, (True, False), ("training: every pass kills 10 %", "use: everybody is back")):
        L = [np.linspace(-1, 1, k) if k > 1 else np.zeros(1) for k in (4, 7, 7, 1)]
        dead = [set(), {1, 4} if drop else set(), {5} if drop else set(), set()]
        for a in range(3):
            for i, ya in enumerate(L[a]):
                for j, yb in enumerate(L[a + 1]):
                    if i not in dead[a] and j not in dead[a + 1]:
                        ax.plot([a, a + 1], [ya, yb], color="0.8", lw=0.8, zorder=1, sketch_params=None)
        for a in range(4):
            for i, ya in enumerate(L[a]):
                d = i in dead[a]
                ax.plot(a, ya, "x" if d else "o", ms=15, color=PINK if d else (BLUE if a in (1, 2) else "0.3"), mew=4 if d else 1, zorder=3)
        ax.text(3.25, 0, "wobbly\noutput" if drop else "quiet\noutput", va="center", fontsize=18, color=PINK if drop else BLUE)
        ax.set_title(ti, fontsize=19); ax.set(xlim=(-0.3, 4.3), ylim=(-1.25, 1.25)); ax.axis("off")
    save(fig, "intro_dropout")

# ---- experts (cartoon) ----
with cartoon():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True, sharey=True)
    r = np.random.default_rng(1)
    for ax, sd, w, ti, col in ((axs[0], 0.12, 1.2, "everybody agrees that it is uncertain", ORANGE), (axs[1], 1.1, 0.25, "everybody is sure, of something else", BLUE)):
        m_ = r.normal(0, sd, 7)
        ax.errorbar(m_, np.arange(7), xerr=w, fmt="o", ms=10, color=col, capsize=5, lw=2)
        ax.set_title(ti, fontsize=19); ax.set(xlim=(-3, 3), yticks=np.arange(7), xlabel="answer", xticks=[])
        ax.set_yticklabels([f"expert {k + 1}" for k in range(7)])
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        ax.patch.set_visible(False)
    save(fig, "intro_experts")

# ---- equations (LaTeX) ----
EQ = {
    "ieq_like": r"p(D\,|\,\theta)=\prod_{n=1}^{N}\frac{1}{\sqrt{2\pi\,\sigma_n^2}}\;\exp\!\left[-\frac{(y_n-\mu_n)^2}{2\sigma_n^2}\right]\qquad \mu_n=\mu_\theta(x_n),\;\;\sigma_n=\sigma_\theta(x_n)",
    "ieq_log": r"-\log p(D\,|\,\theta)=\sum_{n}\left[\,{\color{bb}\frac{(y_n-\mu_n)^2}{2\sigma_n^2}}+{\color{oo}\frac12\log\sigma_n^2}\,\right]+\text{const}",
    "ieq_bayes": r"p(\theta\,|\,D)=\frac{p(D\,|\,\theta)\;p(\theta)}{p(D)}\quad\Rightarrow\quad -\log p(\theta\,|\,D)=\underbrace{-\log p(D\,|\,\theta)}_{\text{NLL}}\;\underbrace{-\log p(\theta)}_{\text{weight decay}}\;+\;\text{const}",
    "ieq_mse": r"\sigma_n=\sigma=\text{const}\quad\Rightarrow\quad -\log p(D\,|\,\theta)=\frac{1}{2\sigma^2}\sum_n (y_n-\mu_n)^2+\text{const}\;=\;\text{MSE}\times\text{const}+\text{const}",
    "ieq_prior": r"p(\theta)=\mathcal N(0,\sigma_0^2)\quad\Rightarrow\quad -\log p(\theta)=\frac{1}{2\sigma_0^2}\sum_k\theta_k^2+\text{const}",
    "ieq_lap": r"p(y\,|\,x)\propto\frac1b\,e^{-|y-\mu|/b}\quad\Rightarrow\quad \frac{|y-\mu|}{b}+\log b\;\;\;\text{(L1 loss)}",
    "ieq_sopt": r"\frac{\partial}{\partial\sigma^2}\,\mathbb{E}\!\left[\frac{(y-\mu)^2}{2\sigma^2}+\frac12\log\sigma^2\right]=-\frac{\mathbb{E}[(y-\mu)^2]}{2\sigma^4}+\frac{1}{2\sigma^2}=0\;\;\Rightarrow\;\;\boxed{\;\sigma^2(x)=\mathbb{E}\!\left[(y-\mu)^2\,\big|\,x\right]\;}",
    "ieq_grad": r"\frac{\partial\mathcal L}{\partial\mu}=\frac{\mu-y}{\sigma^2}",
    "ieq_pred": r"p(y\,|\,x,D)=\int d\theta\;{\color{oo}p(y\,|\,x,\theta)}\;{\color{bb}p(\theta\,|\,D)}\;\approx\;\frac1M\sum_{i=1}^{M}p(y\,|\,x,\theta_i)",
    "ieq_tot": r"\sigma_{\rm tot}^2(x)=\underbrace{{\color{oo}\frac1M\sum_i\sigma_i^2(x)}}_{\sigma_{\rm syst}^2\ \text{(aleatoric)}}\;+\;\underbrace{{\color{bb}\mathrm{Var}_i\,\mu_i(x)}}_{\sigma_{\rm stat}^2\ \text{(epistemic)}}\qquad \bar\mu=\frac1M\sum_i\mu_i",
    "ieq_flow": r"\underbrace{\frac{d\theta}{dt}}_{\substack{\text{how the weights}\\\text{move in training}}}\;=\;\underbrace{{\color{oo}\nabla_{\!\theta}\log p(\theta|D)}}_{\text{pull: towards better fits}}\;\;\underbrace{{\color{bb}-\,\nabla_{\!\theta}\log q(\theta)}}_{\text{push: away from the crowd}}",
    "ieq_step": r"\theta\;\leftarrow\;\theta-\eta\left[\,{\color{oo}\nabla_{\!\theta}\mathcal L(\theta)}+{\color{bb}\nabla_{\!\theta}\log q(\theta)}\,\right]\qquad\quad {\color{oo}\mathcal L(\theta)=-\log p(\theta|D)}=\text{NLL}+\text{weight decay}",
    "ieq_kdeq": r"q(\theta)\approx\frac1M\sum_{j=1}^{M} k(\theta,\theta_j),\quad k(\theta,\theta_j)=e^{-\|\theta-\theta_j\|^2/h}\;\;\Rightarrow\;\; {\color{bb}-\nabla_{\!\theta}\log q\,\big|_{\theta_i}}=\frac2h\,\frac{\sum_j(\theta_i-\theta_j)\,k(\theta_i,\theta_j)}{\sum_jk(\theta_i,\theta_j)}",
    "ieq_box": r"\boxed{\;\sigma^2(x)=\mathbb{E}\!\left[(y-\mu)^2\,\big|\,x\right]\;}",
    "ieq_cov": r"\text{coverage}(\pm1\sigma)=\frac{\text{spectra with }|y-\mu|\le\sigma}{\text{all spectra}}",
    "ieq_ence": r"\text{ENCE}=\frac1K\sum_{k=1}^{K}\frac{\left|\,\sigma_k-\text{RMSE}_k\,\right|}{\sigma_k}",
    "ieq_kl": r"\text{minimize }\;\mathrm{KL}(q\,\|\,p)=\int d\theta\;q\,\log\frac{q}{p}\quad\Rightarrow\quad \dot\theta=\underbrace{{\color{oo}\nabla\log p(\theta|D)}}_{\text{downhill in the loss}}\;\underbrace{{\color{bb}-\,\nabla\log q(\theta)}}_{\text{away from the crowd}}",
    "ieq_kde": r"q(\theta)\approx\frac1M\sum_j k(\theta,\theta_j),\;\; k=e^{-\|\theta-\theta_j\|^2/h}\quad\Rightarrow\quad -\nabla\log q\,\big|_{\theta_i}=\frac2h\,\frac{\sum_j(\theta_i-\theta_j)\,k(\theta_i,\theta_j)}{\sum_jk(\theta_i,\theta_j)}",
    "ieq_loss": r"\mathcal L=\sum_{i=1}^{M}\underbrace{{\color{oo}\mathcal L_{\rm NLL}(\theta_i)}}_{\text{fit the data}}\;+\;\underbrace{\frac{\beta}{N_{\rm train}}}_{\text{how much}}\;\sum_{i=1}^{M}\underbrace{{\color{bb}\log\sum_{j=1}^{M}\exp\!\left(-\frac{\|f_i-\mathrm{sg}(f_j)\|^2}{h}\right)}}_{\text{keep your distance}}",
    "ieq_h": r"h=\mathrm{median}_{i<j}\,\|f_i-f_j\|^2\,/\,\log M",
    "ieq_pull": r"t=\frac{\mu-y}{\sigma}",
    "ieq_drop": r"\sigma^2=\underbrace{s^2}_{\text{real error}}+\underbrace{d^2}_{\text{dropout noise}}\quad\Rightarrow\quad\text{pull width in use}=\frac{s}{\sqrt{s^2+d^2}}<1",
    "ieq_corr": r"\mathrm{Var}(\bar e)=s^2\left[\rho+\frac{1-\rho}{M}\right]\qquad\quad \text{pull}^2=\frac{\rho+(1-\rho)/M}{1+(1-\rho)(1-1/M)}",
}
HEAD = r"\documentclass[border=1pt,varwidth=60cm]{standalone}\usepackage{amsmath,amssymb,xcolor}\definecolor{oo}{HTML}{D9780F}\definecolor{bb}{HTML}{2A6FB0}\begin{document}"
with tempfile.TemporaryDirectory() as d:
    for n, tex in EQ.items():
        (Path(d) / "e.tex").write_text(HEAD + r"$\displaystyle " + tex + r"$\end{document}")
        q = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "e.tex"], cwd=d, capture_output=True, text=True)
        if q.returncode:
            raise RuntimeError(n + q.stdout[-800:])
        subprocess.run(["pdftocairo", "-png", "-singlefile", "-transp", "-r", "600", "e.pdf", str(OUT / n)], cwd=d, check=True)

(OUT / "sizes.json").write_text(json.dumps({q.stem: Image.open(q).size for q in sorted(OUT.glob("*.png"))}))
(OUT / "intro_numbers.json").write_text(json.dumps(NUM, indent=1))
print(json.dumps({k: v for k, v in NUM.items() if not k.startswith("info")}))
