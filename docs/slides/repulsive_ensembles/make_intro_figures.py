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
ingap, indata = (g > GAP[0]) & (g < GAP[1]), ((g > -3.5) & (g < -1.2)) | ((g > 0.8) & (g < 3.5))
NUM["toy_spread"] = {k: [float(Z[k][0].std(0, ddof=1)[w].mean()) for w in (indata, ingap)] for k in ("nll", "rep", "rep30", "repgap")}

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

# ---- pulls and coverage ----
r = np.random.default_rng(0)
z = r.standard_normal(20000)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.5), constrained_layout=True)
bins = np.linspace(-5, 5, 101)
for f, col, lb in ((2.5, BLUE, r"$\sigma$ 2.5$\times$ too large"), (1, "k", "just right"), (0.5, PINK, r"$\sigma$ 2$\times$ too small")):
    a1.hist(z / f, bins=bins, density=True, histtype="step", color=col, lw=2, label=f"{lb}: width {1 / f:.1f}")
    gam = np.linspace(0, 0.999, 200)
    a2.plot(gam, 2 * norm.cdf(norm.ppf((1 + gam) / 2) * f) - 1, color=col)
a1.set(xlabel=r"pull  $(\mu-y)/\sigma$", ylabel="density", xlim=(-5, 5)); a1.legend(loc="upper right", fontsize=12)
a1.set_ylim(0, 1.35)
a2.axvline(0.683, color="0.5", ls=":", lw=1.2); a2.text(0.70, 0.04, r"$1\sigma$")
a2.text(0.25, 0.85, "too cautious", color=BLUE, ha="center"); a2.text(0.62, 0.22, "too cocky", color=PINK, ha="left")
a2.set(xlabel="I claim: the truth is inside with probability …", ylabel="it actually is in …", xlim=(0, 1), ylim=(0, 1.01))
save(fig, "intro_pulls")

# ---- right on average is not enough ----
st_ = np.exp(r.normal(0, 0.8, 20000)); e = st_ * r.standard_normal(20000)
const = np.full_like(st_, np.sqrt((st_**2).mean()))
half = np.sqrt((st_**2).mean()) * (st_ / np.sqrt((st_**2).mean())) ** 0.45
half *= np.sqrt(np.mean((e / half) ** 2))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.4), constrained_layout=True)
for s_, col, lb in ((half, BLUE, "timid: underestimates the differences"), (st_, "k", "knows easy from hard")):
    a1.hist(e / s_, bins=bins, density=True, histtype="step", color=col, lw=2, label=f"{lb} (width {np.std(e / s_):.2f})")
    o = np.array_split(np.argsort(s_), 15)
    a2.plot([np.sqrt((s_[k] ** 2).mean()) for k in o], [np.sqrt((e[k] ** 2).mean()) for k in o], "o-", color=col)
a1.set(xlabel="pull", ylabel="density", xlim=(-5, 5), ylim=(0, 0.75)); a1.legend(loc="upper center", fontsize=12)
li = (0.12, 12)
a2.plot(li, li, "--", color="0.5", lw=1.2); a2.set(xscale="log", yscale="log", xlabel=r"claimed $\sigma$ (in bins)", ylabel="actual rms error in the bin", xlim=li, ylim=li)
save(fig, "intro_ence")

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
