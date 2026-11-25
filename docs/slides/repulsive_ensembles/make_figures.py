"""
Figures and equations for repulsive_ensembles.pptx, computed from the saved predictions of slice 002.
Writes assets/*.png, assets/sizes.json and assets/numbers.json (numbers quoted on the slides).
Run from the repo root:
    JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python docs/slides/repulsive_ensembles/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from PIL import Image
from scipy.stats import norm

from source_jax.eval.metrics import calibration_curve, combine, fit_variance_scale, reliability, summary

OUT = Path(__file__).parent / "assets"
OUT.mkdir(exist_ok=True)
RUNS = Path("runs/2026_11_11_jax_ensemble/out")
TORCH = Path("runs/2025_09_10/out/ensemble/ensemble_2/test_predictions/jax_repredict")
TARGETS = ["T", "H$_2$O", "CO$_2$", "CH$_4$", "CO", "NH$_3$"]
X6 = np.arange(6)
BLUE, PINK, GREEN = "#2a6fb0", "#c2185b", "#1baf7a"  # mu, loglik, mu_logs2
GRAY, ORANGE, PURPLE = "#7a7a7a", "#d9780f", "#6f42a8"  # (a), (a+d), (c+d)
NUM = {}

plt.rcParams.update({
    "font.family": "Carlito", "font.size": 15, "axes.labelsize": 16, "legend.fontsize": 13,
    "mathtext.fontset": "custom", "mathtext.rm": "Carlito", "mathtext.it": "Carlito:italic", "mathtext.bf": "Carlito:bold",
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 6, "ytick.major.size": 6, "xtick.minor.size": 3, "ytick.minor.size": 3,
    "legend.frameon": False, "axes.linewidth": 1.0, "lines.linewidth": 2, "savefig.dpi": 250,
})


def load(run, split="test"):
    z = np.load((RUNS / run if isinstance(run, str) else run) / f"predictions_{split}.npz")
    return {k: z[k].astype(np.float64) for k in z.files}


def meta_nll(run):
    return float(np.mean(json.loads((RUNS / run / "meta.json").read_text())["best_val_nll"][:10]))


def history(run):
    return [json.loads(line) for line in (RUNS / run / "history.jsonl").read_text().splitlines()]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def target_axis(ax):
    ax.set_xticks(X6, TARGETS)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlim(-0.6, 5.6)


def rng(a):
    return [float(np.min(a)), float(np.max(a))]


b0, b0v = load("beta0_seed0"), load("beta0_seed0", "val")
p, y = b0["predictions"], b0["labels"]
c = combine(p)
err = p[..., 0] - y

# ---- 1. the problem: PyTorch ensemble_2, standard combination ----
tp, ty = (lambda z: (z["predictions"], z["labels"]))(load(TORCH))
tc = combine(tp)
pull = (tc["mu"] - ty) / np.sqrt(tc["s2_tot"])
gam, emp = calibration_curve(tc["mu"], tc["s2_tot"], ty, 101)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.7), constrained_layout=True)
a1.fill_between(gam, emp.min(1), emp.max(1), color=GRAY, alpha=0.3, lw=0, label="range of the 6 targets")
a1.plot(gam, emp.mean(1), color=GRAY, label="mean of the 6 targets")
a1.plot([0, 1], [0, 1], "k--", lw=1, label="calibrated")
a1.axvline(0.683, color="k", lw=0.8, ls=":")
a1.text(0.70, 0.04, r"$1\sigma$", fontsize=15)
a1.set(xlabel="nominal coverage", ylabel="observed coverage", xlim=(0, 1), ylim=(0, 1.01))
a1.legend(loc="lower right", bbox_to_anchor=(0.69, 0.0))
bins = np.linspace(-4, 4, 121)
for j, col in zip((0, 2, 5), (BLUE, GREEN, PINK)):
    a2.hist(pull[:, j], bins=bins, density=True, histtype="step", color=col, lw=1.8, label=f"{TARGETS[j]}:  std = {pull[:, j].std():.2f}")
t = np.linspace(-4, 4, 300)
a2.plot(t, norm.pdf(t), "k--", lw=1.2, label=r"$\mathcal{N}(0,1)$")
a2.set(xlabel=r"pull  $(\bar\mu-y)/\sigma_{tot}$", ylabel="density", xlim=(-4, 4))
a2.legend(loc="upper right")
for a in (a1, a2):
    a.xaxis.set_minor_locator(AutoMinorLocator()); a.yaxis.set_minor_locator(AutoMinorLocator())
save(fig, "fig_problem")
NUM["torch"] = dict(cov68=rng((np.abs(pull) <= 1).mean(0)), pull=rng(pull.std(0)),
                    stat_over_syst=rng(np.sqrt(tc["s2_stat"].mean(0) / tc["s2_syst"].mean(0))))

# ---- 2. port validation: RMSE ratio + member val NLL vs epoch ----
h0 = history("beta0_seed0")
ep = np.array([r["epoch"] for r in h0])
val, trn = np.array([r["val_nll"] for r in h0])[:, :10], np.array([r["train_nll"] for r in h0])[:, :10]
rm_j, rm_t = np.sqrt(((c["mu"] - y) ** 2).mean(0)), np.sqrt(((tc["mu"] - ty) ** 2).mean(0))
NUM["rmse_jax"], NUM["rmse_torch"] = rm_j.tolist(), rm_t.tolist()
fig, ax = plt.subplots(figsize=(6.6, 4.6), constrained_layout=True)
ax.plot(ep, val, color=BLUE, lw=0.9, alpha=0.7)
ax.plot([], [], color=BLUE, label="JAX, 10 members")
ax.axhline(-17.745, color="k", ls="--", lw=1.2, label="PyTorch members (mean of 15)")
ax.set(xlabel="epoch", ylabel="validation NLL per member", ylim=(-18.2, -9), xlim=(0, 123))
ax.legend(loc="upper right")
ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
save(fig, "fig_port")

# ---- 3. diagnosis: the single members are already too wide, and their errors are nearly identical ----
pm = (err / np.sqrt(p[..., 1])).std((0, 1))
pt = ((c["mu"] - y) / np.sqrt(c["s2_tot"])).std(0)
pear = np.array([np.mean([np.corrcoef(err[a, :, j], err[b, :, j])[0, 1] for a in range(10) for b in range(a)]) for j in X6])
gain = rm_j / np.sqrt((err**2).mean(1)).mean(0)
NUM["diag"] = dict(member_pull=rng(pm), ens_pull=rng(pt), pearson=rng(pear), gain=rng(gain))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.8, 4.6), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.15, 1]))
a1.axhline(1, color="k", ls="--", lw=1.2); a1.text(5.5, 0.965, "calibrated", ha="right", va="top", fontsize=13)
a1.plot(X6 - 0.1, pm, "o", ms=9, color=BLUE, label=r"single members  $(\mu_i-y)/\sigma_i$")
a1.plot(X6 + 0.1, pt, "s", ms=9, color=GRAY, label=r"ensemble  $(\bar\mu-y)/\sigma_{tot}$")
a1.set(ylabel="pull width (std)", ylim=(0, 1.1)); target_axis(a1); a1.legend(loc="upper left", bbox_to_anchor=(0, 0.9))
a1.yaxis.set_minor_locator(AutoMinorLocator())
a2.plot(err[0, :, 0], err[1, :, 0], ".", ms=3, color=BLUE, alpha=0.35, rasterized=True)
lim = 1500
a2.plot([-lim, lim], [-lim, lim], "k--", lw=1)
a2.set_xscale("symlog", linthresh=10); a2.set_yscale("symlog", linthresh=10)
tk = [-1000, -100, -10, 0, 10, 100, 1000]
for s in ("x", "y"):
    getattr(a2, f"set_{s}ticks")(tk, ["−1000", "−100", "−10", "0", "10", "100", "1000"])
a2.set(xlabel=r"member 0:  $\mu_T-T$  [K]", ylabel=r"member 1:  $\mu_T-T$  [K]", xlim=(-lim, lim), ylim=(-lim, lim))
a2.tick_params(axis="x", labelsize=13); a2.tick_params(axis="y", labelsize=13)
save(fig, "fig_diagnosis")

# ---- 4. dropout: train vs validation NLL ----
fig, ax = plt.subplots(figsize=(6.6, 4.7), constrained_layout=True)
ax.plot(ep, trn.mean(1), color=ORANGE, label="training NLL (dropout on, batch BN)")
ax.plot(ep, val.mean(1), color=BLUE, label="validation NLL (dropout off)")
ax.set(xlabel="epoch", ylabel="NLL, mean of 10 members", ylim=(-18.4, -9), xlim=(0, 123)); ax.legend(loc="upper right")
ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
save(fig, "fig_dropout")
NUM["trainval"] = [float(trn[-1].mean()), float(val[-1].mean())]

# ---- 5. beta scan ----
ref = meta_nll("beta0_seed0")
scan = {
    r"$\mu$": (BLUE, "o", [(1, "beta1_mu_seed0"), (1e2, "beta100_mu_seed0"), (1e3, "beta1000_mu_seed0"), (1e4, "beta1e4_mu_seed0"), (1e5, "beta1e5_mu_seed0")]),
    r"$(\mu,\log\sigma^2)$": (GREEN, "s", [(1e3, "beta1000_mulogs2_seed0"), (1e4, "beta1e4_mulogs2_seed0"), (1e5, "beta1e5_mulogs2_seed0")]),
    r"log-likelihood": (PINK, "D", [(1e3, "beta1000_loglik_seed0"), (1e4, "beta1e4_loglik_seed0"), (1e4, "beta1e4_loglik_seed1"), (1e4, "beta1e4_loglik_seed2"), (1e5, "beta1e5_loglik_seed0")]),
}
fig, ax = plt.subplots(figsize=(7.4, 5.0), constrained_layout=True)
ax.axhline(0, color="k", lw=1, ls="--")
NUM["scan"] = {}
for lab, (col, mk, pts) in scan.items():
    d = [meta_nll(r) - ref for _, r in pts]
    NUM["scan"].update({r: x for (_, r), x in zip(pts, d)})
    xs = sorted({b for b, _ in pts})
    ax.plot(xs, [np.mean([di for (b, _), di in zip(pts, d) if b == x]) for x in xs], color=col, lw=1.4)
    ax.plot([b for b, _ in pts], d, mk, ms=8, color=col, mec="white", mew=0.8, label=lab)
ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.2, linscale=2.2)
ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2, 1], ["−0.2", "−0.1", "0", "0.1", "0.2", "1"])
ax.minorticks_on()
ax.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator([-0.15, -0.05, 0.05, *np.arange(0.3, 1, 0.1), 2, 3, 4]))
ax.set(xlabel=r"repulsion strength $\beta$", ylabel=r"$\Delta$ member validation NLL  (vs $\beta=0$)", xlim=(0.6, 2e5), ylim=(-0.2, 5))
ax.text(0.8, 0.018, r"worse $\uparrow$", fontsize=13); ax.text(0.8, -0.045, r"better $\downarrow$", fontsize=13)
ax.legend(loc="upper left", title="repulsion space")
save(fig, "fig_scan")

# ---- 6. collapse in mu space ----
m4 = load("beta1e4_mu_seed0")["predictions"]
frac0 = (np.abs(err[..., 0]) > 1000).mean(1) * 100
frac4 = (np.abs(m4[..., 0, 0] - y[:, 0]) > 1000).mean(1) * 100
NUM["collapse"] = dict(frac=frac4.tolist(), frac0=rng(frac0), med=rng(np.median(np.abs(m4[..., 0, 0] - y[:, 0]), 1)))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)
mi = np.arange(10)
a1.plot(mi, frac0, "o", ms=8, mfc="white", mec=GRAY, mew=1.6, label=r"$\beta=0$")
a1.plot(mi, frac4, "o", ms=8, color=BLUE, label=r"$\mu$ repulsion, $\beta=10^4$")
a1.set(xlabel="member", ylabel=r"spectra with $|\mu_T-T|>1000$ K  [%]", ylim=(-0.2, 5)); a1.set_xticks(mi); a1.legend(loc="upper right")
a1.yaxis.set_minor_locator(AutoMinorLocator())
for run, lab, col, ls in [("beta1e5_mu_seed0", r"$\mu$, $\beta=10^5$", BLUE, "-"), ("beta1e4_mu_seed0", r"$\mu$, $\beta=10^4$", BLUE, "--"),
                          ("beta1000_mu_seed0", r"$\mu$, $\beta=10^3$", BLUE, ":"), ("beta1e4_loglik_seed0", r"log-lik., $\beta=10^4$", PINK, "-")]:
    h = history(run); a2.semilogy([r["epoch"] for r in h], [r["h"] for r in h], color=col, ls=ls, label=lab)
    NUM.setdefault("h_end", {})[run] = h[-1]["h"]
a2.set(xlabel="epoch", ylabel=r"kernel bandwidth $h$", xlim=(0, 123), ylim=(1e-1, 1e19)); a2.legend(loc="upper left", ncol=2)
save(fig, "fig_collapse")

# ---- 7. loglik 1e4: members' test NLL and RMSE, against the weak-repulsion scatter ----
WEAK = ["beta0_seed0", "beta0_gsig_seed0", "beta1_mu_seed0", "beta100_mu_seed0", "beta1000_mu_seed0", "beta1000_mulogs2_seed0", "beta1000_loglik_seed0"]
LL = [f"beta1e4_loglik_seed{i}" for i in range(3)]
stats = {}
for r in WEAK + LL + ["beta1e5_loglik_seed0"]:
    z, zv = load(r), load(r, "val")
    q = z["predictions"]
    s = summary(q, y, var_scale=fit_variance_scale(zv["predictions"], zv["labels"]))
    nll = 0.5 * ((q[..., 0] - y) ** 2 / q[..., 1] + np.log(q[..., 1]))
    stats[r] = dict(test_nll=float(nll.sum(-1).mean()), rmse=np.array(list(s["rmse"].values())),
                    nll_ad=float(sum(s["nll"].values())), statpull=np.array(list(s["pull_stat_std"].values())),
                    ratio=np.sqrt(combine(q)["s2_stat"].mean(0) / combine(q)["s2_syst"].mean(0)))
base = stats["beta0_seed0"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.7]))
for i, (grp, col, mk) in enumerate([(WEAK, GRAY, "o"), (LL, PINK, "D")]):
    d = [stats[r]["test_nll"] - base["test_nll"] for r in grp]
    a1.plot(i + np.linspace(-0.18, 0.18, len(d)), d, mk, ms=9, color=col)
    NUM[f"dtest_{i}"] = rng(d); NUM[f"nll_ad_{i}"] = rng([stats[r]["nll_ad"] for r in grp])
    R = np.array([100 * (stats[r]["rmse"] / base["rmse"] - 1) for r in grp])
    NUM[f"drmse_{i}"] = dict(min=R.min(0).tolist(), max=R.max(0).tolist())
    for j in X6:
        a2.plot(j + (-0.17, 0.17)[i] + np.linspace(-0.09, 0.09, len(grp)), R[:, j], mk, ms=7, color=col,
                label=(r"no / weak repulsion ($\beta\leq10^3$, 7 runs)", r"log-lik., $\beta=10^4$ (3 seeds)")[i] if j == 0 else None)
a1.axhline(0, color="k", ls="--", lw=1); a2.axhline(0, color="k", ls="--", lw=1)
a1.set_xticks([0, 1], ["no / weak\nrepulsion", "log-lik.\n" + r"$\beta=10^4$"]); a1.set_xlim(-0.6, 1.6)
a1.set(ylabel=r"$\Delta$ member test NLL  (vs $\beta=0$)", ylim=(-0.18, 0.04)); a1.yaxis.set_minor_locator(AutoMinorLocator())
a1.tick_params(axis="x", which="both", bottom=False, top=False)
a2.set(ylabel=r"$\Delta$ ensemble test RMSE  (vs $\beta=0$) [%]", ylim=(-3, 2.6)); target_axis(a2); a2.legend(loc="upper center", ncol=2, columnspacing=1.0, handletextpad=0.2)
a2.yaxis.set_minor_locator(AutoMinorLocator())
save(fig, "fig_gain")

# ---- 8. diversity ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)
for off, grp, col, mk, lab in [(-0.22, ["beta0_seed0"], GRAY, "o", r"$\beta=0$"), (0, LL, PINK, "D", r"log-lik., $\beta=10^4$ (3 seeds)"),
                               (0.22, ["beta1e5_loglik_seed0"], PURPLE, "^", r"log-lik., $\beta=10^5$")]:
    for k, r in enumerate(grp):
        dx = 0.06 * (k - (len(grp) - 1) / 2)
        a1.plot(X6 + off + dx, stats[r]["ratio"], mk, ms=8, color=col, label=lab if k == 0 else None)
        a2.plot(X6 + off + dx, stats[r]["statpull"], mk, ms=8, color=col)
a1.set(ylabel=r"$\sigma_{stat}/\sigma_{syst}$", ylim=(0, 0.62)); a1.legend(loc="upper right"); target_axis(a1)
a2.axhline(1, color="k", ls="--", lw=1.2); a2.text(-0.5, 1.12, "spread = member error", fontsize=13)
a2.set(ylabel=r"stat. pull width  std$[(\mu_i-y)/\sigma_{stat}]$", ylim=(0, 8)); target_axis(a2)
for a in (a1, a2):
    a.yaxis.set_minor_locator(AutoMinorLocator())
save(fig, "fig_diversity")
NUM["ratio"] = {r: rng(stats[r]["ratio"]) for r in ["beta0_seed0", *LL, "beta1e5_loglik_seed0"]}
NUM["ratio_x_1e5"] = (stats["beta1e5_loglik_seed0"]["ratio"] / base["ratio"]).tolist()
NUM["statpull"] = {r: stats[r]["statpull"].tolist() for r in ["beta0_seed0", *LL, "beta1e5_loglik_seed0"]}
NUM["rmse_1e5_pct"] = (100 * (stats["beta1e5_loglik_seed0"]["rmse"] / base["rmse"] - 1)).tolist()

# ---- 9. global head ----
g, gv = load("beta0_gsig_seed0"), load("beta0_gsig_seed0", "val")
gp, gy, pv, yv = g["predictions"], g["labels"], gv["predictions"], gv["labels"]
VAR = {
    "(a) standard": (GRAY, "o", {}),
    "(a+d) rescaled": (ORANGE, "s", dict(var_scale=fit_variance_scale(pv, yv))),
    "(c+d) head, rescaled": (PURPLE, "D", dict(s2_syst_global=g["sigma2_global"], var_scale=fit_variance_scale(pv, yv, s2_syst_global=gv["sigma2_global"]))),
}
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 4.7), constrained_layout=True)
for k, (lab, (col, mk, kw)) in enumerate(VAR.items()):
    cc = combine(gp, **kw)
    gam, emp = calibration_curve(cc["mu"], cc["s2_tot"], gy, 101)
    a1.fill_between(gam, emp.min(1), emp.max(1), color=col, alpha=0.25, lw=0); a1.plot(gam, emp.mean(1), color=col, label=lab)
    rel = reliability(cc["mu"][:, 5], cc["s2_tot"][:, 5], gy[:, 5])
    a2.loglog(rel["rmv"], rel["rmse"], mk + "-", ms=6, lw=1.2, color=col)
    ence = np.array([reliability(cc["mu"][:, j], cc["s2_tot"][:, j], gy[:, j])["ence"] for j in X6])
    a3.plot(X6, ence, mk, ms=9, color=col)
    z = np.abs(cc["mu"] - gy) / np.sqrt(cc["s2_tot"])
    NUM[f"head {lab}"] = dict(ence=rng(ence), cov68=rng((z <= norm.ppf(0.8415)).mean(0)), pull=rng(((cc["mu"] - gy) / np.sqrt(cc["s2_tot"])).std(0)))
a1.plot([0, 1], [0, 1], "k--", lw=1)
a1.set(xlabel="nominal coverage", ylabel="observed coverage", xlim=(0, 1), ylim=(0, 1.01)); a1.legend(loc="lower right")
lims = (2e-3, 1.2); a2.plot(lims, lims, "k--", lw=1)
a2.set(xlabel=r"predicted $\sigma$ (bin of test spectra) [dex]", ylabel="actual RMSE in bin [dex]", xlim=lims, ylim=lims); a2.text(0.05, 0.92, "NH$_3$", transform=a2.transAxes, fontsize=17)
a3.set(ylabel="ENCE  (0 = calibrated per spectrum)", ylim=(0, 0.8)); target_axis(a3); a3.yaxis.set_minor_locator(AutoMinorLocator())
save(fig, "fig_head")

# ---- 10. slice 005: dropout checks and no-dropout ensembles ----
ND = Path("runs/2026_11_24_nodropout/out")
modes = [m for m in json.loads((ND / "checks/dropout_modes.json").read_text()) if m["split"] == "val"]
kern = json.loads((ND / "checks/kernel_spread.json").read_text())
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)
for k, (m, col, mk) in enumerate(zip(modes, (BLUE, GRAY, ORANGE, PURPLE), "os^D")):
    a1.plot(X6 + 0.17 * (k - 1.5), m["pull_std"], mk, ms=8, color=col, label=m["mode"].replace("batch BatchNorm", "batch BN"))
a1.axhline(1, color="k", ls="--", lw=1.2)
a1.set(ylabel="member pull width (validation)", ylim=(0, 1.75)); target_axis(a1); a1.legend(loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.2)
a1.yaxis.set_minor_locator(AutoMinorLocator())
a2.plot(ep, trn.mean(1), color=ORANGE, label="training NLL (dropout on)")
a2.plot(ep, val.mean(1), color=BLUE, label="validation NLL (dropout off)")
a2.set(xlabel="epoch", ylabel="NLL, mean of 10 members", ylim=(-18.4, -9), xlim=(0, 123)); a2.legend(loc="upper right")
a2.xaxis.set_minor_locator(AutoMinorLocator()); a2.yaxis.set_minor_locator(AutoMinorLocator())
save(fig, "fig_modes")

# ---- what dropout does to one error bar (T), and to all six (slide "Guilty") ----
dd = np.load(ND / "checks/dropout_demo.npz")  # runs/2026_11_24_nodropout/checks/dropout_demo.py
dpu = np.load(ND / "checks/dropout_pulls.npz")
sig_T = float(np.median(dd["sig_on"][..., 0]))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.25, 1]))
bins, STD = np.linspace(-60, 60, 121), {}
for m, col in (("off", GRAY), ("on", ORANGE)):
    w = np.abs(dd[f"sig_{m}"][..., 0] / sig_T - 1) < 0.1
    e_ = dd[f"err_{m}"][..., 0][w]
    STD[m] = float(e_.std())
    a1.hist(e_, bins=bins, density=True, histtype="stepfilled" if m == "on" else "step", color=col, alpha=0.45 if m == "on" else 1, lw=2.2)
    NUM.setdefault("guilty", {})[m] = dict(std=STD[m], median_abs=float(np.median(np.abs(e_))), n=int(w.sum()), med_sigma=float(np.median(dd[f"sig_{m}"][..., 0])))
xx = np.linspace(-60, 60, 400)
a1.plot(xx, norm.pdf(xx, 0, sig_T), "k--", lw=1.6)
top = a1.get_ylim()[1]
a1.annotate("", (-sig_T, 0.80 * top), (sig_T, 0.80 * top), arrowprops=dict(arrowstyle="<->", lw=2, color="k", shrinkA=0, shrinkB=0))
a1.text(sig_T + 2, 0.80 * top, f"claimed: ±{sig_T:.0f} K,\ndropout on or off", va="center")
a1.text(17, 0.50 * top, "dropout off,\nas we use them:\n" + f"errors ±{STD['off']:.0f} K", color="0.35", va="center")
a1.text(27, 0.20 * top, "dropout on,\nas in training:\n" + f"errors ±{STD['on']:.0f} K", color=ORANGE, va="center")
a1.set(xlim=(-60, 60), xlabel=f"error of T [K], spectra with a claimed $\\sigma$ of about {sig_T:.0f} K", yticks=[], ylabel="density")
pw = {m: dpu[m].std((0, 1)) for m in ("off", "on")}
a2.axhspan(0, 1, color=BLUE, alpha=0.06, lw=0); a2.axhspan(1, 1.5, color=PINK, alpha=0.06, lw=0); a2.axhline(1, color="k", ls="--", lw=1.2)
a2.text(-0.45, 0.07, "error bars too wide", color=BLUE); a2.text(-0.45, 1.36, "error bars too narrow", color=PINK)
for j in X6:
    a2.annotate("", (j, pw["off"][j] + 0.03), (j, pw["on"][j] - 0.03), arrowprops=dict(arrowstyle="-|>", color="0.6", lw=1.8, shrinkA=0, shrinkB=0))
a2.plot(X6, pw["on"], "o", ms=11, color=ORANGE, label="dropout on"); a2.plot(X6, pw["off"], "o", ms=11, color=GRAY, label="dropout off")
a2.set(ylim=(0, 1.5), ylabel="pull width (1 = right)"); target_axis(a2); a2.legend(loc="upper right")
save(fig, "fig_guilty")
NUM["guilty"]["ratio_median_abs_err"] = rng([np.median(np.abs(dd["err_on"][..., j])) / np.median(np.abs(dd["err_off"][..., j])) for j in X6])

# ---- what the kernel sees (slide "And it fooled the repulsion as well") ----
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
of, on = dd["one_off"][:, 0], dd["one_on"][..., 0]
cen = of.mean()
jit = np.random.default_rng(0).uniform(-0.28, 0.28, on.shape)
for i in range(10):
    a2.plot(on[i] - cen, i + 1 + jit[i], ".", ms=5, color=ORANGE, alpha=0.5, mew=0)
    a2.plot(on[i, 0] - cen, i + 1, "o", ms=9, color=ORANGE, mec="k", mew=1)
    a1.plot(of[i] - cen, i + 1, "o", ms=9, color=GRAY, mec="k", mew=1)
L = 1.05 * np.abs(on - cen).max()
for a_, ti in ((a1, "dropout off: the real difference"), (a2, "dropout on: what the kernel sees")):
    a_.set(xlim=(-L, L), ylim=(0.3, 10.7), yticks=range(1, 11), xlabel="predicted T $-$ mean [K], one spectrum", title=ti)
    a_.tick_params(axis="y", length=0)
a1.text(0.97, 0.04, f"spread ±{of.std(ddof=1):.0f} K", transform=a1.transAxes, ha="right"); a2.text(0.97, 0.04, f"noise ±{on.std(1, ddof=1).mean():.0f} K", transform=a2.transAxes, ha="right", color=ORANGE, bbox=dict(fc="white", ec="none", pad=1))
a1.set_ylabel("network"); a2.set_yticklabels([])
NUM["fooled"] = dict(std_off=float(of.std(ddof=1)), noise_on=float(on.std(1, ddof=1).mean()), row=int(dd["one_row"]), noise_ratio=dd["noise_ratio"].tolist())
kk_ = {(q["run"], q["mode"]): q for q in kern}
for o, run_, col, lab in ((-0.19, "dropout 0.1", ORANGE, "trained with dropout"), (0.19, "no dropout", BLUE, "trained without")):
    tr, ev = kk_[(run_, "training mode")], kk_[(run_, "evaluation")]
    v = np.array(tr["median_std"]) / np.array(ev["median_std"])
    a3.bar(X6 + o, v, 0.36, color=col, label=lab)
    for j in X6:
        a3.text(j + o, v[j] + 0.12, f"{v[j]:.0f}×" if v[j] > 2 else f"{v[j]:.1f}×", ha="center", fontsize=12, color=col)
    NUM["fooled"][run_] = dict(spread=rng(v), h={s_: tr["h"][s_] / ev["h"][s_] for s_ in ("mu", "loglik")})
a3.axhline(1, color="k", ls="--", lw=1.2); a3.set(ylim=(0, 11.5), title="all spectra: spread seen / real spread"); target_axis(a3); a3.legend(loc="upper center", ncol=2, columnspacing=1)
save(fig, "fig_fooled")

nd = [load(ND / f"beta0_seed{i}") for i in range(3)]
nh = [history(f"../../2026_11_24_nodropout/out/beta0_seed{i}") for i in range(3)]
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 4.7), constrained_layout=True)
a1.plot(ep, val.mean(1), color=GRAY, label="dropout 0.1")
for i, (q, c_) in enumerate(zip(nh, (BLUE, GREEN, PINK))):
    a1.plot([r["epoch"] for r in q], [np.mean(r["val_nll"][:10]) for r in q], color=c_, lw=1.2, label=f"no dropout, seed {i}")
a1.set(xlabel="epoch", ylabel="validation NLL, mean of members", ylim=(-28, -8), xlim=(0, 123)); a1.legend(loc="upper right")
a2.axhline(1, color="k", ls="--", lw=1.2); a3.axhline(1, color="k", ls="--", lw=1.2)
a2.plot(X6, pm, "o", ms=9, color=GRAY, label="dropout 0.1")
STATS = {}
for i, (z, c_, mk) in enumerate(zip(nd, (BLUE, GREEN, PINK), "sD^")):
    q, yy = z["predictions"], z["labels"]
    e_ = q[..., 0] - yy
    pw = (e_ / np.sqrt(q[..., 1])).std((0, 1))
    sm = summary(q, yy)
    rm = np.array(list(sm["rmse"].values()))
    STATS[i] = dict(pull=pw, rmse=rm, ens=np.array(list(sm["pull_tot_std"].values())))
    a2.plot(X6 + 0.17 * (i - 1), pw, mk, ms=7, color=c_, label=f"no dropout, seed {i}")
    a3.plot(X6 + 0.17 * (i - 1), rm / rm_j, mk, ms=7, color=c_)
a2.set(ylabel="member pull width (test)", ylim=(0, 1.75)); target_axis(a2); a2.legend(loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.2)
a3.set(ylabel="ensemble RMSE: no dropout / dropout", ylim=(0, 1.1)); target_axis(a3)
for a in (a1, a2, a3):
    a.yaxis.set_minor_locator(AutoMinorLocator())
save(fig, "fig_nodrop")
NUM["nodrop"] = dict(pull=rng([STATS[i]["pull"] for i in STATS]), rmse={t: rng([STATS[i]["rmse"][j] for i in STATS]) for j, t in enumerate("T H2O CO2 CH4 CO NH3".split())})

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.8, 4.6), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.1, 1]))
a1.axhline(1, color="k", ls="--", lw=1.2)
for lab, key, col, mk in (("single members", "pull", BLUE, "o"), ("ensemble, standard (a)", "ens", GRAY, "s")):
    a1.plot(X6, np.mean([STATS[i][key] for i in STATS], 0), mk, ms=9, color=col, label=lab)
    a1.vlines(X6, np.min([STATS[i][key] for i in STATS], 0), np.max([STATS[i][key] for i in STATS], 0), color=col, lw=1.5)
ad = []
for i, z in enumerate(nd):
    zv = load(ND / f"beta0_seed{i}", "val")
    ad.append(summary(z["predictions"], z["labels"], var_scale=fit_variance_scale(zv["predictions"], zv["labels"])))
adp = [np.array(list(q["pull_tot_std"].values())) for q in ad]
a1.plot(X6 + 0.2, np.mean(adp, 0), "D", ms=8, color=ORANGE, label="ensemble, one factor per target (a+d)")
a1.set(ylabel="pull width, no dropout (test)", ylim=(0, 1.75)); target_axis(a1); a1.legend(loc="upper left")
a1.yaxis.set_minor_locator(AutoMinorLocator())
for lab, zs, col in (("dropout 0.1, (a)", [(p, y, None)], GRAY), ("no dropout, (a)", [(z["predictions"], z["labels"], None) for z in nd], BLUE), ("no dropout, (a+d)", [(z["predictions"], z["labels"], 1) for z in nd], ORANGE)):
    cur = []
    for i, (q, yy, sc) in enumerate(zs):
        kk = None
        if sc:
            zv = load(ND / f"beta0_seed{i}", "val"); kk = fit_variance_scale(zv["predictions"], zv["labels"])
        cc = combine(q, var_scale=kk); g_, em = calibration_curve(cc["mu"], cc["s2_tot"], yy, 101); cur.append(em)
    em = np.mean(cur, 0)
    a2.fill_between(g_, em.min(1), em.max(1), color=col, alpha=0.2, lw=0); a2.plot(g_, em.mean(1), color=col, label=lab)
a2.plot([0, 1], [0, 1], "k--", lw=1); a2.set(xlabel="nominal coverage", ylabel="observed coverage", xlim=(0, 1), ylim=(0, 1.01)); a2.legend(loc="lower right")
save(fig, "fig_comb")
NUM["nodrop_ad"] = dict(cov68=rng([list(q["cov0.683"].values()) for q in ad]), ence=rng([list(q["ence"].values()) for q in ad]), pull=rng(adp))

# ---- 11. slice 005: beta scan (loglik) without dropout ----
B0 = [f"beta0_seed{i}" for i in range(3)]
SCAN5 = [(1e2, "beta100_loglik_seed0"), (1e3, "beta1000_loglik_seed0"), (1e4, "beta1e4_loglik_seed0"), (3e4, "beta3e4_loglik_seed0"), (1e5, "beta1e5_loglik_seed0")]
SCANMU = [(1e3, "beta1000_mu_seed0"), (1e4, "beta1e4_mu_seed0")]


def nd_nll(run):
    return float(np.mean(json.loads((ND / run / "meta.json").read_text())["best_val_nll"][:10]))


b_nll = np.array([nd_nll(r) for r in B0])
s_nll = np.array([nd_nll(r) for _, r in SCAN5])
s_dn = s_nll - b_nll.mean()
NUM["nd_scan"] = dict(beta0=b_nll.tolist(), runs=s_nll.tolist(), d_seed0=(s_nll - b_nll[0]).tolist(), spread=float(np.ptp(b_nll)))


def ratio_of(run):
    cc = combine(load(ND / run)["predictions"])
    return np.sqrt(cc["s2_stat"].mean(0) / cc["s2_syst"].mean(0))


R0 = np.array([ratio_of(r) for r in B0])
RB = {r: ratio_of(r) for _, r in SCAN5 + SCANMU}
NUM["nd_ratio"] = dict(beta0=rng(R0), **{r: rng(v) for r, v in RB.items()})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.25]))
a1.axhspan(b_nll.min() - b_nll.mean(), b_nll.max() - b_nll.mean(), color=GRAY, alpha=0.3, lw=0, label=r"$\beta=0$, 3 seeds (range)")
a1.axhline(0, color="k", ls="--", lw=1)
a1.plot([x for x, _ in SCAN5], s_dn, "D", ms=10, color=PINK, label="log-lik., seed 0")
mu_nll = np.array([nd_nll(r) for _, r in SCANMU])
a1.plot([x for x, _ in SCANMU], mu_nll - b_nll.mean(), "o", ms=10, color=BLUE, label=r"$\mu$ space, seed 0")
NUM["nd_scan"]["mu_runs"] = mu_nll.tolist()
a1.set_xscale("log"); a1.set_yscale("symlog", linthresh=0.05, linscale=1.2)
a1.set_yticks([-0.04, 0, 0.04, 0.1, 1], ["−0.04", "0", "0.04", "0.1", "1"])
a1.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator([]))
a1.set(xlabel=r"repulsion strength $\beta$", ylabel=r"$\Delta$ member validation NLL  (vs mean $\beta=0$)", xlim=(50, 2e5), ylim=(-0.06, 2.5))
a1.legend(loc="upper left")
for i in range(3):
    a2.plot(X6 - 0.34, R0[i], "o", ms=6, color=GRAY, label=r"$\beta=0$ (3 seeds)" if i == 0 else None)
for k, (r, lab, col, mk) in enumerate((("beta1e4_loglik_seed0", r"log-lik. $10^4$", PINK, "D"), ("beta3e4_loglik_seed0", r"log-lik. $3\cdot10^4$", GREEN, "^"),
                                      ("beta1e5_loglik_seed0", r"log-lik. $10^5$", PURPLE, "P"), ("beta1000_mu_seed0", r"$\mu$ $10^3$", BLUE, "s"), ("beta1e4_mu_seed0", r"$\mu$ $10^4$", ORANGE, "v"))):
    a2.plot(X6 + 0.14 * k - 0.2, RB[r], mk, ms=7, color=col, label=lab)
a2.set_yscale("log"); a2.set(ylabel=r"$\sigma_{stat}/\sigma_{syst}$  (test)", ylim=(0.1, 60)); target_axis(a2); a2.legend(loc="upper center", ncol=3, columnspacing=0.8, handletextpad=0.2)
save(fig, "fig_scan_nd")

# ---- 12. slice 005: global head without dropout (all finished seeds) ----
HD = [f"beta0_gsig_seed{i}" for i in range(3) if (ND / f"beta0_gsig_seed{i}" / "predictions_test.npz").exists()]
HV = {}
for r in HD:
    g, gv = load(ND / r), load(ND / r, "val")
    pv, yv = gv["predictions"], gv["labels"]
    kw = {
        "a": {}, "a+d": dict(var_scale=fit_variance_scale(pv, yv)), "c": dict(s2_syst_global=g["sigma2_global"]),
        "c+d": dict(s2_syst_global=g["sigma2_global"], var_scale=fit_variance_scale(pv, yv, s2_syst_global=gv["sigma2_global"])),
    }
    HV[r] = {}
    for v, k in kw.items():
        cc = combine(g["predictions"], **k)
        z = (cc["mu"] - g["labels"]) / np.sqrt(cc["s2_tot"])
        HV[r][v] = dict(pull=z.std(0), cov=(np.abs(z) <= 1).mean(0), ence=np.array([reliability(cc["mu"][:, j], cc["s2_tot"][:, j], g["labels"][:, j])["ence"] for j in X6]),
                        nll=(0.5 * np.log(2 * np.pi * cc["s2_tot"]) + 0.5 * z**2).mean(0))
    HV[r]["headonly_pull"] = ((combine(g["predictions"])["mu"] - g["labels"]) / np.sqrt(g["sigma2_global"])).std(0)
NUM["nd_head"] = dict(
    seeds=len(HD), **{v: {m: rng([HV[r][v][m] for r in HD]) for m in ("pull", "cov", "ence")} for v in ("a", "a+d", "c", "c+d")},
    headonly_pull=rng([HV[r]["headonly_pull"] for r in HD]),
    ence_lower=[int(sum((HV[r]["c+d"]["ence"] < HV[r]["a+d"]["ence"]).sum() for r in HD)), 6 * len(HD)],
    nll_lower=[int(sum((HV[r]["c+d"]["nll"] < HV[r]["a+d"]["nll"]).sum() for r in HD)), 6 * len(HD)],
    d_ence={t: [float(HV[r]["c+d"]["ence"][j] - HV[r]["a+d"]["ence"][j]) for r in HD] for j, t in enumerate("T H2O CO2 CH4 CO NH3".split())},
    d_nll_mean=[float((HV[r]["c+d"]["nll"] - HV[r]["a+d"]["nll"]).mean()) for r in HD],
)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
a1.axhline(1, color="k", ls="--", lw=1.2)
for k, (v, col, mk, lab) in enumerate((("a", GRAY, "o", "(a) standard"), ("a+d", ORANGE, "s", "(a+d) rescaled"), ("c", BLUE, "^", "(c) head"), ("c+d", PURPLE, "D", "(c+d) head, rescaled"))):
    for i, r in enumerate(HD):
        a1.plot(X6 + 0.18 * (k - 1.5) + 0.04 * (i - (len(HD) - 1) / 2), HV[r][v]["pull"], mk, ms=7, color=col, label=lab if i == 0 else None)
a1.set(ylabel="ensemble pull width (test)", ylim=(0, 1.75)); target_axis(a1); a1.legend(loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.2)
for k, (v, col, mk) in enumerate((("a+d", ORANGE, "s"), ("c+d", PURPLE, "D"))):
    for i, r in enumerate(HD):
        a2.plot(X6 + 0.24 * (k - 0.5) + 0.06 * (i - (len(HD) - 1) / 2), HV[r][v]["ence"], mk, ms=8, color=col)
a2.set(ylabel="ENCE  (0 = calibrated per spectrum)", ylim=(0, 0.2)); target_axis(a2)
for a in (a1, a2):
    a.yaxis.set_minor_locator(AutoMinorLocator())
save(fig, "fig_head_nd")

# ---- 13. pull histograms with the Gaussian (notes only) ----
PT = np.linspace(-6, 6, 601)


def pull_grid(name, curves, ylim, log=False, lim=4.0, nbins=81, ncol=3, anchor=1.06):
    """2 x 3 panels (targets). curves: (label, color, pulls [..., 6], linewidth); densities use all pulls, also those outside the range."""
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), constrained_layout=True, sharex=True, sharey=True)
    bins = np.linspace(-lim, lim, nbins)
    for j, ax in enumerate(axs.flat):
        for lab, col, q, lw in curves:
            v = q[..., j].ravel()
            h = np.histogram(v, bins=bins)[0] / (v.size * np.diff(bins))
            ax.stairs(h, bins, color=col, lw=lw, label=f"{lab}" if j == 0 else None)
        ax.plot(PT, norm.pdf(PT), "k--", lw=1.3, label=r"$\mathcal{N}(0,1)$" if j == 0 else None)
        for k, (lab, col, q, lw) in enumerate(curves):
            ax.text(0.97, 0.93 - 0.1 * k, f"std {q[..., j].std():.2f}", transform=ax.transAxes, ha="right", va="top", color=col, fontsize=12)
        ax.text(0.04, 0.93, TARGETS[j], transform=ax.transAxes, ha="left", va="top", fontsize=15)
        ax.set(xlim=(-lim, lim), ylim=ylim)
        if log:
            ax.set_yscale("log")
        else:
            ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
        if j >= 3:
            ax.set_xlabel("pull")
        if j % 3 == 0:
            ax.set_ylabel("density")
    fig.legend(loc="outside upper center", ncols=len(curves) + 1, fontsize=14)
    save(fig, name)


_dp = np.load(ND / "checks/dropout_pulls.npz")
pull_grid("fig_pulls_dropout", [("dropout off (as in use)", GRAY, _dp["off"], 2), ("dropout on (as in training)", ORANGE, _dp["on"], 2)], (0, 1.6))
z0, z0v = nd[0], load(ND / "beta0_seed0", "val")
q0, y0 = z0["predictions"], z0["labels"]
c0, c0d = combine(q0), combine(q0, var_scale=fit_variance_scale(z0v["predictions"], z0v["labels"]))
ens_pull = lambda cc: ((cc["mu"] - y0) / np.sqrt(cc["s2_tot"]))  # noqa: E731
pull_grid("fig_pulls_nodrop", [("single members", BLUE, (q0[..., 0] - y0) / np.sqrt(q0[..., 1]), 2), ("ensemble (a)", GRAY, ens_pull(c0), 2)], (0, 1.0))
g0, g0v = load(ND / "beta0_gsig_seed0"), load(ND / "beta0_gsig_seed0", "val")
cgd = combine(g0["predictions"], s2_syst_global=g0["sigma2_global"], var_scale=fit_variance_scale(g0v["predictions"], g0v["labels"], s2_syst_global=g0v["sigma2_global"]))
pull_grid("fig_pulls_fixed", [("(a+d) one factor per target", ORANGE, ens_pull(c0d), 2), ("(c+d) head, rescaled", PURPLE, (cgd["mu"] - g0["labels"]) / np.sqrt(cgd["s2_tot"]), 2)], (1e-4, 2), log=True, lim=6.0, nbins=61)
NUM["pulls_tails"] = {"gauss_gt3": float(2 * norm.sf(3)), "a+d_gt3": (np.abs(ens_pull(c0d)) > 3).mean(0).tolist(),
                      "c+d_gt3": (np.abs((cgd["mu"] - g0["labels"]) / np.sqrt(cgd["s2_tot"])) > 3).mean(0).tolist(),
                      "a+d_max": np.abs(ens_pull(c0d)).max(0).tolist(), "c+d_max": np.abs((cgd["mu"] - g0["labels"]) / np.sqrt(cgd["s2_tot"])).max(0).tolist()}

# ---- equations (Computer Modern) ----
EQ = {
    "eq_nll": r"$\mathcal{L}_i=\sum_{t=1}^{6}\left[\frac{(y_t-\mu_{i,t})^2}{2\sigma_{i,t}^2}+\frac{1}{2}\log\sigma_{i,t}^2\right]$",
    "eq_tot": r"$\sigma^2_{\mathrm{tot}}=\frac{1}{M}\sum_i\sigma_i^2\;+\;\mathrm{Var}_i\,\mu_i\;=\;\sigma^2_{\mathrm{syst}}+\sigma^2_{\mathrm{stat}}$",
    "eq_loss": r"$\mathcal{L}=\sum_{i=1}^{M}\mathcal{L}_i\;+\;\frac{\beta}{N_{\mathrm{train}}}\sum_{i=1}^{M}\log\sum_{j=1}^{M}\exp\left(-\frac{\Vert f_i-\mathrm{sg}(f_j)\Vert^2}{h}\right)$",
    "eq_h": r"$h=\mathrm{med}_{i<j}\,\Vert f_i-f_j\Vert^2\,/\,\log M$",
    "eq_head": r"$\mathcal{L}_{\mathrm{head}}=-\log\mathcal{N}\left(y\,|\,\mathrm{sg}(\bar\mu),\sigma^2_{\mathrm{head}}(x)\right)$",
}
with plt.rc_context({"mathtext.fontset": "cm", "font.family": "serif"}):
    for n, tex in EQ.items():
        f = plt.figure(figsize=(0.01, 0.01)); f.text(0, 0, tex, fontsize=22)
        f.savefig(OUT / f"{n}.png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.02); plt.close(f)

(OUT / "sizes.json").write_text(json.dumps({q.stem: Image.open(q).size for q in sorted(OUT.glob("*.png"))}))
(OUT / "numbers.json").write_text(json.dumps(NUM, indent=1))
print(json.dumps(NUM, indent=None))
