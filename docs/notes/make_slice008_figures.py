"""
Figures and numbers for the slice 008 results report (docs/notes/slice_008_results.tex).
Reads the finished runs in runs/2026_12_02_repulsion_unlabeled/out/ (predictions, meta, history) and the beta = 0 reference
(out/checks/reference.json); rules V and P per run with the same functions as checks/evaluate.py.
Writes docs/notes/figures/s008_*.png and docs/notes/figures/s008_numbers.json.
Run from the repo root (CPU):
    JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python docs/notes/make_slice008_figures.py   [--toy-only: only the introduction toy]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/2026_12_02_repulsion_unlabeled"
OUT = RUN / "out"
FIG = Path(__file__).resolve().parent / "figures"
sys.path.insert(0, str(RUN / "checks"))
from evaluate import run_stats  # noqa: E402

from source_jax.eval.holdout import HARD_TARGETS, help_rules, validation_rules  # noqa: E402

TARGETS = ["T", "H$_2$O", "CO$_2$", "CH$_4$", "CO", "NH$_3$"]
# reference palette (dataviz skill), fixed order per arm; markers as the second encoding
ARM = {
    "A": dict(c="#257de0", m="o", label="A: per-spectrum kernel, unlabeled points"),
    "Apt": dict(c="#00b894", m="D", label="A: per-target kernel, unlabeled points"),
    "A0": dict(c="#f47230", m="s", label="A0: per-spectrum kernel, training batch"),
    "A0pt": dict(c="#b5521b", m="P", label="A0: per-target kernel, training batch"),
    "B1": dict(c="#6a4ce2", m="v", label="B1: bootstrap"),
    "B2": dict(c="#ee7fac", m="^", label="B2: random prior"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def arm_of(name):
    return name.split("_")[1]  # A, A0, Apt, A0pt, B1, B2


def label_of(name):
    """hot_A_b3e4_h1_seed0 -> 'A  β 3e4, h₀' etc."""
    p = name.split("_")
    a = p[1]
    if a in ("A", "A0", "Apt", "A0pt"):
        beta = p[2][1:]
        h = {"h1": "h₀", "h10": "10 h₀"}[p[3]]
        return f"{a} β {beta}, {h}"
    if a == "B2":
        return f"B2 s = {p[2][1:]}"
    return "B1 bootstrap"


def stats_all():
    ref = json.loads((OUT / "checks/reference.json").read_text())
    res = {}
    for run in sorted(OUT.iterdir()):
        if not (run / "predictions_ood_test.npz").exists():
            continue
        n = run.name
        region = n.split("_")[0]
        s, r = run_stats(run), ref[region]
        v = validation_rules(s["val_nll"], r["val_nll"], s["val_rmse"], np.array(r["val_rmse"]), s["member_val_rmse"],
                             np.array(r["member_val_rmse_median"]))
        p = help_rules(region, s["ood_sig_stat"], r["ood_sig_stat"], r["ood_sig_stat_range"], s["ood_w"], r["ood_w"],
                       s["ood_rmse"], r["ood_rmse"], v["V"])
        hist = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
        w0 = np.array(r["ood_w"])
        win = np.abs(np.log(s["ood_w"])) <= 0.7 * np.abs(np.log(w0))
        res[n] = dict(
            region=region, arm=arm_of(n), label=label_of(n), seed=int(n[-1]),
            dnll=float(v["dnll"]), V=bool(v["V"]), V1=bool(v["V1"]), V2=bool(v["V2"]), V3=bool(v["V3"]),
            P1=bool(p["P1"]), P2=bool(p["P2"]), P3=bool(p["P3"]), n_p1=int(p["n_p1"]), n_p2=int(p["n_p2"]),
            mean_abs_log_w=float(p["mean_abs_log_w"]),
            ood_w=s["ood_w"].tolist(), in_p2_window=win.tolist(),
            sig_ratio=(s["ood_sig_stat"] / np.array(r["ood_sig_stat"])).tolist(),
            rmse_ratio=(s["ood_rmse"] / np.array(r["ood_rmse"])).tolist(),
            val_rmse_ratio=(s["val_rmse"] / np.array(r["val_rmse"])).tolist(),
            val_w=s["val_w"].tolist(),
            spread_rep=[h.get("sigma_stat_rep", np.nan) for h in hist],
        )
    return ref, res


def fig_w_heatmap(ref, res):
    """hot, every run: typical factor w per target, with V / P3 and the cost on validation."""
    order = ["A_b1e4_h1_seed0", "A_b3e4_h1_seed0", "A_b3e4_h1_seed1", "A_b3e4_h1_seed2", "A_b3e4_h10_seed0", "A_b3e5_h10_seed0",
             "A_b3e6_h10_seed0", "Apt_b5e1_h1_seed0", "Apt_b5e1_h1_seed1", "Apt_b5e1_h1_seed2", "Apt_b1.5e2_h1_seed0",
             "Apt_b5e2_h1_seed0", "Apt_b2e3_h1_seed0", "Apt_b5e3_h1_seed0", "A0_b3e4_h1_seed0",
             "A0_b3e5_h10_seed0", "A0pt_b5e1_h1_seed0", "B1_seed0", "B2_s0.1_seed0", "B2_s0.3_seed0", "B2_s1_seed0", "B2_s3_seed0"]
    names = ["hot_" + o for o in order]
    W = np.array([ref["hot"]["ood_w"]] + [res[n]["ood_w"] for n in names])
    win = np.array([[False] * 6] + [res[n]["in_p2_window"] for n in names])
    multi = {n[:-1] for n in res if n.endswith("_seed1")}  # settings with more than one seed
    labels = ["β = 0 (reference, 3 seeds)"] + [res[n]["label"] + (f"  (seed {res[n]['seed']})" if n[:-1] in multi else "")
                                              for n in names]
    fig, ax = plt.subplots(figsize=(8.6, 8.4))
    L = np.log2(W)
    im = ax.imshow(L, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=-4.5, vmax=4.5), aspect="auto")
    ax.grid(False)
    for i in range(W.shape[0]):
        for j in range(6):
            ax.text(j, i, f"{W[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(L[i, j]) > 2.6 else INK, fontweight="bold" if win[i, j] else "normal")
            if win[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, fill=False, ec=INK, lw=1.3))
    ax.set_xticks(range(6), TARGETS)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # right-hand columns: validation cost and the verdicts
    ax.text(6.0, -0.9, "val NLL\ncost", ha="left", va="bottom", fontsize=8, color=INK2)
    ax.text(7.05, -0.9, "V", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.text(7.6, -0.9, "P2\n(n of 6)", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.text(8.25, -0.9, "P3", ha="center", va="bottom", fontsize=8, color=INK2)
    for i, n in enumerate(names, start=1):
        r = res[n]
        ax.text(6.0, i, f"{r['dnll']:+.2f}", ha="left", va="center", fontsize=8, color=INK)
        ax.text(7.05, i, "pass" if r["V"] else "fail", ha="center", va="center", fontsize=8, color=INK if r["V"] else INK2)
        ax.text(7.6, i, f"{r['n_p2']}", ha="center", va="center", fontsize=8, color=INK)
        ax.text(8.25, i, "pass" if r["P3"] else "fail", ha="center", va="center", fontsize=8, color=INK if r["P3"] else INK2)
    for y in (0.5, 4.5, 7.5, 10.5, 14.5, 16.5, 17.5, 18.5):
        ax.axhline(y, color="white", lw=2.5)
    ax.set_xlim(-0.5, 8.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, ticks=np.log2([1 / 16, 1 / 4, 1, 4, 16]))
    cb.ax.set_yticklabels(["1/16", "1/4", "1", "4", "16"])
    cb.set_label("w  (1 = honest error bars; > 1 too narrow, < 1 too wide)", fontsize=8)
    cb.outline.set_visible(False)
    fig.savefig(FIG / "s008_w_hot.png")
    plt.close(fig)


# label offsets (points) where the default (5, 3) collides
OFFSETS = {
    "hot_Apt_b2e3_h1_seed0": (-6, 4, "right"), "hot_Apt_b5e3_h1_seed0": (6, 4, "left"), "hot_A_b3e4_h10_seed0": (6, -10, "left"),
    "hot_A0_b3e4_h1_seed0": (0, -14, "center"), "hot_A0_b3e5_h10_seed0": (6, 4, "left"), "hot_B2_s0.3_seed0": (-7, -3, "right"),
    "hot_B2_s1_seed0": (6, -10, "left"), "hot_B2_s3_seed0": (6, 3, "left"),
    "hot_B2_s0.1_seed0": (6, -11, "left"), "hot_Apt_b1.5e2_h1_seed0": (7, -9, "left"),
}


def fig_cost_benefit(ref, res):
    """price on validation (x) vs mean |log w| on the hard targets of ood_test (y), every seed-0 run."""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=False)
    for ax, region in zip(axes, ("hot", "band")):
        hard = HARD_TARGETS[region]
        y0 = float(np.abs(np.log(np.array(ref[region]["ood_w"])[hard])).mean())
        ax.axhline(y0, color=INK2, lw=1, ls="--")
        ax.text(0.0032, y0, " β = 0", va="bottom", ha="left", fontsize=8, color=INK2)
        ax.axhline(0.7 * y0, color=INK2, lw=0.8, ls=":")
        ax.axvline(0.3, color=INK2, lw=1, ls="--")
        ax.text(0.27, 0.62, "V1 limit (+0.3)", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2, rotation=90, ha="right")
        ax.text(0.0032, 0.7 * y0, " 0.7 × β = 0", va="top", fontsize=8, color=INK2)
        seen = set()
        for n, r in res.items():
            if r["region"] != region or r["seed"] != 0:
                continue
            st = ARM[r["arm"]]
            ok = r["V"] and r["P3"]
            ax.scatter(max(r["dnll"], 0.004), r["mean_abs_log_w"], s=46, marker=st["m"], c=st["c"] if ok else "white",
                       edgecolors=st["c"], linewidths=1.6, zorder=3, label=st["label"] if r["arm"] not in seen else None)
            seen.add(r["arm"])
            dx, dy, ha = OFFSETS.get(n, (5, 3, "left"))
            ax.annotate(r["label"].split(" ", 1)[1], (max(r["dnll"], 0.004), r["mean_abs_log_w"]), xytext=(dx, dy),
                        textcoords="offset points", fontsize=7, color=INK2, ha=ha)
        ax.set_xscale("log")
        ax.set_xlim(0.003, 30)
        ax.set_xlabel("cost on validation: member val NLL − β = 0  (nats)")
        ax.set_title(f"{region}: hard targets {'all six' if region == 'hot' else 'T only'}", fontsize=9, loc="left")
    axes[0].set_ylabel("mean |log w| off the data (0 = honest)")
    h, lab = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.13))
    fig.text(0.5, -0.17, "filled: passes V and P3 (eligible for the choice rule); open: fails V or P3", ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "s008_cost_benefit.png")
    plt.close(fig)


def shade(c, f):
    """mix colour c with white: f = 1 full colour, f = 0 white."""
    rgb = np.array(matplotlib.colors.to_rgb(c))
    return tuple(1 - f * (1 - rgb))


def fig_spread(res):
    """spread of the members at the repulsion points (standardized) along training."""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    # (run, arm, shade 0 = light .. 1 = full colour): strength within an arm runs light -> dark
    runs_hot = [("hot_A_b1e4_h1_seed0", "A", 0.55), ("hot_A_b3e4_h1_seed0", "A", 1.0), ("hot_Apt_b5e1_h1_seed0", "Apt", 0.35),
                ("hot_Apt_b1.5e2_h1_seed0", "Apt", 0.5), ("hot_Apt_b5e2_h1_seed0", "Apt", 0.65), ("hot_Apt_b2e3_h1_seed0", "Apt", 0.82),
                ("hot_Apt_b5e3_h1_seed0", "Apt", 1.0), ("hot_A0_b3e4_h1_seed0", "A0", 1.0),
                ("hot_A0pt_b5e1_h1_seed0", "A0pt", 1.0)]
    runs_band = [("band_A_b1e3_h1_seed0", "A", 0.3), ("band_A_b3e3_h1_seed0", "A", 0.5), ("band_A_b1e4_h1_seed0", "A", 0.75),
                 ("band_A_b3e4_h1_seed0", "A", 1.0), ("band_A0_b3e4_h1_seed0", "A0", 1.0),
                 ("band_A0_b3e3_h1_seed0", "A0", 0.5)]
    nudges = {"hot_Apt_b5e3_h1_seed0": 1.25, "hot_Apt_b2e3_h1_seed0": 0.8, "hot_A_b3e4_h1_seed0": 1.12, "hot_Apt_b1.5e2_h1_seed0": 0.92,
              "hot_A_b1e4_h1_seed0": 1.05, "hot_Apt_b5e1_h1_seed0": 0.88, "band_A_b3e3_h1_seed0": 1.45,
              "band_A0_b3e4_h1_seed0": 0.93, "band_A_b1e3_h1_seed0": 0.78, "band_A_b1e4_h1_seed0": 1.12, "band_A0_b3e3_h1_seed0": 0.68, "hot_A0pt_b5e1_h1_seed0": 0.95}
    for ax, runs, title in ((axes[0], runs_hot, "hot (T > 2000 K held out)"), (axes[1], runs_band, "band (1000–1200 K held out)")):
        for n, a, f in runs:
            y = np.array(res[n]["spread_rep"], float)
            ax.plot(np.arange(len(y)), y, color=shade(ARM[a]["c"], f), lw=1.8)
            ax.text(len(y) + 1, y[-1] * nudges.get(n, 1.0), res[n]["label"], fontsize=7, va="center", color=INK)
        ax.set_yscale("log")
        ax.set_ylim(bottom=4e-3)
        ax.set_xlim(0, 160)
        ax.set_xlabel("epoch")
        ax.set_title(title, fontsize=9, loc="left")
    axes[0].set_ylabel("ensemble spread σ_stat at the\nrepulsion points (standardized)")
    fig.tight_layout()
    fig.savefig(FIG / "s008_spread.png")
    plt.close(fig)


def fig_seeds(res):
    """hot A β 3e4, h0, three seeds: where the push goes (σ_stat ratio to β = 0 on ood_test)."""
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    cols = ["#257de0", "#f47230", "#00b894"]
    x = np.arange(6)
    for k, seed in enumerate((0, 1, 2)):
        r = res[f"hot_A_b3e4_h1_seed{seed}"]
        ax.bar(x + (k - 1) * 0.26, r["sig_ratio"], width=0.24, color=cols[k], label=f"seed {seed}", zorder=3)
    ax.axhline(1, color=INK2, lw=1)
    ax.set_yscale("log")
    ax.set_xticks(x, TARGETS)
    ax.set_ylabel("σ_stat off the data / β = 0")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "s008_seeds.png")
    plt.close(fig)


def fig_beta_scan(ref, res):
    """the two arms that were scanned in beta (hot per-target kernel; band A, h0): honesty, accuracy and price vs beta. Dots = seeds, line = seed mean."""
    scans = [("hot", "Apt", "h1", list(range(6)), "hot, A per-target kernel ($h_{0,d}$)"),
             ("band", "A", "h1", [0], "band, A per-spectrum kernel ($h_0$): T")]
    fig, axes = plt.subplots(3, 2, figsize=(9.0, 7.4), sharex="col")
    tcols = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#8a6d00"]
    for col, (region, a, hk, tg, title) in enumerate(scans):
        runs = [n for n, r in res.items() if r["region"] == region and r["arm"] == a and n.split("_")[3] == hk]
        betas = sorted({float(n.split("_")[2][1:]) for n in runs})
        w0 = np.array(ref[region]["ood_w"])
        ax_w, ax_r, ax_c = axes[:, col]
        for j in tg:
            c = tcols[j] if len(tg) > 1 else INK
            mean_w, mean_r = [], []
            for b in betas:
                rs = [res[n] for n in runs if float(n.split("_")[2][1:]) == b]
                ws = [r["ood_w"][j] for r in rs]
                rr = [r["rmse_ratio"][j] for r in rs]
                ax_w.scatter([b] * len(ws), ws, s=10, color=c, alpha=0.6, zorder=3)
                ax_r.scatter([b] * len(rr), rr, s=10, color=c, alpha=0.6, zorder=3)
                mean_w.append(np.exp(np.mean(np.log(ws))))
                mean_r.append(np.mean(rr))
            ax_w.plot(betas, mean_w, color=c, lw=1.4, label=TARGETS[j])
            ax_r.plot(betas, mean_r, color=c, lw=1.4)
            ax_w.scatter([betas[0] / 3], [w0[j]], s=22, marker="s", color=c, zorder=3)
        if len(tg) == 1:
            lo, hi = w0[0] ** -0.7, w0[0] ** 0.7
            ax_w.axhspan(lo, hi, color="#00b894", alpha=0.12, lw=0)
            ax_w.text(betas[-1], hi, "P2 window ", ha="right", va="bottom", fontsize=7, color=INK2)
        else:
            ax_w.legend(ncol=3, fontsize=7, loc="lower left")
        ax_w.axhline(1, color=INK2, lw=1)
        ax_w.set_yscale("log")
        ax_w.set_ylabel("w off the data\n(1 = honest)")
        ax_w.set_title(title, fontsize=9, loc="left")
        ax_w.set_yticks([0.2, 0.3, 0.5, 1, 2, 3, 4], ["0.2", "0.3", "0.5", "1", "2", "3", "4"])
        ax_w.minorticks_off()
        ax_w.text(betas[0] / 3, ax_w.get_ylim()[0], "β = 0", ha="center", va="bottom", fontsize=7, color=INK2)
        ax_r.axhline(1.2, color=INK2, lw=1, ls="--")
        ax_r.set_yscale("log")
        ax_r.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
        ax_r.minorticks_off()
        ax_r.text(betas[-1] * 1.9, 1.2, "P3 limit (1.2) ", ha="right", va="top", fontsize=7, color=INK2)
        ax_r.set_ylabel("RMSE off the data\n/ β = 0")
        dn = {b: [res[n]["dnll"] for n in runs if float(n.split("_")[2][1:]) == b] for b in betas}
        for b in betas:
            ax_c.scatter([b] * len(dn[b]), dn[b], s=12, color=ARM[a]["c"], alpha=0.7, zorder=3)
        ax_c.plot(betas, [np.mean(dn[b]) for b in betas], color=ARM[a]["c"], lw=1.4)
        ax_c.axhline(0.3, color=INK2, lw=1, ls="--")
        ax_c.text(betas[0] / 4.5, 0.3, " V1 limit (+0.3)", va="bottom", fontsize=7, color=INK2)
        ax_c.axhline(0, color=INK2, lw=0.8)
        ax_c.set_ylabel("val NLL cost (nats)")
        ax_c.set_xscale("log")
        ax_c.set_xlabel("β")
        ax_c.set_xlim(betas[0] / 5, betas[-1] * 2)
    fig.tight_layout()
    fig.savefig(FIG / "s008_beta_scan.png")
    plt.close(fig)


def fig_seeds_w(ref, res):
    """hot: w per target and seed for beta = 0, A (one kernel, beta 3e4, h0) and A per-target (beta 5e1); shaded = P2 window."""
    groups = [("β = 0", None, "#8c8c8c", "o"), ("A  β 3e4, h₀ (one kernel)", "hot_A_b3e4_h1_seed{}", ARM["A"]["c"], ARM["A"]["m"]),
              ("A per-target  β 5e1", "hot_Apt_b5e1_h1_seed{}", ARM["Apt"]["c"], ARM["Apt"]["m"])]
    w0 = np.array(ref["hot"]["ood_w"])
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    for j in range(6):
        ax.add_patch(plt.Rectangle((j - 0.4, w0[j] ** -0.7), 0.8, w0[j] ** 0.7 - w0[j] ** -0.7, color="#00b894", alpha=0.12, lw=0))
    for k, (lab, pat, c, m) in enumerate(groups):
        x = np.arange(6) + (k - 1) * 0.25
        for s in (0, 1, 2):
            w = ref["hot"]["ood_w_seeds"][s] if pat is None else res[pat.format(s)]["ood_w"]
            ax.scatter(x, w, s=22, marker=m, color=c, label=lab if s == 0 else None, zorder=3)
    ax.axhline(1, color=INK2, lw=1)
    ax.set_yscale("log")
    ax.set_yticks([0.4, 0.6, 1, 1.5, 2, 3], ["0.4", "0.6", "1", "1.5", "2", "3"])
    ax.minorticks_off()
    ax.set_xticks(range(6), TARGETS)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("w off the data (1 = honest)")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    fig.savefig(FIG / "s008_seeds_w.png")
    plt.close(fig)


def kernel_toy(kind, beta, k=(1.0, 100.0), m=10, steps=4000, lr=2e-3, seed=1):
    """Toy for the introduction (no runs needed): m members in a 2-D mu space (a soft and a stiff target). Each member is pulled back to its own
    beta = 0 position with stiffness k_d (the data pin the stiff target harder) and pushed by the slice 008 kernel with a fixed bandwidth from the
    beta = 0 spread: kind "one" = one kernel over both targets (h = median |mu_i - mu_j|^2), "pt" = one kernel per target (h_d = median of the
    per-target squared differences). Returns the beta = 0 and the final positions."""
    k = np.array(k)
    base = np.random.default_rng(seed).normal(size=(m, 2)) * 0.3 / np.sqrt(k)
    iu = np.triu_indices(m, 1)
    d = base[:, None] - base[None]
    h, hd = np.median((d ** 2).sum(-1)[iu]), np.median((d ** 2)[iu], axis=0)
    mu = base.copy()
    for _ in range(steps):
        d = mu[:, None] - mu[None]
        if kind == "one":
            w = np.exp(-(d ** 2).sum(-1) / h)
            g = ((w / w.sum(1, keepdims=True))[..., None] * (-2 * d / h)).sum(1)
        else:
            w = np.exp(-(d ** 2) / hd)
            g = ((w / w.sum(1, keepdims=True)) * (-2 * d / hd)).sum(1)
        mu -= lr * k * (mu - base) + lr * beta * g  # pull to the own beta = 0 fit, push away from the others
    return base, mu


def fig_kernel_toy():
    """s008_kernel_toy.png: one kernel over all targets pushes along the soft direction only; one kernel per target pushes every target."""
    base, one = kernel_toy("one", 0.3)
    _, pt = kernel_toy("pt", 0.3)
    c0, s0 = base.mean(0), base.std(0)
    from matplotlib.patches import Ellipse
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 3.3), sharex=True, sharey=True)
    panels = [(base, "A  no repulsion (β = 0)", "#9a9a9a"), (one, "B  one kernel over all targets", ARM["A"]["c"]),
              (pt, "C  one kernel per target", ARM["Apt"]["c"])]
    for ax, (mu, title, c) in zip(axs, panels):
        b, e = (base - c0) / s0, (mu - c0) / s0
        r = mu.std(0) / s0
        ax.add_patch(plt.Circle((0, 0), 3.0, fill=False, ls="--", lw=0.9, ec=INK2))  # the spread we want: 3x the beta = 0 spread
        ax.add_patch(Ellipse((0, 0), 2 * r[0], 2 * r[1], fill=True, fc=c, alpha=0.18, ec=c, lw=1.2))  # the spread we get (1 sigma)
        if mu is not base:
            for p, q in zip(b, e):
                ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK2, shrinkA=0, shrinkB=3, mutation_scale=6))
            ax.scatter(b[:, 0], b[:, 1], s=14, facecolors="none", edgecolors="#9a9a9a", lw=0.8, zorder=3)
        ax.scatter(e[:, 0], e[:, 1], s=26, color=c, edgecolors="white", lw=0.6, zorder=4)
        ax.set_title(f"{title}\nspread ×{r[0]:.1f} (T), ×{r[1]:.1f} (H$_2$O)", fontsize=9, loc="left")
        ax.set_aspect("equal")
        ax.set_xlim(-6.5, 6.5)
        ax.set_ylim(-5.5, 5.5)
        ax.set_xlabel("member μ: T (soft)")
    axs[0].set_ylabel("member μ: H$_2$O (stiff)")
    axs[0].annotate("spread needed", (2.12, 2.12), (2.6, 3.9), fontsize=7.5, color=INK2,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=INK2))
    axs[0].annotate("spread we get", (0.7, -0.7), (1.2, -3.9), fontsize=7.5, color=INK2,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=INK2))
    fig.tight_layout()
    fig.savefig(FIG / "s008_kernel_toy.png")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    fig_kernel_toy()
    if "--toy-only" in sys.argv:  # the toy needs no runs
        return
    ref, res = stats_all()
    fig_w_heatmap(ref, res)
    fig_cost_benefit(ref, res)
    fig_spread(res)
    fig_seeds(res)
    fig_beta_scan(ref, res)
    fig_seeds_w(ref, res)
    slim = {n: {k: v for k, v in r.items() if k != "spread_rep"} for n, r in res.items()}
    (FIG / "s008_numbers.json").write_text(json.dumps(dict(reference=ref, runs=slim), indent=1))
    print("wrote", sorted(p.name for p in FIG.glob("s008_*")))


if __name__ == "__main__":
    main()
