"""
Figures of Part III of the running notes (docs/notes/repulsive_ensembles.tex): one network for any instrument.
Reads the tracked tables docs/overview/data/{rbar,warning,noise_scan}.csv (slices 012-015); the numbers of the precision figure are copied from
docs/slices/020-nine-gas-precision.md ("The gap") and docs/RESULTS.md (2026-12-24, slice 020).
Writes docs/notes/figures/any_{binning,noise,precision}.png. Run from the repo root (CPU):
    ~/miniconda3/envs/exoplanets-jax/bin/python docs/notes/make_binning_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/overview/data"
FIG = Path(__file__).resolve().parent / "figures"
BLUE, ORANGE, GREEN, INK, INK2, GRID = "#257de0", "#f47230", "#00a07a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def binning():
    err = pl.read_csv(DATA / "rbar.csv").filter(pl.col("set").str.contains(r"^S\d+$")).with_columns(bins=pl.col("set").str.slice(1).cast(int)).sort("bins")
    warn = pl.read_csv(DATA / "warning.csv").sort("bins")
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.1), width_ratios=[1.35, 1])
    for model, label, color, marker in [("Ariel-only network", "trained on the Ariel bins only", ORANGE, "s"), ("Deep Sets (011)", "any binning, Deep Sets", GREEN, "D"),
                                        ("Set Transformer (final)", "any binning, Set Transformer", BLUE, "o")]:
        d = err.filter(pl.col("model") == model)
        a.plot(d["bins"], d["error"], color=color, marker=marker, ms=4, lw=1.6, label=label)
    a.axhline(1, color=INK2, ls="--", lw=1)
    a.text(1, 1.12, "knows only the prior", color=INK2, fontsize=8)
    a.set(xscale="log", yscale="log", ylim=(0.25, 2e5), xlabel="number of bins", ylabel="error / prior width", title="A  Error")
    a.legend(fontsize=8, loc="upper left")
    b.plot(warn["bins"], 100 * warn["flagged"], color=BLUE, marker="o", ms=4, lw=1.6)
    b.set(xscale="log", ylim=(-3, 100), xlabel="number of bins", ylabel="spectra flagged (%)", title="B  Warning from the disagreement")
    fig.tight_layout()
    fig.savefig(FIG / "any_binning.png")


def noise():
    scan = pl.read_csv(DATA / "noise_scan.csv").filter((pl.col("bins") == "Ariel bins") & (pl.col("parameter") == "T"))
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.9), sharex=True)
    for model, own, label, color, marker in [("old", "old", "noise tied to the planet", ORANGE, "s"), ("new", "new", "noise independent of the planet", BLUE, "o")]:
        d = scan.filter((pl.col("model") == model) & (pl.col("noise") == own)).sort("k")
        axes[0].plot(d["k"], d["shift"], color=color, marker=marker, ms=4, lw=1.6, label=label)
        axes[1].plot(d["k"], d["typical"], color=color, marker=marker, ms=4, lw=1.6, label=label)
    for ax, title, y in [(axes[0], "A  Common shift", "median shift of T / prior width"), (axes[1], "B  Shift of a typical spectrum", "median |shift| of T / prior width")]:
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2], ["0.5", "1", "2"])
        ax.minorticks_off()
        ax.set(title=title, xlabel="stated error bars multiplied by", ylabel=y)
    axes[0].legend(fontsize=8, title="trained with", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "any_noise.png")


def precision():
    sn = ["10-30", "30-100", "100-300", "300-1000"]  # S/N > 1000 is off scale (width 6, center 4)
    single = {"width": ([1.22, 1.23, 1.33, 1.79], [1.19, 1.21, 1.35, 1.62]), "center": ([0.30, 0.38, 0.54, 0.87], [0.32, 0.35, 0.59, 1.07])}
    pair = {"width": [1.21, 1.24, 1.40, 1.84], "center": [0.28, 0.34, 0.52, 0.77]}
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0))
    for ax, key, title, ideal in [(axes[0], "width", "A  Error bar", 1), (axes[1], "center", "B  Distance of the means", 0)]:
        for k, (values, marker) in enumerate(zip(single[key], ("o", "^"))):
            ax.plot(sn, values, color=BLUE, marker=marker, ms=5, lw=1.2, label=f"one network, seed {k}")
        ax.plot(sn, pair[key], color=ORANGE, marker="s", ms=4, lw=1.6, label="both together")
        ax.axhline(ideal, color=INK2, ls="--", lw=1)
        ax.set(title=title, xlabel="S/N of the features", ylabel="in units of the retrieval's sd")
        ax.tick_params(axis="x", labelsize=8)
    axes[0].legend(fontsize=8)
    c = axes[2]
    c.plot([0, 1, 2, 3, 4], [0.45, 0.42, 0.40, 0.39, 0.38], color=BLUE, marker="o", mfc="white", ms=5, lw=1.4, label="expected")
    c.plot([0, 1], [0.48, 0.42], color=ORANGE, marker="s", ms=5, ls="none", label="measured")
    c.axhline(0.3, color=INK2, ls="--", lw=1)
    c.text(0, 0.305, "target proposed for the next step", color=INK2, fontsize=8)
    c.set_xticks(range(5), ["1", "2", "5", "10", "∞"])
    c.set(ylim=(0.25, 0.52), title="C  More networks (S/N 10–1000)", xlabel="networks averaged", ylabel="distance / retrieval's sd")
    c.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "any_precision.png")


if __name__ == "__main__":
    binning()
    noise()
    precision()
