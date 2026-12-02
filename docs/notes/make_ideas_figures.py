"""
Figures of docs/notes/paper_ideas_sbi.tex -> docs/notes/figures/ideas_*.png.
Schematic figures only (no trained models); the bin wavelengths come from data/cleaned_up_version/wavelengths.npy.
Run from the repo root:
    ~/miniconda3/envs/exoplanets-jax/bin/python docs/notes/make_ideas_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / "figures"
BLUE, PINK, GREEN, GRAY, ORANGE, PURPLE = "#2a6fb0", "#c2185b", "#1baf7a", "#7a7a7a", "#d9780f", "#6f42a8"
plt.rcParams.update({
    "font.family": "Carlito", "font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16, "legend.fontsize": 13,
    "mathtext.fontset": "custom", "mathtext.rm": "Carlito", "mathtext.it": "Carlito:italic", "mathtext.bf": "Carlito:bold",
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 6, "ytick.major.size": 6, "legend.frameon": False, "axes.linewidth": 1.0, "lines.linewidth": 2, "savefig.dpi": 200,
})

# Wavelength groups for the compositional test (edges in micron); chosen to resemble the JWST instruments used for WASP-39b.
GROUPS = [("A: 0.55–2.8 µm\n≈ NIRISS SOSS", 0.0, 2.8, BLUE, 1.6), ("B: 2.8–5.3 µm\n≈ NIRSpec G395H", 2.8, 5.3, ORANGE, 4.0),
          ("C: 5.3–7.3 µm\n≈ start of MIRI LRS", 5.3, 8.0, PURPLE, 6.45)]
# JWST instrument modes (approximate wavelength ranges, micron) used in the WASP-39b Early Release Science programme.
INSTR = [("NIRISS SOSS", 0.6, 2.8), ("NIRCam F322W2", 2.4, 4.0), ("NIRSpec G395H", 2.87, 5.14), ("NIRSpec PRISM", 0.6, 5.3),
         ("MIRI LRS", 5.0, 12.0)]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def fig_bins():
    wl = np.load("data/cleaned_up_version/wavelengths.npy")
    fig, ax = plt.subplots(figsize=(12, 3.6))
    for i, (name, lo, hi) in enumerate(INSTR):
        y = 1.6 + 0.42 * i
        ax.plot([lo, min(hi, 8.0)], [y, y], color=GRAY, lw=6, solid_capstyle="butt", alpha=0.55)
        ax.text(min(hi, 8.0) + 0.08 if hi < 7.5 else lo - 0.08, y, name + (" (to 12 µm)" if hi > 8 else ""), va="center", fontsize=12,
                color="black", ha="left" if hi < 7.5 else "right")
    for name, lo, hi, col, xlab in GROUPS:
        sel = (wl >= lo) & (wl < hi)
        ax.vlines(wl[sel], 0.15, 1.15, color=col, lw=2)
        ax.text(xlab, -0.1, f"{name}, {sel.sum()} bins", ha="center", va="top", fontsize=12, color=col)
    ax.set_xlim(0.4, 8.0)
    ax.set_ylim(-1.15, 1.6 + 0.42 * len(INSTR))
    ax.set_yticks([])
    ax.set_xlabel("wavelength [µm]")
    ax.text(0.42, 0.65, "our 52 bins", rotation=90, va="center", ha="right", fontsize=12)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.tick_params(top=False, right=False)
    save(fig, "ideas_bins")


def gauss2d(x, y, mu, cov):
    d = np.stack([x - mu[0], y - mu[1]], -1)
    inv = np.linalg.inv(cov)
    return np.exp(-0.5 * np.einsum("...i,ij,...j->...", d, inv, d))


def fig_compose():
    """Toy: two wavelength groups constrain different combinations of (T, log X); their product is sharp."""
    x, y = np.meshgrid(np.linspace(-3, 3, 400), np.linspace(-3, 3, 400))
    truth = np.array([0.3, -0.4])
    c1 = np.array([[1.6, 1.45], [1.45, 1.4]])  # degenerate along T ~ log X
    c2 = np.array([[1.3, -1.0], [-1.0, 0.95]])  # degenerate along the other diagonal
    p1, p2 = gauss2d(x, y, truth + [0.15, 0.05], c1), gauss2d(x, y, truth + [-0.1, 0.1], c2)
    prod = p1 * p2
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True)
    for ax, p, col, title in [(axs[0], p1, BLUE, r"$p(\theta\,|\,x_A)$: group A alone"),
                              (axs[1], p2, ORANGE, r"$p(\theta\,|\,x_B)$: group B alone"),
                              (axs[2], prod, GREEN, r"$\propto p(\theta|x_A)\,p(\theta|x_B)\,/\,p(\theta)$")]:
        if ax is axs[2]:
            ax.contour(x, y, p1, levels=[np.exp(-2), np.exp(-0.5)], colors=BLUE, linewidths=1, alpha=0.4)
            ax.contour(x, y, p2, levels=[np.exp(-2), np.exp(-0.5)], colors=ORANGE, linewidths=1, alpha=0.4)
        m = p.max()
        ax.contourf(x, y, p, levels=[m * np.exp(-2), m * np.exp(-0.5), m * 1.01], colors=[col, col], alpha=0.35)
        ax.contour(x, y, p, levels=[m * np.exp(-2), m * np.exp(-0.5)], colors=col, linewidths=2)
        ax.plot(*truth, marker="*", ms=16, color="black", ls="none")
        ax.set_title(title, fontsize=14)
        ax.set_xlabel(r"$T$ (standardized)")
        ax.set_aspect("equal")
    axs[0].set_ylabel(r"$\log X_{\mathrm{H_2O}}$ (standardized)")
    axs[0].text(-2.8, 2.6, "schematic, flat prior", fontsize=12, color=GRAY, va="top")
    save(fig, "ideas_compose")


if __name__ == "__main__":
    fig_bins()
    fig_compose()
