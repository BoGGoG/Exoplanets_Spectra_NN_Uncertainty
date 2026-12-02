"""
Figure 1 of docs/plans/BinningIndependent.tex -> docs/plans/figures/binning_concept.{pdf,png}.

A toy, but an exact one (it is the linear-Gaussian model of Stage 0 in the plan):
  depth(lambda) = r + a * f(lambda),  r = continuum level (plays the role of the planet radius),
                                      a = band strength (plays the role of an abundance),
  f = two absorption bands with fine line structure (band 2 half as high and wider than band 1). Nothing is tuned: the bar
  heights are the exact top-hat averages of the spectrum over each bin.
Each binning is a set of top-hat bins with photon-noise error bars (sigma_i proportional to 1/sqrt(bin width), same exposure).
The posterior of (r, a) is Gaussian and exact: P = (S^-1 + H^T C^-1 H)^-1, mean = P (S^-1 m0 + H^T C^-1 y), H = [1, A f].

No data are read. Run from the repo root (Carlito font from the exoplanets-jax env):
    ~/miniconda3/envs/exoplanets-jax/bin/python docs/plans/make_concept_figure.py
"""

from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "figures"
BLUE, ORANGE, INK, GRAY = "#2a6fb0", "#d9780f", "#1f2a44", "#8a8a8a"

# ------------------------------------------------------------------------------------------------ the toy model
LAM = np.linspace(0.5, 9.5, 18001)                       # "high-resolution" simulation grid
EDGES_FINE = np.array([0.5, 1.0, 1.35, 1.6, 1.8, 1.95, 2.1, 2.25, 2.45, 2.75, 3.15, 3.6,
                       4.3, 5.0, 5.6, 6.1, 6.6, 7.1, 7.7, 8.5, 9.5])
EDGES_COARSE = np.array([0.5, 2.2, 4.0, 6.0, 9.5])            # wide, uneven bins; none is pure continuum
TRUTH = np.array([1.0, 1.0])                             # (r, a)
PRIOR_MEAN, PRIOR_SD = np.array([1.0, 1.0]), np.array([0.35, 0.45])
SIGMA_REF, WIDTH_REF = 0.075, 0.3                        # error bar of a bin of width 0.3


def gauss(x, mu, s):
    return np.exp(-0.5 * ((x - mu) / s) ** 2)


def top_hat(edges, values, lam=LAM):
    """Exact top-hat average of a finely sampled function over each bin (trapezoid rule on the fine grid)."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (lam >= lo) & (lam <= hi)
        out.append(np.trapezoid(values[m], lam[m]) / (hi - lo))
    return np.array(out)


def template():
    lines = 1 + 0.28 * np.cos(2 * np.pi * LAM / 0.11)    # unresolved line structure inside the bands
    band1 = 1.0 * gauss(LAM, 2.05, 0.32)
    band2 = 0.5 * gauss(LAM, 6.5, 1.2)
    return (band1 + band2) * lines


def binned(edges, f, rng):
    width = np.diff(edges)
    sigma = SIGMA_REF * np.sqrt(WIDTH_REF / width)
    fbar = top_hat(edges, f)
    y = TRUTH[0] + TRUTH[1] * fbar + rng.normal(0, sigma)
    return dict(edges=edges, centre=0.5 * (edges[1:] + edges[:-1]), fbar=fbar, sigma=sigma, y=y)


def posterior(t):
    H = np.column_stack([np.ones_like(t["fbar"]), t["fbar"]])
    Cinv = np.diag(1 / t["sigma"] ** 2)
    Sinv = np.diag(1 / PRIOR_SD ** 2)
    P = np.linalg.inv(Sinv + H.T @ Cinv @ H)
    return P @ (Sinv @ PRIOR_MEAN + H.T @ Cinv @ t["y"]), P


# ------------------------------------------------------------------------------------------------ drawing
def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "Carlito", "font.size": 13.5, "axes.labelsize": 14,
        "mathtext.fontset": "custom", "mathtext.rm": "Carlito", "mathtext.it": "Carlito:italic", "mathtext.bf": "Carlito:bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9,
        "axes.edgecolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555",
        "savefig.dpi": 220,
    })
    return plt


def gradient_fill(ax, x, y, y0, color, alpha_top=0.55):
    """Fill between y0 and y with a vertical colour gradient (transparent at the bottom)."""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Polygon

    rgb = np.array(to_rgb(color))
    grad = np.zeros((256, 1, 4))
    grad[..., :3] = rgb
    grad[..., 3] = alpha_top * np.linspace(0, 1, 256)[:, None] ** 0.55
    ymax = y.max()
    im = ax.imshow(grad, extent=[x.min(), x.max(), y0, ymax], origin="lower", aspect="auto", zorder=1)
    clip = Polygon(np.column_stack([np.r_[x[0], x, x[-1]], np.r_[y0, y, y0]]), closed=True, fc="none", ec="none")
    ax.add_patch(clip)
    im.set_clip_path(clip)


def draw_bins(ax, t, depth, color, y0):
    from matplotlib.patches import FancyBboxPatch

    ax.plot(LAM, depth, color=GRAY, lw=0.6, alpha=0.55, zorder=2)
    for lo, hi, yb in zip(t["edges"][:-1], t["edges"][1:], TRUTH[0] + TRUTH[1] * t["fbar"]):
        gap = 0.025
        ax.add_patch(FancyBboxPatch((lo + gap, y0), hi - lo - 2 * gap, yb - y0, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=color, ec="none", alpha=0.22, zorder=3, mutation_aspect=0.25))
        ax.plot([lo + gap, hi - gap], [yb, yb], color=color, lw=2.6, solid_capstyle="round", zorder=4)
    ax.errorbar(t["centre"], t["y"], yerr=t["sigma"], fmt="o", ms=5.5, mfc="white", mec=INK, mew=1.4,
                ecolor=INK, elinewidth=1.3, capsize=2.5, zorder=6)


def ellipse(ax, mean, P, nsig, **kw):
    from matplotlib.patches import Ellipse

    vals, vecs = np.linalg.eigh(P)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    w, h = 2 * nsig * np.sqrt(vals[1]), 2 * nsig * np.sqrt(vals[0])
    ax.add_patch(Ellipse(mean, w, h, angle=ang, **kw))


def main():
    plt = setup()
    from matplotlib.patches import ConnectionPatch, FancyBboxPatch

    f = template()
    depth = TRUTH[0] + TRUTH[1] * f
    rng = np.random.default_rng(7)
    fine, coarse = binned(EDGES_FINE, f, rng), binned(EDGES_COARSE, f, rng)
    post = {"fine": posterior(fine), "coarse": posterior(coarse)}
    sd = {k: np.sqrt(np.diag(P)) for k, (_, P) in post.items()}
    print(f"coarse f averages {np.round(coarse['fbar'], 3)}; posterior sd (r, a): fine {np.round(sd['fine'], 3)}, "
          f"coarse {np.round(sd['coarse'], 3)}")

    fig = plt.figure(figsize=(10.6, 5.9))
    gs = fig.add_gridspec(3, 3, width_ratios=[3.3, 1.2, 2.35], height_ratios=[1, 1, 1], hspace=0.42, wspace=0.06,
                          left=0.045, right=0.95, top=0.93, bottom=0.08)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[i, 0]) for i in range(3))
    ax_mid = fig.add_subplot(gs[:, 1]); ax_mid.axis("off")
    ax_d = fig.add_subplot(gs[:, 2])
    y0, ytop = 0.85, depth.max() * 1.08

    # a: the atmosphere at high resolution
    gradient_fill(ax_a, LAM, depth, y0, INK, alpha_top=0.6)
    ax_a.plot(LAM, depth, color=INK, lw=0.9, zorder=3)
    for c, lab in [(2.05, "band 1"), (6.5, "band 2")]:
        m = np.abs(LAM - c) < 0.06
        ax_a.annotate(lab, (c, depth[m].max()), xytext=(c + 0.55, depth[m].max() + 0.12), fontsize=12.5, color="#444444",
                      arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8))

    # b, c: two binnings of the same atmosphere
    draw_bins(ax_b, fine, depth, BLUE, y0)
    draw_bins(ax_c, coarse, depth, ORANGE, y0)

    titles = [("a", "One atmosphere, simulated at high resolution"),
              ("b", f"Fine binning: {len(fine['y'])} narrow bins"),
              ("c", f"Coarse binning: {len(coarse['y'])} wide bins of unequal width")]
    for ax, (letter, title) in zip((ax_a, ax_b, ax_c), titles):
        ax.set_xlim(LAM[0], LAM[-1]); ax.set_ylim(y0, ytop)
        ax.set_title(rf"$\mathbf{{{letter}}}$   {title}", loc="left", fontsize=14.5, pad=4)
        ax.set_yticks([1, 2, 3]); ax.set_ylabel("depth")
        if ax is not ax_c:
            ax.set_xticklabels([])
    ax_c.set_xlabel("wavelength (arbitrary units)")

    # middle: one network for both binnings
    box = FancyBboxPatch((0.1, 0.40), 0.8, 0.20, boxstyle="round,pad=0.02,rounding_size=0.06", transform=ax_mid.transAxes,
                         fc="#f3f5fa", ec=INK, lw=1.3)
    ax_mid.add_patch(box)
    ax_mid.text(0.5, 0.515, "one trained\nnetwork", transform=ax_mid.transAxes, ha="center", va="center", fontsize=13.5,
                fontweight="bold", color=INK, linespacing=1.1)
    ax_mid.text(0.5, 0.435, "reads any binning", transform=ax_mid.transAxes, ha="center", va="center", fontsize=11, color="#555555")
    for src, col, yy in [(ax_b, BLUE, 0.56), (ax_c, ORANGE, 0.44)]:
        fig.add_artist(ConnectionPatch((1.01, 0.5), (0.1, yy), coordsA=src.transAxes, coordsB=ax_mid.transAxes,
                                       arrowstyle="-|>", mutation_scale=16, color=col, lw=2.0,
                                       connectionstyle="arc3,rad=-0.12" if col == BLUE else "arc3,rad=0.12"))
    for col, yy, rad in [(BLUE, 0.56, -0.12), (ORANGE, 0.44, 0.12)]:
        fig.add_artist(ConnectionPatch((0.9, yy), (-0.03, 0.5 + (yy - 0.5) * 0.6), coordsA=ax_mid.transAxes, coordsB=ax_d.transAxes,
                                       arrowstyle="-|>", mutation_scale=16, color=col, lw=2.0, connectionstyle=f"arc3,rad={rad}"))

    # d: the exact posteriors
    ellipse(ax_d, PRIOR_MEAN, np.diag(PRIOR_SD ** 2), 2, fc="none", ec=GRAY, lw=1.2, ls=(0, (4, 3)), zorder=1)
    for key, col in [("coarse", ORANGE), ("fine", BLUE)]:
        mean, P = post[key]
        ellipse(ax_d, mean, P, 2, fc=col, ec="none", alpha=0.18, zorder=2)
        ellipse(ax_d, mean, P, 1, fc=col, ec="none", alpha=0.45, zorder=3)
        ellipse(ax_d, mean, P, 2, fc="none", ec=col, lw=1.6, zorder=4)
    ax_d.plot(*TRUTH, marker="*", ms=17, mfc="white", mec=INK, mew=1.5, zorder=6, ls="none")
    ax_d.set_xlim(0.2, 1.8); ax_d.set_ylim(0.0, 2.2)
    ax_d.set_xlabel(r"continuum level $r$  (like the planet radius)")
    ax_d.set_ylabel(r"band strength $a$  (like an abundance)")
    ax_d.yaxis.tick_right(); ax_d.yaxis.set_label_position("right")
    ax_d.set_title(r"$\mathbf{d}$   What a correct retrieval returns", loc="left", fontsize=14.5, pad=4)
    ax_d.grid(color="#e6e6e6", lw=0.7, zorder=0)
    mc, Pc = post["coarse"]
    vals, vecs = np.linalg.eigh(Pc)
    tip = mc + 2 * np.sqrt(vals[1]) * vecs[:, 1] * np.sign(vecs[1, 1])
    ax_d.annotate("coarse: wider, and $r$, $a$\nstrongly correlated", tip, xytext=(0.26, 1.72), fontsize=12.5, color="#333333", bbox=dict(fc="white", ec="none", pad=1),
                  va="top", arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.0, relpos=(0.75, 0.0), shrinkA=2, shrinkB=1))
    mf, Pf = post["fine"]
    ax_d.annotate("fine: both\npinned down", mf + np.array([0.04, -0.03]), xytext=(1.22, 0.6), fontsize=12.5,
                  color="#333333", bbox=dict(fc="white", ec="none", pad=1), arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.0))
    ax_d.text(0.36, 0.3, "prior\n(95 %)", fontsize=12, color="#666666", ha="center", va="center")
    ax_d.text(1.06, 1.06, "truth", fontsize=12, color="#333333", ha="left", va="bottom")
    ax_d.text(0.98, 0.015, "shaded: 68 % and 95 %", transform=ax_d.transAxes, ha="right", va="bottom", fontsize=11.5,
              color="#666666")

    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"binning_concept.{ext}", bbox_inches="tight", pad_inches=0.05)
    print("wrote", OUT / "binning_concept.pdf")


if __name__ == "__main__":
    main()
