"""
Figures and numbers of docs/plans/BinningIndependent.tex -> docs/plans/figures/.

Inputs (read only; nothing in data/ is written or changed):
  data/cleaned_up_version/wavelengths.npy            centres of our 52 bins (edges are not stored)
  data/cleaned_up_version/cache/spectra.npy          the simulated spectra (only for the feature-size scale)
  data/observation_wasp39b.npy                       WASP-39b, combined JWST spectrum (233 points: wavelength, depth; no
                                                     uncertainties, no bin widths)
  data/wasp_39b_rebinning/obs_wasp39b_rebinned_*.npy the historical 2025 rebinnings onto our 52 bins

Outputs (new files, distinct names; the historical arrays are never overwritten):
  figures/binning_wasp39b.png, figures/binning_grid.png
  figures/binning_wasp39b_diagnostic_2026_12_02.csv  per-bin table (edges, coverage, contributing cells, all rebinnings)
  figures/binning_summary_2026_12_02.json            the numbers quoted in the plan

ASSUMPTIONS (the files carry no widths):
  * target edges: geometric midpoints between our bin centres (first/last bin mirrored);
  * source cells: each published point covers half the distance to its neighbours, except across a jump in point spacing
    (detector gap or instrument join, ratio > GAP_RATIO), where the cell is capped at the half-width on its other side.
    Parts of a target bin not covered by any cell are reported as uncovered, not filled.

Run from the repo root (figures need the Carlito font, found by the exoplanets-jax env; Spectres is optional and only in the 3.10 env):
    ~/miniconda3/envs/exoplanets-jax/bin/python docs/plans/make_binning_figures.py
    ~/miniconda3/envs/3.10/bin/python docs/plans/make_binning_figures.py --numbers-only   # Spectres cross-check
Regression test: tests_jax/test_binning_diagnostic.py.
"""

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "figures"
DATA = Path("data")
GAP_RATIO = 3.0
TAG = "2026_12_02"
BLUE, ORANGE, GREEN, PURPLE, GRAY = "#2a6fb0", "#d9780f", "#1baf7a", "#8e44ad", "#8a8a8a"


# ----------------------------------------------------------------------------------------------- operators
def edges_from_centres(c):
    """Target bin edges at the geometric midpoints between centres (an assumption: the files store centres only)."""
    c = np.asarray(c, float)
    mid = np.sqrt(c[1:] * c[:-1])
    return np.concatenate([[c[0] ** 2 / mid[0]], mid, [c[-1] ** 2 / mid[-1]]])


def source_cells(x, gap_ratio=GAP_RATIO):
    """Cells [lo, hi] of a point spectrum: half-way to each neighbour, but a side facing a spacing more than
    ``gap_ratio`` times the spacing on the other side (gap / instrument join) is capped at the other side's half-width.
    Returns lo, hi and a boolean array marking capped points."""
    x = np.asarray(x, float)
    if np.any(np.diff(x) <= 0):
        raise ValueError("source wavelengths must be strictly increasing")
    dx = np.diff(x)
    left = np.concatenate([[dx[0]], dx]) / 2      # half-distance to the left neighbour (mirrored at the start)
    right = np.concatenate([dx, [dx[-1]]]) / 2    # half-distance to the right neighbour (mirrored at the end)
    cap_r = right > gap_ratio * left
    cap_l = left > gap_ratio * right
    right = np.where(cap_r, left, right)
    left = np.where(cap_l, right, left)
    return x - left, x + right, cap_l | cap_r


def tophat_rebin(lo, hi, y, edges):
    """Overlap-weighted (top-hat) average of piecewise-constant cells onto target bins.
    The range check uses exactly the cells that contribute to the average (weight > 0).
    Returns a dict of arrays: mean, cell_min, cell_max, n_cells, covered (fraction of the target bin covered)."""
    lo, hi, y, edges = (np.asarray(a, float) for a in (lo, hi, y, edges))
    n = len(edges) - 1
    out = {k: np.full(n, np.nan) for k in ("mean", "cell_min", "cell_max", "covered")}
    out["n_cells"] = np.zeros(n, int)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        w = np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0.0, None)
        use = w > 0
        out["covered"][i] = w.sum() / (b - a)
        out["n_cells"][i] = use.sum()
        if use.any():
            out["mean"][i] = np.sum(w[use] * y[use]) / w[use].sum()
            out["cell_min"][i] = y[use].min()
            out["cell_max"][i] = y[use].max()
    return out


def mean_of_points_inside(x, y, edges):
    """Plain mean of the points whose centres fall inside each bin (a 'simple' binner)."""
    out = np.full(len(edges) - 1, np.nan)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        m = (x >= a) & (x < b)
        if m.any():
            out[i] = y[m].mean()
    return out


def outside_range(v, r):
    return int(np.sum((v < r["cell_min"] - 1e-12) | (v > r["cell_max"] + 1e-12)))


def stats_ppm(d):
    d = np.abs(np.asarray(d)) * 1e6
    d = d[~np.isnan(d)]
    return {"median_ppm": round(float(np.median(d)), 1), "max_ppm": round(float(d.max()), 1), "n": int(d.size)}


# ----------------------------------------------------------------------------------------------- data
def load():
    wl = np.load(DATA / "cleaned_up_version/wavelengths.npy")
    obs = np.load(DATA / "observation_wasp39b.npy")
    reb = DATA / "wasp_39b_rebinning"
    hist = {  # as stored; all notebooks pair index i with wavelengths[i] (ascending)
        "linear": np.load(reb / "obs_wasp39b_rebinned_emilie.npy")[:, 1],
        "leonardo": np.load(reb / "obs_wasp39b_rebinned_leonardo.npy"),
        "taurex_flux": np.load(reb / "obs_wasp39b_rebinned_taurex_flux.npy"),
        "taurex_simple": np.load(reb / "obs_wasp39b_rebinned_taurex_simple.npy"),
    }
    return wl, obs, hist


def analyse(wl, obs, hist):
    x, y = obs[:, 0], obs[:, 1]
    edges = edges_from_centres(wl)
    lo, hi, capped = source_cells(x)
    th = tophat_rebin(lo, hi, y, edges)
    inside = mean_of_points_inside(x, y, edges)
    s = {"assumptions": {"target_edges": "geometric midpoints of the 52 centres", "gap_ratio": GAP_RATIO,
                         "source_cells": "half-way to neighbours, capped at gaps/joins"}}
    s["source"] = {"n_points": int(len(x)), "range_um": [float(x[0]), float(x[-1])],
                   "capped_points_um": [round(float(v), 4) for v in x[capped]],
                   "has_uncertainties": False, "has_bin_widths": False}
    s["coverage"] = {"bins_partially_covered": [{"bin": int(i), "centre_um": round(float(wl[i]), 3),
                                                 "covered": round(float(th["covered"][i]), 3)}
                                                for i in np.where(th["covered"] < 0.999)[0]],
                     "bins_with_one_contributing_cell": int(np.sum(th["n_cells"] == 1)),
                     "min_contributing_cells": int(th["n_cells"].min())}
    s["tophat_outside_contributing_cell_range"] = outside_range(th["mean"], th)
    s["linear_vs_tophat"] = stats_ppm(hist["linear"] - th["mean"])
    s["linear_vs_tophat"]["argmax_um"] = round(float(wl[np.nanargmax(np.abs(hist["linear"] - th["mean"]))]), 3)
    s["linear_outside_contributing_cell_range"] = outside_range(hist["linear"], th)
    s["emilie_equals_leonardo"] = bool(np.array_equal(hist["linear"], hist["leonardo"]))
    s["linear_file_vs_np_interp_at_centres"] = stats_ppm(hist["linear"] - np.interp(wl, x, y))
    for name in ("taurex_flux", "taurex_simple"):
        f = hist[name]
        s[name] = {
            "stored_order_vs_tophat": stats_ppm(f - th["mean"]),
            "reversed_order_vs_tophat": stats_ppm(f[::-1] - th["mean"]),
            "stored_order_vs_mean_of_points_inside": stats_ppm(f - inside),
            "reversed_order_vs_mean_of_points_inside": stats_ppm(f[::-1] - inside),
            "stored_order_outside_contributing_cell_range": outside_range(f, th),
            "reversed_order_outside_contributing_cell_range": outside_range(f[::-1], th),
        }
        d = np.abs(f[::-1] - th["mean"]) * 1e6
        s[name]["reversed_vs_tophat_largest_um"] = [round(float(wl[i]), 3) for i in np.argsort(-d)[:4]]
    s["taurex_flux_vs_taurex_simple"] = stats_ppm(hist["taurex_flux"] - hist["taurex_simple"])
    s["tophat_vs_mean_of_points_inside"] = stats_ppm(th["mean"] - inside)
    try:
        import spectres  # optional

        sp = spectres.spectres(wl, x, y, fill=np.nan, verbose=False)
        s["spectres"] = {"vs_tophat": stats_ppm(sp - th["mean"]), "vs_linear": stats_ppm(sp - hist["linear"])}
    except ImportError:
        s["spectres"] = None  # not installed here; see binning_spectres_check_<TAG>.json (written by the 3.10 env)
    sims = np.load(DATA / "cleaned_up_version/cache/spectra.npy", mmap_mode="r")
    s["simulated_feature_size_ppm"] = {"median_std_over_bins": round(float(np.median(np.std(np.asarray(sims), axis=1)) * 1e6), 1),
                                       "n_spectra": int(sims.shape[0])}
    i43 = int(np.argmin(np.abs(wl - 4.305)))
    s["co2_bin_4p3um_percent"] = {"tophat": round(float(th["mean"][i43] * 100), 3),
                                  "linear": round(float(hist["linear"][i43] * 100), 3),
                                  "taurex_flux_stored": round(float(hist["taurex_flux"][i43] * 100), 3),
                                  "taurex_flux_reversed": round(float(hist["taurex_flux"][::-1][i43] * 100), 3)}
    table = {"centre_um": wl, "edge_lo_um": edges[:-1], "edge_hi_um": edges[1:], "covered": th["covered"],
             "n_cells": th["n_cells"], "cell_min": th["cell_min"], "cell_max": th["cell_max"], "tophat": th["mean"],
             "mean_points_inside": inside, "linear_hist": hist["linear"], "taurex_flux_stored": hist["taurex_flux"],
             "taurex_flux_reversed": hist["taurex_flux"][::-1], "taurex_simple_stored": hist["taurex_simple"],
             "taurex_simple_reversed": hist["taurex_simple"][::-1]}
    return s, table, th


# ----------------------------------------------------------------------------------------------- figures
def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "Carlito", "font.size": 14, "axes.labelsize": 15, "legend.fontsize": 12.5,
        "mathtext.fontset": "custom", "mathtext.rm": "Carlito", "mathtext.it": "Carlito:italic", "mathtext.bf": "Carlito:bold",
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 5, "ytick.major.size": 5, "legend.frameon": False, "axes.linewidth": 1.0, "lines.linewidth": 2,
        "savefig.dpi": 200,
    })
    return plt


def fig_wasp39b(plt, wl, obs, hist, th):
    top = th["mean"]
    flux = hist["taurex_flux"]
    fig, (ax, bx, cx) = plt.subplots(3, 1, figsize=(11, 8.6), sharex=True,
                                     gridspec_kw={"height_ratios": [2.1, 1.1, 0.5], "hspace": 0.07})
    keep = obs[:, 0] < 7.6
    ax.plot(obs[keep, 0], obs[keep, 1] * 1e2, "o", ms=3.2, color=GRAY, alpha=0.55, label="published points (233, native)")
    ax.plot(wl, top * 1e2, "-^", ms=5.5, lw=1.6, color=GREEN, label="top-hat average (reconstructed operator, this note)")
    ax.plot(wl, hist["linear"] * 1e2, "-o", ms=4.5, lw=1.4, color=BLUE, label="2025: linear interpolation at the centres")
    ax.plot(wl, flux * 1e2, "-s", ms=5, lw=1.6, color=ORANGE, label="2025: TauREx flux file, paired as in the notebooks")
    ax.set_ylabel("transit depth [%]")
    ax.set_ylim(2.03, 2.30)
    ax.legend(loc="upper left")
    ax.text(0.99, 0.95, "A", transform=ax.transAxes, ha="right", va="top", fontsize=18, fontweight="bold")

    bx.axhline(0, color="black", lw=0.8)
    bx.plot(wl, (hist["linear"] - top) * 1e6, "-o", ms=4.5, lw=1.4, color=BLUE, label="linear − top-hat")
    bx.plot(wl, (flux - top) * 1e6, "-s", ms=5, lw=1.6, color=ORANGE, label="TauREx file as paired − top-hat")
    bx.plot(wl, (flux[::-1] - top) * 1e6, "-D", ms=4.5, lw=1.4, color=PURPLE, label="TauREx file reversed − top-hat")
    bx.set_ylabel("difference [ppm]")
    bx.set_ylim(-1150, 1150)
    bx.legend(loc="upper right", ncol=1, fontsize=11.5, bbox_to_anchor=(0.965, 1.0))
    bx.text(0.99, 0.92, "B", transform=bx.transAxes, ha="right", va="top", fontsize=18, fontweight="bold")

    cx.bar(wl, th["covered"], width=np.diff(edges_from_centres(wl)) * 0.85, color=GRAY)
    cx.axhline(1, color="black", lw=0.8)
    cx.set_ylim(0, 1.2)
    cx.set_yticks([0, 1])
    cx.set_ylabel("covered")
    cx.set_xlabel("wavelength [µm]")
    cx.set_xlim(0.45, 7.6)
    cx.text(0.99, 0.9, "C", transform=cx.transAxes, ha="right", va="top", fontsize=18, fontweight="bold")
    fig.savefig(OUT / "binning_wasp39b.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def split_instruments(x):
    """Boolean mask of the MIRI LRS points in the combined WASP-39b file: they sit on a 0.25 um grid starting at 5.125 um
    (checked by eye on the file: 26 points 5.125 ... 11.375); everything else is NIRSpec PRISM (0.53 ... 5.34 um).
    The two segments overlap at 5.125-5.34 um, so a resolving power from the spacing of neighbours must be computed per instrument."""
    k = (x - 5.125) / 0.25
    return (x >= 5.12) & (np.abs(k - np.round(k)) < 1e-6)


def resolving_power_from_spacing(x):
    """R = x / dx with dx the spacing of neighbouring points (central difference; one-sided at the ends).
    Assumes adjacent bins touch: the files carry no bin widths."""
    dx = np.gradient(x)
    return x / dx


def fig_grid(plt, wl, obs):
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

    x = obs[:, 0]
    miri = split_instruments(x)
    e = edges_from_centres(wl)
    R = wl / np.diff(e)
    n_inside = np.array([np.sum((x >= a) & (x < b)) for a, b in zip(e[:-1], e[1:])])
    n_beyond = int(np.sum(x >= e[-1]))
    print(f"grid figure: PRISM {np.sum(~miri)} points, MIRI {np.sum(miri)}; points per our bin min {n_inside.min()} "
          f"median {np.median(n_inside):.0f} max {n_inside.max()}; {n_beyond} points beyond {e[-1]:.2f} um")

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[2.3, 1], hspace=0.12))
    INST = "#5a5a5a"

    # A: resolving power of both binnings
    for m, mk, lab in [(~miri, "o", "JWST NIRSpec PRISM"), (miri, "D", "JWST MIRI LRS")]:
        ax.plot(x[m], resolving_power_from_spacing(x[m]), mk, ms=3.4 if mk == "o" else 4.2, color=INST if mk == "D" else GRAY,
                alpha=0.75, mec="none", label=f"WASP-39b as published, {lab}")
    for a, b, r in zip(e[:-1], e[1:], R):
        ax.plot([a, b], [r, r], color=BLUE, lw=3.4, solid_capstyle="butt")
        ax.plot([b, b], [r * 0.92, r * 1.08], color="white", lw=2.0)  # visible gap between adjacent bins
    ax.plot([], [], color=BLUE, lw=3.4, label="our 52 bins (Ariel-like grid)")
    for xt, yt, txt in [(0.72, 2.45, "3 broad bands"), (1.45, 6.6, "R ≈ 10"), (2.75, 36, "R = 50"), (5.6, 10.3, "R ≈ 15")]:
        ax.text(xt, yt, txt, ha="center", va="center", fontsize=12.5, color=BLUE)
    # which instrument covers what (WASP-39b): brackets at the top
    for lo, hi, yb, txt in [(x[~miri].min(), x[~miri].max(), 900, "JWST NIRSpec PRISM"),
                            (x[miri].min(), x[miri].max(), 2000, "JWST MIRI LRS (0.25 µm bins)")]:
        ax.plot([lo, hi], [yb, yb], color=INST, lw=1.2)
        for xe in (lo, hi):
            ax.plot([xe, xe], [yb / 1.15, yb], color=INST, lw=1.2)
        ax.text(np.sqrt(lo * hi), yb * 1.18, txt, ha="center", va="bottom", fontsize=11.5, color=INST)
    ax.axvspan(e[-1], 12.2, color="#f2f2f2", zorder=0)
    ax.text(9.4, 3.0, "beyond our grid:\nnot used", ha="center", va="center", fontsize=11.5, color="#777777")
    ax.set_yscale("log")
    ax.set_ylim(1.5, 4000)
    ax.set_ylabel(r"resolving power $\lambda/\Delta\lambda$" + "\n(higher = narrower bins)")
    handles, labels = ax.get_legend_handles_labels()
    ax.text(0.005, 0.97, "A", transform=ax.transAxes, ha="left", va="top", fontsize=18, fontweight="bold")

    # B: how many published points end up in each of our bins
    for a, b, n in zip(e[:-1], e[1:], n_inside):
        bx.bar(np.sqrt(a * b), n, width=(b - a) * 0.9, color=BLUE, alpha=0.75)
    bx.axvspan(e[-1], 12.2, color="#f2f2f2", zorder=0)
    bx.text(9.4, 0.62 * n_inside.max(), f"{n_beyond} points", ha="center", va="center", fontsize=11.5, color="#777777")
    bx.set_ylabel("published points\nper bin of ours")
    bx.set_xscale("log")
    bx.set_xlim(0.45, 12.2)
    bx.xaxis.set_major_locator(FixedLocator([0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 10]))
    bx.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    bx.xaxis.set_minor_locator(NullLocator())
    bx.xaxis.set_minor_formatter(NullFormatter())
    bx.set_xlabel("wavelength [µm] (log scale)")
    bx.text(0.005, 0.95, "B", transform=bx.transAxes, ha="left", va="top", fontsize=18, fontweight="bold")
    bx.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.5), ncol=3, frameon=False, fontsize=11, columnspacing=1.2)
    fig.savefig(OUT / "binning_grid.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def write_table(table):
    cols = list(table)
    with open(OUT / f"binning_wasp39b_diagnostic_{TAG}.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for i in range(len(table["centre_um"])):
            f.write(",".join(f"{table[c][i]:.8g}" for c in cols) + "\n")


if __name__ == "__main__":
    import sys

    OUT.mkdir(exist_ok=True)
    wl, obs, hist = load()
    summary, table, th = analyse(wl, obs, hist)
    if summary["spectres"] is not None:  # Spectres check in its own file, so a run without Spectres does not drop it
        (OUT / f"binning_spectres_check_{TAG}.json").write_text(json.dumps(summary["spectres"], indent=1))
    if "--numbers-only" in sys.argv:
        print(json.dumps(summary["spectres"], indent=1))
        sys.exit(0)
    plt = _style()
    fig_wasp39b(plt, wl, obs, hist, th)
    fig_grid(plt, wl, obs)
    write_table(table)
    (OUT / f"binning_summary_{TAG}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
