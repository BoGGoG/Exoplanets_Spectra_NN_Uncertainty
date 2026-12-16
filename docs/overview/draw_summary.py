"""Draw the two figures of the summary at the top of notebooks/slice_016_overview.py (SVG).

Run from the repo root (CPU, seconds; importing draw_networks.py redraws its figures too):
    JAX_PLATFORMS=cpu ~/miniconda3/envs/exoplanets-jax/bin/python docs/overview/draw_summary.py

net_summary_binning.svg: stored predictions (binnings*.csv, the planet of section 8). net_summary_errorbars.svg: a sketch, no data.
"""
import math

import numpy as np
import polars as pl
from draw_networks import BLUE, GREY, INK, ORANGE, OUT, Figure


def gauss(x, mean, sd):
    return np.exp(-0.5 * ((x - mean) / sd) ** 2) / sd


def curve(fig, xs, ys, color, width=2.0, fill=0.0, dash=""):
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    fig.parts.append(f'<polyline points="{points}" fill="{color if fill else "none"}" fill-opacity="{fill}" stroke="{color}" stroke-width="{width}"'
                     + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")


def line(fig, x1, y1, x2, y2, color=GREY, width=1.0, dash=""):
    curve(fig, (x1, x2), (y1, y2), color, width, dash=dash)


def binning():
    fig = Figure("summary_binning", 960, 372)
    bins, answers = pl.read_csv(OUT / "binnings.csv"), pl.read_csv(OUT / "binnings_answer.csv")
    rows = [("coarse: 22 bins", "22 wide bins"), ("Ariel: 52 bins", "52 bins (Ariel)"), ("fine: 275 bins", "275 narrow bins")]
    panels = [("T", "Temperature (K)", 600, 2800, (1000, 1500, 2000, 2500)), ("CO2", "CO₂ abundance (log₁₀)", -5.4, -3.6, (-5, -4.5, -4))]
    fig.text(150, 22, "The same planet, measured in different bins", 14, True)
    fig.text(435, 22, "One network", 14, True)
    fig.text(745, 22, "Predictions with uncertainties", 14, True)
    fig.box(365, 125, 140, 120, "neural network", ("the same one", "for all binnings"), "learned")
    for k, (name, label) in enumerate(rows):
        top, height = 42 + 98 * k, 68
        base = top + height
        d = bins.filter(pl.col("binning") == name)
        px = lambda lam: 20 + 260 * np.log(lam / 0.5) / math.log(7.8 / 0.5)
        py = lambda depth: base - 6 - (height - 12) * (depth - 1.40) / (1.70 - 1.40)
        line(fig, 20, base, 280, base)
        for lo, hi, depth in d.select("lo", "hi", "depth").iter_rows():
            line(fig, px(lo), py(depth), max(px(hi), px(lo) + 1.5), py(depth), BLUE, 3)
        fig.text(24, top + 10, label, 12.5, anchor="start")
        middle = top + height / 2
        fig.arrow((290, middle), (325, middle), (358, 185 + 30 * (k - 1)))
        fig.arrow((512, 185 + 30 * (k - 1)), (540, middle), (560, middle))
        for j, (p, _, lo, hi, _) in enumerate(panels):
            x0, w = 575 + 190 * j, 170
            a = answers.filter((pl.col("binning") == name) & (pl.col("parameter") == p)).row(0, named=True)
            peak = 1 / answers.filter((pl.col("parameter") == p) & pl.col("binning").is_in([r[0] for r in rows]))["sd"].min()
            grid = np.linspace(lo, hi, 160)
            sx = lambda v: x0 + w * (v - lo) / (hi - lo)
            curve(fig, sx(grid), base - (height - 8) * gauss(grid, a["mean"], a["sd"]) / peak, BLUE, 2, 0.18)
            line(fig, x0, base, x0 + w, base)
            line(fig, sx(a["true"]), top - 2, sx(a["true"]), base, INK, 1.8, "5 3")
    for j, (_, title, lo, hi, ticks) in enumerate(panels):
        x0, w = 575 + 190 * j, 170
        for v in ticks:
            fig.text(x0 + w * (v - lo) / (hi - lo), 322, f"{v:g}".replace("-", "−"), 11.5)
        fig.text(x0 + w / 2, 340, title, 12.5)
    for lam in (0.5, 1, 2, 5):
        fig.text(20 + 260 * math.log(lam / 0.5) / math.log(7.8 / 0.5), 322, f"{lam:g}", 11.5)
    fig.text(150, 340, "wavelength (µm)", 12.5)
    fig.text(745, 362, "dashed: true value · curve: predicted probability, wide = unsure", 12, color="#555555")
    fig.save()


def errorbars():
    fig = Figure("summary_errorbars", 960, 232)
    grid = np.linspace(-5, 5, 240)
    agree, disagree = np.array([-0.25, -0.1, 0.05, 0.15, 0.3]), np.array([-2.0, -1.1, 0.1, 0.9, 2.1])
    panels = [("1. One network", "predicts best value and error bar", [0.0], False),
              ("2. Several networks agree", "→ the error bar stays as it is", agree, True),
              ("3. Several networks disagree", "→ the error bar grows", disagree, True)]
    for k, (title, subtitle, means, several) in enumerate(panels):
        x0, w, base, height, sd = 25 + 320 * k, 270, 190, 110, 0.8
        sx = lambda v: x0 + w * (v + 5) / 10
        sy = lambda v: base - height * v * 0.8
        fig.text(x0 + w / 2, 22, title, 14, True)
        fig.text(x0 + w / 2, 42, subtitle, 12.5)
        total = math.sqrt(sd**2 + float(np.var(means)))
        if several:
            for m in means:
                curve(fig, sx(grid), sy(gauss(grid, m, sd)), BLUE, 1.3)
        color = ORANGE if several else BLUE
        curve(fig, sx(grid), sy(gauss(grid, float(np.mean(means)), total)), color, 3, 0.15)
        line(fig, x0, base, x0 + w, base)
        mean = float(np.mean(means))
        line(fig, sx(mean - total), base + 12, sx(mean + total), base + 12, color, 3)
        fig.parts.append(f'<circle cx="{sx(mean):.1f}" cy="{base + 12}" r="5" fill="{color}"/>')
        fig.text(sx(mean + total) + 9, base + 16, "error bar (1σ)", 12, anchor="start")
    fig.text(480, 227, "Sketch. Blue: single networks · orange: all networks combined", 12, color="#555555")
    fig.save()


if __name__ == "__main__":
    binning()
    errorbars()
