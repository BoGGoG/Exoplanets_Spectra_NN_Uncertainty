"""
Figures of the slice 006 hold-out test for the deck (assets/ho_*.png), drawn from the slice 006 notebook.

The notebook (notebooks/slice_006_repulsion_hold_out.py) is run as a script (app.run()), and its data and chart helpers are reused
(curve_df, ratio_df, spec, abs_panel, ratio_panel, shade, x_T), so the slides show exactly the notebook's curves.
Charts are rendered with vl_convert in Calibri (the Windows font directory), 2x scale.

Run from the repo root (CPU, ~30 s):
    JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python docs/slides/repulsive_ensembles/make_holdout_figures.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import vl_convert as vlc

REPO = Path(__file__).resolve().parents[3]
ASSETS = Path(__file__).resolve().parent / "assets"
FONT_DIR = Path("/mnt/c/Windows/Fonts")


def load_notebook():
    spec = importlib.util.spec_from_file_location("slice006_nb", REPO / "notebooks/slice_006_repulsion_hold_out.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, defs = mod.app.run()
    return defs


def style(chart):
    """Slide fonts: Calibri, larger labels."""
    return (
        chart.configure(font="Calibri")
        .configure_axis(labelFontSize=14, titleFontSize=15, titleFontWeight="normal")
        .configure_title(fontSize=17, fontWeight="bold", anchor="middle")
        .configure_legend(labelFontSize=15, titleFontSize=15, symbolSize=300)
        .configure_view(stroke="#bbbbbb")
    )


def save(chart, name):
    out = ASSETS / f"{name}.png"
    out.write_bytes(vlc.vegalite_to_png(style(chart).to_json(), scale=2))
    print("wrote", out.relative_to(REPO))


def main():
    if FONT_DIR.exists():
        vlc.register_font_directory(str(FONT_DIR))
    d = load_notebook()
    alt, pl = d["alt"], d["pl"]
    TARGETS, UNITS, VARIANTS = d["TARGETS"], d["UNITS"], d["VARIANTS"]
    curve_df, ratio_df, spec = d["curve_df"], d["ratio_df"], d["spec"]
    abs_panel, ratio_panel, shade, x_T = d["abs_panel"], d["ratio_panel"], d["shade"], d["x_T"]
    names = {"T": "T", "H2O": "H₂O", "CO2": "CO₂", "CH4": "CH₄", "CO": "CO", "NH3": "NH₃"}
    b0 = VARIANTS["b0"]

    # 1. design: where the held-out regions lie in T
    from source_jax.data import load_grouped_split

    _, y, *_ = load_grouped_split(n_bins=52)
    edges = np.arange(0, 5600, 100)
    h, _ = np.histogram(y[:, 0], edges)
    hist = pl.DataFrame(dict(T_lo=edges[:-1], T_hi=edges[1:], spectra=h))
    regions = pl.DataFrame(dict(region=["band (held out)", "hot (held out)"], lo=[1000, 2000], hi=[1200, 5500]))
    rect = alt.Chart(regions).mark_rect(opacity=0.18, color="#6a4ce2").encode(x="lo:Q", x2="hi:Q")
    bars = alt.Chart(hist).mark_bar(color="#8a8a8a", stroke="white", strokeWidth=1).encode(
        x=alt.X("T_lo:Q", title="planet temperature T [K]", bin="binned"), x2="T_hi:Q", y=alt.Y("spectra:Q", title="spectra per 100 K"))
    txt = alt.Chart(regions).mark_text(align="left", dx=4, dy=8, baseline="top", color="#444", fontSize=15).encode(x="lo:Q", y=alt.value(0), text="region")
    save((rect + bars + txt).properties(width=640, height=330), "ho_design")

    # 2. T along T: error, claimed error bar, spread, full-data error (top); typical over-confidence, all ensembles (bottom); hot | band
    def region_T(region, title):
        top = abs_panel(curve_df.filter((pl.col("region") == region) & (pl.col("target") == "T") & pl.col("variant").is_in([b0, "all data"])),
                        region, "T: error / error bar [K]", title, 520, 300)
        bot = ratio_panel(ratio_df.filter((pl.col("region") == region) & (pl.col("target") == "T")), region,
                          "error bar of a typical spectrum too small by", 520, 170)
        return alt.vconcat(top, bot, spacing=10).resolve_scale(color="independent", strokeDash="independent")

    save(alt.hconcat(region_T("hot", "held out: T > 2000 K"), region_T("band", "held out: 1000 < T ≤ 1200 K"), spacing=40), "ho_T")

    # 3. typical over-confidence per target along T, all ensembles (hot; band for the backup)
    def factor_grid(region):
        c = [ratio_panel(ratio_df.filter((pl.col("region") == region) & (pl.col("target") == t)), region, names[t], 330, 175) for t in TARGETS]
        return alt.vconcat(alt.hconcat(*c[:3]), alt.hconcat(*c[3:]))

    save(factor_grid("hot"), "ho_factor_hot")
    save(factor_grid("band"), "ho_factor_band")

    # 4. single spectra (T), β = 0 seed 0: error with its ±1σ bar, and pulls
    def spectra(region, lo, hi, n_bars=400, n_pts=4000):
        sp = spec[(region, b0, 0)]
        sel = np.flatnonzero((sp["y"][:, 0] > lo) & (sp["y"][:, 0] <= hi))
        rng = np.random.default_rng(0)

        def frame(idx):
            return pl.DataFrame(dict(T=sp["y"][idx, 0], error=sp["mu"][idx, 0] - sp["y"][idx, 0], sig=sp["sig_tot"][idx, 0]))

        a = frame(rng.choice(sel, size=min(n_bars, len(sel)), replace=False)).with_columns(lo=pl.col("error") - pl.col("sig"), hi=pl.col("error") + pl.col("sig"))
        x = x_T(region, lo, hi)
        ysc = alt.Scale(type="symlog", constant=1)
        zero = alt.Chart().mark_rule(color="#666").encode(y=alt.datum(0))
        err_bars = alt.Chart(a).mark_rule(color="#6a3fd0", opacity=0.5, strokeWidth=1.5).encode(x=x, y=alt.Y("lo:Q", title="predicted − true T [K]", scale=ysc), y2="hi:Q")
        pts = alt.Chart(a).mark_point(filled=True, size=22, color="#1f1f1f").encode(x=x, y=alt.Y("error:Q", scale=ysc))
        top = alt.layer(shade(region, lo, hi), zero, err_bars, pts).properties(width=900, height=280,
                                                                              title=f"{n_bars} spectra: error (black) and the claimed ±1σ error bar (purple)")
        b = frame(rng.choice(sel, size=min(n_pts, len(sel)), replace=False)).with_columns(pull=(pl.col("error") / pl.col("sig")).clip(-12, 12))
        band = alt.Chart(pl.DataFrame(dict(lo=[-1.0], hi=[1.0]))).mark_rect(color="#6a3fd0", opacity=0.10).encode(y="lo:Q", y2="hi:Q")
        pp = alt.Chart(b).mark_circle(size=10, opacity=0.35, color="#1f1f1f").encode(
            x=x, y=alt.Y("pull:Q", title="pull = error / error bar", scale=alt.Scale(domain=[-12, 12])))
        bot = alt.layer(shade(region, lo, hi), band, zero, pp).properties(width=900, height=200,
                                                                       title=f"pulls of {n_pts:,} spectra; honest: 68 % inside the purple band")
        return alt.vconcat(top, bot, spacing=10)

    save(spectra("band", 700, 1500), "ho_spectra_band")
    save(spectra("hot", 1500, 5500), "ho_spectra_hot")

    # 5. pull bands along T, all targets, β = 0, seeds pooled (backup)
    T_EDGES = d["T_EDGES"]
    rows = []
    for region in ("hot", "band"):
        sps = [v for (r, lab, s), v in spec.items() if r == region and lab == b0]
        yy = np.concatenate([v["y"] for v in sps])
        pull = np.concatenate([(v["mu"] - v["y"]) / v["sig_tot"] for v in sps])
        e = T_EDGES[region]
        for lo, hi in zip(e[:-1], e[1:]):
            sel = (yy[:, 0] > lo) & (yy[:, 0] <= hi)
            if sel.sum() < 20:
                continue
            q = np.percentile(pull[sel], [2.5, 16, 50, 84, 97.5], axis=0)
            rows += [dict(region=region, target=t, T=(lo + hi) / 2, q025=q[0, j], q16=q[1, j], q50=q[2, j], q84=q[3, j], q975=q[4, j]) for j, t in enumerate(TARGETS)]
    pq = pl.DataFrame(rows)

    def pull_panel(region, t):
        dd = pq.filter((pl.col("region") == region) & (pl.col("target") == t))
        x, ys = x_T(region), alt.Scale(domain=[-10, 10], clamp=True)
        ref = alt.Chart(pl.DataFrame(dict(lo=[-1.0], hi=[1.0]))).mark_rect(color="#6a3fd0", opacity=0.10).encode(y=alt.Y("lo:Q", scale=ys), y2="hi:Q")
        zero = alt.Chart().mark_rule(color="#666").encode(y=alt.datum(0))
        wide = alt.Chart(dd).mark_area(color="#1f1f1f", opacity=0.12).encode(x=x, y=alt.Y("q025:Q", scale=ys, title="pull"), y2="q975:Q")
        inner = alt.Chart(dd).mark_area(color="#1f1f1f", opacity=0.25).encode(x=x, y=alt.Y("q16:Q", scale=ys), y2="q84:Q")
        med = alt.Chart(dd).mark_line(color="#1f1f1f", strokeWidth=2.5).encode(x=x, y=alt.Y("q50:Q", scale=ys))
        return alt.layer(shade(region), ref, wide, inner, zero, med).properties(width=330, height=175, title=names[t])

    c = [pull_panel("hot", t) for t in TARGETS]
    save(alt.vconcat(alt.hconcat(*c[:3]), alt.hconcat(*c[3:])), "ho_pulls_hot")


if __name__ == "__main__":
    main()
