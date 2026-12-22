import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    os.environ.setdefault("JAX_PLATFORMS", "cpu")     # before PLATON is imported; no GPU needed
    from platon.TP_profile import Profile
    from platon.transit_depth_calculator import TransitDepthCalculator
    from platon.constants import M_jup, R_jup, R_sun, k_B, G, AMU

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))
    from source_jax.binning.instruments import layout
    from source_jax.binning.layouts import log_edges

    return (
        AMU,
        G,
        M_jup,
        Profile,
        ROOT,
        R_jup,
        R_sun,
        TransitDepthCalculator,
        json,
        k_B,
        layout,
        log_edges,
        mo,
        np,
        plt,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Where should the model atmosphere end: 1e-6 or 1e-9 bar?

    - **Gaurav's table:** the atmosphere goes from 10 bar up to **1e-6 bar**. Above that there is no gas in the model.
    - **Our proposal:** up to **1e-9 bar**, the lowest pressure PLATON allows, still with 100 layers.
    - **Why:** the gas above 1e-6 bar still blocks some starlight, mostly in strong absorption bands. A model that ends there makes these bands too weak.
    """)


@app.cell
def _(np, plt):
    GASES = ["H2O", "CO2", "CH4", "CO", "NH3", "HCN", "SO2", "C2H2", "CS2"]
    TOPS = {"1e-6 bar (Gaurav)": 1e-1, "1e-9 bar (proposal)": 1e-4}          # Pa
    LAYERS = {1e-1: 100, 1e-4: 143}      # equally thick layers, so that only the top differs; section 3 has 1e-9 bar with 100 layers
    COLOR = {"1e-6 bar (Gaurav)": "#f47230", "1e-9 bar (proposal)": "#257de0"}
    INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "legend.frameon": False})

    # 150 random planets: Gaurav's ranges, nine gases from -9 to -3
    N = 150
    rng = np.random.default_rng(1)
    T, rp, mp, rs = rng.uniform([300, 0.1, 0.01, 0.5], [3000, 2, 5, 2], (N, 4)).T
    logx = rng.uniform(-9, -3, (N, 9))

    def planet_text(i, per_line=9):
        """All parameters of planet i: the planet, then log10 of each gas's mixing ratio (per_line gases per line)."""
        gases = [f"{g} {x:.2f}" for g, x in zip(GASES, logx[i])]
        lines = [f"T = {T[i]:.0f} K, R_p = {rp[i]:.3f} R_J, M_p = {mp[i]:.3f} M_J, R_s = {rs[i]:.3f} R_sun"]
        return "\n".join(lines + ["log X: " + ", ".join(gases[k:k + per_line]) for k in range(0, 9, per_line)])

    SHARED = ("All planets: atmosphere from 10 bar to the top, 100 layers to 1e-6 bar, 143 to 1e-9 bar (equally thick layers).\n"
              "Isothermal, R_p at 10 bar, rest H2 and He (He / H2 = 0.17), star a blackbody of 5772 K (only for the bound check), "
              "no clouds or haze; PLATON 7 with gas, H-, Rayleigh scattering and collision-induced absorption.")
    return (
        COLOR,
        GASES,
        INK,
        LAYERS,
        MUTED,
        N,
        SHARED,
        T,
        TOPS,
        logx,
        mp,
        planet_text,
        rp,
        rs,
    )


@app.cell
def _(
    GASES,
    LAYERS,
    M_jup,
    N,
    Profile,
    R_jup,
    R_sun,
    T,
    TOPS,
    TransitDepthCalculator,
    layout,
    logx,
    mo,
    mp,
    np,
    rp,
    rs,
):
    def calculator(lo, hi):
        calc = TransitDepthCalculator(include_opacities=GASES, ref_pressure=1e6)      # planet radius at 10 bar
        calc.change_wavelength_bins(1e-6 * np.column_stack([lo, hi]))
        return calc

    def depth_ppm(calc, i, p_top):
        """PLATON's own function; NaN if PLATON calls the planet unbound."""
        x = 10 ** logx[i]; h2 = (1 - x.sum()) / 1.17
        try:
            d = calc.compute_depths(Profile(np.geomspace(p_top, 1e6, LAYERS[p_top]), np.full(LAYERS[p_top], T[i])), rs[i] * R_sun, mp[i] * M_jup, rp[i] * R_jup,
                                    logZ=None, CO_ratio=None, gases=["H2", "He", *GASES], vmrs=np.r_[h2, 0.17 * h2, x])[1]
            return 1e6 * np.asarray(d, float)
        except Exception as e:
            if "unbound" not in str(e).lower():
                raise
            return np.full(1, np.nan)

    lo, hi = layout("ariel"); center = (lo + hi) / 2
    sigma = 30 * np.sqrt(center / (hi - lo) / 100)          # ppm: 30 ppm for a bin of R = 100
    ariel = calculator(lo, hi)
    on_ariel = {k: np.array([depth_ppm(ariel, i, p) * np.ones(len(lo)) for i in range(N)]) for k, p in TOPS.items()}
    gauravs, ours = on_ariel.values()
    ok = np.isfinite(gauravs + ours).all(1)
    worst = np.where(ok, np.abs((ours - gauravs) / sigma).max(1), np.nan)       # largest difference in any Ariel bin, in sigma
    mo.md(f"{ok.sum()} of {N} planets are accepted with both pressures.")
    return calculator, center, depth_ppm, gauravs, ok, ours, sigma, worst


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. The same planet with both pressures
    - **The list:** the 147 random planets, sorted by how much the pressure matters (largest difference in any Ariel bin, in σ), smallest first.
    - **"85 % of the list":** 85 % of the planets are affected less than this one, 15 % more. So 50 % is the typical planet, 95 % a strongly affected one.
    - Left: spectra at R = 200. Right: 1e-9 bar minus 1e-6 bar in the Ariel bins.
    - **Assumed noise** (grey, ±1σ): our own choice, not Ariel's real noise and not from PLATON. 30 ppm for a bin of R = 100; narrower bins collect less light and get more, wider bins less (∝ √R). The same for all planets. The spectra themselves are noise-free.
    - **For half of the planets it hardly matters. For others, the difference in the strong bands is far larger than the assumed noise.**
    """)


@app.cell
def _(TOPS, calculator, depth_ppm, log_edges, np, ok, worst):
    order = np.where(ok)[0][np.argsort(worst[ok])]
    examples = [order[int(q * (len(order) - 1))] for q in (0.5, 0.85, 0.95)]

    e = log_edges(0.5, 7.8, 200); lam = np.sqrt(e[1:] * e[:-1])
    fine = calculator(e[:-1], e[1:])
    line = {k: [depth_ppm(fine, i, p) for i in examples] for k, p in TOPS.items()}

    ticks = [0.5, 1, 2, 3, 5, 7]
    return examples, lam, line, ticks


@app.cell
def _(
    COLOR,
    INK,
    SHARED,
    TOPS,
    center,
    examples,
    gauravs,
    lam,
    line,
    ours,
    planet_text,
    plt,
    sigma,
    ticks,
    worst,
):
    def _figure():
        fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True, layout="constrained", width_ratios=[1.5, 1])
        for j, (row, i, q) in enumerate(zip(axes, examples, (50, 85, 95))):
            for k in TOPS:
                row[0].plot(lam, line[k][j], color=COLOR[k], lw=1.5, label=k)
            row[0].set_title(f"{q} % of the list\n{planet_text(i, per_line=5)}", loc="left", fontsize=9)
            row[0].set_ylabel("transit depth (ppm)")
            row[1].fill_between(center, -sigma, sigma, color="#d9d9d9", lw=0, label="assumed noise, ±1σ")
            row[1].plot(center, (ours - gauravs)[i], "o", ms=5, color=INK, mec="white", mew=0.5, label="missing depth")
            row[1].set_title(f"largest difference: {worst[i]:.1f}σ", loc="left", fontsize=10); row[1].set_ylabel("difference (ppm)")
            for ax in row:
                ax.grid(axis="y"); ax.set_axisbelow(True); ax.set_xscale("log"); ax.set_xticks(ticks, ticks); ax.minorticks_off()
        axes[0, 0].legend(loc="upper left", fontsize=9); axes[0, 1].set_ylim(-25, 45); axes[0, 1].legend(loc="upper left", fontsize=9)
        for ax in axes[-1]:
            ax.set_xlabel("wavelength (µm)")
        fig.supxlabel(SHARED, fontsize=8, color=INK)
        return fig

    _figure()


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Why: which pressure do we see?
    - The transit depth gives a radius, and the radius corresponds to a pressure: roughly the height where the atmosphere becomes opaque. Same three planets, calculated up to 1e-9 bar.
    - **Two effects of the missing gas:**
      - *Line cores* (light blue lines inside the shaded area): completely opaque above 1e-6 bar.
      - *Thin gas:* where the curve comes close to the shaded area, the gas above is not opaque, but still blocks a little light at many wavelengths.
    - A little is enough: in large, light planets, one scale height is worth many times the assumed noise (numbers below the figure).
    """)


@app.cell
def _(
    AMU,
    G,
    GASES,
    M_jup,
    R_jup,
    R_sun,
    T,
    TOPS,
    TransitDepthCalculator,
    depth_ppm,
    examples,
    k_B,
    logx,
    mp,
    np,
    rp,
    rs,
):
    def pressure_seen(depth, i):
        """Pressure (bar) at the radius R_s * sqrt(depth), isothermal atmosphere with 10 bar at R_p."""
        x = 10 ** logx[i]; h2 = (1 - x.sum()) / 1.17
        mass = np.array([18.015, 44.01, 16.043, 28.01, 17.031, 27.025, 64.066, 26.037, 76.14])
        mu = 2.016 * h2 + 4.003 * 0.17 * h2 + (x * mass).sum()
        r = rs[i] * R_sun * np.sqrt(depth * 1e-6)
        return 10 * np.exp((1 / r - 1 / (rp[i] * R_jup)) * G * mp[i] * M_jup * mu * AMU / (k_B * T[i]))

    full = TransitDepthCalculator(include_opacities=GASES, ref_pressure=1e6)      # PLATON's own grid, R = 20,000
    wl_full = np.asarray(full.atm.lambda_grid, float) * 1e6; use = (wl_full > 0.5) & (wl_full < 7.8)
    at_full = {k: [depth_ppm(full, i, p)[use] for i in examples] for k, p in TOPS.items()}
    return at_full, pressure_seen, use, wl_full


@app.cell
def _(
    COLOR,
    INK,
    MUTED,
    SHARED,
    at_full,
    examples,
    lam,
    line,
    planet_text,
    plt,
    pressure_seen,
    ticks,
    use,
    wl_full,
):
    def _figure():
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.8), sharey=True, layout="constrained")
        for j, (ax, i, q) in enumerate(zip(axes, examples, (50, 85, 95))):
            ax.axhspan(1e-9, 1e-6, color="#f0efec", zorder=0); ax.axhline(1e-6, color=MUTED, lw=1, ls="--")
            ax.plot(wl_full[use], pressure_seen(at_full["1e-9 bar (proposal)"][j], i), color="#9dc8f7", lw=0.4, rasterized=True, label="R = 20,000")
            ax.plot(lam, pressure_seen(line["1e-9 bar (proposal)"][j], i), color=COLOR["1e-9 bar (proposal)"], lw=1.5, label="R = 200")
            ax.set(xscale="log", yscale="log", ylim=(10, 1e-9), xlabel="wavelength (µm)")
            ax.set_title(f"{q} % of the list\n" + planet_text(i, per_line=3).replace(", R_p", "\nR_p", 1), loc="left", fontsize=7.5)
            ax.set_xticks(ticks, ticks); ax.minorticks_off()
        axes[0].set_ylabel("pressure we see (bar), top = high up")
        axes[0].text(0.52, 2.5e-9, "missing in Gaurav's model", color=INK, fontsize=9, va="top")
        for handle in axes[0].legend(loc="lower right", fontsize=9).get_lines():
            handle.set_linewidth(2)
        fig.supxlabel(SHARED, fontsize=7.5, color=INK)
        return fig

    _figure()


@app.cell
def _(
    AMU,
    G,
    M_jup,
    R_jup,
    R_sun,
    T,
    TOPS,
    at_full,
    examples,
    k_B,
    mo,
    mp,
    pressure_seen,
    rp,
    rs,
    sigma,
):
    def _numbers():
        rows = []
        for j, (i, q) in enumerate(zip(examples, (50, 85, 95))):
            a, b = (at_full[k][j] for k in TOPS)
            above = pressure_seen(b, i) < 1e-6
            gravity = G * mp[i] * M_jup / (rp[i] * R_jup) ** 2
            H = 1e6 * 2 * rp[i] * R_jup * (k_B * T[i] / (2.3 * AMU * gravity)) / (rs[i] * R_sun) ** 2
            rows.append(f"| {q} % | {H:.0f} ppm | {(b - a)[above].sum() / (b - a).sum():.0%} |")
        head = f"Assumed noise per Ariel bin: {sigma.min():.0f}–{sigma.max():.0f} ppm.\n\n| place in the list | one scale height | share of the difference from opaque line cores |\n|---|---|---|\n"
        return mo.md(head + "\n".join(rows))

    _numbers()


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. How much does it change the retrieved parameters?
    - 150 other random planets, 13 free parameters (T, nine gases, R_p, M_p, R_s), the same assumed noise (30 ppm at R = 100), compared with a finer model up to 1e-9 bar.
    - **Uncertainty** = the 1σ error an ideal retrieval would have for this planet and instrument, estimated from the assumed noise, PLATON's response to each parameter and the prior ranges.
    - A planet counts if **at least one** of its 13 parameters is shifted by more than half of its uncertainty.
    - A linear estimate of the shifts, not full retrievals.
    - **1e-9 bar with 100 layers agrees with the finer model for every instrument (0 %), 1e-6 bar does not.**
    """)


@app.cell
def _(ROOT, json):
    result = json.loads((ROOT / "runs/2026_12_21_nine_gas_top_pressure/out/result.json").read_text())
    names = {"ariel": "Ariel", "miri_mrs": "MIRI MRS", "nirspec_prism": "NIRSpec PRISM", "nirspec_g395h": "NIRSpec G395H", "niriss_soss_o1": "NIRISS SOSS", "wfc3_g141": "WFC3 G141"}
    cases = {"1e-6 bar (Gaurav)": "1e-6 bar, 100", "1e-9 bar (proposal)": "1e-9 bar, 100"}
    return cases, names, result


@app.cell
def _(COLOR, cases, names, np, plt, result):
    def _figure():
        fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
        for s, (label, c) in zip((-0.2, 0.2), cases.items()):
            share = [100 * result["instruments"][n][c]["over_half"] for n in names]
            y = np.arange(len(names)) + s
            ax.barh(y, share, height=0.36, color=COLOR[label], label=label)
            for a, b in zip(share, y):
                ax.text(a + 0.3, b, f"{a:.0f} %", va="center", fontsize=9)
        ax.set_yticks(range(len(names)), names.values()); ax.invert_yaxis(); ax.grid(axis="x"); ax.set_axisbelow(True); ax.set_xlim(0, 25)
        ax.set_xlabel("planets with a parameter shifted by more than half its uncertainty (%)"); ax.legend(loc="lower right")
        return fig

    _figure()


@app.cell
def _(mo, result):
    _rej = result["rejected"]
    mo.md(f"Planets PLATON rejects as unbound: {_rej['1e-6 bar, 100']:.1%} at 1e-6 bar, {_rej['1e-9 bar, 100']:.1%} at 1e-9 bar.")


@app.cell
def _(mo):
    mo.md(r"""
    ## Summary
    - **For 1e-9 bar:** gas that matters is no longer left out, and the number of layers stays at 100.
    - **Against it:** it departs from Gaurav's table, and PLATON rejects slightly more very light, hot planets.
    - **When it matters:** the error cancels if training and retrieval both use 1e-6 bar, but not for real planets.
    - **Limit of both:** real atmospheres are not that simple so high up (we assume one temperature and constant composition).

    **Question: may we use 1e-9 bar instead of 1e-6 bar?**
    """)


if __name__ == "__main__":
    app.run()
