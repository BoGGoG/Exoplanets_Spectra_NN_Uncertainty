import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    import sys
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    # run from the repo root regardless of where marimo was started; the generator runs on the CPU here (fast enough, reproducible)
    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    import jax
    import jax.numpy as jnp

    from source_jax.atmo import bands as BD
    from source_jax.atmo import generator as G
    from source_jax.binning.layouts import log_edges, pad, random_layout

    _ = alt.data_transformers.disable_max_rows()

    # palette as in the slice 009 / 010 notebooks; our data = ink, the generator = orange
    INK, GREY = "#1f2a44", "#9aa0a6"
    DATA_C, GEN_C, BLUE = INK, "#f47230", "#257de0"
    MOL_COLORS = {"H2O": "#257de0", "CO2": "#c2185b", "CH4": "#00b894", "CO": "#f2a600", "NH3": "#7c4dff"}
    LAM_TICKS = [0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7]
    return (
        BD,
        BLUE,
        DATA_C,
        G,
        GEN_C,
        GREY,
        INK,
        LAM_TICKS,
        MOL_COLORS,
        Path,
        alt,
        jax,
        jnp,
        json,
        log_edges,
        mo,
        np,
        pl,
        random_layout,
    )


@app.cell
def _(LAM_TICKS, alt):
    def lam_x(title="wavelength λ (µm)", domain=(0.5, 7.8)):
        """Log wavelength axis with explicit ticks (log axes need explicit values and nice=False)."""
        return alt.X("λ:Q", title=title, scale=alt.Scale(type="log", domain=list(domain), nice=False),
                     axis=alt.Axis(values=LAM_TICKS, format="~g"))

    return (lam_x,)


@app.cell
def _(mo):
    mo.md(r"""
    # Slice 011: a simple spectrum generator in the right ballpark

    - **Why:** the binning-independent model (slices 007–010) needs spectra **on any binning**; our 105,887 spectra exist only on the 52 Ariel
      bins, and the real simulators are not available yet
    - **What:** a cheap generator with **the same six parameters and prior ranges as our data** ($T$, $\log X$ of H₂O, CO₂, CH₄, CO, NH₃),
      Ariel's range 0.5–7.8 µm, any binning; the spectra only need to be **roughly right** (band positions, feature sizes, depth levels)
    - **Not** a real simulator: made-up cross sections at the real band positions, one closed formula instead of radiative transfer
    - Code: `source_jax/atmo/` (`bands.py`: the bands, version **bands-v1**, frozen; `generator.py`: prior, planet, formula, noise, binning)

    Sections: 0 how the data are generated · 1 example spectra next to ours · 2 the ballpark check · 3 checks of the generator ·
    summary. Training on it (model L of slice 009, six outputs) comes next (step 3).
    """)


@app.cell
def _(G, jax, jnp, np):
    # our data (noise-free ABC spectra on the 52 Ariel bins) and 20,000 generator draws on the same (rebuilt) bins, noise-free
    DATA_D = np.load("data/cleaned_up_version/cache/spectra.npy")
    DATA_TH = np.load("data/cleaned_up_version/cache/labels.npy")
    GEN = G.make()
    ARIEL_LO, ARIEL_HI = G.ariel_layout()
    ARIEL_C = 0.5 * (ARIEL_LO + ARIEL_HI)
    _n = 20000
    _LO = jnp.asarray(np.tile(ARIEL_LO, (_n, 1)), jnp.float32)
    _HI = jnp.asarray(np.tile(ARIEL_HI, (_n, 1)), jnp.float32)
    _out = G.simulate(jax.random.PRNGKey(0), GEN, _LO, _HI, jnp.ones_like(_LO, bool))
    GEN_D = np.asarray(_out["mu"], np.float64)
    GEN_TH = np.asarray(_out["theta"], np.float64)
    GEN_NU = {k: np.asarray(_out[k], np.float64) for k in ("r0", "rstar", "g", "exposure")}
    NAMES = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]

    def shape_stats(d, th):
        """mean depth, feature size / mean depth, shape s = (d - min) / (max - min), signature per parameter (top fifth - bottom fifth of mean s)."""
        mean = d.mean(1)
        amp = d.max(1) - d.min(1)
        s = (d - d.min(1, keepdims=True)) / amp[:, None]
        sig = {}
        for j, name in enumerate(NAMES):
            x = th[:, j]
            if j == 0:
                a, b = np.quantile(x, [0.2, 0.8])
            else:
                lo, hi = G.LOGX_RANGES[j - 1]
                a, b = lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo)
            sig[name] = s[x >= b].mean(0) - s[x <= a].mean(0)
        return dict(mean=mean, rel=amp / mean, s=s, sig=sig)

    ST_GEN, ST_DATA = shape_stats(GEN_D, GEN_TH), shape_stats(DATA_D, DATA_TH)
    return (
        ARIEL_C,
        ARIEL_HI,
        ARIEL_LO,
        DATA_D,
        DATA_TH,
        GEN,
        GEN_D,
        GEN_TH,
        NAMES,
        ST_DATA,
        ST_GEN,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 0. How the data are generated

    One example: **draw the parameters $\theta$ and a planet → spectrum on a fine grid → draw a binning → average over each bin → add noise.**
    Everything on the GPU, fresh for every batch (≈ 2 ms per 512 spectra).

    ### 0.1 Parameters and prior

    | parameter | range | prior | as in our data |
    |---|---|---|---|
    | $T$ (K), isothermal | 100–5500 | the distribution of our 105,887 labels | yes (same values) |
    | $\log_{10} X_\text{H2O}$, $\log_{10} X_\text{CH4}$ | −9 … −3 | uniform | yes |
    | $\log_{10} X_\text{CO2}$, $\log_{10} X_\text{NH3}$ | −9 … −4 | uniform | yes |
    | $\log_{10} X_\text{CO}$ | −6 … −3 | uniform | yes |

    - $X$: volume mixing ratio; the rest is H₂ and He (He/H₂ = 0.17, as in our data)
    - **planet and star are nuisance parameters** (drawn, not predicted; the network averages over them, as with our data):
      - radius ratio $k = R_0/R_\star$ from **our data's $\sqrt{\text{mean depth}}$, given $T$** (tables per $T$ decile) → depths like ours,
        hot planets larger (as in the real planet list)
      - $R_\star$ 0.4–1.8 $R_\odot$ (log-uniform), $R_0 = 0.9\,k R_\star$ (the 0.9: $k$ includes the atmosphere)
      - mass from a mass–radius relation (Chen & Kipping 2017), scatter 0.3 dex; Jupiter-size planets 0.3–6 $M_J$ → gravity $g$
    """)


@app.cell
def _(DATA_C, DATA_D, DATA_TH, GEN_C, GEN_D, GEN_TH, alt, np, pl):
    _rng = np.random.default_rng(0)
    _i_d = _rng.choice(DATA_D.shape[0], 3000, replace=False)
    _i_g = _rng.choice(GEN_D.shape[0], 3000, replace=False)
    _sc = pl.concat([
        pl.DataFrame({"T": DATA_TH[_i_d, 0], "k": np.sqrt(DATA_D[_i_d].mean(1)), "source": "our data"}),
        pl.DataFrame({"T": GEN_TH[_i_g, 0], "k": np.sqrt(GEN_D[_i_g].mean(1)), "source": "generator"}),
    ])
    _col = alt.Color("source:N", scale=alt.Scale(domain=["our data", "generator"], range=[DATA_C, GEN_C]), legend=alt.Legend(orient="top", title=None))
    _scatter = alt.Chart(_sc).mark_point(size=8, opacity=0.35, filled=False).encode(
        x=alt.X("T:Q", title="T (K)", scale=alt.Scale(type="log", domain=[100, 5500], nice=False), axis=alt.Axis(values=[100, 200, 500, 1000, 2000, 5000])),
        y=alt.Y("k:Q", title="√(mean depth) ≈ R/R⋆", scale=alt.Scale(type="log", domain=[0.005, 0.4], nice=False),
                axis=alt.Axis(values=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4])),
        color=_col).properties(width=380, height=260, title="planet size vs T (3000 spectra each)")
    _edges = np.geomspace(100, 5500, 41)
    _h = []
    for _src, _t in (("our data", DATA_TH[:, 0]), ("generator", GEN_TH[:, 0])):
        _c, _ = np.histogram(_t, _edges)
        _h.append(pl.DataFrame({"T": np.sqrt(_edges[1:] * _edges[:-1]), "fraction": _c / _c.sum(), "source": _src}))
    _hist = alt.Chart(pl.concat(_h)).mark_line(interpolate="step", strokeWidth=2).encode(
        x=alt.X("T:Q", title="T (K)", scale=alt.Scale(type="log", domain=[100, 5500], nice=False), axis=alt.Axis(values=[100, 200, 500, 1000, 2000, 5000])),
        y=alt.Y("fraction:Q", title="fraction per bin"), color=_col).properties(width=300, height=260, title="T distribution")
    alt.hconcat(_hist, _scatter)


@app.cell
def _(mo):
    mo.md(r"""
    ### 0.2 The spectrum

    Transit radius of an isothermal atmosphere, one closed formula (Heng & Kitzmann 2017; for real opacities within ≈ 10 ppm of full radiative transfer):

    $$R(\lambda) = R_0 + H\left[\gamma + \ln\!\Big(\frac{P_0\,\kappa(\lambda)}{g}\sqrt{\frac{2\pi R_0}{H}}\Big)\right], \qquad
    d(\lambda) = \Big(\frac{R(\lambda)}{R_\star}\Big)^2, \qquad H = \frac{k_B T}{\mu\, m_u\, g}$$

    - $d$: **transit depth** · $H$: **scale height** · $R_0$: radius at $P_0 = 10$ bar (below it opaque) · $\mu$: mean molecular weight ·
      $\gamma = 0.577$
    - **opacity** $\kappa = \frac{1}{\mu m_u}\big[\sum_k X_k\,\sigma_k(\lambda, T) + X_\text{H2}\,\sigma_\text{Rayleigh} + X_\text{H2}^2\, n\, k_\text{CIA}\big]$
    - $\sigma_k$: **made-up cross sections**: a few Gaussian bands (in $\ln\lambda$) **at the real band centres**, a floor between bands, and a
      ripple (period $\Delta\ln\lambda = 0.004$, i.e. $R \approx 250$) for the **unresolved lines**; hotter → wider, lower bands
    - continuum: H₂ Rayleigh scattering (real), a stand-in for H₂–H₂ / H₂–He collision-induced absorption (bumps at 1.2, 2.4 µm, rise to the red)
    - **what makes retrievals hard is in it:**
      - *saturation:* $R$ grows only with $\ln X$; ×10 in a dominant band lifts it by $H\ln 10$, which $R_0$ can mimic
      - *feature size ∝ $H$:* $T$ and the abundances trade off
      - *upper limits:* below the continuum a molecule is invisible
      - *overlapping bands:* H₂O / CO₂ / CH₄ near 2.7 and 3.3 µm, CO / CO₂ near 4.5 µm
    - strengths of the bands: tuned once by eye against our data (section 2), then frozen
    """)


@app.cell
def _(BD, G, GEN, GREY, MOL_COLORS, alt, jnp, lam_x, log_edges, np, pl):
    # left: band envelopes (no ripple) at 1000 K, cm^2 per molecule; right: one planet, H2O from -9 to -3, others low
    _lam = G.fine_grid()[::4]
    _lnc, _amp, _wid, _floor, _scale, _ = BD.band_arrays()
    _rows = []
    for _k, _m in enumerate(BD.MOLECULES):
        _p = _floor[_k] + sum(_amp[_k, _b] * np.exp(-0.5 * ((np.log(_lam) - _lnc[_k, _b]) / _wid[_k, _b]) ** 2) for _b in range(_lnc.shape[1]))
        _rows.append(pl.DataFrame({"λ": _lam, "σ": _p * _scale[_k] / BD.CM2, "curve": _m}))
    _n_ref = BD.P_CIA / (G.K_B * 1000.0) * 1e-6  # cm^-3
    _rows.append(pl.DataFrame({"λ": _lam, "σ": BD.rayleigh_h2(_lam) / BD.CM2, "curve": "H2 Rayleigh"}))
    _rows.append(pl.DataFrame({"λ": _lam, "σ": BD.cia_coefficient(_lam) / BD.CM5 * _n_ref * 0.85, "curve": "CIA stand-in (0.1 bar)"}))
    _dom = list(BD.MOLECULES) + ["H2 Rayleigh", "CIA stand-in (0.1 bar)"]
    _rng_c = [MOL_COLORS[m] for m in BD.MOLECULES] + [GREY, "#5f6368"]
    _bands = alt.Chart(pl.concat(_rows)).mark_line(strokeWidth=1.6).encode(
        x=lam_x(), y=alt.Y("σ:Q", title="cross section (cm² per molecule)", scale=alt.Scale(type="log", domain=[1e-31, 1e-18], nice=False),
                            axis=alt.Axis(values=[1e-30, 1e-28, 1e-26, 1e-24, 1e-22, 1e-20, 1e-18], format=".0e")),
        color=alt.Color("curve:N", scale=alt.Scale(domain=_dom, range=_rng_c), legend=alt.Legend(orient="right", title=None)),
        strokeDash=alt.condition("datum.curve == 'H2 Rayleigh' || datum.curve == 'CIA stand-in (0.1 bar)'", alt.value([4, 3]), alt.value([1, 0])),
    ).properties(width=430, height=260, title="made-up cross sections at 1000 K (band envelopes, without the line ripple)")

    _e = log_edges(0.5, 7.8, 100)
    _xs = [-9.0, -7.0, -5.0, -3.0]
    _th = jnp.asarray([[1000.0, _x, -8.0, -8.0, -6.0, -9.0] for _x in _xs], jnp.float32)
    _nu = {"r0": jnp.full(4, G.R_JUP, jnp.float32), "g": jnp.full(4, 10.0, jnp.float32), "rstar": jnp.full(4, G.R_SUN, jnp.float32)}
    _mu = np.asarray(G.binned_depth(GEN, _th, _nu, jnp.asarray(np.tile(_e[:-1], (4, 1)), jnp.float32), jnp.asarray(np.tile(_e[1:], (4, 1)), jnp.float32)))
    _sp = pl.concat([pl.DataFrame({"λ": np.sqrt(_e[1:] * _e[:-1]), "depth (%)": 100 * _mu[_i], "log X_H2O": f"{_x:.0f}"}) for _i, _x in enumerate(_xs)])
    _h2o = alt.Chart(_sp).mark_line(strokeWidth=1.5).encode(
        x=lam_x(), y=alt.Y("depth (%):Q", scale=alt.Scale(zero=False)),
        color=alt.Color("log X_H2O:N", scale=alt.Scale(domain=["-9", "-7", "-5", "-3"], range=["#c6dbef", "#6baed6", "#2171b5", "#08306b"]),
                        legend=alt.Legend(orient="top", title="log X_H2O")),
    ).properties(width=430, height=260, title="one planet (1 R_J, g = 10, 1000 K), R = 100 bins: H2O from 10⁻⁹ to 10⁻³")
    alt.hconcat(_bands, _h2o).resolve_scale(color="independent")


@app.cell
def _(mo):
    mo.md(r"""
    - left: CO₂ at 4.3 µm and CH₄ at 3.3 µm are the strongest bands, as in real spectra; between the bands only the floors and the continuum
    - right: at $10^{-9}$ water is invisible (continuum only); every factor 100 lifts the bands by about the same amount (**logarithmic growth**),
      and at $10^{-3}$ the windows fill in

    ### 0.3 Bins and noise

    $$\bar d_i = \frac{1}{hi_i - lo_i}\int_{lo_i}^{hi_i} d(\lambda)\, d\lambda, \qquad y_i = \bar d_i + \sigma_i\,\varepsilon_i, \qquad
    \sigma_i = 0.25\, \delta_H\, m\, s(\lambda_i)\, \sqrt{\frac{0.1\ \mu\text{m}}{hi_i - lo_i}}$$

    - **top-hat bin average** on a fine grid of 6870 points ($\Delta\ln\lambda = 4\cdot10^{-4}$; converged, section 3)
    - **noise scales with the planet's signal** $\delta_H = 2 (R_0/R_\star)^2\, H/R_0$ (the depth of one scale height): our data have no error
      bars; the Ariel challenge chose for every planet the number of transits that reaches a fixed signal-to-noise → same idea
    - $s(\lambda)$: photon noise of a 5500 K black-body star (normalized at 1.5 µm) → **more noise to the red** (×3.1 at 4 µm, ×7.9 at 7.8 µm)
    - $1/\sqrt{\text{width}}$: wider bins collect more light; **exposure** $\ln m \sim U(\ln 0.5, \ln 2)$, one per spectrum, independent of $\theta$
    - the network gets $(lo_i, hi_i, y_i, \sigma_i)$ for every bin, as in Stage 0a
    """)


@app.cell
def _(
    ARIEL_HI,
    ARIEL_LO,
    BLUE,
    G,
    GEN,
    GREY,
    INK,
    alt,
    jax,
    jnp,
    lam_x,
    log_edges,
    np,
    pl,
):
    # one prior draw: R = 300 bins (grey, ~ the fine spectrum), the 52 Ariel bins (dashed, noise-free) and the measured y ± sigma (blue)
    _key = jax.random.PRNGKey(11)
    _th = G.sample_theta(_key, GEN, 1)
    _nu = G.sample_nuisance(jax.random.fold_in(_key, 1), _th, GEN)
    _e = log_edges(0.5, 7.8, 300)
    _fine = np.asarray(G.binned_depth(GEN, _th, _nu, jnp.asarray(_e[None, :-1], jnp.float32), jnp.asarray(_e[None, 1:], jnp.float32)))[0]
    _lo, _hi = jnp.asarray(ARIEL_LO[None], jnp.float32), jnp.asarray(ARIEL_HI[None], jnp.float32)
    _mu = np.asarray(G.binned_depth(GEN, _th, _nu, _lo, _hi))[0]
    _sg = np.asarray(G.noise_sd(_th, _nu, _lo, _hi))[0]
    _y = _mu + _sg * np.random.default_rng(3).standard_normal(_mu.size)
    _t = np.asarray(_th)[0]
    _f = 1e6
    _c = alt.Chart(pl.DataFrame({"λ": np.sqrt(_e[1:] * _e[:-1]), "d": _f * _fine})).mark_line(color=GREY, strokeWidth=1).encode(
        x=lam_x(), y=alt.Y("d:Q", title="depth (ppm)", scale=alt.Scale(zero=False)))
    _b = pl.DataFrame({"lo": ARIEL_LO, "hi": ARIEL_HI, "λ": np.sqrt(ARIEL_LO * ARIEL_HI), "avg": _f * _mu, "y": _f * _y,
                       "ylo": _f * (_y - _sg), "yhi": _f * (_y + _sg)})
    _avg = alt.Chart(_b).mark_rule(color=INK, strokeWidth=2, strokeDash=[5, 3]).encode(x="lo:Q", x2="hi:Q", y="avg:Q")
    _meas = alt.Chart(_b).mark_point(color=BLUE, filled=False, size=25).encode(x="λ:Q", y="y:Q")
    _err = alt.Chart(_b).mark_rule(color=BLUE, strokeWidth=1.2).encode(x="λ:Q", y="ylo:Q", y2="yhi:Q")
    _title = (f"T = {_t[0]:.0f} K, log X = {_t[1]:.1f} / {_t[2]:.1f} / {_t[3]:.1f} / {_t[4]:.1f} / {_t[5]:.1f} (H2O/CO2/CH4/CO/NH3), "
              f"R0 = {float(_nu['r0'][0]) / G.R_JUP:.2f} R_J")
    _spec = (_c + _avg + _err + _meas).properties(width=560, height=260, title=_title)
    _l = np.geomspace(0.5, 7.8, 200)
    _s = alt.Chart(pl.DataFrame({"λ": _l, "s": np.asarray(G.photon_shape(jnp.asarray(_l)))})).mark_line(color=INK, strokeWidth=2).encode(
        x=lam_x(), y=alt.Y("s:Q", title="noise factor s(λ)", scale=alt.Scale(type="log", domain=[0.5, 10], nice=False),
                            axis=alt.Axis(values=[0.5, 1, 2, 5, 10]))).properties(width=280, height=260, title="noise shape: 5500 K star")
    alt.hconcat(_spec, _s)


@app.cell
def _(mo):
    mo.md(r"""
    - grey: the same spectrum in $R = 300$ bins (close to the fine grid) · dashed: the 52 Ariel bins, noise-free · blue: measured $y \pm \sigma$
    - **the Ariel bins** are rebuilt from our bin centres (only those are stored): photometers 0.5–0.6–0.8–1.1 µm, then $R \approx 10, 50, 15$;
      inner edges halfway (in $\ln\lambda$) between the centres; the $R \approx 50$ channel then ends at 3.76 µm, the last one at 7.52 µm

    ### 0.4 Random binnings

    As in slice 009 (same code, `random_layout`), now in **0.5–7.8 µm**: full range (50 %) or a sub-range ≥ 1.5 µm; $R$ log-uniform in
    $[R_\text{min}, R_\text{max}]$ (training: up to 100); jittered edges, random merges, dropped bins, one block gap. Twelve examples:
    """)


@app.cell
def _(INK, alt, np, pl, random_layout):
    _rng = np.random.default_rng(7)
    _rows = []
    for _j in range(12):
        _lo, _hi = random_layout(_rng, r_range=(1.0, 100.0), lam_range=(0.5, 7.8))
        _rows.append(pl.DataFrame({"lo": _lo, "hi": _hi, "row": f"layout {_j + 1} ({_lo.size} bins)"}))
    _df = pl.concat(_rows)
    _order = _df["row"].unique(maintain_order=True).to_list()
    alt.Chart(_df).mark_bar(color=INK, opacity=0.8, stroke="white", strokeWidth=0.6, height=12).encode(
        x=alt.X("lo:Q", title="wavelength λ (µm)", scale=alt.Scale(type="log", domain=[0.5, 7.8], nice=False),
                axis=alt.Axis(values=[0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7], format="~g")),
        x2="hi:Q", y=alt.Y("row:N", sort=_order, title=None)).properties(width=700, height=20 * 12, title="12 random layouts, R ≤ 100")


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Example spectra next to ours

    Twelve random spectra each, on the 52 Ariel bins, noise-free, **relative to their mean depth** (the absolute depth is set by the planet
    and star; section 2 compares it separately).
    """)


@app.cell
def _(ARIEL_C, DATA_C, DATA_D, GEN_C, GEN_D, alt, lam_x, np, pl):
    _rng = np.random.default_rng(1)

    def _panel(d, color, title):
        _idx = _rng.choice(d.shape[0], 12, replace=False)
        _df = pl.concat([pl.DataFrame({"λ": ARIEL_C, "rel": 100 * (d[i] / d[i].mean() - 1), "spectrum": str(i)}) for i in _idx])
        return alt.Chart(_df).mark_line(color=color, strokeWidth=1.1, opacity=0.75, point=alt.OverlayMarkDef(color=color, size=8, filled=False)).encode(
            x=lam_x(), y=alt.Y("rel:Q", title="depth / mean depth − 1 (%)", scale=alt.Scale(domain=[-30, 40], clamp=True)),
            detail="spectrum:N").properties(width=460, height=280, title=title)

    alt.hconcat(_panel(DATA_D, DATA_C, "our data (ABC, TauREx): 12 random spectra"), _panel(GEN_D, GEN_C, "generator: 12 random draws"))


@app.cell
def _(mo):
    mo.md(r"""
    - same kind of shapes: a low region near 1 µm, bands at 1.4, 1.9, 2.7, 3.3, 4.3 µm, a high red end in many spectra
    - our data look *smoother* across 2–4 µm (real band systems are broad); the generator's bands are more peaked

    ## 2. The ballpark check

    20,000 generator draws vs all 105,887 of our spectra on the Ariel bins, both noise-free. Compared as **distributions** (our planets' $R_\star$,
    $M_p$ are not available here, so not spectrum by spectrum).
    """)


@app.cell
def _(DATA_C, GEN_C, ST_DATA, ST_GEN, alt, np, pl):
    def _hist(key, edges, title, xtitle, ticks):
        _rows = []
        for _src, _st in (("our data", ST_DATA), ("generator", ST_GEN)):
            _c, _ = np.histogram(_st[key], edges)
            _rows.append(pl.DataFrame({"x": np.sqrt(edges[1:] * edges[:-1]), "fraction": _c / _c.sum(), "source": _src}))
        return alt.Chart(pl.concat(_rows)).mark_line(interpolate="step", strokeWidth=2).encode(
            x=alt.X("x:Q", title=xtitle, scale=alt.Scale(type="log", domain=[edges[0], edges[-1]], nice=False), axis=alt.Axis(values=ticks, format="~g")),
            y=alt.Y("fraction:Q", title="fraction per bin"),
            color=alt.Color("source:N", scale=alt.Scale(domain=["our data", "generator"], range=[DATA_C, GEN_C]), legend=alt.Legend(orient="top", title=None)),
        ).properties(width=380, height=240, title=title)

    alt.hconcat(_hist("mean", np.geomspace(1e-5, 0.2, 61), "mean depth", "mean depth", [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]),
                _hist("rel", np.geomspace(1e-3, 3.0, 61), "feature size / mean depth", "(max − min) / mean depth", [0.001, 0.01, 0.1, 1]))


@app.cell
def _(ST_DATA, ST_GEN, mo, np, pl):
    _q = [5, 25, 50, 75, 95]
    _rows = []
    for _lab, _k in (("mean depth", "mean"), ("feature size / mean depth", "rel")):
        for _src, _st in (("our data", ST_DATA), ("generator", ST_GEN)):
            _rows.append([_lab, _src] + [f"{v:.3g}" for v in np.percentile(_st[_k], _q)])
    _tab = pl.DataFrame(_rows, schema=["quantity", "source", "5 %", "25 %", "50 %", "75 %", "95 %"], orient="row")
    mo.vstack([mo.md("Percentiles:"), mo.Html(
        "<table style='border-collapse:collapse;font-size:13px'>" + "<tr>" + "".join(f"<th style='padding:3px 10px;border-bottom:1.5px solid #1f2a44;text-align:left'>{c}</th>" for c in _tab.columns) + "</tr>"
        + "".join("<tr>" + "".join(f"<td style='padding:3px 10px;border-bottom:1px solid #e6e6e6'>{v}</td>" for v in r) + "</tr>" for r in _tab.iter_rows()) + "</table>")])


@app.cell
def _(mo):
    mo.md(r"""
    - **depth level: matches** (by construction: the radius ratio is drawn from our data, given $T$)
    - **feature size: same lower end and middle, too few large features**: median 0.13 vs 0.16; below 0.02: 3.9 % vs 3.5 %;
      above 0.5: 3 % vs 10 % → the generator lacks the most extended atmospheres (largest $H/R_0$)

    **Shape** $s = (d - \min d)/(\max d - \min d)$ per spectrum (0 = lowest bin, 1 = highest): median and 25–75 % per bin.
    """)


@app.cell
def _(ARIEL_C, DATA_C, GEN_C, ST_DATA, ST_GEN, alt, lam_x, np, pl):
    _rows = []
    for _src, _st in (("our data", ST_DATA), ("generator", ST_GEN)):
        _p = np.percentile(_st["s"], [25, 50, 75], axis=0)
        _rows.append(pl.DataFrame({"λ": ARIEL_C, "lo": _p[0], "med": _p[1], "hi": _p[2], "source": _src}))
    _df = pl.concat(_rows)
    _col = alt.Color("source:N", scale=alt.Scale(domain=["our data", "generator"], range=[DATA_C, GEN_C]), legend=alt.Legend(orient="top", title=None))
    _band = alt.Chart(_df).mark_area(opacity=0.18).encode(x=lam_x(), y=alt.Y("lo:Q", title="shape s"), y2="hi:Q", color=_col)
    _line = alt.Chart(_df).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=False, size=14)).encode(x=lam_x(), y="med:Q", color=_col)
    (_band + _line).properties(width=700, height=260, title="shape s: median (line) and 25–75 % (band)")


@app.cell
def _(mo):
    mo.md(r"""
    - same overall form: lowest near 1 µm, bands at 1.4, 1.9, 2.7, 3.3, 4.3 µm
    - in our data the **red end is higher** (median 0.86 at 7.3 µm vs 0.46): a stronger continuum to the red (real CIA, real H₂O wings);
      the generator's windows (3.8, 5–6 µm) are deeper

    **Signature of each parameter:** mean shape of the spectra in the **top fifth** of its prior range minus the **bottom fifth**
    ($T$: hottest minus coolest fifth). Positive = the parameter raises that part of the spectrum relative to the rest.
    """)


@app.cell
def _(ARIEL_C, DATA_C, GEN_C, NAMES, ST_DATA, ST_GEN, alt, lam_x, np, pl):
    _charts = []
    for _name in NAMES:
        _df = pl.concat([pl.DataFrame({"λ": ARIEL_C, "signature": _st["sig"][_name], "source": _src})
                         for _src, _st in (("our data", ST_DATA), ("generator", ST_GEN))])
        _r = np.corrcoef(ST_DATA["sig"][_name], ST_GEN["sig"][_name])[0, 1]
        _line = alt.Chart(_df).mark_line(strokeWidth=1.6, point=alt.OverlayMarkDef(filled=False, size=12)).encode(
            x=lam_x(), y=alt.Y("signature:Q", title="Δ shape"),
            color=alt.Color("source:N", scale=alt.Scale(domain=["our data", "generator"], range=[DATA_C, GEN_C]), legend=alt.Legend(orient="top", title=None)))
        _zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="#cccccc").encode(y="y:Q")
        _title = f"{_name}: {'hot − cool' if _name == 'T' else 'high − low'} (correlation {_r:.2f})"
        _charts.append((_zero + _line).properties(width=330, height=190, title=_title))
    alt.vconcat(alt.hconcat(*_charts[:3]), alt.hconcat(*_charts[3:]))


@app.cell
def _(mo):
    mo.md(r"""
    - **every molecule's signature sits at the right wavelengths** (correlation with our data 0.70–0.91; $T$ 0.55):
      H₂O 1.4 / 1.9 / 2.7 / 6.3 µm, CO₂ 4.3 (and 2.7), CH₄ 2.3 / 3.3 / 7.7, CO 4.6, NH₃ 1.5 / 2.0–2.3 / 3.0 / 6.1 µm
    - **too strong in the generator** (peaks ≈ 1.4× ours; CO 2×): an abundant molecule dominates our spectra more than real ones
      (logarithmic growth: lowering a band's strength hardly changes this; real bands are broader and overlap more)
    - $T$: hot spectra higher at 3–5 µm, as in our data; the data's dip at 2.2–2.4 µm (real hot bands) is missing
    - **verdict: in the ballpark.** Same parameters, ranges, depth levels and band positions; the differences are in the details
      (band shapes, red continuum, tails of the feature size). *Good enough to develop the networks; not for conclusions about real spectra.*

    ## 3. Checks of the generator

    | check | result |
    |---|---|
    | grey opacity (no bands, no ripple) | flat spectrum, equal to the formula computed by hand |
    | Rayleigh only | slope $dR/d\ln\lambda = -4H$ (±0.03 H) |
    | ×10 in a dominant band (CO₂, 4.3 µm) | $R$ rises by $H\ln 10$ (±0.01 H) |
    | fine grid, $\Delta\ln\lambda = 4\cdot10^{-4}$ (6870 points) | binned depths within 0.011 σ (R = 100), 0.020 σ (R = 300) of a grid 8× finer |
    | float32 (GPU) vs float64 | within 0.002 σ (after a fix: in SI units the CIA coefficient underflowed float32 to zero) |
    | speed | ≈ 2 ms per batch of 512 random layouts on the GPU (one training step ≈ 16 ms); CPU 16–23 ms |

    Tests: `tests_jax/test_atmo.py` (10); timing and the tuning script: `runs/2026_12_09_atmo_generator/`.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Deep Sets model L trained on it (step 3)

    - **model:** model L of slice 009 (Deep Sets, full-covariance Gaussian head, precision features), **six outputs**; tokens see
      $y/c - 1$ and $\sigma/c$ with $c$ the spectrum's mean depth, $\log c$ enters after the pooling
    - **training:** random layouts with $R \in [0.5, 100]$ in 0.5–7.8 µm, fresh $\theta$, planet and noise every batch
    - **runs:** **G** (general; seeds 0, 1) and **SP** (specialist: the same network trained **only on the Ariel 52 bins**; the reference
      for G on those bins)
    - no exact posterior: accuracy and calibration **against the true θ**; units = prior sd (1 = no better than the prior mean)
    """)


@app.cell
def _(Path, mo):
    _run = Path("runs/2026_12_09_atmo_deepsets")
    # first = 100k cosine; dec200 = the fixed 1M-schedule run to 200k (stable phase) + a 50k linear decay (2026-12-11)
    _opts = {"250k: 200k stable + 50k decay": "dec200", "first look (100k steps)": "first"}
    _avail = {k: v for k, v in _opts.items() if (_run / f"out_{v}_g_s0" / "eval" / "summary.json").exists()} or _opts
    batch = mo.ui.dropdown(options=_avail, value=next(iter(_avail)), label="runs")
    batch
    return (batch,)


@app.cell
def _(Path, batch, json, np):
    _run = Path("runs/2026_12_09_atmo_deepsets")
    _pre = f"{batch.value}_"
    RUNS = {"G s0": _run / f"out_{_pre}g_s0", "G s1": _run / f"out_{_pre}g_s1", "SP s0": _run / f"out_{_pre}sp_s0"}
    RUN_COLORS = {"G s0": "#257de0", "G s1": "#8cb8ee", "SP s0": "#c2185b"}

    def _hist(d):
        h = [json.loads(l) for l in (d / "history.jsonl").read_text().splitlines()]
        _o = d / "branch_origin" / "state.json"
        if _o.exists():  # a decay branch: the parent's history up to the branch point first
            _st = json.loads(_o.read_text())
            _ph = Path(_st["parent"]) / "history.jsonl"
            if _ph.exists():
                h = [r for r in (json.loads(l) for l in _ph.read_text().splitlines()) if r["step"] <= _st["step"]] + h
        return h

    HIST = {k: _hist(d) for k, d in RUNS.items() if (d / "history.jsonl").exists()}
    EVAL = {k: json.loads((d / "eval" / "summary.json").read_text()) for k, d in RUNS.items() if (d / "eval" / "summary.json").exists()}
    EVAL_ARR = {k: dict(np.load(d / "eval" / "arrays.npz")) for k, d in RUNS.items() if (d / "eval" / "arrays.npz").exists()}
    PNAMES = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]
    # prior moments used to standardize θ (the same for every run)
    _meta = json.loads((next(iter(RUNS.values())) / "meta.json").read_text()) if (next(iter(RUNS.values())) / "meta.json").exists() else None
    PRIOR_M0 = np.array(_meta["prior_mean"]) if _meta else None
    PRIOR_S0 = np.array(_meta["prior_sd"]) if _meta else None
    return EVAL, EVAL_ARR, HIST, PNAMES, PRIOR_M0, PRIOR_S0, RUN_COLORS


@app.cell
def _(HIST, RUN_COLORS, alt, mo, pl):
    mo.stop(not HIST, mo.md("*No training history yet.*"))
    _rows = []
    for _k, _h in HIST.items():
        for _r in _h:
            _rows.append(dict(run=_k, step=_r["step"], weights="raw", nll=_r["nll_ensemble"]))
            if "ema" in _r:
                _rows.append(dict(run=_k, step=_r["step"], weights="EMA", nll=_r["ema"]["nll_ensemble"]))
    _df = pl.DataFrame(_rows)
    _col = alt.Color("run:N", scale=alt.Scale(domain=list(RUN_COLORS), range=list(RUN_COLORS.values())), legend=alt.Legend(orient="top", title=None))
    _base = alt.Chart(_df).encode(x=alt.X("step:Q", title="training step"), y=alt.Y("nll:Q", title="validation NLL (prior-standardized θ)", scale=alt.Scale(zero=False)),
                                  color=_col, strokeDash=alt.StrokeDash("weights:N", scale=alt.Scale(domain=["raw", "EMA"], range=[[1, 0], [5, 3]]),
                                                                          legend=alt.Legend(orient="top", title=None)),
                                  tooltip=["run", "step", "weights", alt.Tooltip("nll:Q", format=".3f")])
    _chart = (_base.mark_line(strokeWidth=1.8) + _base.mark_point(size=14, filled=True)).properties(
        width=620, height=280, title="validation NLL during training (lower = better; G on random layouts, SP on the Ariel bins; 250k: decay from 200k)")
    _chart


@app.cell
def _(mo):
    mo.md(r"""
    ### 4.0 Training stability of the 1M runs

    - **first 1M runs diverged** (cosine 2e-3 over 1M, stopped at ≈ 490k by a Windows restart): members die from ≈ 80k steps
    - cause: lr ≈ 2e-3 for long → weights grow → overconfident on rare training spectra (σ at the floor 1e-3, NLL up to 1e19) →
      clipped spikes, each a full Adam step towards one spectrum → more growth
    - dead members: **frozen** (gradient inf in float32, every update skipped) or **collapsed to the prior** (NLL exactly 3.0)
    - **fix:** σ floor 1e-2; training loss grows only logarithmically beyond Mahalanobis q = 50; member rescue (rollback to the last
      healthy state, dotted lines if any); validation and evaluation keep the exact NLL
    - fixed runs: 200k-step test of the same schedule, then decay branches (4.0 shows the stable part)
    """)


@app.cell
def _(Path, json):
    _run = Path("runs/2026_12_09_atmo_deepsets")
    STAB = {}
    for _ver, _pre in (("diverged", "out_diverged_"), ("fixed", "out_")):
        for _name, _lab in (("g_s0", "G s0"), ("g_s1", "G s1"), ("sp_s0", "SP s0")):
            _f = _run / f"{_pre}{_name}" / "history.jsonl"
            if _f.exists():
                STAB[(_ver, _lab)] = [json.loads(_l) for _l in _f.read_text().splitlines()]
    return (STAB,)


@app.cell
def _(GREY, STAB, alt, mo, np, pl):
    mo.stop(not STAB, mo.md("*No 1M-run histories.*"))
    _rows, _resc = [], []
    for (_ver, _run), _h in STAB.items():
        for _r in _h:
            for _k, _v in enumerate(_r["nll_members"]):
                # members far off (up to 1e23) are drawn at the top edge; the tooltip has the value
                _rows.append(dict(version=_ver, run=_run, step=_r["step"] / 1000, member=f"m{_k}", nll=float(np.clip(_v, -6, 10)) if np.isfinite(_v) else 10.0,
                                  nll_true=f"{_v:.3g}"))
            if "rescue" in _r:
                _resc += [dict(version=_ver, run=_run, step=_r["step"] / 1000)]
    _df = pl.DataFrame(_rows)
    _mcol = alt.Color("member:N", scale=alt.Scale(domain=[f"m{k}" for k in range(5)],
                                                  range=["#257de0", "#f47230", "#2a9d8f", "#c2185b", "#7b61ff"]),
                      legend=alt.Legend(orient="top", title="member"))
    _x = alt.X("step:Q", title="training step (thousands)", scale=alt.Scale(domain=[0, 500], nice=False))

    def _panel(ver, run):
        _sub = _df.filter((pl.col("version") == ver) & (pl.col("run") == run))
        _g = alt.Chart(_sub).mark_line(strokeWidth=1.3, point=alt.OverlayMarkDef(size=8)).encode(
            x=_x, y=alt.Y("nll:Q", title="member val NLL (clipped to 10)", scale=alt.Scale(domain=[-6, 10] if run.startswith("SP") else [-1.5, 10])),
            color=_mcol, tooltip=["version", "run", "member", alt.Tooltip("step:Q", title="step (k)"), alt.Tooltip("nll_true:N", title="val NLL")])
        _lay = [_g]
        _rs = [r for r in _resc if r["version"] == ver and r["run"] == run]
        if _rs:
            _lay.append(alt.Chart(pl.DataFrame(_rs)).mark_rule(color=GREY, strokeDash=[2, 2]).encode(x="step:Q"))
        return alt.layer(*_lay).properties(width=250, height=170, title=f"{run}, {ver}")

    _runs = ["G s0", "G s1", "SP s0"]
    alt.vconcat(*[alt.hconcat(*[_panel(v, r) for r in _runs if (v, r) in STAB]) for v in ("diverged", "fixed")]).resolve_scale(color="shared")


@app.cell
def _(BLUE, STAB, alt, mo, pl):
    mo.stop(not STAB, None)
    _rows = []
    for (_ver, _run), _h in STAB.items():
        for _r in _h:
            # the 'clipped' fraction counts member updates with gradient norm > 100 (non-finite ones included)
            _rows.append(dict(version=_ver, run=_run, step=_r["step"] / 1000, clipped=max(_r["frac_clipped"], 1e-5),
                              gmax=min(max(_r["grad_norm_max"]), 1e20)))
    _df = pl.DataFrame(_rows)
    _col = alt.Color("version:N", scale=alt.Scale(domain=["diverged", "fixed"], range=["#c2185b", BLUE]), legend=alt.Legend(orient="top", title=None))
    _x = alt.X("step:Q", title="training step (thousands)", scale=alt.Scale(domain=[0, 500], nice=False))
    _tip = ["version", "run", alt.Tooltip("step:Q", title="step (k)"), alt.Tooltip("clipped:Q", format=".2%"), alt.Tooltip("gmax:Q", format=".2g")]
    _a = alt.Chart(_df).mark_line(strokeWidth=1.4).encode(
        x=_x, y=alt.Y("clipped:Q", title="fraction clipped", scale=alt.Scale(type="log", domain=[1e-5, 1])), color=_col, tooltip=_tip)
    _b = alt.Chart(_df).mark_line(strokeWidth=1.4).encode(
        x=_x, y=alt.Y("gmax:Q", title="largest gradient norm", scale=alt.Scale(type="log", domain=[10, 1e20]), axis=alt.Axis(format=".0e", values=[1e1, 1e5, 1e10, 1e15, 1e20])), color=_col, tooltip=_tip)
    _runs = ["G s0", "G s1", "SP s0"]
    mo.vstack([
        mo.md("**Per 10k steps: fraction of member updates clipped (gradient norm > 100; 1e-5 = none) and the largest gradient norm** "
              "(inf drawn at 1e20)"),
        alt.vconcat(alt.hconcat(*[_a.transform_filter(alt.datum.run == r).properties(width=250, height=150, title=r) for r in _runs]),
                    alt.hconcat(*[_b.transform_filter(alt.datum.run == r).properties(width=250, height=150) for r in _runs])
                    ).resolve_scale(color="shared"),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ### 4.1 Accuracy: RMSE / prior sd per parameter
    """)


@app.cell
def _(EVAL, PNAMES, RUN_COLORS, alt, mo, pl):
    mo.stop(not EVAL, mo.md("*No evaluation yet (written after training).*"))
    _rows = []
    for _k, _e in EVAL.items():
        for _set, _lab in (("A", "random layouts (A)"), ("ariel", "Ariel 52 bins"), ("merged", "Ariel, pairs merged")):
            if _k.startswith("SP") and _set == "A":
                continue
            for _j, _p in enumerate(PNAMES):
                _rows.append(dict(run=_k, test=_lab, parameter=_p, rmse=_e["sets"][_set]["rmse_rel_prior"][_j]))
    _df = pl.DataFrame(_rows)
    _chart = alt.Chart(_df).mark_point(filled=True, size=70).encode(
        x=alt.X("parameter:N", sort=PNAMES, title=None), y=alt.Y("rmse:Q", title="RMSE / prior sd", scale=alt.Scale(zero=True)),
        color=alt.Color("run:N", scale=alt.Scale(domain=list(RUN_COLORS), range=list(RUN_COLORS.values())), legend=alt.Legend(orient="top", title=None)),
        xOffset="run:N", tooltip=["run", "test", "parameter", alt.Tooltip("rmse:Q", format=".3f")],
    ).properties(width=260, height=240).facet(column=alt.Column("test:N", title=None, sort=["random layouts (A)", "Ariel 52 bins", "Ariel, pairs merged"]))
    _chart


@app.cell
def _(EVAL, PNAMES, mo, np):
    mo.stop(not EVAL, None)
    _rows = []
    for _k, _e in EVAL.items():
        for _set in ("A", "ariel", "merged", "C", "C2"):
            _s = _e["sets"][_set]
            _rows.append([_k, _set, f"{_s['n_bins_median']:.0f}", f"{_s['nll']:+.2f}"] + [f"{v:.2f}" for v in _s["rmse_rel_prior"]]
                         + [f"{_s['chi2_cov']['68.3']:.3f}", f"{_s.get('D_frac_flagged', np.nan):.2f}"])
    _cols = ["run", "test set", "bins (median)", "NLL"] + [f"RMSE {p}" for p in PNAMES] + ["joint 68 % cov.", "D flagged"]
    _th = "".join(f"<th style='padding:3px 8px;border-bottom:1.5px solid #1f2a44;text-align:left'>{c}</th>" for c in _cols)
    _tr = "".join("<tr>" + "".join(f"<td style='padding:3px 8px;border-bottom:1px solid #e6e6e6'>{v}</td>" for v in r) + "</tr>" for r in _rows)
    mo.Html(f"<table style='border-collapse:collapse;font-size:12.5px'><tr>{_th}</tr>{_tr}</table>")


@app.cell
def _(mo):
    mo.md(r"""
    ### 4.2 Calibration against the true θ

    Fraction of spectra whose true value lies inside the central interval of each level (ideal: the diagonal). Below the diagonal =
    intervals too narrow (overconfident).
    """)


@app.cell
def _(EVAL, PNAMES, RUN_COLORS, alt, mo, pl):
    mo.stop(not EVAL, mo.md("*No evaluation yet.*"))
    _rows = []
    for _k, _e in EVAL.items():
        for _set, _lab in (("A", "random layouts (A)"), ("ariel", "Ariel 52 bins")):
            if _k.startswith("SP") and _set == "A":
                continue
            _c = _e["sets"][_set]["curve"]
            for _j, _p in enumerate(PNAMES):
                for _lev, _cov in zip(_c["levels"], _c["coverage"][_j]):
                    _rows.append(dict(run=_k, test=_lab, parameter=_p, level=_lev, coverage=_cov))
    _df = pl.DataFrame(_rows)
    _diag = alt.Chart(pl.DataFrame(dict(level=[0.0, 1.0], coverage=[0.0, 1.0]))).mark_line(color="#9aa0a6", strokeDash=[4, 3]).encode(x="level:Q", y="coverage:Q")
    _lines = alt.Chart(_df).mark_line(strokeWidth=1.6, point=alt.OverlayMarkDef(size=12)).encode(
        x=alt.X("level:Q", title="nominal level"), y=alt.Y("coverage:Q", title="coverage"),
        color=alt.Color("run:N", scale=alt.Scale(domain=list(RUN_COLORS), range=list(RUN_COLORS.values())), legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("test:N", scale=alt.Scale(domain=["Ariel 52 bins", "random layouts (A)"], range=[[1, 0], [5, 3]]),
                                  legend=alt.Legend(orient="top", title=None)),
        detail="test:N",
        tooltip=["run", "test", alt.Tooltip("level:Q", format=".3f"), alt.Tooltip("coverage:Q", format=".3f")])
    _charts = [(_diag + _lines.transform_filter(alt.datum.parameter == _p)).properties(width=230, height=200, title=_p) for _p in PNAMES]
    alt.vconcat(alt.hconcat(*_charts[:3]), alt.hconcat(*_charts[3:])).resolve_scale(color="shared")


@app.cell
def _(mo):
    mo.md(r"""
    ### 4.3 Upper limits: small abundances

    Spectra grouped by the **predicted** value, in thirds of each prior range (lowest third = "the network says small": an upper limit).
    Per third: 68 % coverage (ideal 0.683) and the mean pull $(\theta - \hat\theta)/\hat\sigma$ (ideal 0; positive = estimate too low).
    G on set A, SP on the Ariel bins.

    - grouped by the **true** value instead, even an exact posterior fails (it shrinks towards the prior mean); so not by the true value
    """)


@app.cell
def _(EVAL, PNAMES, RUN_COLORS, alt, mo, pl):
    mo.stop(not EVAL, mo.md("*No evaluation yet.*"))
    _rows = []
    for _k, _e in EVAL.items():
        _set = "ariel" if _k.startswith("SP") else "A"
        for _j, (_p, _full) in enumerate(zip(PNAMES, ["T", "log_H2O", "log_CO2", "log_CH4", "log_CO", "log_NH3"])):
            for _i, _st in enumerate(_e["sets"][_set].get("strata_pred", {}).get(_full, [])):
                _rows.append(dict(run=f"{_k} ({'Ariel' if _set == 'ariel' else 'A'})", parameter=_p, third=["low", "middle", "high"][_i],
                                  cov68=_st["cov68"], pull=_st["pull_mean"]))
    _df = pl.DataFrame(_rows)
    _dom = [f"{k} ({'Ariel' if k.startswith('SP') else 'A'})" for k in RUN_COLORS]
    _col = alt.Color("run:N", scale=alt.Scale(domain=_dom, range=list(RUN_COLORS.values())), legend=alt.Legend(orient="top", title=None))
    _x = alt.X("third:N", sort=["low", "middle", "high"], title="predicted value, third of the prior range")
    _c1 = alt.Chart(_df).mark_line(point=True).encode(x=_x, y=alt.Y("cov68:Q", title="68 % coverage", scale=alt.Scale(domain=[0.4, 1.0])), color=_col,
                                                     tooltip=["run", "parameter", "third", alt.Tooltip("cov68:Q", format=".3f")])
    _r1 = alt.Chart(pl.DataFrame(dict(y=[0.683]))).mark_rule(color="#9aa0a6", strokeDash=[4, 3]).encode(y="y:Q")
    _c2 = alt.Chart(_df).mark_line(point=True).encode(x=_x, y=alt.Y("pull:Q", title="mean pull"), color=_col,
                                                     tooltip=["run", "parameter", "third", alt.Tooltip("pull:Q", format=".3f")])
    _r2 = alt.Chart(pl.DataFrame(dict(y=[0.0]))).mark_rule(color="#9aa0a6", strokeDash=[4, 3]).encode(y="y:Q")
    alt.vconcat(
        alt.hconcat(*[(_r1 + _c1.transform_filter(alt.datum.parameter == _p)).properties(width=140, height=170, title=_p) for _p in PNAMES]),
        alt.hconcat(*[(_r2 + _c2.transform_filter(alt.datum.parameter == _p)).properties(width=140, height=170) for _p in PNAMES]),
    ).resolve_scale(color="shared")


@app.cell
def _(mo):
    mo.md(r"""
    ### 4.4 Number of bins, and beyond the training range

    Regular full-range layouts with 1 … 1200 bins, the same 500 spectra (θ, planet) at every bin number. Training reaches ≈ 275 bins
    over the full range ($R = 100$). Right: fraction flagged by the member disagreement $D$ (threshold: exceeded by 5 % of set A).
    Below: RMSE per parameter.
    """)


@app.cell
def _(EVAL, RUN_COLORS, alt, mo, pl):
    mo.stop(not EVAL, mo.md("*No evaluation yet.*"))
    _rows = []
    for _k, _e in EVAL.items():
        if _k.startswith("SP"):
            continue
        for _name, _s in _e["sets"].items():
            if _name.startswith("S") and _name[1:].isdigit():
                _rows.append(dict(run=_k, bins=int(_name[1:]), nll=_s["nll"], flagged=_s["D_frac_flagged"]))
    _df = pl.DataFrame(_rows)
    _col = alt.Color("run:N", scale=alt.Scale(domain=["G s0", "G s1"], range=[RUN_COLORS["G s0"], RUN_COLORS["G s1"]]), legend=alt.Legend(orient="top", title=None))
    _x = alt.X("bins:Q", title="number of bins", scale=alt.Scale(type="log"), axis=alt.Axis(values=[1, 3, 10, 30, 100, 300, 1000], format="~g"))
    _rule = alt.Chart(pl.DataFrame(dict(bins=[275]))).mark_rule(color="#9aa0a6", strokeDash=[4, 3]).encode(x="bins:Q")
    _a = alt.Chart(_df).mark_line(point=True).encode(x=_x, y=alt.Y("nll:Q", title="NLL of the true θ"), color=_col,
                                                     tooltip=["run", "bins", alt.Tooltip("nll:Q", format=".3f")])
    _b = alt.Chart(_df).mark_line(point=True).encode(x=_x, y=alt.Y("flagged:Q", title="fraction flagged by D", scale=alt.Scale(domain=[0, 1])), color=_col,
                                                     tooltip=["run", "bins", alt.Tooltip("flagged:Q", format=".3f")])
    alt.hconcat((_rule + _a).properties(width=380, height=240, title="NLL vs number of bins"),
                (_rule + _b).properties(width=380, height=240, title="member disagreement flags"))


@app.cell
def _(EVAL_ARR, PNAMES, PRIOR_M0, PRIOR_S0, RUN_COLORS, alt, mo, np, pl):
    mo.stop(not EVAL_ARR or PRIOR_M0 is None, mo.md("*No evaluation yet.*"))
    _UNITS = ["T (K)"] + [f"log X {_p} (dex)" for _p in PNAMES[1:]]
    _A_EDGES = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300]  # set A grouped by its number of bins

    def _rmse(a, name, sel=slice(None)):
        """RMSE of the ensemble mean (mean of the member means) per parameter, in θ units."""
        th_hat = PRIOR_M0 + PRIOR_S0 * a[f"{name}__mu"][:, sel].astype(np.float64).mean(0)
        return np.sqrt(np.mean((th_hat - a[f"{name}__theta"][sel]) ** 2, 0))

    _rows = []
    for _k, _a in EVAL_ARR.items():
        _pts = [("Ariel 52 bins", 52, int(_a["ariel__n_bins"].size), _rmse(_a, "ariel"))]
        if not _k.startswith("SP"):
            _pts += [("regular layouts (S)", int(_n[1:]), int(_a[f"{_n}__n_bins"].size), _rmse(_a, _n))
                     for _n in sorted({_key.split("__")[0] for _key in _a if _key.startswith("S") and _key.split("__")[0][1:].isdigit()},
                                      key=lambda _s: int(_s[1:]))]
            _nb = _a["A__n_bins"]
            for _lo, _hi in zip(_A_EDGES[:-1], _A_EDGES[1:]):
                _sel = np.flatnonzero((_nb >= _lo) & (_nb < _hi))
                if _sel.size:
                    _pts.append(("random layouts (A), grouped", float(np.median(_nb[_sel])), int(_sel.size), _rmse(_a, "A", _sel)))
        for _test, _bins, _n, _r in _pts:
            _rows += [dict(run=_k, test=_test, bins=_bins, n=_n, parameter=_p, rmse=float(_r[_j])) for _j, _p in enumerate(PNAMES)]
    _df = pl.DataFrame(_rows).with_columns(pl.col("rmse").round(4))
    _prior = pl.DataFrame(dict(parameter=PNAMES, rmse=[float(v) for v in PRIOR_S0]))

    _x = alt.X("bins:Q", title="number of bins", scale=alt.Scale(type="log", domain=[1, 1200], nice=False), axis=alt.Axis(values=[1, 3, 10, 30, 100, 300, 1000], format="~g"))
    _col = alt.Color("run:N", scale=alt.Scale(domain=list(RUN_COLORS), range=list(RUN_COLORS.values())), legend=alt.Legend(orient="top", title=None))
    _y = alt.Y("rmse:Q", title="RMSE", scale=alt.Scale(zero=True))
    _tip = ["run", "test", alt.Tooltip("bins:Q", format=".0f"), "n", "parameter", alt.Tooltip("rmse:Q", format=".3g")]
    _lines = alt.Chart(_df).transform_filter(alt.datum.test != "Ariel 52 bins").mark_line(strokeWidth=1.6, point=alt.OverlayMarkDef(size=14)).encode(
        x=_x, y=_y, color=_col,
        strokeDash=alt.StrokeDash("test:N", scale=alt.Scale(domain=["regular layouts (S)", "random layouts (A), grouped"], range=[[1, 0], [5, 3]]),
                                  legend=None),
        detail="test:N", tooltip=_tip)
    _ariel = alt.Chart(_df).transform_filter(alt.datum.test == "Ariel 52 bins").mark_point(shape="square", size=55, filled=True, opacity=0.85).encode(
        x=_x, y=_y, color=_col, tooltip=_tip)
    _rule_x = alt.Chart(pl.DataFrame(dict(bins=[275]))).mark_rule(color="#9aa0a6", strokeDash=[4, 3]).encode(x="bins:Q")
    _rule_y = alt.Chart(_prior).mark_rule(color="#9aa0a6", strokeDash=[2, 2]).encode(y=_y, tooltip=[alt.Tooltip("rmse:Q", title="prior sd", format=".3g")])

    def _panel(j):
        _f = alt.datum.parameter == PNAMES[j]
        return (_rule_x + _rule_y.transform_filter(_f) + _lines.transform_filter(_f) + _ariel.transform_filter(_f)).properties(
            width=250, height=180, title=_UNITS[j])

    mo.vstack([
        mo.md(r"""
        **RMSE of the ensemble mean vs number of bins, in θ units** (T in K, log X in dex)

        - solid: G on the regular layouts (S, the same 500 spectra at every bin number); dashed: G on set A grouped by bin number
        - squares: every run on the Ariel 52 bins (SP = specialist)
        - grey dotted: prior sd (= RMSE of the prior mean); grey dashed: ≈ 275 bins (edge of training)
        """),
        alt.vconcat(alt.hconcat(*[_panel(j) for j in range(3)]), alt.hconcat(*[_panel(j) for j in range(3, 6)])).resolve_scale(color="shared"),
    ])


@app.cell
def _(EVAL_ARR, PRIOR_M0, PRIOR_S0, np):
    from source_jax.atmo.train import mixture_z as _mixture_z
    from source_jax.atmo.train import nll_z as _nll_z

    def _post(a, name):
        """Ensemble Gaussian (moment-matched member mixture) per spectrum: mean, sd (θ units), pull, NLL (standardized units)."""
        mm, mc = _mixture_z(a[f"{name}__mu"].astype(np.float64), a[f"{name}__L"].astype(np.float64))
        z = (a[f"{name}__theta"] - PRIOR_M0) / PRIOR_S0
        sd = np.sqrt(np.einsum("bii->bi", mc))
        return dict(mean=PRIOR_M0 + PRIOR_S0 * mm, sd=PRIOR_S0 * sd, pull=(z - mm) / sd, nll=_nll_z(z, mm, mc), theta=a[f"{name}__theta"])

    # pull = (true - predicted mean) / predicted sd, as in evaluate.metrics (positive = estimate too low)
    POST = {_k: {_s: _post(_a, _s) for _s in ("A", "ariel", "merged", "C2")} for _k, _a in EVAL_ARR.items()}
    return (POST,)


@app.cell
def _(G, GEN, jax, jnp, log_edges, np, random_layout):
    from functools import lru_cache as _lru_cache

    from source_jax.atmo.evaluate import SEEDS as _SEEDS
    from source_jax.binning.layouts import merge_pairs as _merge_pairs
    from source_jax.binning.layouts import pad as _pad

    _CHUNK = 256  # chunk of simulate_layouts in evaluate.build_sets: a spectrum's key is fold_in(set key, start of its chunk)

    @_lru_cache(maxsize=None)
    def _padded_set(name):
        """Padded layouts LO, HI, M of a test set, drawn exactly as in evaluate.build_sets."""
        if name == "ariel":
            return _pad([G.ariel_layout()] * 5000)
        rr, n = {"A": ((0.5, 100.0), 5000), "C": ((150.0, 300.0), 2000), "C2": ((300.0, 1000.0), 2000)}[name]
        rng = np.random.default_rng(_SEEDS[name])
        return _pad([random_layout(rng, r_range=rr, lam_range=(G.LAM_MIN, G.LAM_MAX)) for _ in range(n)])

    @_lru_cache(maxsize=None)
    def _chunk_sim(src, c):
        """The simulated chunk of a test set that starts at spectrum c (as in evaluate.build_sets)."""
        LO, HI, M = _padded_set(src)
        sl = slice(c, c + _CHUNK)
        return G.simulate(jax.random.fold_in(jax.random.PRNGKey(_SEEDS[src]), c), GEN, jnp.asarray(LO[sl], jnp.float32),
                          jnp.asarray(HI[sl], jnp.float32), jnp.asarray(M[sl]))

    def test_spectra(name, idx):
        """Spectra idx of a test set (A, ariel, merged, C, C2), regenerated as in evaluate.build_sets (same θ, planet, noise)."""
        src = "ariel" if name == "merged" else name
        LO, HI, M = _padded_set(src)
        out = []
        for b in idx:
            c = (b // _CHUNK) * _CHUNK
            sim = _chunk_sim(src, c)
            j, n = b - c, int(M[b].sum())
            lo, hi = LO[b, :n].astype(np.float64), HI[b, :n].astype(np.float64)
            y, s = np.asarray(sim["y"][j, :n], np.float64), np.asarray(sim["sigma"][j, :n], np.float64)
            if name == "merged":  # neighbouring Ariel bins merged in pairs, noise propagated (evaluate.merge_set)
                lo, hi, B = _merge_pairs(*G.ariel_layout())
                y, s = B @ y, np.sqrt((B**2) @ s**2)
            out.append(dict(set=name, index=int(b), lo=lo, hi=hi, y=y, sigma=s, theta=np.asarray(sim["theta"][j], np.float64),
                            nuis={k: sim[k][j:j + 1] for k in ("r0", "g", "rstar", "exposure")}))
        return out

    _E300 = log_edges(0.5, 7.8, 300)

    def true_curve(spec):
        """Noise-free spectrum of a test spectrum in R = 300 bins (ppm), as the grey line of section 0.3."""
        d = G.binned_depth(GEN, jnp.asarray(spec["theta"][None], jnp.float32), spec["nuis"],
                           jnp.asarray(_E300[None, :-1], jnp.float32), jnp.asarray(_E300[None, 1:], jnp.float32))
        return {"λ": np.round(np.sqrt(_E300[1:] * _E300[:-1]), 4), "ppm": np.round(1e6 * np.asarray(d, np.float64)[0], 2)}

    return test_spectra, true_curve


@app.cell
def _(
    G,
    GREY,
    INK,
    LAM_TICKS,
    PNAMES,
    POST,
    RUN_COLORS,
    alt,
    np,
    pl,
    true_curve,
):
    _T_Q = np.load("source_jax/atmo/t_quantiles.npy")
    # x axis of every marginal = the full prior range
    _PRIOR_RANGE = [(float(_T_Q[0]), float(_T_Q[-1]))] + [(float(_a), float(_b)) for _a, _b in G.LOGX_RANGES]
    _AX_TITLES = ["T (K)"] + [f"log X {_p}" for _p in PNAMES[1:]]

    def _run_col(runs):
        return alt.Color("run:N", scale=alt.Scale(domain=list(runs), range=[RUN_COLORS[k] for k in runs]), legend=alt.Legend(orient="top", title=None))

    def _spectrum_chart(spec, title):
        # values rounded: the chart data are embedded in the output (marimo limits the output size per cell)
        bins = pl.DataFrame({"lo": spec["lo"], "hi": spec["hi"], "c": np.sqrt(spec["lo"] * spec["hi"]), "y": 1e6 * spec["y"],
                             "y_lo": 1e6 * (spec["y"] - spec["sigma"]), "y_hi": 1e6 * (spec["y"] + spec["sigma"])}).with_columns(
            pl.col("lo", "hi", "c").round(4), pl.col("y", "y_lo", "y_hi").round(2))
        x = alt.X("λ:Q", title="wavelength λ (µm)", scale=alt.Scale(type="log", domain=[0.5, 7.8], nice=False),
                  axis=alt.Axis(values=LAM_TICKS, format="~g"))
        line = alt.Chart(pl.DataFrame(true_curve(spec))).mark_line(color=GREY, strokeWidth=1).encode(
            x=x, y=alt.Y("ppm:Q", title="depth (ppm)", scale=alt.Scale(zero=False)))
        hbar = alt.Chart(bins).mark_rule(color=INK, strokeWidth=2).encode(x="lo:Q", x2="hi:Q", y="y:Q")
        vbar = alt.Chart(bins).mark_rule(color=INK, strokeWidth=1).encode(x="c:Q", y="y_lo:Q", y2="y_hi:Q")
        return (line + hbar + vbar).properties(width=340, height=190, title=title)

    def _marginal_chart(spec, runs, j):
        lo, hi = _PRIOR_RANGE[j]
        rows = []
        for k in runs:
            m, s = POST[k][spec["set"]]["mean"][spec["index"], j], POST[k][spec["set"]]["sd"][spec["index"], j]
            # fine points around the peak so that narrow posteriors are drawn smoothly; only inside the prior range
            x = np.concatenate([np.linspace(lo, hi, 100), m + s * np.linspace(-4, 4, 41)])
            x = np.sort(x[(x >= lo) & (x <= hi)])
            rows.append(pl.DataFrame({"x": x, "density": np.exp(-0.5 * ((x - m) / s) ** 2) / s, "run": k}))
        # density relative to the highest curve of the panel (y axis hidden), rounded: smaller embedded chart data
        df = pl.concat(rows).with_columns((pl.col("density") / pl.col("density").max()).round(4), pl.col("x").round(2 if j == 0 else 4))
        dens = alt.Chart(df).mark_line(strokeWidth=1.8).encode(
            x=alt.X("x:Q", title=_AX_TITLES[j], scale=alt.Scale(domain=[lo, hi], nice=False),
                    axis=alt.Axis(values=[1000, 3000, 5000], format="~s") if j == 0 else alt.Axis(tickCount=4, format="~g")),
            y=alt.Y("density:Q", axis=None), color=_run_col(runs), detail="run:N")
        truth = alt.Chart(pl.DataFrame({"x": [float(spec["theta"][j])]})).mark_rule(color=INK, strokeWidth=1.5, strokeDash=[4, 2]).encode(x="x:Q")
        return (dens + truth).properties(width=125, height=62)

    def example_row(spec, label, runs):
        """One test spectrum: what the network sees (left) and the predicted marginals of the runs (right)."""
        runs = [k for k in runs if k in POST]
        n = spec["lo"].size
        R = float(np.median(np.sqrt(spec["lo"] * spec["hi"]) / (spec["hi"] - spec["lo"])))
        nll = " · ".join(f"{k} {POST[k][spec['set']]['nll'][spec['index']]:+.1f}" for k in runs)
        panels = [_marginal_chart(spec, runs, j) for j in range(6)]
        grid = alt.vconcat(alt.hconcat(*panels[:3]), alt.hconcat(*panels[3:])).properties(
            title=alt.TitleParams(f"NLL of the true θ: {nll}", fontSize=11, fontWeight="normal"))
        return alt.hconcat(_spectrum_chart(spec, f"{label}: {n} bin{'s' if n > 1 else ''}, R ≈ {R:.0f}"), grid)

    def example_block(specs, labels, runs):
        return alt.vconcat(*[example_row(s, l, runs) for s, l in zip(specs, labels)]).resolve_scale(color="shared")

    return (example_block,)


@app.cell
def _(EVAL_ARR, np):
    # typical examples: the first 25 spectra of set A with at least 35 bins (index order, not picked; the layouts are the same in every run)
    _nb = next(iter(EVAL_ARR.values()))["A__n_bins"] if EVAL_ARR else np.zeros(0)
    TYPICAL_IDX = [int(i) for i in np.flatnonzero(_nb >= 35)[:25]]
    return (TYPICAL_IDX,)


@app.cell
def _(POST, TYPICAL_IDX, example_block, mo, test_spectra):
    mo.stop(not POST, mo.md("*No evaluation yet.*"))
    _typ = test_spectra("A", TYPICAL_IDX[0:5])
    mo.vstack([
        mo.md(r"""
        ### 4.5 Examples from the test sets

        - **left:** what the network sees: bins (horizontal bar) with ±1σ; grey = the noise-free spectrum ($R = 300$), not seen by the network
        - **right:** predicted marginal of each parameter (ensemble Gaussian) over the **full prior range**; dashed line = true value;
          NLL of the true θ in the title (standardized units, lower = better)

        **Typical: the first 25 spectra of set A with ≥ 35 bins** (index order, not picked; 28 % of set A has ≥ 35 bins; five cells of
        five, marimo caps the output size per cell):
        """),
        example_block(_typ, [f"A #{s['index']}" for s in _typ], ["G s0", "G s1"]),
    ])


@app.cell
def _(POST, TYPICAL_IDX, example_block, test_spectra):
    _typ2 = test_spectra("A", TYPICAL_IDX[5:10]) if POST else []
    example_block(_typ2, [f"A #{s['index']}" for s in _typ2], ["G s0", "G s1"]) if _typ2 else None


@app.cell
def _(POST, TYPICAL_IDX, example_block, test_spectra):
    _typ3 = test_spectra("A", TYPICAL_IDX[10:15]) if POST else []
    example_block(_typ3, [f"A #{s['index']}" for s in _typ3], ["G s0", "G s1"]) if _typ3 else None


@app.cell
def _(POST, TYPICAL_IDX, example_block, test_spectra):
    _typ4 = test_spectra("A", TYPICAL_IDX[15:20]) if POST else []
    example_block(_typ4, [f"A #{s['index']}" for s in _typ4], ["G s0", "G s1"]) if _typ4 else None


@app.cell
def _(POST, TYPICAL_IDX, example_block, test_spectra):
    _typ5 = test_spectra("A", TYPICAL_IDX[20:25]) if POST else []
    example_block(_typ5, [f"A #{s['index']}" for s in _typ5], ["G s0", "G s1"]) if _typ5 else None


@app.cell
def _(POST, example_block, mo, test_spectra):
    mo.stop(not POST, None)
    _ar = test_spectra("ariel", [0, 1]) + test_spectra("merged", [0])
    mo.vstack([
        mo.md("**Ariel 52 bins, G vs the specialist SP: the first two spectra; then the first one with neighbouring bins merged in pairs** "
              "(a binning SP never saw):"),
        example_block(_ar, ["Ariel #0", "Ariel #1", "Ariel #0, pairs merged"], ["G s0", "G s1", "SP s0"]),
    ])


@app.cell
def _(POST, example_block, mo, np, test_spectra):
    mo.stop(not POST or "G s0" not in POST, None)
    _worst = [int(i) for i in np.argsort(POST["G s0"]["A"]["nll"])[::-1][:3]]
    _bad = test_spectra("A", _worst)
    mo.vstack([
        mo.md("**The three worst spectra of set A for G s0** (largest NLL out of 5000):"),
        example_block(_bad, [f"A #{s['index']} (worst)" for s in _bad], ["G s0", "G s1"]),
    ])


@app.cell
def _(POST, example_block, mo, test_spectra):
    mo.stop(not POST, None)
    _c2 = test_spectra("C2", [0])
    mo.vstack([
        mo.md("**Beyond the training range: set C2** (R 300–1000), first spectrum:"),
        example_block(_c2, ["C2 #0"], ["G s0", "G s1"]),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    Readings (first look, 100k; the same at 250k):

    - few bins → wide marginals; on the Ariel bins G ≈ SP (SP somewhat narrower for T)
    - merged Ariel pairs: G hardly moves; SP's T and NH₃ shift and widen (NLL ≈ 0 vs −5)
    - **worst spectra = overconfident:** two hot planets seen through 1–5 bins (true $T$ 4200 / 5100 K, predicted ≈ 1400 ± 450 K)
      and a false CO₂ detection (true $\log X = -8.7$, predicted $-5.4 \pm 0.7$)
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### 4.6 Pulls

    - **pull** $t = (\theta_\text{true} - \hat\theta)/\hat\sigma$ per parameter (ensemble Gaussian); calibrated Gaussian posteriors → $t \sim \mathcal N(0, 1)$ (grey)
    - the check of Bahl et al. 2025 / 2026 and Butter et al. 2026 (pulls against a unit Gaussian, globally and per region); here for
      **G s0 on set A** and **G s0 vs SP s0 on the Ariel bins**
    - top: shape (linear); bottom: tails (log scale); table: sd and kurtosis of $t$ (unit Gaussian: 1 and 3; uniform: 1.8)
    """)


@app.cell
def _(BLUE, GREY, PNAMES, POST, RUN_COLORS, alt, mo, np, pl):
    mo.stop(not POST, mo.md("*No evaluation yet.*"))
    _edges = np.linspace(-4.0, 4.0, 33)
    _cases = [c for c in (("G s0", "A", "G s0, set A"), ("G s0", "ariel", "G s0, Ariel bins"), ("SP s0", "ariel", "SP s0, Ariel bins")) if c[0] in POST]
    _labs = [c[2] for c in _cases]
    _rows, _stats = [], []
    for _k, _s, _lab in _cases:
        _p = POST[_k][_s]["pull"]
        _st = [_lab]
        for _j, _name in enumerate(PNAMES):
            _c, _ = np.histogram(_p[:, _j], _edges)
            _rows.append(pl.DataFrame({"t": 0.5 * (_edges[1:] + _edges[:-1]), "density": _c / (_p.shape[0] * np.diff(_edges)),
                                       "case": _lab, "parameter": _name}))
            _d = _p[:, _j] - _p[:, _j].mean()
            _st.append(f"{_p[:, _j].std():.2f} · {np.mean(_d**4) / np.mean(_d**2) ** 2:.1f}")
        _stats.append(_st)
    _df = pl.concat(_rows)
    _x = np.linspace(-4, 4, 201)
    _gauss = pl.DataFrame({"t": _x, "density": np.exp(-0.5 * _x**2) / np.sqrt(2 * np.pi)})
    _palette = {"G s0, set A": BLUE, "G s0, Ariel bins": BLUE, "SP s0, Ariel bins": RUN_COLORS["SP s0"]}
    _col = alt.Color("case:N", scale=alt.Scale(domain=_labs, range=[_palette[l] for l in _labs]), legend=alt.Legend(orient="top", title=None))
    _dash = alt.StrokeDash("case:N", scale=alt.Scale(domain=_labs, range=[[5, 3] if l == "G s0, Ariel bins" else [1, 0] for l in _labs]), legend=None)
    _xenc = alt.X("t:Q", title="pull t", scale=alt.Scale(domain=[-4, 4], nice=False))

    def _panel(name, log):
        ys = alt.Scale(type="log", domain=[1e-4, 1.0], nice=False) if log else alt.Scale(domain=[0, 0.75])
        if log:
            g = alt.Chart(_gauss.filter(pl.col("density") > 1e-4)).mark_line(color=GREY, strokeWidth=3, opacity=0.6, clip=True).encode(
                x=_xenc, y=alt.Y("density:Q", scale=ys, title="density (log)"))
        else:
            g = alt.Chart(_gauss).mark_area(color=GREY, opacity=0.3, clip=True).encode(x=_xenc, y=alt.Y("density:Q", scale=ys, title="density"))
        h = alt.Chart(_df.filter((pl.col("parameter") == name) & (pl.col("density") > 0))).mark_line(
            interpolate="step", strokeWidth=1.6, clip=True).encode(
            x=_xenc, y=alt.Y("density:Q", scale=ys), color=_col, strokeDash=_dash,
            tooltip=["case", alt.Tooltip("t:Q", format=".2f"), alt.Tooltip("density:Q", format=".4f")])
        return (g + h).properties(width=175, height=110 if log else 150, title="" if log else name)

    _chart = alt.vconcat(alt.hconcat(*[_panel(n, False) for n in PNAMES]),
                         alt.hconcat(*[_panel(n, True) for n in PNAMES])).resolve_scale(color="shared", strokeDash="shared")
    _th = "".join(f"<th style='padding:3px 8px;border-bottom:1.5px solid #1f2a44;text-align:left'>{c}</th>" for c in ["sd · kurtosis of t"] + PNAMES)
    _tr = "".join("<tr>" + "".join(f"<td style='padding:3px 8px;border-bottom:1px solid #e6e6e6'>{v}</td>" for v in r) + "</tr>" for r in _stats)
    mo.vstack([_chart, mo.Html(f"<table style='border-collapse:collapse;font-size:12.5px'><tr>{_th}</tr>{_tr}</table>")])


@app.cell
def _(G, GREY, PNAMES, POST, alt, mo, np, pl):
    mo.stop(not POST or "G s0" not in POST, None)
    # thirds of the PREDICTED value, as strata_pred in evaluate.metrics (T: by quantile of the true values; log X: thirds of the prior range)
    _P = POST["G s0"]["A"]
    _edges = np.linspace(-4.0, 4.0, 33)
    _rows = []
    for _j, _name in enumerate(PNAMES):
        _cut = np.quantile(_P["theta"][:, 0], [0, 1 / 3, 2 / 3, 1]) if _j == 0 else np.linspace(*G.LOGX_RANGES[_j - 1], 4)
        _third = np.clip(np.searchsorted(_cut, _P["mean"][:, _j], side="right") - 1, 0, 2)
        for _i, _lab in enumerate(["low", "middle", "high"]):
            _p = _P["pull"][_third == _i, _j]
            _c, _ = np.histogram(_p, _edges)
            _rows.append(pl.DataFrame({"t": 0.5 * (_edges[1:] + _edges[:-1]), "density": _c / (max(_p.size, 1) * np.diff(_edges)),
                                       "third": _lab, "n": _p.size, "parameter": _name}))
    _df = pl.concat(_rows)
    _x = np.linspace(-4, 4, 201)
    _gauss = pl.DataFrame({"t": _x, "density": np.exp(-0.5 * _x**2) / np.sqrt(2 * np.pi)})
    _xenc = alt.X("t:Q", title="pull t", scale=alt.Scale(domain=[-4, 4], nice=False))
    _ys = alt.Scale(domain=[0, 0.8])
    _col = alt.Color("third:N", scale=alt.Scale(domain=["low", "middle", "high"], range=["#08306b", "#4292c6", "#9ecae1"]),
                     legend=alt.Legend(orient="top", title="predicted third"))

    def _panel(name):
        g = alt.Chart(_gauss).mark_area(color=GREY, opacity=0.3).encode(x=_xenc, y=alt.Y("density:Q", scale=_ys, title="density"))
        h = alt.Chart(_df.filter(pl.col("parameter") == name)).mark_line(interpolate="step", strokeWidth=1.6, clip=True).encode(
            x=_xenc, y=alt.Y("density:Q", scale=_ys), color=_col,
            tooltip=["third", "n", alt.Tooltip("t:Q", format=".2f"), alt.Tooltip("density:Q", format=".3f")])
        return (g + h).properties(width=175, height=150, title=name)

    mo.vstack([
        mo.md("**Per region (as in Butter et al. 2026): G s0 on set A, grouped by the predicted value** (thirds as in 4.3; low third of a "
              "log X = an upper limit; spectra per third in the tooltip):"),
        alt.hconcat(*[_panel(n) for n in PNAMES]).resolve_scale(color="shared"),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    Readings (first look, 100k; coverage unchanged at 250k):

    - **log X: flat top, cut-off tails** (beyond $|t| = 2.5$: 0.3–0.6 % vs 1.2 % for a Gaussian; kurtosis 2.2–2.7): the true posteriors
      end at the prior bounds, a Gaussian cannot → the same finding as the coverage in 4.2
    - flattest in the **lowest predicted third** (upper limits): close to uniform in $\pm 2$
    - **T: skewed, long right tail** (true $T$ above the estimate; 1 % beyond $t = 3$ vs 0.13 %): hot planets, rare in the prior
      (99 % below 3300 K), pulled to the bulk with too small an sd (worst examples in 4.5)
    - G and SP on the Ariel bins: the same shapes; G's pulls a bit narrower (sd 0.90–0.94 vs 0.97–1.01: intervals slightly too wide)
    - → a non-Gaussian head (bounded / mixture / flow) should fix the log X shape; the T tail may need it too
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## Summary and next step

    1. **A generator with our data's parameters and priors**, any binning in 0.5–7.8 µm, fresh spectra on the GPU at ≈ 2 ms per batch
    2. **in the ballpark of our data:** depth levels match, feature sizes in the middle, every molecule at the right wavelengths;
       bands somewhat too dominant, red end too low
    3. **step 3 (section 4), first look: 100k steps, preliminary** (rules in the slice file; `runs/2026_12_09_atmo_deepsets/rules_first.txt`)
       - **binning independence works:** on the Ariel bins G is close to the specialist SP for the molecules (RMSE +3–5 %), worse for
         $T$ (+17 %); on merged Ariel bins G is fine (NLL −3.9) and SP fails (+8.6, never saw that binning)
       - **but costs NLL:** G − SP = +0.77 nats on the Ariel bins → *large cost* by rule Q2 (at 100k steps; SP still improves slowly)
       - **calibration: the shape is wrong, not the width:** log X: 68 % intervals hold too few (0.62–0.65 on A), 95 % too many (0.97–0.98)
         → the true posteriors are flatter than a Gaussian (e.g. "anything below 10⁻⁶"); $T$ intervals too wide (0.73) → *miscalibrated* (Q1)
       - **pulls (4.6):** log X flat-topped with cut-off tails (posteriors end at the prior bounds); $T$ with a long tail to hot planets,
         which the worst spectra show as overconfident estimates (4.5)
       - **upper limits:** no bias (mean pull |·| ≤ 0.06), coverage low as above (H₂O 0.59) → *fail* (Q3, grouped by predicted value;
         amendment approved by Marco 2026-12-09)
       - **beyond the range:** NLL rises past ≈ 300 bins; $D$ flags 80–100 % from 500 bins (5 % in range), but also 33 % of the Ariel spectra
       - **training:** loss spikes (gradient norms up to 1e13), contained by clipping; two earlier attempts needed fixes (slice log)
    4. **more steps (2026-12-11):** the first 1M runs diverged (4.0; fixed: σ floor, robust loss tail, member rescue); 200k stable +
       50k decay = 250k vs 100k: **+0.05–0.1 nats**, Ariel gap G − SP 0.77 → 0.68, SP saturated, **calibration unchanged**, beyond the
       range worse (RESULTS 2026-12-11) → steps are not where the gains are
    5. **next:** a non-Gaussian head (mixture / flow) for the shape problem, a new structure (own slice)
    """)


if __name__ == "__main__":
    app.run()
