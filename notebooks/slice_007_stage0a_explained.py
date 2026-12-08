import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    import sys
    from functools import lru_cache
    from pathlib import Path

    # the model is small: run it on the CPU and leave the (shared) GPU alone
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import altair as alt
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import marimo as mo
    import numpy as np
    import optax
    import polars as pl

    # run from the repo root regardless of where marimo was started
    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))

    from source_jax.binning import layouts as LY
    from source_jax.binning import toy as TOY
    from source_jax.binning.gauss import kl_gauss, mixture_moments, sd_corr, to_theta_units
    from source_jax.binning.model import DeepSetsGaussian, SetConfig, tokens
    from source_jax.binning.train0a import load, predict

    _ = alt.data_transformers.disable_max_rows()
    RUN_DIR = Path("runs/2026_12_03_stage0a")
    # every trained ensemble of Stage 0a: label -> output directory
    RUNS = {
        "attempt 1": "out",
        "attempt 2a": "out_90k",
        "attempt 2b": "out_90k_rmin05",
        "D1: 3× longer": "out_diag_270k",
        "D2: 2× wider": "out_diag_wide",
    }
    # reference palette (validated, categorical slots 1-5); ink = the exact answer, grey = context
    INK, GREY, LIGHT = "#1f2a44", "#9aa0a6", "#e6e6e6"
    BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
    RUN_COLORS = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
    toy = TOY.Toy.make()
    return (
        AQUA,
        BLUE,
        DeepSetsGaussian,
        GREY,
        INK,
        LIGHT,
        LY,
        ORANGE,
        RUNS,
        RUN_COLORS,
        RUN_DIR,
        SetConfig,
        TOY,
        YELLOW,
        alt,
        eqx,
        jax,
        jnp,
        json,
        kl_gauss,
        load,
        lru_cache,
        mixture_moments,
        mo,
        np,
        optax,
        pl,
        predict,
        sd_corr,
        to_theta_units,
        tokens,
        toy,
    )


@app.cell
def _(mo):
    import re as _re

    def show_table(df):
        """Plain HTML table (renders in the live notebook and in the static HTML export, unlike mo.ui.table)."""
        def cell(v):
            s = "" if v is None else str(v)
            return _re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        head = "".join(f"<th style='text-align:left;padding:4px 10px;border-bottom:1.5px solid #1f2a44'>{c}</th>" for c in df.columns)
        body = "".join("<tr>" + "".join(f"<td style='text-align:left;padding:4px 10px;border-bottom:1px solid #e6e6e6;vertical-align:top'>{cell(v)}</td>"
                                        for v in row) + "</tr>" for row in df.iter_rows())
        return mo.Html(f"<table style='border-collapse:collapse;font-size:13px;margin:6px 0'><thead><tr>{head}</tr></thead>"
                       f"<tbody>{body}</tbody></table>")

    return (show_table,)


@app.cell
def _(mo):
    mo.md(r"""
    # Slice 007, Stage 0a explained: one network for any binning, on a toy with an exact answer

    This notebook explains *what* we did in Stage 0a and *how*, step by step: the goal (1), the data (2), the model (3) and the training (4),
    and the results (5): is it good or bad? The verdict and the detailed evaluation are in `slice_007_binning_plan.py`, section 4.
    Everything below is computed live from the code in `source_jax/binning/` and the trained runs in `runs/2026_12_03_stage0a/`.
    """)


@app.cell
def _(
    LY,
    RUNS,
    RUN_DIR,
    TOY,
    eqx,
    jax,
    load,
    lru_cache,
    mixture_moments,
    np,
    predict,
    toy,
):
    def ellipse(mean, cov, region=1, n=90):
        """Points on the boundary of the central 68.3 % (region=1) or 95.4 % (region=2) probability region of a 2-d Gaussian.
        In 2-d these are the ellipses at sqrt(chi2_2 quantile) = 1.52 and 2.48 'sigma' (the 1-sigma ellipse holds only 39 %)."""
        nsig = np.sqrt(-2.0 * np.log(1.0 - (0.683, 0.954)[region - 1]))
        t = np.linspace(0, 2 * np.pi, n)
        vals, vecs = np.linalg.eigh(cov)
        pts = vecs @ (np.sqrt(np.maximum(vals, 0))[:, None] * np.vstack([np.cos(t), np.sin(t)])) * nsig
        return mean[0] + pts[0], mean[1] + pts[1]

    def simulate_one(lo, hi, theta, exposure, seed):
        """One noisy binned spectrum, with the same code as in training (toy.simulate_np), and its exact posterior."""
        rng = np.random.default_rng(seed)
        LO, HI, M = LY.pad([(np.asarray(lo, float), np.asarray(hi, float))])
        sim = TOY.simulate_np(toy, LO, HI, M, rng, theta=np.array([theta], float), exposure=np.array([exposure], float))
        em, ec = TOY.exact_posterior(sim["fbar"], sim["y"], sim["sigma"], M)
        n = len(lo)
        return dict(lo=np.asarray(lo, float), hi=np.asarray(hi, float), y=sim["y"][0, :n], sigma=sim["sigma"][0, :n],
                    fbar=sim["fbar"][0, :n], theta=np.asarray(theta, float), exposure=float(exposure),
                    exact_mean=em[0], exact_cov=ec[0])

    @lru_cache(maxsize=None)
    def load_run(name):
        """(stacked ensemble, model config, train config) of one run."""
        return load(RUN_DIR / RUNS[name])

    def member(models, k):
        """Member k of a stacked ensemble (all arrays carry the member index first)."""
        return jax.tree_util.tree_map(lambda x: x[k] if eqx.is_array(x) else x, models)

    def network_posterior(name, spec):
        """Posterior of one spectrum from a run: member means [5, 2], covs [5, 2, 2], mixture mean [2], cov [2, 2] (theta units)."""
        models = load_run(name)[0]
        LO, HI, M = LY.pad([(spec["lo"], spec["hi"])])
        n = spec["lo"].size
        Y, S = np.zeros_like(LO), np.ones_like(LO)
        Y[0, :n], S[0, :n] = spec["y"], spec["sigma"]
        means, covs = predict(models, LO, HI, Y, S, M)
        mm, mc = mixture_moments(means, covs)
        return means[:, 0], covs[:, 0], mm[0], mc[0]

    def curve_df(theta, step=6):
        """Noise-free spectrum d(lambda) = r + a f(lambda) on (every step-th point of) the fine grid."""
        g = toy.grid[::step]
        return {"λ": g, "depth": theta[0] + theta[1] * toy.f[::step]}

    def bins_df(spec, label):
        """One row per bin: edges, centre, measured depth and its error bar."""
        return {"binning": [label] * spec["lo"].size, "lo": spec["lo"], "hi": spec["hi"], "centre": 0.5 * (spec["lo"] + spec["hi"]),
                "y": spec["y"], "y_lo": spec["y"] - spec["sigma"], "y_hi": spec["y"] + spec["sigma"], "σ": spec["sigma"]}

    return (
        bins_df,
        curve_df,
        ellipse,
        load_run,
        member,
        network_posterior,
        simulate_one,
    )


@app.cell
def _(alt, pl):
    def spectrum_chart(curve, bins, colors, title, width=560, height=260, y_domain=None):
        """Noise-free spectrum (grey line) + bins (horizontal bar = bin, vertical bar = ±1 sigma), coloured by binning."""
        cdf = pl.DataFrame(curve)
        bdf = pl.DataFrame(bins)
        ys = alt.Scale(domain=y_domain) if y_domain else alt.Scale(zero=False)
        dom = list(dict.fromkeys(bdf["binning"].to_list()))
        col = alt.Color("binning:N", scale=alt.Scale(domain=dom, range=colors[: len(dom)]), legend=alt.Legend(orient="top", title=None))
        line = alt.Chart(cdf).mark_line(color="#9aa0a6", strokeWidth=1).encode(
            x=alt.X("λ:Q", title="wavelength λ (µm)", scale=alt.Scale(domain=[0.5, 9.5])), y=alt.Y("depth:Q", title="depth", scale=ys))
        hbar = alt.Chart(bdf).mark_rule(strokeWidth=3).encode(
            x="lo:Q", x2="hi:Q", y="y:Q", color=col,
            tooltip=["binning", alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f"), alt.Tooltip("y:Q", format=".3f"),
                     alt.Tooltip("σ:Q", format=".3f")])
        vbar = alt.Chart(bdf).mark_rule(strokeWidth=1.5).encode(x="centre:Q", y="y_lo:Q", y2="y_hi:Q", color=col)
        return (line + hbar + vbar).properties(width=width, height=height, title=title)

    def ellipse_chart(rows, domain, colors, dashes, title, width=330, height=260, truth=None):
        """Contours (rows: who, curve, r, a, o; inner = 68 %, outer = 95 % region), a dot at each posterior mean,
        and optionally the true theta as a cross."""
        df = pl.DataFrame(rows)
        # centre of each posterior = mean of its contour points without the repeated end point (exact for an ellipse)
        centres = (df.filter(pl.col("o") < pl.col("o").max().over("curve")).group_by("curve", maintain_order=True)
                   .agg(pl.col("who").first(), pl.col("r").mean(), pl.col("a").mean())
                   .filter(~pl.col("who").str.contains("member")).unique("who", maintain_order=True))
        cscale = alt.Scale(domain=domain, range=colors)
        dots = alt.Chart(centres).mark_circle(size=55, opacity=1).encode(
            x="r:Q", y="a:Q", color=alt.Color("who:N", scale=cscale, legend=None),
            tooltip=["who", alt.Tooltip("r:Q", title="mean r", format=".3f"), alt.Tooltip("a:Q", title="mean a", format=".3f")])
        sub = "inner / outer contour: 68 % / 95 % region · dot: posterior mean (the prediction)" + (" · ✚ true θ" if truth is not None else "")
        ch = alt.Chart(df).mark_line(strokeWidth=2).encode(
            x=alt.X("r:Q", title="r (continuum level)", scale=alt.Scale(zero=False)),
            y=alt.Y("a:Q", title="a (band strength)", scale=alt.Scale(zero=False)),
            order="o:Q", detail="curve:N",
            color=alt.Color("who:N", scale=cscale, legend=alt.Legend(orient="top", title=None)),
            strokeDash=alt.StrokeDash("who:N", scale=alt.Scale(domain=domain, range=dashes), legend=None),
            tooltip=["who", "curve"]) + dots
        if truth is not None:
            lab = "true θ"
            tdf = pl.DataFrame({"r": [truth[0]], "a": [truth[1]], "what": [lab]})
            ch = ch + alt.Chart(tdf).mark_point(size=160, strokeWidth=2.5, filled=False).encode(
                x="r:Q", y="a:Q", color=alt.value("#f47230"),
                shape=alt.Shape("what:N", scale=alt.Scale(domain=[lab], range=["cross"]), legend=alt.Legend(orient="top", title=None, labelLimit=0)),
                tooltip=["what", alt.Tooltip("r:Q", format=".3f"), alt.Tooltip("a:Q", format=".3f")])
        return ch.properties(width=width, height=height,
                             title=alt.TitleParams(title, subtitle=sub, subtitleFontSize=10, subtitleColor="#555555"))

    return ellipse_chart, spectrum_chart


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. What we are trying to do

    - A transmission spectrum is published **on its own bins** (edges, widths, error bars differ between papers and instruments).
    - The right answer (the posterior of the atmosphere's parameters) **depends on the binning**: coarse bins tell less than fine bins.
    - Goal: **one network** that reads a spectrum *on any binning* and returns that binning's posterior.
    - Stage 0a tests the machinery on a **toy** where the right answer is a formula, so we can check the network spectrum by spectrum.

    Below: one toy "atmosphere" θ = (r, a), measured with the fine and the coarse binning of plan Fig. 1. Same truth, two different correct answers.
    """)


@app.cell
def _(
    BLUE,
    LY,
    ORANGE,
    alt,
    bins_df,
    curve_df,
    ellipse,
    ellipse_chart,
    mo,
    np,
    simulate_one,
    spectrum_chart,
):
    THETA_DEMO = np.array([0.9, 1.2])
    spec_fine = simulate_one(*LY.from_edges(LY.FIG1_FINE), THETA_DEMO, 1.0, seed=11)
    spec_coarse = simulate_one(*LY.from_edges(LY.FIG1_COARSE), THETA_DEMO, 1.0, seed=12)
    _bins = {k: np.concatenate([bins_df(spec_fine, "fine: 20 bins")[k], bins_df(spec_coarse, "coarse: 4 bins")[k]])
             for k in bins_df(spec_fine, "x")}
    _left = spectrum_chart(curve_df(THETA_DEMO), _bins, [BLUE, ORANGE], "the same spectrum, binned two ways")
    _rows = []
    for _lab, _sp in [("exact posterior, fine bins", spec_fine), ("exact posterior, coarse bins", spec_coarse)]:
        for _ns in (1, 2):
            _x, _y = ellipse(_sp["exact_mean"], _sp["exact_cov"], _ns)
            _rows += [{"who": _lab, "curve": f"{_lab} {(68, 95)[_ns - 1]} %", "r": a, "a": b, "o": i} for i, (a, b) in enumerate(zip(_x, _y))]
    _right = ellipse_chart(_rows, ["exact posterior, fine bins", "exact posterior, coarse bins"], [BLUE, ORANGE], [[1, 0], [1, 0]],
                           "the right answers", truth=THETA_DEMO)
    mo.vstack([
        alt.hconcat(_left, _right).resolve_scale(color="independent", shape="independent"),
        mo.md(f"""
        Coarse bins give a posterior that is {np.sqrt(spec_coarse['exact_cov'][0, 0] / spec_fine['exact_cov'][0, 0]):.1f}× wider in r and strongly
        tilted (correlation {spec_coarse['exact_cov'][0, 1] / np.sqrt(spec_coarse['exact_cov'][0, 0] * spec_coarse['exact_cov'][1, 1]):+.2f}:
        a higher continuum can be traded for weaker bands). The network has to produce **both** ellipses, from the bins alone.
        **How to read the posterior plots (here and below):** the inner contour encloses 68 % of the posterior probability, the outer one 95 %.
        The dot is the posterior mean, i.e. the predicted θ. The orange cross is the true θ used to simulate the spectrum. The noise moves
        the posterior away from it, so for a correct posterior the cross lies outside the inner contour in about one spectrum in three and
        outside the outer one in one in twenty: a cross outside the inner contour is normal. (The familiar 1σ ellipse would hold
        only 39 % in two dimensions, which is why it is not drawn.)
        """),
    ])
    return spec_coarse, spec_fine


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. The data

    All data are simulated on the fly. One training example = **one spectrum**: draw θ, draw a binning ("layout"), average the spectrum over each bin, add noise.

    Sections 2.1–2.3 give every formula and distribution; 2.7 gives the random seeds. Where the pieces come from: section 6.

    ### 2.1 The spectrum: d(λ) = r + a · f(λ)

    The "true" spectrum (transit depth against wavelength λ in µm, on 0.5 ≤ λ ≤ 9.5) has two parameters, θ = (r, a):
    a flat continuum level r plus a band strength a times a **fixed template** f(λ):

    $$f(\lambda) = \Big[\,1.0\cdot e^{-\frac12\left(\frac{\lambda-2.05}{0.32}\right)^2} \;+\; 0.5\cdot e^{-\frac12\left(\frac{\lambda-6.5}{1.2}\right)^2}\Big]
    \cdot\Big[\,1 + 0.28\,\cos\!\big(2\pi\,\lambda / 0.11\big)\Big]$$

    - First bracket, the **envelope**: band 1 at 2.05 µm (width 0.32 µm, height 1) and band 2 at 6.5 µm (width 1.2 µm, height 0.5).
    - Second bracket, the **lines**: a ±28 % modulation with period 0.11 µm. A bin narrower than about half a period (0.05 µm; R ≳ 40 at 2 µm)
      sees the individual lines; a wider bin averages over them, so its value differs from f at the bin centre, as with unresolved molecular lines.
    - f is tabulated on **18,001 equally spaced points** from 0.5 to 9.5 µm (spacing 0.0005 µm, ≈ 220 points per line period) and taken as
      **linear between them**. This piecewise-linear f is "the" spectrum; all bin averages are exact integrals of it.
    - Prior (independent): **r ~ N(1, 0.35²)**, **a ~ N(1, 0.45²)**. Nothing else about the spectrum is random.

    **Where it comes from.** f is **made up**: it is not a molecule and not from a paper. We wrote it for Fig. 1 of the plan
    (`docs/plans/make_concept_figure.py`) and reused it unchanged; every number above (and the prior) was chosen by hand. What it should have:
    a narrow and a wide band, line structure that wide bins wash out, and an exact answer. Its form is the weak-band limit of a transmission
    spectrum: the apparent radius of a planet is z(λ) = H · ln(opacity) + const (H = scale height; Lecavelier des Etangs et al. 2008, eq. 1).
    With a continuum opacity κ_c and a weak band X · κ_b, ln(κ_c + X κ_b) ≈ ln κ_c + X κ_b / κ_c, i.e. depth ≈ r + a · f with r = continuum
    level and a ∝ H · X. Stage 0b of the plan drops this linearisation (saturating bands, several absorbers). Depths here are in arbitrary units.
    """)


@app.cell
def _(GREY, INK, alt, np, pl, toy):
    # thinned grids keep the chart data small (marimo output limit); 0.006 µm spacing still resolves the 0.11 µm lines
    _g = toy.grid[::12]
    _env = np.exp(-0.5 * ((_g - 2.05) / 0.32) ** 2) + 0.5 * np.exp(-0.5 * ((_g - 6.5) / 1.2) ** 2)
    _tdf = pl.concat([pl.DataFrame({"λ": _g, "value": toy.f[::12], "curve": "f(λ)"}),
                      pl.DataFrame({"λ": _g, "value": _env, "curve": "envelope (first bracket)"})])
    _tmpl = alt.Chart(_tdf).mark_line(strokeWidth=1.2).encode(
        x=alt.X("λ:Q", title="wavelength λ (µm)"), y=alt.Y("value:Q", title="f(λ)"),
        color=alt.Color("curve:N", scale=alt.Scale(domain=["f(λ)", "envelope (first bracket)"], range=[INK, "#f47230"]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("curve:N", scale=alt.Scale(domain=["f(λ)", "envelope (first bracket)"], range=[[1, 0], [5, 3]]), legend=None),
        detail="curve:N").properties(width=480, height=220, title="template f(λ)")
    _zoom = alt.Chart(pl.DataFrame({"λ": toy.grid[::2], "f": toy.f[::2]}).filter((pl.col("λ") > 1.5) & (pl.col("λ") < 2.6))).mark_line(
        color=INK, strokeWidth=1.5).encode(x=alt.X("λ:Q", title="wavelength λ (µm)", scale=alt.Scale(domain=[1.5, 2.6])),
                                           y=alt.Y("f:Q", title="f(λ)")).properties(width=300, height=220, title="zoom: the line structure")
    _rng = np.random.default_rng(5)
    _th = 1.0 + np.array([0.35, 0.45]) * _rng.standard_normal((12, 2))
    _rows = []
    for _k, (_r, _a) in enumerate(_th):
        _rows.append(pl.DataFrame({"λ": toy.grid[::30], "depth": _r + _a * toy.f[::30], "draw": f"r={_r:.2f}, a={_a:.2f}"}))
    _draws = alt.Chart(pl.concat(_rows)).mark_line(color=GREY, strokeWidth=1, opacity=0.8).encode(
        x=alt.X("λ:Q", title="wavelength λ (µm)"), y=alt.Y("depth:Q", title="d(λ)"), detail="draw:N", tooltip=["draw"]).properties(
        width=480, height=220, title="12 spectra with θ drawn from the prior")
    alt.vconcat(alt.hconcat(_tmpl, _zoom), _draws)


@app.cell
def _(mo):
    mo.md(r"""
    ### 2.2 From a spectrum to bins, and the noise

    A binned spectrum is a list of bins i = 1 … n, each with edges [loᵢ, hiᵢ] (µm, hiᵢ > loᵢ, inside 0.5–9.5; bins do not overlap but may have
    gaps between them). For each bin:

    $$\bar f_i = \frac{1}{hi_i - lo_i}\int_{lo_i}^{hi_i} f(\lambda)\,d\lambda, \qquad
    y_i = r + a\,\bar f_i + \sigma_i\,\varepsilon_i, \qquad \varepsilon_i \sim N(0, 1)\ \text{independent},$$

    $$\sigma_i = 0.075\cdot\sqrt{\frac{0.3\ \mu\text{m}}{hi_i - lo_i}}\cdot m, \qquad \ln m \sim U(\ln 0.5,\ \ln 2)\ \text{(one } m \text{ per spectrum)}.$$

    - **f̄ᵢ is exact** for the piecewise-linear f: with F(x) = ∫ from 0.5 to x of f (trapezoid sums on the grid, exact for a linear f) plus the
      quadratic piece inside the grid cell that contains x, f̄ᵢ = (F(hiᵢ) − F(loᵢ)) / (hiᵢ − loᵢ). A bin narrower than one grid cell is also exact.
    - **Noise:** a bin of width 0.3 µm has σ = 0.075 at m = 1; σ ∝ 1/√width (photon noise: a wider bin collects more light).
      m (the "exposure", 0.5 to 2) scales all σᵢ of a spectrum together, and is drawn independently of θ and of the binning.
    - The network receives (loᵢ, hiᵢ, yᵢ, σᵢ) for every bin; it never sees r, a, f̄ᵢ or m.
    """)


@app.cell
def _(BLUE, GREY, INK, LY, ORANGE, TOY, alt, np, pl, simulate_one, toy):
    # left: a zoom on a few bins: the bin average (what a noise-free instrument measures) and one noisy measurement
    _lo, _hi = LY.from_edges(LY.log_edges(1.4, 2.9, 6.0))
    _sp = simulate_one(_lo, _hi, np.array([1.0, 1.0]), 1.0, seed=4)
    _m = (toy.grid > 1.35) & (toy.grid < 2.95)
    _curve = alt.Chart(pl.DataFrame({"λ": toy.grid[_m][::2], "d": (1.0 + toy.f[_m])[::2]})).mark_line(color=GREY, strokeWidth=1).encode(
        x=alt.X("λ:Q", title="wavelength λ (µm)", scale=alt.Scale(domain=[1.35, 2.95])), y=alt.Y("d:Q", title="depth", scale=alt.Scale(zero=False)))
    _bdf = pl.DataFrame({"lo": _sp["lo"], "hi": _sp["hi"], "c": 0.5 * (_sp["lo"] + _sp["hi"]), "avg": 1.0 + _sp["fbar"], "y": _sp["y"],
                         "ylo": _sp["y"] - _sp["sigma"], "yhi": _sp["y"] + _sp["sigma"], "σ": _sp["sigma"]})
    _avg = alt.Chart(_bdf).mark_rule(color=INK, strokeWidth=2, strokeDash=[5, 3]).encode(
        x="lo:Q", x2="hi:Q", y="avg:Q", tooltip=[alt.Tooltip("avg:Q", title="bin average", format=".3f")])
    _meas = alt.Chart(_bdf).mark_rule(color=BLUE, strokeWidth=3).encode(
        x="lo:Q", x2="hi:Q", y="y:Q", tooltip=[alt.Tooltip("y:Q", title="measured", format=".3f"), alt.Tooltip("σ:Q", format=".3f")])
    _err = alt.Chart(_bdf).mark_rule(color=BLUE, strokeWidth=1.5).encode(x="c:Q", y="ylo:Q", y2="yhi:Q")
    _zoom = (_curve + _avg + _meas + _err).properties(width=480, height=250,
                                                      title="grey: spectrum · dashed: bin average · blue: measured value ± σ")
    # right: sigma against bin width for three exposure factors
    _w = np.geomspace(0.005, 9.0, 100)
    _sdf = pl.concat([pl.DataFrame({"bin width Δλ (µm)": _w, "σ": TOY.noise_sd(_w, _m2), "exposure m": f"m = {_m2}"})
                      for _m2 in (0.5, 1.0, 2.0)])
    _sig = alt.Chart(_sdf).mark_line(strokeWidth=2).encode(
        x=alt.X("bin width Δλ (µm):Q", scale=alt.Scale(type="log")), y=alt.Y("σ:Q", title="noise σ per bin", scale=alt.Scale(type="log")),
        color=alt.Color("exposure m:N", scale=alt.Scale(range=[BLUE, INK, ORANGE]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["exposure m", alt.Tooltip("bin width Δλ (µm):Q", format=".3f"), alt.Tooltip("σ:Q", format=".3f")]).properties(
        width=330, height=250, title="noise per bin: σ ∝ 1/√(width)")
    alt.hconcat(_zoom, _sig).resolve_scale(color="independent")


@app.cell
def _(mo, pl, show_table):
    mo.vstack([
        mo.md(r"""
        ### 2.3 Random binnings ("layouts")

        Every training spectrum gets its **own, new** layout, so no layout is seen twice. Exact algorithm (`layouts.random_layout`);
        U(x, y) = uniform on [x, y], all draws independent. The last column gives the random numbers in the order they are drawn (needed only to reproduce
        our numbers from the seeds; see 2.7). The recipe is ours (plan, Sec. 5); its parts follow section 6.
        """),
        show_table(pl.DataFrame({
            "step": ["1. range", "2. bin size", "3. jitter", "4. merges", "5. dropped bins", "6. one gap"],
            "exactly what happens": [
                "with probability 1/2 the full range [λ_lo, λ_hi] = [0.5, 9.5] µm; otherwise span s ~ U(1.5, 9.0) µm, λ_lo ~ U(0.5, 9.5 − s), λ_hi = min(λ_lo + s, 9.5)",
                "resolving power R with ln R ~ U(ln R_min, ln R_max); n = max(1, ⌈R · ln(λ_hi/λ_lo)⌉) bins with edges e_k = λ_lo · (λ_hi/λ_lo)^(k/n), k = 0 … n "
                "(e_0 = λ_lo and e_n = λ_hi exactly). So Δλ/λ ≈ 1/R for every bin",
                "only if n ≥ 2: every inner edge e_k (k = 1 … n−1) moves by δ_k = u_k · w_k with u_k ~ U(−0.3, 0.3) and w_k = the width of the bin on its "
                "left or on its right (coin flip); a δ_k that would push e_k outside (λ_lo, λ_hi) is clipped to [−0.3 · left width, +0.3 · right width]; "
                "then the edges are sorted",
                "with probability 1/2 (if ≥ 2 bins): q ~ U(0, 0.3); each of the inner edges is removed with probability q, so the bins on both "
                "sides become one bin",
                "with probability 1/2 (if ≥ 2 bins): q ~ U(0, 0.3); each bin is removed with probability q (if all would go, one random bin "
                "is kept). Removed bins leave gaps",
                "with probability 0.3 (if ≥ 3 bins): start g uniform in {0, …, n−1}, length L = 1 + uniform integer in {0, …, max(1, ⌊n/3⌋) − 1}; "
                "bins g … min(n, g + L) − 1 are removed (skipped if no bin would be left)",
            ],
            "random numbers, in order": ["u ~ U(0,1) (full if < 1/2); if not full: s, then λ_lo", "ln R", "all n−1 values u_k, then n−1 coin flips",
                                         "u (merge if < 1/2); n−1 uniforms (edge removed if < q); then q", "u (drop if < 1/2); n uniforms; then q; "
                                         "(one integer if all dropped)", "u (gap if < 0.3); g; L − 1"],
            "R range": ["", "R_min = 1 (attempts 1, 2a) or 0.5 (2b, D1, D2); R_max = 100", "", "", "", ""],
        })),
    ])


@app.cell
def _(BLUE, GREY, LY, RUN_COLORS, TOY, alt, mo, np, pl):
    def layout_steps(seed, R):
        """Illustration only: the steps of layouts.random_layout on the full range, each optional step forced on (same formulas)."""
        rng = np.random.default_rng(seed)
        edges = LY.log_edges(TOY.LAM_MIN, TOY.LAM_MAX, R)
        out = [("1–2. log-spaced edges (R = %g)" % R, edges[:-1], edges[1:])]
        inner = edges[1:-1]
        left, right = inner - edges[:-2], edges[2:] - inner
        delta = rng.uniform(-0.3, 0.3, inner.size) * np.where(rng.random(inner.size) < 0.5, left, right)
        edges = np.concatenate([[edges[0]], np.sort(inner + delta), [edges[-1]]])
        lo, hi = edges[:-1], edges[1:]
        out.append(("3. jitter the edges", lo, hi))
        starts = np.concatenate([[True], rng.random(lo.size - 1) >= 0.25])
        idx = np.cumsum(starts) - 1
        lo = np.array([lo[idx == k][0] for k in range(idx[-1] + 1)])
        hi = np.array([hi[idx == k][-1] for k in range(idx[-1] + 1)])
        out.append(("4. merge neighbours", lo, hi))
        keep = rng.random(lo.size) >= 0.2
        lo, hi = lo[keep], hi[keep]
        out.append(("5. drop bins", lo, hi))
        g0 = lo.size // 3
        keep = np.ones(lo.size, bool)
        keep[g0:g0 + max(1, lo.size // 5)] = False
        out.append(("6. cut a gap", lo[keep], hi[keep]))
        return out

    def barcode(rows, title, height_per_row=26, color=BLUE):
        df = pl.DataFrame(rows)
        order = list(dict.fromkeys(df["row"].to_list()))
        return alt.Chart(df).mark_rect(color=color, stroke="white", strokeWidth=1.5).encode(
            x=alt.X("lo:Q", title="wavelength λ (µm)", scale=alt.Scale(domain=[0.5, 9.5])), x2="hi:Q",
            y=alt.Y("row:N", sort=order, title=None),
            tooltip=["row", alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f"), alt.Tooltip("Δλ/λ:Q", format=".3f")],
        ).properties(width=760, height=height_per_row * len(order), title=title)

    _rows = []
    for _name, _lo, _hi in layout_steps(seed=2, R=6):
        _rows += [{"row": _name, "lo": a, "hi": b, "Δλ/λ": (b - a) / (0.5 * (a + b))} for a, b in zip(_lo, _hi)]
    _steps = barcode(_rows, "one layout, step by step (each box is one bin)")
    _rng = np.random.default_rng(21)
    _rows = []
    for _i in range(14):
        _lo, _hi = LY.random_layout(_rng, r_range=(0.5, 100.0))
        _rows += [{"row": f"layout {_i + 1}: {_lo.size} bins", "lo": a, "hi": b, "Δλ/λ": (b - a) / (0.5 * (a + b))} for a, b in zip(_lo, _hi)]
    _many = barcode(_rows, "14 random training layouts (R in [0.5, 100], as in attempt 2b)", height_per_row=20, color=RUN_COLORS[0])
    mo.vstack([_steps, _many, mo.md(f"<span style='color:{GREY}'>Very fine layouts (R near 100, ~300 bins) look like a solid bar.</span>")])


@app.cell
def _(mo):
    mo.md(r"""
    ### 2.4 Six training examples

    Exactly what the network sees: bins (horizontal bar = bin, vertical bar = ±1σ). The grey line is the true spectrum, which the network does **not** see.
    """)


@app.cell
def _(BLUE, LY, TOY, alt, bins_df, curve_df, np, pl, simulate_one):
    _rng = np.random.default_rng(31)
    _charts = []
    for _i in range(6):
        _lo, _hi = LY.random_layout(_rng, r_range=(0.5, 100.0))
        _th = TOY.PRIOR_MEAN + TOY.PRIOR_SD * _rng.standard_normal(2)
        _m = float(np.exp(_rng.uniform(np.log(0.5), np.log(2.0))))
        _sp = simulate_one(_lo, _hi, _th, _m, seed=100 + _i)
        _c = pl.DataFrame(curve_df(_th, step=12))
        _b = pl.DataFrame(bins_df(_sp, "x"))
        _line = alt.Chart(_c).mark_line(color="#9aa0a6", strokeWidth=1).encode(x=alt.X("λ:Q", title="λ (µm)", scale=alt.Scale(domain=[0.5, 9.5])),
                                                                                y=alt.Y("depth:Q", title="depth", scale=alt.Scale(zero=False)))
        _h = alt.Chart(_b).mark_rule(color=BLUE, strokeWidth=2.5).encode(x="lo:Q", x2="hi:Q", y="y:Q",
                                                                         tooltip=[alt.Tooltip("y:Q", format=".3f"), alt.Tooltip("σ:Q", format=".3f")])
        _v = alt.Chart(_b).mark_rule(color=BLUE, strokeWidth=1).encode(x="centre:Q", y="y_lo:Q", y2="y_hi:Q")
        _charts.append((_line + _h + _v).properties(width=330, height=190,
                                                     title=f"{_lo.size} bins · r={_th[0]:.2f}, a={_th[1]:.2f} · m={_m:.2f}"))
    alt.vconcat(alt.hconcat(*_charts[:3]), alt.hconcat(*_charts[3:]))


@app.cell
def _(LY, TOY, np, toy):
    # statistics over many training examples (the 2b training distribution)
    _rng = np.random.default_rng(41)
    STAT_N = 5000
    _lays = [LY.random_layout(_rng, r_range=(0.5, 100.0)) for _ in range(STAT_N)]
    _LO, _HI, _M = LY.pad(_lays)
    _sim = TOY.simulate_np(toy, _LO, _HI, _M, _rng)
    _em, _ec = TOY.exact_posterior(_sim["fbar"], _sim["y"], _sim["sigma"], _M)
    stats = dict(
        n_bins=_M.sum(1),
        rel_width=((_HI - _LO) / (0.5 * (_HI + _LO)))[_M],
        sigma=_sim["sigma"][_M],
        sd_r=np.sqrt(_ec[:, 0, 0]), sd_a=np.sqrt(_ec[:, 1, 1]),
        corr=_ec[:, 0, 1] / np.sqrt(_ec[:, 0, 0] * _ec[:, 1, 1]),
        LO=_LO, HI=_HI, M=_M,
    )
    return STAT_N, stats


@app.cell
def _(BLUE, GREY, INK, ORANGE, STAT_N, TOY, alt, mo, np, pl, stats):
    def hist(values, title, xtitle, log=False, bins=40, color=BLUE, width=330, extra=None):
        v = np.log10(values) if log else np.asarray(values)
        counts, edges = np.histogram(v, bins=bins)
        if log:
            edges = 10 ** edges
        df = pl.DataFrame({"lo": edges[:-1], "hi": edges[1:], "count": counts})
        ch = alt.Chart(df).mark_rect(color=color, stroke="white", strokeWidth=1).encode(
            x=alt.X("lo:Q", title=xtitle, scale=alt.Scale(type="log" if log else "linear")), x2="hi:Q",
            y=alt.Y("count:Q", title="count"),
            tooltip=[alt.Tooltip("lo:Q", format=".3g"), alt.Tooltip("hi:Q", format=".3g"), "count"])
        if extra is not None:
            ch = ch + extra
        return ch.properties(width=width, height=200, title=title)

    _lam = np.linspace(0.5, 9.5, 400)
    _cov = [float(np.mean(np.any(stats["M"] & (stats["LO"] <= l) & (stats["HI"] >= l), axis=1))) for l in _lam]
    _cover = alt.Chart(pl.DataFrame({"λ": _lam, "fraction": _cov})).mark_line(color=BLUE, strokeWidth=2).encode(
        x=alt.X("λ:Q", title="wavelength λ (µm)"), y=alt.Y("fraction:Q", title="fraction of spectra", scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("λ:Q", format=".2f"), alt.Tooltip("fraction:Q", format=".2f")]).properties(
        width=330, height=200, title="how often each wavelength is covered by a bin")
    _prior_r = alt.Chart(pl.DataFrame({"x": [TOY.PRIOR_SD[0]]})).mark_rule(color=ORANGE, strokeDash=[4, 3], strokeWidth=2).encode(x="x:Q")
    _prior_a = alt.Chart(pl.DataFrame({"x": [TOY.PRIOR_SD[1]]})).mark_rule(color=ORANGE, strokeDash=[4, 3], strokeWidth=2).encode(x="x:Q")
    _row1 = alt.hconcat(*[
        hist(stats["n_bins"], "bins per spectrum", "number of bins", log=True),
        hist(stats["rel_width"], "bin width (all bins)", "Δλ/λ (≈ 1/R)", log=True),
        _cover])
    _row2 = alt.hconcat(*[
        hist(stats["sigma"], "noise per bin (all bins)", "σ", log=True),
        hist(stats["sd_r"], "exact posterior width of r (dashed: prior)", "posterior sd of r", log=True, color=INK, extra=_prior_r),
        hist(stats["sd_a"], "exact posterior width of a (dashed: prior)", "posterior sd of a", log=True, color=INK, extra=_prior_a)])
    _row3 = hist(stats["corr"], "exact posterior correlation of r and a", "correlation ρ(r, a)", color=INK)
    _q = lambda v: f"{np.quantile(v, 0.05):.3g} / {np.median(v):.3g} / {np.quantile(v, 0.95):.3g}"
    mo.vstack([
        mo.md(f"""
        ### 2.5 Statistics of the training data ({STAT_N:,} examples from the 2b distribution)

        5 % / median / 95 %: bins per spectrum {_q(stats['n_bins'])};
        posterior sd of r {_q(stats['sd_r'])}, of a {_q(stats['sd_a'])} (prior: 0.35, 0.45). Blue: the data; ink: the exact answer the network must learn.
        """),
        _row1, _row2, _row3,
        mo.md(f"<span style='color:{GREY}'>Most spectra pin θ down far better than the prior, but over a wide range (two decades in width), "
              "and r and a are usually strongly anti-correlated. The peak at a's prior width (0.45): spectra whose bins miss both bands "
              "say nothing about a.</span>"),
    ])


@app.cell
def _(mo, pl, show_table):
    mo.vstack([
        mo.md(r"""
        ### 2.6 The test sets (fixed seeds, never used in training)

        θ is drawn from the prior; noise and exposure are fresh. The network's answer is compared with the exact formula on every spectrum.
        """),
        show_table(pl.DataFrame({
            "set": ["A", "B fine", "B coarse", "C", "D", "E"],
            "what": ["2000 random layouts from the recipe of 2.3 with R in [1, 100]",
                     "1000 spectra on the fine layout of Fig. 1: 20 bins, edges 0.5, 1.0, 1.35, 1.6, 1.8, 1.95, 2.1, 2.25, 2.45, 2.75, 3.15, 3.6, "
                     "4.3, 5.0, 5.6, 6.1, 6.6, 7.1, 7.7, 8.5, 9.5 µm",
                     "1000 spectra on the coarse layout of Fig. 1: 4 bins, edges 0.5, 2.2, 4.0, 6.0, 9.5 µm",
                     "1000 random layouts from the recipe of 2.3 with R in [150, 300] (finer than in training)",
                     "1000 spectra on one bin [0.5, 9.5] µm",
                     "the spectra of A, bins 2k and 2k+1 merged where they touch: y' = width-weighted mean, σ' propagated (√Σ wᵢ² σᵢ²)"],
            "how it is drawn (NumPy default_rng)": ["seed 101: the 2000 layouts one after another, then all spectra at once (θ, m, noise; 2.7)",
                                                     "seed 102: simulate the 1000 spectra", "the same generator as B fine, continued",
                                                     "seed 103: 1000 layouts, then simulate", "seed 104: simulate", "no new random numbers"],
            "role": ["pass test (all 4 criteria)", "pass test (KL, width, correlation)", "pass test (KL, width, correlation)", "reported only",
                     "reported only", "reported only: merging must never make the posterior narrower"],
        })),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ### 2.7 Random numbers, to reproduce our exact numbers

    The formulas of 2.1–2.3 define the data; the seeds below only fix *which* random spectra we drew.
    NumPy `np.random.default_rng(seed)` (PCG64), one generator per stream:

    - **Training** (each run, run seed 0): seed 1000. Repeat: draw 50 × 128 layouts (2.3) one after another; sort them by number of bins
      (stable sort); cut into 50 batches of 128; pad each batch to a multiple of 32 bins (padded slots: dummy bin [0.5, 1.5] µm, masked out);
      shuffle the 50 batches (`permutation`); then, one per training step, take the **last** batch of the list and simulate its 128 spectra
      with the same generator: θ (128 × 2 normals), m (128 uniforms), noise (128 × padded length normals; padded slots get noise too, unused).
      Sorting by length only reduces padding; it does not change which spectra are drawn.
    - **Validation:** seed 2000: 512 layouts from the run's own recipe, padded and simulated once.
    - **Test sets:** seeds 101–104 (table in 2.6); set A always uses R in [1, 100], for every run.

    Check (8 Dec 2026): an independent NumPy re-implementation of 2.1–2.3 and of these streams reproduces the package's template, layouts,
    the first 60 training batches, the validation set and test set A (with the exact posteriors) bit for bit.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. The model

    A **Deep Sets** network: it treats a spectrum as a *set* of bins, so it accepts any number of bins in any order.
    Its output is a **Gaussian** for θ (a mean and a full 2×2 covariance). An **ensemble** of 5 such networks is trained and averaged.
    """)


@app.cell
def _(BLUE, DeepSetsGaussian, GREY, INK, ORANGE, SetConfig, jax, mo):
    # drawn from the model itself: layer widths and parameter counts are read from a freshly built member
    _m = DeepSetsGaussian(SetConfig(), key=jax.random.PRNGKey(0))

    def _layers(mlp):
        dims = [mlp.layers[0].weight.shape[1]] + [lin.weight.shape[0] for lin in mlp.layers]
        return dims, [lin.weight.size + lin.bias.size for lin in mlp.layers]

    _phi_dims, _phi_par = _layers(_m.phi)
    _rho_dims, _rho_par = _layers(_m.rho)
    _n_member = sum(_phi_par) + sum(_rho_par)
    _dmax = max(_phi_dims + _rho_dims)
    _CY, _HMAX, _Y0, _H = 252, 190, 70, 360   # centre line, bar height of the widest layer, top and height of the panels
    _svg = []

    def _text(x, y, s, size=12, weight="normal", color=INK, anchor="middle", italic=False):
        _svg.append(f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' font-weight='{weight}' fill='{color}' text-anchor='{anchor}'"
                    + (" font-style='italic'" if italic else "") + f">{s}</text>")

    def _arrow(x, label, length=58):
        _svg.append(f"<line x1='{x + 4}' y1='{_CY}' x2='{x + length - 6}' y2='{_CY}' stroke='{INK}' stroke-width='1.5' marker-end='url(#arr)'/>")
        _text(x + length / 2, _CY - 9, label, 11.5, color=INK)
        return x + length

    def _box(x, w, title, lines, data=False):
        """A fixed operation (dashed, no parameters) or the data (solid ink)."""
        y0, h = _Y0 + 40, _H - 80
        style = f"stroke='{INK}' stroke-width='1.5'" if data else f"stroke='{GREY}' stroke-width='1.5' stroke-dasharray='6 4'"
        _svg.append(f"<rect x='{x}' y='{y0}' width='{w}' height='{h}' rx='8' fill='white' {style}/>")
        _text(x + w / 2, y0 + 24, title, 13, "bold")
        for _k, _line in enumerate(lines):
            _text(x + w / 2, y0 + 54 + 19 * _k, _line, 12)
        if not data:
            _text(x + w / 2, y0 + h - 14, "0 parameters (fixed)", 11.5, color="#6b7177", italic=True)
        return x + w

    def _network(x, color, bg, name, sub, dims, par, copies=False):
        """A learned MLP: one bar per layer of neurons (height ∝ width), one band per linear layer W x + b."""
        gap, bw, pad = 100, 14, 34
        w = gap * (len(dims) - 1) + bw + 2 * pad
        if copies:  # the same φ runs on every bin: shadow copies behind the panel
            for _o in (16, 8):
                _svg.append(f"<rect x='{x + _o}' y='{_Y0 - _o}' width='{w}' height='{_H}' rx='10' fill='{bg}' stroke='{color}' stroke-width='1' opacity='0.6'/>")
            _text(x + w + 16, _Y0 - 22, "× n bins, same weights", 11.5, color=color, anchor="end", italic=True)
        _svg.append(f"<rect x='{x}' y='{_Y0}' width='{w}' height='{_H}' rx='10' fill='{bg}' stroke='{color}' stroke-width='2'/>")
        _text(x + w / 2, _Y0 + 22, name, 14, "bold", color)
        _text(x + w / 2, _Y0 + 40, sub, 11.5)
        xs = [x + pad + i * gap for i in range(len(dims))]
        hs = [max(5.0, _HMAX * d / _dmax) for d in dims]
        for i in range(len(dims) - 1):  # bands: one dense linear layer each
            x1, x2 = xs[i] + bw, xs[i + 1]
            _svg.append(f"<polygon points='{x1},{_CY - hs[i] / 2} {x2},{_CY - hs[i + 1] / 2} {x2},{_CY + hs[i + 1] / 2} {x1},{_CY + hs[i] / 2}' "
                        f"fill='{color}' fill-opacity='0.16'/>")
            _text((x1 + x2) / 2, _CY + 4, f"{par[i]:,}", 11, "bold")
        for i, (d, hh) in enumerate(zip(dims, hs)):  # bars: the layers of neurons
            _svg.append(f"<rect x='{xs[i]}' y='{_CY - hh / 2}' width='{bw}' height='{hh}' rx='2' fill='{color}'/>")
            _text(xs[i] + bw / 2, _CY - hh / 2 - 7, str(d), 12, "bold")
            _text(xs[i] + bw / 2, _CY + hh / 2 + 16, "in" if i == 0 else ("out" if i == len(dims) - 1 else "GELU"), 10.5, color="#6b7177")
        _text(x + w / 2, _Y0 + _H - 32, f"{sum(par):,} learned parameters", 13, "bold", color)
        _text(x + w / 2, _Y0 + _H - 14, "number in a band = weights + biases of that linear layer", 10.5, color="#6b7177")
        return x + w

    _x = 10
    _x_start = _x
    _x = _box(_x, 132, "spectrum", ["n bins, any n,", "in any order;", "each bin:", "(lo, hi, y, σ)"], data=True)
    _x = _arrow(_x, "n × 4")
    _x_member = _x
    _x = _box(_x, 150, "token per bin", ["position (1)", "relative width (1)", "depth y (1)", "error bar ln σ (1)", "sin / cos of position (20)"])
    _x = _arrow(_x, "n × 24")
    _x = _network(_x, BLUE, "#eef5fd", "φ: neural network", "applied to each bin on its own", _phi_dims, _phi_par, copies=True)
    _x = _arrow(_x + 16, "n × 64")
    _x = _box(_x, 150, "pool over bins", ["s = Σᵢ mᵢ cᵢ", "(mask m: padding → 0)", "h = sign(s) · ln(1 + |s|)", "n × 64 → 64", "order and n drop out"])
    _x = _arrow(_x, "64")
    _x = _network(_x, ORANGE, "#fef3ec", "ρ: neural network", "once per spectrum", _rho_dims, _rho_par)
    _x = _arrow(_x, "5")
    _x = _box(_x, 178, "Gaussian for θ", ["mean μ = (o₁, o₂)", "L₁₁ = softplus(o₃) + 0.001", "L₂₁ = o₄", "L₂₂ = softplus(o₅) + 0.001", "covariance Σ = L Lᵀ"])
    _W = _x + 10
    # bracket: one member of the ensemble
    _yb = _Y0 + _H + 22
    _svg.append(f"<path d='M{_x_member},{_yb - 8} V{_yb} H{_x} V{_yb - 8}' fill='none' stroke='{INK}' stroke-width='1.2'/>")
    _text((_x_member + _x) / 2, _yb + 20, f"one member of the ensemble: {_n_member:,} learned parameters (φ {sum(_phi_par):,} + ρ {sum(_rho_par):,})", 13, "bold")
    _text((_x_member + _x) / 2, _yb + 40, f"the ensemble: 5 members (own random start weights, same batches); their 5 Gaussians are merged into one; "
          f"{5 * _n_member:,} parameters in total", 12)
    # legend
    _svg.append(f"<rect x='{_x_start}' y='8' width='26' height='14' rx='3' fill='{BLUE}'/><rect x='{_x_start + 28}' y='8' width='26' height='14' rx='3' fill='{ORANGE}'/>")
    _text(_x_start + 62, 20, "learned (neural network; trained). Blue: runs per bin; orange: runs once per spectrum", 12, anchor="start")
    _svg.append(f"<rect x='{_x_start + 600}' y='8' width='40' height='14' rx='3' fill='white' stroke='{GREY}' stroke-width='1.5' stroke-dasharray='6 4'/>")
    _text(_x_start + 648, 20, "fixed operation (formula, nothing learned)", 12, anchor="start")
    _Hsvg = _yb + 52
    _diagram = (f"<div style='overflow-x:auto'><svg viewBox='0 0 {_W} {_Hsvg}' width='100%' style='max-width:{_W}px;min-width:1100px;font-family:sans-serif'>"
                f"<defs><marker id='arr' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'>"
                f"<path d='M0,0 L10,5 L0,10 z' fill='{INK}'/></marker></defs>{''.join(_svg)}</svg></div>")
    mo.vstack([
        mo.md("### 3.1 Overview (one member of the ensemble)"),
        mo.Html(_diagram),
        mo.md("""
        - **Filled panels = the two neural networks**, the only parts with trainable weights. Each bar is a layer of neurons (its height ∝ the number,
          printed above it); each shaded band between two bars is one dense linear layer W x + b, with its number of weights + biases.
        - **Dashed boxes = fixed operations** (formulas; nothing in them is learned): the token features (3.2), the pooling, and the read-out of the Gaussian.
        - **Blue part (per bin):** the same small network φ looks at each bin on its own (the shadow copies: one per bin, all with the same weights).
        - **Orange part (whole spectrum):** the codes are **added up**; the sum does not depend on the order or the number of bins. ρ turns it into the answer.
        - Activation: GELU after every hidden layer; no activation after the last layer of φ and ρ.
        - Why a sum: in this toy the exact posterior depends on the data only through five sums over bins (Σw, Σw f̄, Σw f̄², Σw y, Σw f̄ y with w = 1/σ²),
          so a summed encoder *can* represent it exactly. Passing is necessary, not sufficient for real spectra.
        """),
    ])


@app.cell
def _(SetConfig, jnp, mo, np, pl, show_table, spec_fine, tokens):
    _cfg = SetConfig()
    _i = 6  # bin 7 of the fine layout of section 1 (on the flank of band 1)
    _lo, _hi, _y, _s = (float(spec_fine[k][_i]) for k in ("lo", "hi", "y", "sigma"))
    _lam, _w = 0.5 * (_lo + _hi), _hi - _lo
    _u = np.log(_lam / 0.5) / np.log(19.0)
    _t = np.asarray(tokens(jnp.asarray([_lo]), jnp.asarray([_hi]), jnp.asarray([_y]), jnp.asarray([_s]), _cfg.n_freq))[0]
    _steps = pl.DataFrame({
        "step": ["raw input of one bin", "bin centre and width", "position u", "feature 1: position", "feature 2: relative width",
                 "feature 3: depth", "feature 4: error bar", "features 5–14", "features 15–24"],
        "formula (fixed, nothing learned)": ["(lo, hi, y, σ)", "λ = (lo + hi) / 2,  Δλ = hi − lo", "u = ln(λ / 0.5 µm) / ln 19   (0 … 1 over 0.5–9.5 µm)",
                                             "2u − 1", "(ln(Δλ/λ) + 3) / 2", "(y − 1.5) / 0.5", "ln(σ / 0.075)",
                                             "sin(2π k u),  k = 1, 2, 4, …, 512", "cos(2π k u),  k = 1, 2, 4, …, 512"],
        "value for bin 7 of the fine spectrum": [f"({_lo:.2f}, {_hi:.2f}, {_y:.3f}, {_s:.3f})", f"λ = {_lam:.3f} µm,  Δλ = {_w:.3f} µm", f"{_u:.4f}",
                                                 f"{_t[0]:+.3f}", f"{_t[1]:+.3f}", f"{_t[2]:+.3f}", f"{_t[3]:+.3f}",
                                                 ", ".join(f"{v:+.2f}" for v in _t[4:14]), ", ".join(f"{v:+.2f}" for v in _t[14:24])],
        "why": ["what the instrument gives", "", "log scale: bins of constant R have constant width in u", "where the bin is (−1 … +1)",
                "how wide the bin is (≈ −ln R; R = 100 → −0.8, R = 1 → +1.5)", "the measurement (prior range of depths ≈ 0.5–3)",
                "how much to trust it (0 at the reference noise)", "fine position: lets φ tell nearby wavelengths apart",
                "(sin and cos together fix the phase)"],
    })
    mo.vstack([
        mo.md(r"""
        ### 3.2 Step 1: from a bin to its token (fixed formulas, no learned embedding)

        Each bin arrives as **4 raw numbers (lo, hi, y, σ)**. Fixed formulas, with **no trainable parameters**, turn them into a
        **token** of 24 numbers. There is no lookup-table embedding as for words in a language model: the inputs are numbers already.
        The learned "embedding" is the **first layer of φ**, a linear map 24 → 128 (W t + b, then GELU), the counterpart of the patch
        embedding of a Vision Transformer. The fixed scalings put every feature roughly into [−2, 2], so that no feature dominates that layer.
        Worked example, one bin:
        """),
        show_table(_steps),
        mo.md(r"""
        **Why the sin / cos features.** An MLP fed only the scalar position learns fine wiggles of a function of it slowly ("spectral bias",
        Tancik et al. 2020); sin / cos of growing frequency make them easy. One period of sin(2π k u) spans Δ ln λ = ln 19 / k. The lines
        of f (period 0.11 µm) have Δ ln λ = 0.11 / λ = 0.22 at 0.5 µm down to 0.012 at 9.5 µm, i.e. k ≈ 13 … 250: inside the range 1 … 512.
        The network is **never given f or f̄**: it has to learn the bin average f̄(λ, Δλ) from the training data, through φ.
        """),
    ])


@app.cell
def _(BLUE, LIGHT, ORANGE, SetConfig, alt, jnp, np, pl, spec_fine, tokens):
    _cfg = SetConfig()
    tok_fine = np.asarray(tokens(jnp.asarray(spec_fine["lo"]), jnp.asarray(spec_fine["hi"]), jnp.asarray(spec_fine["y"]),
                                 jnp.asarray(spec_fine["sigma"]), _cfg.n_freq))
    _names = ["position", "width", "depth y", "error σ"] + [f"sin k={2**k}" for k in range(10)] + [f"cos k={2**k}" for k in range(10)]
    _df = pl.DataFrame([{"bin": i + 1, "feature": _names[j], "value": float(tok_fine[i, j])} for i in range(tok_fine.shape[0])
                        for j in range(tok_fine.shape[1])])
    _heat = alt.Chart(_df).mark_rect(stroke="white", strokeWidth=0.5).encode(
        x=alt.X("feature:N", sort=_names, title=None, axis=alt.Axis(labelAngle=-50)), y=alt.Y("bin:O", title="bin (fine layout of Fig. 1)"),
        color=alt.Color("value:Q", scale=alt.Scale(domain=[-2, 0, 2], range=[BLUE, LIGHT, ORANGE], clamp=True), title="value"),
        tooltip=["bin", "feature", alt.Tooltip("value:Q", format=".3f")]).properties(width=620, height=330,
                                                                                    title="the 20 tokens of the fine spectrum of section 1")
    _u = np.linspace(0, 1, 600)
    _lam = 0.5 * 19 ** _u
    _pe = pl.concat([pl.DataFrame({"λ": _lam, "value": np.sin(2 * np.pi * k * _u), "feature": f"sin, k = {k}"}) for k in (1, 4, 32)])
    _pec = alt.Chart(_pe).mark_line(strokeWidth=1.5).encode(
        x=alt.X("λ:Q", title="wavelength λ (µm, log scale)", scale=alt.Scale(type="log", domain=[0.5, 9.5])), y=alt.Y("value:Q", title=None),
        color=alt.Color("feature:N", scale=alt.Scale(range=[BLUE, ORANGE, "#1f2a44"]), legend=alt.Legend(orient="top", title=None))).properties(
        width=330, height=200, title="three of the 20 encoding features")
    alt.hconcat(_heat, _pec).resolve_scale(color="independent")
    return (tok_fine,)


@app.cell
def _(
    BLUE,
    LY,
    ORANGE,
    TOY,
    alt,
    jax,
    jnp,
    load_run,
    member,
    mo,
    np,
    pl,
    show_table,
    toy,
):
    _m0 = member(load_run("attempt 2b")[0], 0)

    def _mlp_rows(mlp, part):
        out = []
        for _j, _lin in enumerate(mlp.layers):
            _last = _j == len(mlp.layers) - 1
            _n_out, _n_in = _lin.weight.shape
            out.append({"part": part, "operation": f"linear layer {_j + 1}: W x + b" + ("  (no activation)" if _last else ", then GELU"),
                        "shape": f"{_n_in} → {_n_out}", "parameters": f"{_n_in * _n_out + _n_out:,}"})
        return out

    _rows = ([{"part": "token", "operation": "fixed formulas of 3.2, for every bin i", "shape": "4 → 24", "parameters": "0"}]
             + _mlp_rows(_m0.phi, "φ (same weights for every bin)")
             + [{"part": "pool", "operation": "s = Σᵢ mᵢ cᵢ  (mᵢ = 1 for a real bin, 0 for a padding slot)", "shape": "n × 64 → 64", "parameters": "0"},
                {"part": "pool", "operation": "h = sign(s) · ln(1 + |s|), elementwise", "shape": "64 → 64", "parameters": "0"}]
             + _mlp_rows(_m0.rho, "ρ")
             + [{"part": "output", "operation": "μ = (o₁, o₂);  L₁₁ = softplus(o₃) + 0.001,  L₂₁ = o₄,  L₂₂ = softplus(o₅) + 0.001;  Σ = L Lᵀ",
                 "shape": "5 → mean (2), covariance (2×2)", "parameters": "0"},
                {"part": "output", "operation": "back to θ units: mean = (1, 1) + (0.35, 0.45) · μ,  cov = D Σ D with D = diag(0.35, 0.45)",
                 "shape": "", "parameters": "0"}])
    _tot = sum(int(r["parameters"].replace(",", "")) for r in _rows)
    _rows.append({"part": "total", "operation": "one member", "shape": "", "parameters": f"{_tot:,}"})

    # what the pooling does: the sum grows with the number of bins, the compressed vector much less
    _rng = np.random.default_rng(7)
    _LO, _HI, _M = LY.pad([LY.random_layout(_rng, r_range=(0.5, 100.0)) for _ in range(300)])
    _sim = TOY.simulate_np(toy, _LO, _HI, _M, _rng)
    _h = np.asarray(jax.vmap(_m0.summary)(*(jnp.asarray(a) for a in (_LO, _HI, _sim["y"], _sim["sigma"], _M))))
    _s = np.sign(_h) * np.expm1(np.abs(_h))
    _n = _M.sum(1)
    _pdf = pl.concat([pl.DataFrame({"bins": _n, "mean |value|": np.abs(_s).mean(1), "vector": "sum s"}),
                      pl.DataFrame({"bins": _n, "mean |value|": np.abs(_h).mean(1), "vector": "h = sign(s) ln(1 + |s|)"})])
    _pool = alt.Chart(_pdf).mark_circle(size=22, opacity=0.7).encode(
        x=alt.X("bins:Q", title="number of bins in the spectrum", scale=alt.Scale(type="log")),
        y=alt.Y("mean |value|:Q", title="mean |component| (64 components)", scale=alt.Scale(type="log")),
        color=alt.Color("vector:N", scale=alt.Scale(domain=["sum s", "h = sign(s) ln(1 + |s|)"], range=[ORANGE, BLUE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["vector", "bins", alt.Tooltip("mean |value|:Q", format=".2f")]).properties(
        width=420, height=240, title="pooling, 300 random spectra (attempt 2b, member 1)")
    mo.vstack([
        mo.md(r"""
        ### 3.3 Layer by layer

        For one spectrum with bins i = 1 … n (one member; the numbers in the table are read from the trained network):

        $$t_i = \mathrm{token}(lo_i, hi_i, y_i, \sigma_i),\qquad c_i = \phi(t_i),\qquad s = \sum_i m_i\, c_i,\qquad
        h = \mathrm{sign}(s)\,\ln(1+|s|),\qquad o = \rho(h)\ \to\ (\mu, L)$$
        """),
        show_table(pl.DataFrame(_rows)),
        mo.md(r"""
        - **GELU**(x) = x · Φ(x), Φ = standard normal CDF (a smooth ReLU).
        - **Padding:** a training batch pads all spectra to the same length; the mask mᵢ removes the padding slots *before* the sum,
          so they have no effect (checked in 3.6).
        - **Why the log after the sum:** spectra have 1 to ≈ 300 bins, so the sum grows ≈ 30-fold (orange, in the chart below). The fixed map
          sign · ln(1 + |·|) keeps ρ's input in a narrow range (blue: ≈ 3-fold) and keeps sign and order. Nothing in it is learned.
        - **Why L and not Σ:** any L with a positive diagonal gives a valid covariance Σ = L Lᵀ; the loss needs only L (4.1).
        - **Start values:** every weight and bias uniform in ±1/√(inputs of the layer) (Equinox default), each member from its own random key
          (split from seed 0). float32 throughout.
        """),
        _pool,
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ### 3.4 Steps 2–4, with the trained network (attempt 2b, member 1) on the fine spectrum of section 1
    """)


@app.cell
def _(
    BLUE,
    INK,
    LIGHT,
    ORANGE,
    alt,
    ellipse,
    ellipse_chart,
    jax,
    jnp,
    load_run,
    member,
    mo,
    np,
    pl,
    show_table,
    spec_fine,
    to_theta_units,
    tok_fine,
):
    _models = load_run("attempt 2b")[0]
    _m0 = member(_models, 0)
    _t = jnp.asarray(tok_fine)
    codes = np.asarray(jax.vmap(_m0.phi)(_t))          # [n bins, 64]
    _s = codes.sum(0)
    _h = np.sign(_s) * np.log1p(np.abs(_s))
    _out = np.asarray(_m0.rho(jnp.asarray(_h)))         # 5 numbers
    _mu, _L = _m0(*(jnp.asarray(spec_fine[k]) for k in ("lo", "hi", "y", "sigma")), jnp.ones(spec_fine["lo"].size, bool))
    _mean, _cov = to_theta_units(np.asarray(_mu, float), np.asarray(_L, float))
    _cdf = pl.DataFrame([{"bin": i + 1, "code unit": j + 1, "value": float(codes[i, j])} for i in range(codes.shape[0]) for j in range(codes.shape[1])])
    _lim = float(np.quantile(np.abs(codes), 0.98))
    _heat = alt.Chart(_cdf).mark_rect().encode(
        x=alt.X("code unit:O", title="code unit (1 … 64)", axis=alt.Axis(labels=False, ticks=False)), y=alt.Y("bin:O"),
        color=alt.Color("value:Q", scale=alt.Scale(domain=[-_lim, 0, _lim], range=[BLUE, LIGHT, ORANGE], clamp=True), title="value"),
        tooltip=["bin", "code unit", alt.Tooltip("value:Q", format=".3f")]).properties(width=560, height=300, title="step 2: φ gives every bin a code")
    _sdf = pl.DataFrame({"code unit": np.arange(1, 65), "sum": _s, "after sign·log(1+|x|)": _h})
    _bars = alt.Chart(_sdf).mark_bar(color=ORANGE, cornerRadiusEnd=2).encode(
        x=alt.X("code unit:O", axis=alt.Axis(labels=False, ticks=False)), y=alt.Y("after sign·log(1+|x|):Q"),
        tooltip=["code unit", alt.Tooltip("sum:Q", format=".3f"), alt.Tooltip("after sign·log(1+|x|):Q", format=".3f")]).properties(
        width=560, height=150, title="step 3: add the 20 codes, then compress: one vector of 64 numbers for the whole spectrum")
    _tab = pl.DataFrame({
        "ρ output": ["1", "2", "3", "4", "5"],
        "raw value": [f"{v:+.3f}" for v in _out],
        "becomes": ["mean of r (standardized)", "mean of a (standardized)", "L₁₁ = softplus(·) + 0.001", "L₂₁ (as is)", "L₂₂ = softplus(·) + 0.001"],
    })
    _rows = []
    for _who, _mm, _cc in [("exact", spec_fine["exact_mean"], spec_fine["exact_cov"]), ("network, member 1", _mean, _cov)]:
        for _ns in (1, 2):
            _x, _y = ellipse(_mm, _cc, _ns)
            _rows += [{"who": _who, "curve": f"{_who} {(68, 95)[_ns - 1]} %", "r": a, "a": b, "o": i} for i, (a, b) in enumerate(zip(_x, _y))]
    _ell = ellipse_chart(_rows, ["exact", "network, member 1"], [INK, BLUE], [[1, 0], [6, 3]], "step 4: the answer", truth=spec_fine["theta"])
    mo.vstack([
        _heat, _bars,
        mo.md(r"""
        **Step 4: ρ gives 5 numbers.** They are read as a mean μ and a lower-triangular matrix L (diagonal kept positive), in
        *standardized* units z = (θ − prior mean) / prior sd. The covariance is Σ = L Lᵀ (always valid). Converting back:
        θ = (1, 1) + (0.35, 0.45) · z.
        """),
        show_table(_tab),
        _ell,
    ])


@app.cell
def _(
    BLUE,
    GREY,
    INK,
    alt,
    ellipse,
    ellipse_chart,
    mo,
    network_posterior,
    spec_coarse,
    spec_fine,
):
    _charts = []
    for _lab, _sp in [("fine binning", spec_fine), ("coarse binning", spec_coarse)]:
        _mm, _cc, _mixm, _mixc = network_posterior("attempt 2b", _sp)
        _rows = []
        for _k in range(_mm.shape[0]):
            _x, _y = ellipse(_mm[_k], _cc[_k], 1)
            _rows += [{"who": "5 members (68 %)", "curve": f"member {_k + 1}", "r": a, "a": b, "o": i} for i, (a, b) in enumerate(zip(_x, _y))]
        for _who, _m, _c in [("exact", _sp["exact_mean"], _sp["exact_cov"]), ("ensemble (mixture)", _mixm, _mixc)]:
            for _ns in (1, 2):
                _x, _y = ellipse(_m, _c, _ns)
                _rows += [{"who": _who, "curve": f"{_who} {(68, 95)[_ns - 1]} %", "r": a, "a": b, "o": i} for i, (a, b) in enumerate(zip(_x, _y))]
        _charts.append(ellipse_chart(_rows, ["exact", "ensemble (mixture)", "5 members (68 %)"], [INK, BLUE, GREY], [[1, 0], [6, 3], [2, 2]],
                                     _lab, truth=_sp["theta"]))
    mo.vstack([
        mo.md(r"""
        ### 3.5 The ensemble: 5 members, one answer

        5 copies of the network, trained together on the same data from different random starting weights. Their 5 Gaussians are combined into one
        (same mean and covariance as the equal mixture): mean = average of the means; covariance = average covariance + spread of the means.
        """),
        alt.hconcat(*_charts).resolve_scale(shape="independent"),
    ])


@app.cell
def _(
    DeepSetsGaussian,
    LY,
    SetConfig,
    eqx,
    jax,
    jnp,
    load_run,
    member,
    mo,
    np,
    pl,
    show_table,
    spec_fine,
):
    def _count(cfg):
        m = DeepSetsGaussian(cfg, key=jax.random.PRNGKey(0))
        n = lambda t: sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_array)))
        return n(m.phi), n(m.rho)
    _std, _wide = _count(SetConfig()), _count(SetConfig(phi_width=256, code_dim=128))
    _ptab = pl.DataFrame({
        "": ["φ (per bin)", "ρ (whole spectrum)", "one member", "ensemble of 5"],
        "standard (attempts 1, 2a, 2b, D1)": [f"{_std[0]:,}", f"{_std[1]:,}", f"{sum(_std):,}", f"{5 * sum(_std):,}"],
        "wide (D2: φ 256 wide, code 128)": [f"{_wide[0]:,}", f"{_wide[1]:,}", f"{sum(_wide):,}", f"{5 * sum(_wide):,}"],
    })
    # checks: shuffled bins and zero padding give the same answer
    _m0 = member(load_run("attempt 2b")[0], 0)
    _args = [jnp.asarray(spec_fine[k]) for k in ("lo", "hi", "y", "sigma")]
    _n = spec_fine["lo"].size
    _mu, _L = _m0(*_args, jnp.ones(_n, bool))
    _perm = np.random.default_rng(0).permutation(_n)
    _mu2, _L2 = _m0(*(a[_perm] for a in _args), jnp.ones(_n, bool))
    _LO, _HI, _M = LY.pad([(spec_fine["lo"], spec_fine["hi"])], n_pad=64)
    _Y, _S = np.zeros_like(_LO), np.ones_like(_LO)
    _Y[0, :_n], _S[0, :_n] = spec_fine["y"], spec_fine["sigma"]
    _mu3, _L3 = _m0(jnp.asarray(_LO[0]), jnp.asarray(_HI[0]), jnp.asarray(_Y[0]), jnp.asarray(_S[0]), jnp.asarray(_M[0]))
    _d_perm = float(max(np.abs(_mu - _mu2).max(), np.abs(_L - _L2).max()))
    _d_pad = float(max(np.abs(_mu - _mu3).max(), np.abs(_L - _L3).max()))
    mo.vstack([
        mo.md("### 3.6 Size, and two checks"),
        show_table(_ptab),
        mo.md(f"""
        - **Order does not matter:** the 20 bins in random order change the output by at most {_d_perm:.1e} (float32 rounding).
        - **Padding does not matter:** padded to 64 slots with a mask (as in training batches), the output changes by at most {_d_pad:.1e}.
        """),
    ])


@app.cell
def _(RUNS, mo):
    run_pick = mo.ui.dropdown(options=list(RUNS), value="attempt 2b", label="trained network")
    layout_pick = mo.ui.dropdown(options=["random", "Fig. 1 fine (20 bins)", "Fig. 1 coarse (4 bins)", "one bin"], value="random", label="binning")
    R_pick = mo.ui.slider(steps=[0.5, 1, 2, 3, 5, 10, 20, 30, 50, 100], value=10, label="R (random binning)")
    seed_pick = mo.ui.number(start=0, stop=100_000, value=3, label="seed (layout and noise)")
    m_pick = mo.ui.slider(0.5, 2.0, step=0.1, value=1.0, label="exposure m")
    r_pick = mo.ui.slider(0.0, 2.0, step=0.05, value=1.0, label="true r")
    a_pick = mo.ui.slider(0.0, 2.2, step=0.05, value=1.0, label="true a")
    mo.vstack([
        mo.md("### 3.7 Try it: any binning, any θ, any trained run (in the live notebook)"),
        mo.hstack([run_pick, layout_pick, R_pick, seed_pick], justify="start"),
        mo.hstack([m_pick, r_pick, a_pick], justify="start"),
    ])
    return R_pick, a_pick, layout_pick, m_pick, r_pick, run_pick, seed_pick


@app.cell
def _(
    BLUE,
    GREY,
    INK,
    LY,
    R_pick,
    TOY,
    a_pick,
    alt,
    bins_df,
    curve_df,
    ellipse,
    ellipse_chart,
    kl_gauss,
    layout_pick,
    m_pick,
    mo,
    network_posterior,
    np,
    r_pick,
    run_pick,
    sd_corr,
    seed_pick,
    simulate_one,
    spectrum_chart,
):
    _rng = np.random.default_rng(int(seed_pick.value))
    if layout_pick.value == "random":
        _lo, _hi = LY.random_layout(_rng, r_range=(float(R_pick.value), float(R_pick.value)))
    elif layout_pick.value.startswith("Fig. 1 fine"):
        _lo, _hi = LY.from_edges(LY.FIG1_FINE)
    elif layout_pick.value.startswith("Fig. 1 coarse"):
        _lo, _hi = LY.from_edges(LY.FIG1_COARSE)
    else:
        _lo, _hi = np.array([TOY.LAM_MIN]), np.array([TOY.LAM_MAX])
    _th = np.array([r_pick.value, a_pick.value])
    _sp = simulate_one(_lo, _hi, _th, m_pick.value, seed=int(seed_pick.value) + 7)
    _mm, _cc, _mixm, _mixc = network_posterior(run_pick.value, _sp)
    _rows = []
    for _k in range(_mm.shape[0]):
        _x, _y = ellipse(_mm[_k], _cc[_k], 1)
        _rows += [{"who": "members (68 %)", "curve": f"member {_k + 1}", "r": a, "a": b, "o": i} for i, (a, b) in enumerate(zip(_x, _y))]
    for _who, _m, _c in [("exact", _sp["exact_mean"], _sp["exact_cov"]), ("network", _mixm, _mixc)]:
        for _ns in (1, 2):
            _x, _y = ellipse(_m, _c, _ns)
            _rows += [{"who": _who, "curve": f"{_who} {(68, 95)[_ns - 1]} %", "r": a, "a": b, "o": i} for i, (a, b) in enumerate(zip(_x, _y))]
    _kl = float(kl_gauss(_sp["exact_mean"][None], _sp["exact_cov"][None], _mixm[None], _mixc[None])[0])
    _sde, _rhoe = sd_corr(_sp["exact_cov"][None])
    _sdn, _rhon = sd_corr(_mixc[None])
    mo.vstack([
        alt.hconcat(spectrum_chart(curve_df(_th), bins_df(_sp, f"{_lo.size} bins"), [BLUE], "the spectrum the network sees"),
                   ellipse_chart(_rows, ["exact", "network", "members (68 %)"], [INK, BLUE, GREY], [[1, 0], [6, 3], [2, 2]],
                                 run_pick.value, truth=_th)).resolve_scale(color="independent", shape="independent"),
        mo.md(f"KL(exact ‖ network) = **{_kl:.3f}** nats · width network/exact: r **{_sdn[0, 0] / _sde[0, 0]:.3f}**, "
              f"a **{_sdn[0, 1] / _sde[0, 1]:.3f}** · correlation exact {_rhoe[0]:+.3f}, network {_rhon[0]:+.3f}"),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Training

    ### 4.1 One training step

    1. Draw **128 new spectra** (new layout, new θ from the prior, new noise and exposure for each). Nothing is ever reused.
    2. All 5 members predict a Gaussian for each spectrum.
    3. Loss of each member = its average negative log-likelihood (NLL) of the true θ, below; total loss = the sum over the 5 members.
    4. One AdamW update of all members (they do not interact; they only share the batch).

    **The loss** for one spectrum, in standardized units z = (θ − prior mean) / prior sd, without the constant:

    $$\text{NLL} = \tfrac12\,\big\lVert L^{-1}(z-\mu)\big\rVert^2 + \log L_{11} + \log L_{22}$$

    Minimizing its average over many spectra makes μ the posterior mean and L Lᵀ the posterior covariance, so no "true posterior" is needed in
    training: only θ, which we drew ourselves.
    """)


@app.cell
def _(mo, pl, show_table):
    mo.vstack([
        mo.md("### 4.2 All training settings"),
        show_table(pl.DataFrame({
            "setting": ["batch", "data", "batching", "ensemble", "loss", "optimizer", "weight decay", "learning rate", "gradient clipping",
                        "precision", "steps", "validation", "model selection", "seed", "code"],
            "value": [
                "128 spectra per step",
                "simulated fresh every step; examples seen = steps × 128 (e.g. 90k steps → 11.5 million spectra)",
                "layouts for 50 batches drawn at once, sorted by number of bins, cut into batches (similar lengths), padded to a multiple of 32 with a mask; batch order shuffled",
                "5 members, different random initial weights, the same batches",
                "Gaussian NLL in standardized units, mean over the batch, summed over members",
                "AdamW (β₁ = 0.9, β₂ = 0.999, ε = 1e-8: optax defaults)",
                "1e-4 (applied to all weights and biases)",
                "linear warm-up 0 → 1e-3 over 500 steps, then cosine decay to 1e-5 at the last step",
                "none",
                "float32 (the exact reference in float64)",
                "30k (attempt 1), 90k (2a, 2b, D2), 270k (D1)",
                "512 fixed spectra (seed 2000) from the run's own training recipe, every 2k–10k steps: median KL to the exact posterior",
                "none: the weights after the last step are used (no early stopping)",
                "0 for every run (members: 5 keys split from it; data: seed 1000)",
                "`source_jax/binning/train0a.py`, `model.py`",
            ],
        })),
    ])


@app.cell
def _(BLUE, ORANGE, YELLOW, alt, mo, np, optax, pl):
    _rows = []
    for _steps, _lab in [(30000, "30k steps (attempt 1)"), (90000, "90k steps (2a, 2b, D2)"), (270000, "270k steps (D1)")]:
        _sched = optax.join_schedules([optax.linear_schedule(0.0, 1e-3, 500), optax.cosine_decay_schedule(1e-3, _steps - 500, alpha=1e-2)], [500])
        _s = np.unique(np.concatenate([np.linspace(1, 2000, 200), np.linspace(1, _steps, 600)]).astype(int))
        _rows.append(pl.DataFrame({"step": _s, "learning rate": [float(_sched(int(x))) for x in _s], "schedule": _lab}))
    _df = pl.concat(_rows)
    _col = alt.Color("schedule:N", scale=alt.Scale(domain=["30k steps (attempt 1)", "90k steps (2a, 2b, D2)", "270k steps (D1)"], range=[BLUE, ORANGE, YELLOW]),
                     legend=alt.Legend(orient="top", title=None))
    _full = alt.Chart(_df.filter(pl.col("step") >= 500)).mark_line(strokeWidth=2).encode(
        x=alt.X("step:Q", title="training step"), y=alt.Y("learning rate:Q", scale=alt.Scale(type="log", domain=[1e-5, 2e-3])), color=_col,
        tooltip=["schedule", "step", alt.Tooltip("learning rate:Q", format=".2e")]).properties(width=480, height=230, title="learning rate (after the warm-up)")
    _warm = alt.Chart(_df.filter(pl.col("step") <= 2000)).mark_line(strokeWidth=2).encode(
        x=alt.X("step:Q", title="training step (first 2000)"), y=alt.Y("learning rate:Q", title="learning rate"), color=_col).properties(
        width=260, height=230, title="zoom: the 500-step warm-up")
    mo.vstack([mo.md("### 4.3 Learning-rate schedules"), alt.hconcat(_full, _warm)])


@app.cell
def _(RUNS, RUN_DIR, json, mo, pl, show_table):
    _what = {"attempt 1": "first try", "attempt 2a": "3× longer", "attempt 2b": "3× longer + wider bins in training",
             "D1: 3× longer": "diagnostic: 2b, 3× longer again", "D2: 2× wider": "diagnostic: 2b with a 2× wider network"}
    _rows = []
    for _name, _d in RUNS.items():
        _meta = json.loads((RUN_DIR / _d / "meta.json").read_text())
        _t, _s = _meta["train_config"], _meta["set_config"]
        _rows.append({"run": _name, "change": _what[_name], "steps": f"{_t['steps'] // 1000}k",
                      "spectra seen": f"{_t['steps'] * _t['batch_size'] / 1e6:.1f} M", "R range": f"{_t['r_min']:g}–{_t['r_max']:g}",
                      "φ width / code": f"{_s['phi_width']} / {_s['code_dim']}", "device": _meta["backend"].upper(),
                      "time": f"{_meta['train_time_s'] / 60:.0f} min", "output": f"{RUN_DIR / _d}"})
    mo.vstack([mo.md("### 4.4 The five trained runs (everything else as in 4.2)"), show_table(pl.DataFrame(_rows))])


@app.cell
def _(GREY, RUNS, RUN_COLORS, RUN_DIR, alt, json, mo, pl):
    _rows = []
    for _name, _d in RUNS.items():
        _steps = json.loads((RUN_DIR / _d / "meta.json").read_text())["train_config"]["steps"]
        for _l in (RUN_DIR / _d / "history.jsonl").read_text().splitlines():
            _r = json.loads(_l)
            _rows.append({"run": _name, "step": _r["step"], "fraction of training": _r["step"] / _steps, "KL": _r["kl_median_ensemble"],
                          "σ_r ratio": _r["sd_ratio_median"][0], "train NLL": sum(_r["train_nll_members"]) / len(_r["train_nll_members"]),
                          "lr": _r["lr"]})
    _df = pl.DataFrame(_rows)
    _col = alt.Color("run:N", scale=alt.Scale(domain=list(RUNS), range=RUN_COLORS), legend=alt.Legend(orient="top", title=None))
    _tt = ["run", "step", alt.Tooltip("KL:Q", format=".4f"), alt.Tooltip("σ_r ratio:Q", format=".3f"), alt.Tooltip("lr:Q", format=".1e")]
    _rule = alt.Chart(pl.DataFrame({"y": [0.05]})).mark_rule(color=GREY, strokeDash=[4, 3]).encode(y="y:Q")

    def _kl(x, title, xt):
        return (alt.Chart(_df).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30)).encode(
            x=alt.X(f"{x}:Q", title=xt), y=alt.Y("KL:Q", title="validation: median KL to the exact posterior", scale=alt.Scale(type="log")),
            color=_col, tooltip=_tt) + _rule).properties(width=430, height=280, title=title)
    _nll = alt.Chart(_df).mark_line(strokeWidth=2).encode(
        x=alt.X("step:Q", title="training step"), y=alt.Y("train NLL:Q", title="training loss (NLL, member mean)", scale=alt.Scale(zero=False)),
        color=_col, tooltip=_tt).properties(width=430, height=230, title="training loss")
    mo.vstack([
        mo.md(r"""
        ### 4.5 Learning curves

        Left: against the step. Right: against the fraction of training, i.e. against the learning-rate schedule: most of the gain comes
        late, when the learning rate has decayed. Dashed: the pass threshold 0.05. (The validation spectra follow each run's own recipe,
        so runs with R from 0.5 and from 1 are not on exactly the same set.) D1 has one short loss spike near step 180k and recovers.
        """),
        alt.hconcat(_kl("step", "validation KL against the step", "training step"),
                   _kl("fraction of training", "… against the fraction of training", "fraction of training (step / total steps)")),
        _nll,
    ])


@app.cell
def _(RUNS, RUN_DIR, json, np):
    # evaluation outputs of every run (written by source_jax.binning.eval0a): per-spectrum arrays and summaries
    EVAL = {_name: dict(np.load(RUN_DIR / _d / "eval/arrays.npz")) for _name, _d in RUNS.items()}
    SUMM = {_name: json.loads((RUN_DIR / _d / "eval/summary.json").read_text()) for _name, _d in RUNS.items()}
    SET_LABELS = {"A": "A: random", "B_fine": "B fine", "B_coarse": "B coarse", "C_finer": "C: finer", "D_one_bin": "D: one bin"}
    return EVAL, SET_LABELS, SUMM


@app.cell
def _(SUMM, mo):
    _b, _d = SUMM["attempt 2b"], SUMM["D1: 3× longer"]

    def _wid(s, k):
        return " / ".join(f"{(v - 1) * 100:+.0f} %" for v in s[k]["sd_ratio_median"])

    def _cov(s, k):
        return f"{s[k]['coverage']['68.3']['frac']:.1%} / {s[k]['coverage']['95.4']['frac']:.1%}"

    mo.md(f"""
    ## 5. Results: is it good or bad?

    The exact posterior is the best answer any method can give, so every number here is a **distance to the best possible answer**
    (not to the true θ). "Width" = network error bar / exact error bar (1 = perfect, > 1 = too cautious, < 1 = overconfident), given as r / a.

    **Short answer** for attempt 2b (the official attempt) and D1 (the same, trained 3× longer):

    | | attempt 2b | D1 | verdict |
    |---|---|---|---|
    | **A**: random layouts like in training: width | {_wid(_b, "A")} | {_wid(_d, "A")} | **good** (bar: ±5 %) |
    | A: mean off by (in exact sd) | {_b["A"]["mean_err_sd_absmedian"][0]:.2f} / {_b["A"]["mean_err_sd_absmedian"][1]:.2f} | {_d["A"]["mean_err_sd_absmedian"][0]:.2f} / {_d["A"]["mean_err_sd_absmedian"][1]:.2f} | **good**: a tenth of the error bar |
    | A: true θ inside the 68 % / 95 % region | {_cov(_b, "A")} | {_cov(_d, "A")} | **good** (nominal 68.3 / 95.4 %) |
    | **D**: one bin over everything: width | {_wid(_b, "D_one_bin")} | {_wid(_d, "D_one_bin")} | **good** |
    | **B fine** (Fig. 1, 20 bins): width | {_wid(_b, "B_fine")} | {_wid(_d, "B_fine")} | **not good enough**: r too wide |
    | **B coarse** (Fig. 1, 4 bins): width | {_wid(_b, "B_coarse")} | {_wid(_d, "B_coarse")} | **not good enough** for 2b; D1 passes |
    | **C**: finer than training (R 150–300): width | {_wid(_b, "C_finer")} | {_wid(_d, "C_finer")} | **bad**: no extrapolation |
    | **E**: merge two neighbouring bins → posterior must get wider; network gets narrower in | {_b["E_merge"]["frac_net_narrower"]:.0%} of spectra | {_d["E_merge"]["frac_net_narrower"]:.0%} | **bad** (exact: 0 %) |

    In words: the method **works** (the right answer, with honest error bars, on any layout like those in training). It is **a few per cent
    short** of our accuracy bar on the two fixed layouts, where it is too cautious rather than overconfident, and longer training closes most
    of that gap. It does **not** extrapolate to bins finer than in training, and it violates the merge consistency in a third of the spectra.
    Sections 5.1–5.7 show where these statements come from.
    """)


@app.cell
def _(BLUE, INK, alt, ellipse, ellipse_chart, kl_gauss, mo, np, spec_fine):
    _m, _c = spec_fine["exact_mean"], spec_fine["exact_cov"]
    _sd = np.sqrt(np.diag(_c))
    _cases = [("widths +5 % (our bar)", _m, _c * 1.05**2), ("widths +13 % (2b, B coarse)", _m, _c * 1.13**2),
              ("mean off by 0.3 sd in r", _m + np.array([0.3 * _sd[0], 0.0]), _c), ("widths +70 % (2b, set C)", _m, _c * 1.7**2)]
    _charts = []
    for _title, _mm, _cc in _cases:
        _kl = float(kl_gauss(_m[None], _c[None], _mm[None], _cc[None])[0])
        _rows = []
        for _who, _a, _b in [("exact", _m, _c), ("a network answer (made up)", _mm, _cc)]:
            for _ns in (1, 2):
                _x, _y = ellipse(_a, _b, _ns)
                _rows += [{"who": _who, "curve": f"{_who} {(68, 95)[_ns - 1]} %", "r": u, "a": v, "o": i} for i, (u, v) in enumerate(zip(_x, _y))]
        _charts.append(ellipse_chart(_rows, ["exact", "a network answer (made up)"], [INK, BLUE], [[1, 0], [6, 3]],
                                     f"{_title}: KL = {_kl:.3f}", width=250, height=210))
    mo.vstack([
        mo.md(r"""
        ### 5.1 How to read the numbers

        Four made-up "network answers" for the fine spectrum of section 1 (68 % and 95 % regions), with their KL divergence from the exact posterior:
        """),
        alt.hconcat(*_charts),
        mo.md(r"""
        - **KL** (Kullback–Leibler divergence, in nats) measures the whole Gaussian at once: 0 = identical. For uncorrelated parameters a mean off by δ error bars
          gives KL = δ²/2 (0.05 ↔ δ = 0.3); for correlated ones a shift across the ellipse costs more (third panel: 0.3 sd in r alone, KL 0.097); both widths off by a factor s give KL = 1/s² − 1 + 2 ln s (s = 1.05 → 0.005, s = 1.13 → 0.03).
        - The **pass rule** (fixed before the runs) asks, as medians over the spectra of a set: KL ≤ 0.05 (C1), widths within 5 % (C2),
          correlation within 0.05 (C3), and on set A coverage within 2 standard errors of nominal (C4). C2 is the strictest.
        """),
    ])


@app.cell
def _(
    BLUE,
    INK,
    LIGHT,
    ORANGE,
    RUNS,
    SET_LABELS,
    SUMM,
    alt,
    mo,
    pl,
    show_table,
):
    _rows = []
    for _run in RUNS:
        for _k, _lab in SET_LABELS.items():
            _s = SUMM[_run][_k]
            _rows.append({"run": _run, "set": _lab, "KL": _s["kl_median"], "width_r": _s["sd_ratio_median"][0], "width_a": _s["sd_ratio_median"][1]})
    _df = pl.DataFrame(_rows)

    def _heat(col, scale, fmt, title, dark):
        base = alt.Chart(_df).encode(x=alt.X("set:N", sort=list(SET_LABELS.values()), title=None, axis=alt.Axis(labelAngle=0)),
                                     y=alt.Y("run:N", sort=list(RUNS), title=None))
        rect = base.mark_rect(stroke="white", strokeWidth=2).encode(color=alt.Color(f"{col}:Q", scale=scale, legend=None),
                                                                     tooltip=["run", "set", alt.Tooltip(f"{col}:Q", format=fmt)])
        text = base.mark_text(fontSize=12).encode(text=alt.Text(f"{col}:Q", format=fmt),
                                                  color=alt.condition(dark, alt.value("white"), alt.value(INK)))
        return (rect + text).resolve_scale(color="independent").properties(width=380, height=170, title=title)

    _div = alt.Scale(domain=[0.7, 1.0, 1.3], range=[BLUE, LIGHT, ORANGE], clamp=True)
    _kl = _heat("KL", alt.Scale(domain=[0, 0.3], range=[LIGHT, BLUE], clamp=True), ".3f", "median KL (bar ≤ 0.05)", alt.datum.KL > 0.2)
    _wr = _heat("width_r", _div, ".2f", "median width of r (bar 0.95–1.05)", (alt.datum.width_r > 1.25) | (alt.datum.width_r < 0.75))
    _wa = _heat("width_a", _div, ".2f", "median width of a (bar 0.95–1.05)", (alt.datum.width_a > 1.25) | (alt.datum.width_a < 0.75))
    _tab = []
    for _run in RUNS:
        _s = SUMM[_run]
        _tab.append({"run": _run, **{f"{SET_LABELS[k]}": "✓" if all(_s[k]["criteria"].values()) else
                                     "✗ " + ", ".join(c.split("_")[0] for c, ok in _s[k]["criteria"].items() if not ok)
                                     for k in ("A", "B_fine", "B_coarse")},
                     "pass rule": "passed" if _s["decision"]["passed"] else "not passed"})
    mo.vstack([
        mo.md(r"""
        ### 5.2 All runs at a glance

        Medians over the spectra of each test set. Orange = too wide (cautious), blue = too narrow (overconfident). C and D are reported only.
        """),
        alt.vconcat(_kl, alt.hconcat(_wr, _wa).resolve_scale(color="independent")).resolve_scale(color="independent"),
        mo.md("**Pass rule per set** (✓ = C1–C3 met, plus C4 on A; ✗ lists the failed criteria):"),
        show_table(pl.DataFrame(_tab)),
        mo.md(r"""
        Training steps: attempt 1 30k; 2a, 2b and D2 90k; D1 270k. The number of steps is what matters most: attempt 1 is worst,
        D1 is best on every set, and the 2× wider network (D2) at 90k steps is only a little better than 2b.
        """),
    ])


@app.cell
def _(EVAL, RUNS, RUN_COLORS, SET_LABELS, alt, mo, np, pl):
    _rows = []
    for _run in RUNS:
        for _k, _lab in SET_LABELS.items():
            _z = EVAL[_run]
            for _metric, _v in [("width of r", _z[f"{_k}__sd_ratio"][:, 0]), ("width of a", _z[f"{_k}__sd_ratio"][:, 1]),
                                ("KL", _z[f"{_k}__kl"]), ("|mean error| of r (in exact sd)", np.abs(_z[f"{_k}__mean_err_sd"][:, 0]))]:
                _q = np.quantile(_v, [0.1, 0.25, 0.5, 0.75, 0.9])
                _rows.append({"run": _run, "set": _lab, "metric": _metric, "q10": _q[0], "q25": _q[1], "median": _q[2], "q75": _q[3], "q90": _q[4]})
    _df = pl.DataFrame(_rows)
    _col = alt.Color("run:N", scale=alt.Scale(domain=list(RUNS), range=RUN_COLORS), legend=alt.Legend(orient="top", title=None))

    def _panel(metric, log, ref):
        d = _df.filter(pl.col("metric") == metric)
        ys = alt.Scale(type="log", domain=list(log)) if log else alt.Scale(zero=False)
        enc = dict(x=alt.X("set:N", sort=list(SET_LABELS.values()), title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("run:N", sort=list(RUNS)),
                   color=_col)
        whisk = alt.Chart(d).mark_rule(strokeWidth=1.2, clip=True).encode(y=alt.Y("q10:Q", title=metric, scale=ys), y2="q90:Q", **enc)
        box = alt.Chart(d).mark_bar(width=7, opacity=0.55, clip=True).encode(y=alt.Y("q25:Q", scale=ys), y2="q75:Q", **enc)
        med = alt.Chart(d).mark_tick(thickness=2.5, size=11, color="#1f2a44").encode(
            y=alt.Y("median:Q", scale=ys), x=enc["x"], xOffset=enc["xOffset"],
            tooltip=["run", "set", alt.Tooltip("q10:Q", format=".3f"), alt.Tooltip("median:Q", format=".3f"), alt.Tooltip("q90:Q", format=".3f")])
        layers = [whisk, box, med]
        if ref is not None:
            layers.insert(0, alt.Chart(pl.DataFrame({"y": ref})).mark_rule(color="#9aa0a6", strokeDash=[4, 3]).encode(y=alt.Y("y:Q", scale=ys)))
        return alt.layer(*layers).properties(width=470, height=230, title=metric)

    mo.vstack([
        mo.md(r"""
        ### 5.3 Per spectrum, not only the median

        Line: 10–90 % of the spectra of a set; bar: 25–75 %; dark tick: median. Dashed: the bars of the pass rule.
        """),
        alt.vconcat(alt.hconcat(_panel("width of r", (0.8, 5.0), [0.95, 1.05]), _panel("width of a", (0.8, 5.0), [0.95, 1.05])),
                    alt.hconcat(_panel("KL", (0.001, 5.0), [0.05]), _panel("|mean error| of r (in exact sd)", (0.005, 5.0), None))),
        mo.md(r"""
        - On A, 64 % of the spectra (2b; D1: 81 %) have an error bar of r within ±5 % of the exact one; one in ten is more than 10 % too wide (2b).
        - On B the whole box is above 1: on a fixed layout the error is a **systematic offset** for that layout, not noise that averages out.
        - On C (finer than training) the spread explodes: some spectra get error bars several times too wide.
        - Mean errors (2b): a tenth of the error bar on A, a fortieth on D, a fifth on B, three quarters on C.
        """),
    ])


@app.cell
def _(BLUE, EVAL, ORANGE, alt, mo, np, pl):
    _runs = {"attempt 2b": BLUE, "D1: 3× longer": ORANGE}
    _rows = []
    _edges = np.exp(np.linspace(np.log(0.5), np.log(320), 15))
    for _run in _runs:
        _z = EVAL[_run]
        _R = np.concatenate([_z["A__R_median"], _z["C_finer__R_median"]])
        _w = np.concatenate([_z["A__sd_ratio"][:, 0], _z["C_finer__sd_ratio"][:, 0]])
        for _a, _b in zip(_edges[:-1], _edges[1:]):
            _k = (_R >= _a) & (_R < _b)
            if _k.sum() >= 20:
                _q = np.quantile(_w[_k], [0.25, 0.5, 0.75])
                _rows.append({"run": _run, "R": float(np.sqrt(_a * _b)), "q25": _q[0], "median": _q[1], "q75": _q[2], "n": int(_k.sum())})
    _df = pl.DataFrame(_rows)
    _col = alt.Color("run:N", scale=alt.Scale(domain=list(_runs), range=list(_runs.values())), legend=alt.Legend(orient="top", title=None))
    _x = alt.X("R:Q", title="resolving power of the layout (median λ/Δλ of its bins)", scale=alt.Scale(type="log", domain=[0.5, 320]))
    _ys = alt.Scale(type="log", domain=[0.9, 3.5])
    _band = alt.Chart(_df).mark_area(opacity=0.18, clip=True).encode(x=_x, y=alt.Y("q25:Q", title="width of r: network / exact", scale=_ys),
                                                                     y2="q75:Q", color=_col)
    _line = alt.Chart(_df).mark_line(strokeWidth=2, clip=True, point=alt.OverlayMarkDef(size=30)).encode(
        x=_x, y=alt.Y("median:Q", scale=_ys), color=_col, tooltip=["run", alt.Tooltip("R:Q", format=".1f"), alt.Tooltip("median:Q", format=".3f"), "n"])
    _train = alt.Chart(pl.DataFrame({"R": [100.0], "t": ["training stops at R = 100"]})).mark_rule(color="#1f2a44", strokeDash=[5, 3]).encode(x="R:Q")
    _ttext = alt.Chart(pl.DataFrame({"R": [100.0], "y": [2.8], "t": ["end of training range"]})).mark_text(align="right", dx=-5, fontSize=11).encode(
        x="R:Q", y=alt.Y("y:Q", scale=_ys), text="t:N")
    _ok = alt.Chart(pl.DataFrame({"y": [0.95], "y2": [1.05]})).mark_rect(color="#9aa0a6", opacity=0.15).encode(y=alt.Y("y:Q", scale=_ys), y2="y2:Q")
    _left = alt.layer(_ok, _band, _line, _train, _ttext).properties(width=470, height=260, title="sets A and C: error against bin size")

    _rows = []
    _medges = np.exp(np.linspace(np.log(0.5), np.log(2.0), 9))
    for _run in _runs:
        for _k, _lab in [("B_fine", "B fine"), ("B_coarse", "B coarse")]:
            _m, _w = EVAL[_run][f"{_k}__exposure"], EVAL[_run][f"{_k}__sd_ratio"][:, 0]
            for _a, _b in zip(_medges[:-1], _medges[1:]):
                _sel = (_m >= _a) & (_m < _b)
                _rows.append({"run": _run, "layout": _lab, "m": float(np.sqrt(_a * _b)), "median": float(np.median(_w[_sel]))})
    _bdf = pl.DataFrame(_rows)
    _right = alt.layer(
        alt.Chart(pl.DataFrame({"y": [0.95], "y2": [1.05]})).mark_rect(color="#9aa0a6", opacity=0.15).encode(y="y:Q", y2="y2:Q"),
        alt.Chart(_bdf).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30)).encode(
            x=alt.X("m:Q", title="exposure factor m (σ ∝ m: right = noisier)", scale=alt.Scale(type="log", domain=[0.5, 2])),
            y=alt.Y("median:Q", title="width of r: network / exact", scale=alt.Scale(zero=False)),
            color=_col, strokeDash=alt.StrokeDash("layout:N", scale=alt.Scale(domain=["B fine", "B coarse"], range=[[1, 0], [5, 3]]),
                                                  legend=alt.Legend(orient="top", title=None)),
            tooltip=["run", "layout", alt.Tooltip("m:Q", format=".2f"), alt.Tooltip("median:Q", format=".3f")]),
    ).properties(width=400, height=260, title="set B: error against the noise level")
    mo.vstack([
        mo.md(r"""
        ### 5.4 Where the error comes from

        Median (line) and middle half (band, left) of the width ratio of r, in bins of the x variable. Grey band: within ±5 %.
        """),
        alt.hconcat(_left, _right).resolve_scale(color="shared"),
        mo.md(r"""
        - **Left:** within the training range the error bars are 2–5 % too wide at every bin size, slightly worse towards R = 100.
          Beyond R = 100 (set C) the network has never seen such narrow bins and the error grows quickly: it does not extrapolate.
        - **Right:** on the fixed layouts the network is most off for the **least noisy** spectra (small m), where the exact posterior is
          narrowest: it does not get narrow enough. Training 3× longer (D1) lowers the whole curve.
        """),
    ])


@app.cell
def _(SET_LABELS, SUMM, mo, pl, show_table):
    _rows = []
    for _k, _lab in SET_LABELS.items():
        for _lev in ("68.3", "95.4"):
            _e = SUMM["attempt 2b"][_k]["exact_coverage"][_lev]
            _rows.append({"set": _lab, "region": f"{_lev} %",
                          "exact posterior": f"{_e['frac']:.1%}",
                          "attempt 2b": f"{SUMM['attempt 2b'][_k]['coverage'][_lev]['frac']:.1%}",
                          "D1": f"{SUMM['D1: 3× longer'][_k]['coverage'][_lev]['frac']:.1%}",
                          "± 1 standard error": f"{_e['se']:.1%}"})
    mo.vstack([
        mo.md(r"""
        ### 5.5 Calibration: how often is the true θ inside the region?

        Fraction of the test spectra whose true θ lies inside the network's central 68.3 % / 95.4 % region (a joint 2-d region). The exact
        posterior is shown as the reference: it differs from nominal only by chance.
        """),
        show_table(pl.DataFrame(_rows)),
        mo.md(r"""
        Coverage is right wherever the widths are right (A, D) and slightly high where the network is too wide (B coarse, C): too-wide
        error bars contain the truth too often. Coverage is a weak test here (it needs ≈ 10 % width errors to show at all); KL and widths
        against the exact answer are the sharp ones.
        """),
    ])


@app.cell
def _(BLUE, EVAL, ORANGE, SUMM, alt, mo, np, pl):
    _runs = {"attempt 2b": BLUE, "D1: 3× longer": ORANGE}
    _df = pl.concat([pl.DataFrame({"run": _r, "exact": EVAL[_r]["E__dlogdet_exact"] / 2, "network": EVAL[_r]["E__dlogdet_net"] / 2})
                     for _r in _runs])
    _lim = float(np.quantile(np.abs(_df["network"].to_numpy()), 0.995))
    _pts = alt.Chart(_df).mark_circle(size=12, opacity=0.45, clip=True).encode(
        x=alt.X("exact:Q", title="exact: change of ln(area of the ellipse)", scale=alt.Scale(domain=[-0.2, _lim])),
        y=alt.Y("network:Q", title="network: change of ln(area)", scale=alt.Scale(domain=[-_lim * 0.6, _lim])),
        color=alt.Color("run:N", scale=alt.Scale(domain=list(_runs), range=list(_runs.values())), legend=alt.Legend(orient="top", title=None)),
        tooltip=["run", alt.Tooltip("exact:Q", format=".3f"), alt.Tooltip("network:Q", format=".3f")])
    _diag = alt.Chart(pl.DataFrame({"x": [0.0, _lim], "y": [0.0, _lim]})).mark_line(color="#1f2a44", strokeDash=[4, 3], clip=True).encode(x="x:Q", y="y:Q")
    _zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="#9aa0a6").encode(y="y:Q")
    _e2, _e1 = SUMM["attempt 2b"]["E_merge"], SUMM["D1: 3× longer"]["E_merge"]
    mo.vstack([
        mo.md(rf"""
        ### 5.6 A consistency check: merging bins must never help

        Take each spectrum of set A, merge neighbouring pairs of bins (width-weighted average, errors propagated), and compare the posterior
        before and after. Merging throws information away, so the ellipse must get **larger**: the exact one always does (x > 0).
        Points below the grey line: the network's ellipse got *smaller*, which is impossible for a correct answer.
        2b: {_e2['frac_net_narrower']:.0%} of {_e2['n']} spectra ({_e2['frac_net_narrower_by_more_than_5pct_area']:.0%} by more than 5 % in area);
        D1: {_e1['frac_net_narrower']:.0%} ({_e1['frac_net_narrower_by_more_than_5pct_area']:.0%}).
        """),
        alt.layer(_zero, _diag, _pts).properties(width=420, height=300),
        mo.md(r"""
        The network's change differs from the exact one by 3.5 % of the area (median; D1: 2.3 %), the size of the width errors of 5.3.
        Where the exact ellipse grows by less than 2 % (45 % of the spectra) the network shrinks it in 65 % of them; where it grows by more
        than 5 %, almost never. So the violation is the width error seen from another side, not a separate failure. It matters because a
        user who rebins would get a *narrower* answer.
        """),
    ])


@app.cell
def _(LY, TOY, lru_cache, np, toy):
    @lru_cache(maxsize=None)
    def _test_set(name):
        """Test set A, B fine, B coarse or C, regenerated exactly as in eval0a (same seeds, same order of random draws)."""
        if name == "A":
            rng = np.random.default_rng(101)
            lays = [LY.random_layout(rng, r_range=(1.0, 100.0)) for _ in range(2000)]
        elif name in ("B_fine", "B_coarse"):
            rng = np.random.default_rng(102)
            if name == "B_coarse":  # B coarse continues the generator after the 1000 fine spectra
                LO, HI, M = LY.pad([LY.from_edges(LY.FIG1_FINE)] * 1000)
                TOY.simulate_np(toy, LO, HI, M, rng)
            lays = [LY.from_edges(LY.FIG1_FINE if name == "B_fine" else LY.FIG1_COARSE)] * 1000
        else:
            rng = np.random.default_rng(103)
            lays = [LY.random_layout(rng, r_range=(150.0, 300.0)) for _ in range(1000)]
        LO, HI, M = LY.pad(lays)
        sim = TOY.simulate_np(toy, LO, HI, M, rng)
        em, ec = TOY.exact_posterior(sim["fbar"], sim["y"], sim["sigma"], M)
        return LO, HI, M, sim, em, ec

    def test_spectra(name, idx):
        """Spectra number idx of a test set, as dicts like simulate_one."""
        LO, HI, M, sim, em, ec = _test_set(name)
        out = []
        for b in idx:
            n = int(M[b].sum())
            out.append(dict(lo=LO[b, :n], hi=HI[b, :n], y=sim["y"][b, :n], sigma=sim["sigma"][b, :n], fbar=sim["fbar"][b, :n],
                            theta=sim["theta"][b], exposure=float(sim["exposure"][b]), exact_mean=em[b], exact_cov=ec[b], index=int(b)))
        return out

    return (test_spectra,)


@app.cell
def _(
    AQUA,
    BLUE,
    INK,
    alt,
    bins_df,
    curve_df,
    ellipse,
    ellipse_chart,
    kl_gauss,
    network_posterior,
    np,
    spectrum_chart,
):
    EX_RUNS = {"attempt 2b": BLUE, "D1: 3× longer": AQUA}

    def example_panel(spec, label):
        """Spectrum (left) and posteriors (right): exact, attempt 2b, D1 (68 % and 95 % regions, means, true theta)."""
        rows, kls = [], []
        for who, m, c in [("exact", spec["exact_mean"], spec["exact_cov"])] + [
                (run, *network_posterior(run, spec)[2:]) for run in EX_RUNS]:
            if who != "exact":
                kls.append(f"{who.split(':')[0]} {float(kl_gauss(spec['exact_mean'][None], spec['exact_cov'][None], m[None], c[None])[0]):.3f}")
            for ns in (1, 2):
                x, y = ellipse(m, c, ns)
                rows += [{"who": who, "curve": f"{who} {(68, 95)[ns - 1]} %", "r": u, "a": v, "o": i} for i, (u, v) in enumerate(zip(x, y))]
        n = spec["lo"].size
        R = float(np.median(0.5 * (spec["lo"] + spec["hi"]) / (spec["hi"] - spec["lo"])))
        sp = spectrum_chart(curve_df(spec["theta"], step=24), bins_df(spec, "measured bins"), [INK],
                            f"{label}: {n} bins, R ≈ {R:.0f}, m = {spec['exposure']:.2f}", width=330, height=170)
        el = ellipse_chart(rows, ["exact", *EX_RUNS], [INK, *EX_RUNS.values()], [[1, 0], [6, 3], [6, 3]],
                           "KL: " + ", ".join(kls), width=230, height=170, truth=spec["theta"])
        return alt.hconcat(sp, el).resolve_scale(color="independent", strokeDash="independent", shape="independent")

    def example_grid(specs, labels, per_row=2):
        panels = [example_panel(s, l) for s, l in zip(specs, labels)]
        ind = dict(color="independent", strokeDash="independent", shape="independent")
        return alt.vconcat(*[alt.hconcat(*panels[i:i + per_row]).resolve_scale(**ind) for i in range(0, len(panels), per_row)]).resolve_scale(**ind)

    return (example_grid,)


@app.cell
def _(example_grid, mo, test_spectra):
    _typ = test_spectra("A", [0, 1, 2, 3])
    mo.vstack([
        mo.md(r"""
        ### 5.7 Examples from the test sets

        Left: what the network sees (bins with ±1σ; grey: the true spectrum, which it does not see). Right: 68 % and 95 % regions and means (dots) of the exact
        posterior (dark) and of the ensembles of attempt 2b (blue, dashed) and D1 (aqua, dashed); ✚ = true θ; KL of each in the title.

        **Typical: the first four spectra of set A** (random layouts, not picked):
        """),
        example_grid(_typ, [f"A #{s['index']}" for s in _typ]),
    ])


@app.cell
def _(example_grid, mo, test_spectra):
    _B = test_spectra("B_fine", [0, 1]) + test_spectra("B_coarse", [0, 1])
    mo.vstack([
        mo.md("**The two fixed layouts of Fig. 1 (set B), first two spectra each:** the network's r error bar is visibly too long."),
        example_grid(_B, ["B fine #0", "B fine #1", "B coarse #0", "B coarse #1"]),
    ])


@app.cell
def _(EVAL, example_grid, mo, np, test_spectra):
    _worst = [int(i) for i in np.argsort(EVAL["attempt 2b"]["A__kl"])[::-1][:4]]
    _bad = test_spectra("A", _worst)
    mo.vstack([
        mo.md(r"""
        **The four worst spectra of set A** (largest KL for attempt 2b, out of 2000): all have a long, thin exact posterior (correlation
        −0.7 to −0.98), where a small error in tilt or width costs a lot of KL.
        """),
        example_grid(_bad, [f"A #{s['index']} (worst)" for s in _bad]),
    ])


@app.cell
def _(example_grid, mo, test_spectra):
    _C = test_spectra("C", [0, 1])
    mo.vstack([
        mo.md("**Finer than in training (set C), first two spectra:** hundreds of very narrow bins; both networks are far too cautious."),
        example_grid(_C, [f"C #{s['index']}" for s in _C]),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Where it comes from

    **Made up by us** (plan `docs/plans/BinningIndependent.tex`, Sec. 5–6): the template f and all its numbers, the prior, the noise level
    0.075 at 0.3 µm, the wavelength range, the layout recipe (2.3) and the two layouts of Fig. 1. They were chosen to make the problem hard in the
    right ways (unresolved lines, missing and merged bins) while keeping the exact answer.

    **Standard pieces, with a reference:**

    | piece | where in this notebook | reference |
    |---|---|---|
    | depth = continuum + H · ln(opacity); the toy is its weak-band limit | 2.1 | Lecavelier des Etangs, Pont, Vidal-Madjar, Sing 2008, A&A 481, L83, eq. 1 ([doi](https://doi.org/10.1051/0004-6361:200809388), [arXiv:0802.3228](https://arxiv.org/abs/0802.3228)) |
    | bin value = average of the fine spectrum over the bin (flux-conserving rebinning, as in SpectRes) | 2.2 | Carnall 2017, *SpectRes* ([arXiv:1705.05165](https://arxiv.org/abs/1705.05165)) |
    | σ ∝ 1/√(bin width): photon (Poisson) noise, N photons ∝ width; flat stellar spectrum and throughput assumed (our simplification) | 2.2 | counting statistics, no specific paper |
    | exact posterior of a linear model with Gaussian prior and noise (Bayesian linear regression; here with σᵢ per bin) | 1, 2.2 | Bishop 2006, *Pattern Recognition and Machine Learning*, Sec. 3.3.1, eqs. 3.50–3.51 ([doi](https://doi.org/10.1007/978-0-387-45528-0)) |
    | bins of constant resolving power R (log-spaced edges) | 2.3 | as in the binning study of Davey, Yip, Al-Refaie, Waldmann 2024, MNRAS 536, 2618 ([doi](https://doi.org/10.1093/mnras/stae2731), [arXiv:2407.09296](https://arxiv.org/abs/2407.09296)) |
    | train on randomly dropped / cut parts of the data, so one network serves many data configurations | 2.3 | Kofler et al. 2025, *Dingo-T1* ([arXiv:2512.02968](https://arxiv.org/abs/2512.02968)); they also find data-like masks beat purely random ones |
    | why: neural retrievals so far need a fixed wavelength grid | 1 | Ardévol Martínez, Min, Kamp, Palmer 2022, A&A 662, A108 ([arXiv:2203.01236](https://arxiv.org/abs/2203.01236)) |
    | Deep Sets: ρ(Σ φ(xᵢ)) | 3 | Zaheer et al. 2017 ([arXiv:1703.06114](https://arxiv.org/abs/1703.06114)); limits of the summed code: Wagstaff et al. 2019 ([arXiv:1901.09006](https://arxiv.org/abs/1901.09006)) |
    | sin / cos position features; spectral bias of MLPs | 3.2 | Vaswani et al. 2017 ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762)); Tancik et al. 2020 ([arXiv:2006.10739](https://arxiv.org/abs/2006.10739)) |
    | network outputs mean and full covariance, trained with the Gaussian NLL | 3, 4.1 | Nix, Weigend 1994 (mean and variance; [doi](https://doi.org/10.1109/ICNN.1994.374138)); full covariance for retrievals: Ardévol Martínez et al. 2022 |
    | ensemble of independently trained networks | 3.5 | Lakshminarayanan, Pritzel, Blundell 2017 ([arXiv:1612.01474](https://arxiv.org/abs/1612.01474)) |
    | GELU; AdamW; cosine decay | 3, 4 | Hendrycks, Gimpel 2016 ([arXiv:1606.08415](https://arxiv.org/abs/1606.08415)); Loshchilov, Hutter 2019 ([arXiv:1711.05101](https://arxiv.org/abs/1711.05101)); Loshchilov, Hutter 2017 ([arXiv:1608.03983](https://arxiv.org/abs/1608.03983)) |
    | JAX, Equinox, Optax | 4 | Kidger, Garcia 2021, *Equinox* ([arXiv:2111.00254](https://arxiv.org/abs/2111.00254)) |

    PDFs and one-page summaries of most of these: `references/` (index `references/README.md`).
    """)


if __name__ == "__main__":
    app.run()
