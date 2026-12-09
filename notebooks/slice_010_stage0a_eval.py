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

    # run from the repo root regardless of where marimo was started; inference-free notebook, keep JAX off the GPU
    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    _ = alt.data_transformers.disable_max_rows()

    # every evaluated Stage 0a run of slices 007 / 009 used here; all were evaluated on the same test spectra (same seeds, same layouts, same noise)
    _R07, _LR, _S12 = Path("runs/2026_12_03_stage0a"), Path("runs/2026_12_08_stage0a_lr"), Path("runs/2026_12_08_stage0a_steps12")
    _POOL, _LONG = Path("runs/2026_12_09_stage0a_pool"), Path("runs/2026_12_08_stage0a_long")
    RUNS = {
        "2b": dict(arm="2b (007)", seed=0, dir=_R07 / "out_90k_rmin05", note="slice 007 attempt 2b: 90k steps of 128, lr 1e-3"),
        "D1": dict(arm="D1 (007, 3× steps)", seed=0, dir=_R07 / "out_diag_270k", note="2b for 270k steps"),
        "base s0": dict(arm="base", seed=0, dir=_LR / "out_lr2e-3_clip", note="2b with lr 2e-3 and gradient clipping (009 baseline)"),
        "base s1": dict(arm="base", seed=1, dir=_LR / "out_lr2e-3_clip_seed1", note=""),
        "O1 s0": dict(arm="O1 oracle bin average", seed=0, dir=_S12 / "out_o1_s0", note="base + exact bin average as a token feature"),
        "O1 s1": dict(arm="O1 oracle bin average", seed=1, dir=_S12 / "out_o1_s1", note=""),
        "O2 s0": dict(arm="O2 batch 512", seed=0, dir=_S12 / "out_o2_s0", note="base with batch 512"),
        "O2 s1": dict(arm="O2 batch 512", seed=1, dir=_S12 / "out_o2_s1", note=""),
        "P s0": dict(arm="P layout pool", seed=0, dir=_POOL / "out_p_s0", note="O2 with the layout pool (1M) on the GPU"),
        "P s1": dict(arm="P layout pool", seed=1, dir=_POOL / "out_p_s1", note=""),
        "F s0": dict(arm="F pool + precision", seed=0, dir=_POOL / "out_f_s0", note="P + precision features w, w·y"),
        "F s1": dict(arm="F pool + precision", seed=1, dir=_POOL / "out_f_s1", note=""),
        "step 0": dict(arm="step 0 (R ≤ 300, 1M × 128)", seed=0, dir=_LONG / "out", note="1M steps of 128 on R ≤ 300, old pipeline"),
        "L s0": dict(arm="L phase 2 (1M × 512)", seed=0, dir=_POOL / "out_l_s0", note="F settings, pool 4M, 1M steps of 512 (passes)"),
        "L s1": dict(arm="L phase 2 (1M × 512)", seed=1, dir=_POOL / "out_l_s1", note=""),
    }
    # reference palette (validated categorical slots) as in the slice 009 notebooks; grey = context
    INK, GREY = "#1f2a44", "#9aa0a6"
    ARM_COLORS = {
        "2b (007)": GREY,
        "D1 (007, 3× steps)": "#00b894",
        "base": INK,
        "O1 oracle bin average": "#257de0",
        "O2 batch 512": "#f47230",
        "P layout pool": "#f2a600",
        "F pool + precision": "#ee7fac",
        "step 0 (R ≤ 300, 1M × 128)": "#7c4dff",
        "L phase 2 (1M × 512)": "#c2185b",
    }
    RUN_COLOR = {k: ARM_COLORS[v["arm"]] for k, v in RUNS.items()}
    # the model this notebook is about: L, seed 0 (lower validation KL than seed 1: 0.0029 vs 0.0032); seed 1 only as a check of chance
    BEST, BEST_S1 = "L s0", "L s1"
    S1_COLOR = "#e8a0bf"
    # most bins a training layout can have: a full-range regular layout at the largest R (n = R ln(9.5 / 0.5) + 0.5)
    MAX_BINS_R100, MAX_BINS_R300 = 294, 884
    return (
        ARM_COLORS,
        BEST,
        BEST_S1,
        GREY,
        INK,
        MAX_BINS_R100,
        RUNS,
        RUN_COLOR,
        S1_COLOR,
        alt,
        json,
        mo,
        np,
        pl,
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
    # Slice 010: a closer look at the best Stage 0a model (L)

    - **Toy:** a spectrum $d(\lambda) = r + a\,f(\lambda)$ (depth against wavelength $\lambda$), averaged over arbitrary bins, plus noise →
      the network returns the posterior of $\theta = (r, a)$ (details: section 0)
    - **Network:** Deep Sets over the bins, full-covariance Gaussian output, **ensemble of 5 members**
    - **Exact posterior known** → every error is measurable
    - **Training target: the true $\theta$** (loss = how likely the true $\theta$ is under the predicted Gaussian); the network *never sees the
      exact posterior*. The exact posterior is used **only for evaluation** (section 1 explains why both fit together)

    **The model: L, seed 0** (slice 009)
    - layout pool + precision features ($1/\sigma_i^2$, $y_i/\sigma_i^2$ per bin); 1M steps of 512 spectra; trained on $R \in [0.5, 100]$
    - the only model that passes the 007 rule
    - **seed 1** (*L s1*: same settings; other initial weights, training spectra, validation set): light and dashed where shown →
      *the gap between the seeds = how much a result is chance*
    - seed 0 chosen by its validation KL (0.0029 vs 0.0032), not by the test sets

    Nothing retrained: saved evaluations + the saved models run again on the test sets (`runs/2026_12_09_stage0a_examples/`,
    `runs/2026_12_09_stage0a_best/`)

    Sections: 0 how the data are generated · 1 single spectra · 2 where the errors remain · 3 beyond the training range ·
    4 accuracy and calibration · 5 do the members disagree when the model is wrong? · 6 comparison with the earlier runs
    """)


@app.cell
def _(RUNS, json, np):
    def load_run(d):
        out = dict(summ=json.loads((d / "eval/summary.json").read_text()), arr=dict(np.load(d / "eval/arrays.npz")),
                   meta=json.loads((d / "meta.json").read_text()))
        _ns = d / "eval/new_sets.npz"
        out["new"] = dict(np.load(_ns)) if _ns.exists() else None
        return out

    DATA = {name: load_run(r["dir"]) for name, r in RUNS.items()}
    # 50 example spectra per test set with every member's posterior (runs/2026_12_09_stage0a_examples/examples.py, inference with the saved weights)
    EX = {name: dict(np.load(f"runs/2026_12_09_stage0a_examples/out/{'__'.join(r['dir'].parts[-2:])}.npz")) for name, r in RUNS.items()}
    N_EX = EX["L s0"]["ex_A__theta"].shape[0]
    return DATA, EX, N_EX


@app.cell
def _(DATA, np):
    # regenerate test set A exactly as eval0a does (numpy only, no network) to get each spectrum's exact posterior width
    from source_jax.binning import layouts as LY
    from source_jax.binning.eval0a import R_RANGE_A, SEEDS
    from source_jax.binning.toy import PRIOR_SD, Toy, exact_posterior, noise_sd, simulate_np, template

    TOY = Toy.make()
    _rng = np.random.default_rng(SEEDS["A"])
    _lays = [LY.random_layout(_rng, r_range=R_RANGE_A) for _ in range(DATA["L s0"]["arr"]["A__kl"].size)]
    _LO, _HI, _M = LY.pad(_lays)
    _sim = simulate_np(TOY, _LO, _HI, _M, _rng)
    _em, _ec = exact_posterior(_sim["fbar"], _sim["y"], _sim["sigma"], _M)
    assert np.allclose(_sim["theta"], DATA["L s0"]["arr"]["A__theta"]), "regenerated set A differs from the evaluated one"
    # exact posterior sd relative to the prior sd (small = the spectrum is very informative)
    A_EXACT_SD_REL = np.sqrt(np.einsum("bii->bi", _ec)) / PRIOR_SD
    return A_EXACT_SD_REL, LY, TOY, exact_posterior, noise_sd, template


@app.cell
def _(INK, alt, np, pl):
    K68 = float(np.sqrt(-2 * np.log(1 - 0.683)))  # radius of the joint 68.3 % region of a 2-d Gaussian in sd units

    def ellipse(mean, cov, k=K68, n=90):
        """Points of the k-sigma contour of a 2-d Gaussian."""
        t = np.linspace(0, 2 * np.pi, n)
        return mean[None, :] + k * (np.linalg.cholesky(cov) @ np.stack([np.cos(t), np.sin(t)])).T

    def whiten(mean, cov, ref_mean, ref_cov):
        """Mean and covariance in the coordinates where the reference Gaussian is the unit circle."""
        Li = np.linalg.inv(np.linalg.cholesky(ref_cov))
        return Li @ (mean - ref_mean), Li @ cov @ Li.T

    def kl_split(arr, prefix):
        """KL(exact || net) per spectrum, split into a position part (mean offset) and a shape part (widths, correlation).
        Computed in units of the exact sd from the saved per-spectrum ratios; the sum reproduces the saved KL."""
        s = arr[f"{prefix}__sd_ratio"]
        re_ = arr[f"{prefix}__rho_exact"]
        rn = re_ + arr[f"{prefix}__rho_err"]
        d = arr[f"{prefix}__mean_err_sd"]
        Se = np.stack([np.stack([np.ones_like(re_), re_], -1), np.stack([re_, np.ones_like(re_)], -1)], -2)
        off = rn * s[:, 0] * s[:, 1]
        Sn = np.stack([np.stack([s[:, 0] ** 2, off], -1), np.stack([off, s[:, 1] ** 2], -1)], -2)
        iSn = np.linalg.inv(Sn)
        pos = 0.5 * np.einsum("bi,bij,bj->b", d, iSn, d)
        shape = 0.5 * (np.einsum("bij,bji->b", iSn, Se) - 2 + np.linalg.slogdet(Sn)[1] - np.linalg.slogdet(Se)[1])
        return pos, shape

    def binned(x, y, n=10, q=(0.25, 0.5, 0.75)):
        """Equal-count bins of x; per bin: median x and quantiles of y."""
        order = np.argsort(x)
        rows = []
        for idx in np.array_split(order, n):
            qs = np.quantile(y[idx], q)
            rows.append(dict(x=float(np.median(x[idx])), lo=float(qs[0]), med=float(qs[1]), hi=float(qs[2])))
        return rows

    def marker_key(items):
        """Hand-made key for the point markers: items = [(label, shape, filled)]. Vega-Lite cannot draw
        filled and open symbols in one automatic legend (it hides the symbol outline when the fill is encoded)."""
        df = pl.DataFrame([dict(i=k, label=l, shape=sh, fill=INK if f else "transparent") for k, (l, sh, f) in enumerate(items)])
        y = alt.Y("i:O", axis=None)
        pts = alt.Chart(df).mark_point(stroke=INK, strokeWidth=1.6, size=90, opacity=1).encode(
            x=alt.value(8), y=y, shape=alt.Shape("shape:N", scale=None), fill=alt.Fill("fill:N", scale=None))
        txt = alt.Chart(df).mark_text(align="left", fontSize=11, color=INK).encode(x=alt.value(20), y=y, text="label:N")
        return alt.layer(pts, txt).properties(width=190, height=20 * len(items), view=alt.ViewBackground(stroke=None))

    return binned, ellipse, kl_split, marker_key, whiten


@app.cell
def _(mo):
    mo.md(r"""
    ## 0. How the data are generated

    One example = one simulated spectrum: **draw $\theta$ → spectrum $d(\lambda)$ → draw a binning → average $d$ over each bin → add noise.**
    Training spectra are generated on the fly; the test sets come from fixed seeds and are never used in training.

    ### 0.1 The spectrum

    $$d(\lambda) = r + a\, f(\lambda), \qquad 0.5 \le \lambda \le 9.5\ \mu\text{m}$$

    - **$\lambda$: wavelength** in µm (0.5–9.5 µm) · **$d(\lambda)$: transit depth** at that wavelength (the fraction of starlight blocked
      during the transit; arbitrary units here)
    - **$r$**: flat continuum level · **$a$**: band strength · **$f$**: a fixed template, the same for every spectrum

    $$f(\lambda) = \Big[\,e^{-\frac{1}{2}\left(\frac{\lambda-2.05}{0.32}\right)^2} + 0.5\, e^{-\frac{1}{2}\left(\frac{\lambda-6.5}{1.2}\right)^2}\Big]
    \cdot\Big[\,1 + 0.28\cos\left(2\pi\lambda / 0.11\right)\Big]$$

    - **envelope** (first bracket): a narrow band at 2.05 µm, a wide, weaker band at 6.5 µm
    - **lines** (second bracket): ±28 % with period 0.11 µm → *resolved only by bins narrower than ≈ 0.05 µm*; wider bins average them out,
      like unresolved molecular lines
    - **physics:** the weak-band limit of a transmission spectrum. Apparent radius $\approx H \ln(\text{opacity}) + \text{const}$; continuum
      $\kappa_c$ plus a weak band $X\kappa_b$: $\ln(\kappa_c + X\kappa_b) \approx \ln\kappa_c + X\kappa_b/\kappa_c$ → depth $\approx r + a f$
      with *$a \propto$ scale height × abundance*
    - made up for Fig. 1 of the plan (not a real molecule)
    - **prior:** $r \sim N(1, 0.35^2)$, $a \sim N(1, 0.45^2)$, independent
    """)


@app.cell
def _(GREY, INK, TOY, alt, np, pl):
    _g, _f = TOY.grid[::12], TOY.f[::12]
    _env = np.exp(-0.5 * ((_g - 2.05) / 0.32) ** 2) + 0.5 * np.exp(-0.5 * ((_g - 6.5) / 1.2) ** 2)
    _dom = ["f(λ)", "envelope"]
    _tdf = pl.concat([pl.DataFrame({"λ": _g, "value": _f, "curve": "f(λ)"}), pl.DataFrame({"λ": _g, "value": _env, "curve": "envelope"})])
    _tmpl = alt.Chart(_tdf).mark_line(strokeWidth=1.2).encode(
        x=alt.X("λ:Q", title="wavelength λ (µm)"), y=alt.Y("value:Q", title="f(λ)"),
        color=alt.Color("curve:N", scale=alt.Scale(domain=_dom, range=[INK, "#f47230"]), legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("curve:N", scale=alt.Scale(domain=_dom, range=[[1, 0], [5, 3]]), legend=None),
        detail="curve:N").properties(width=430, height=200, title="template f(λ)")
    _zm = (TOY.grid > 1.5) & (TOY.grid < 2.6)
    _zoom = alt.Chart(pl.DataFrame({"λ": TOY.grid[_zm][::2], "f": TOY.f[_zm][::2]})).mark_line(color=INK, strokeWidth=1.5).encode(
        x=alt.X("λ:Q", title="wavelength λ (µm)", scale=alt.Scale(domain=[1.5, 2.6])), y=alt.Y("f:Q", title="f(λ)")).properties(
        width=280, height=200, title="zoom: the lines (period 0.11 µm)")
    _th = np.array([1.0, 1.0]) + np.array([0.35, 0.45]) * np.random.default_rng(5).standard_normal((12, 2))
    _draws = alt.Chart(pl.concat([pl.DataFrame({"λ": TOY.grid[::30], "depth": _r + _a * TOY.f[::30], "draw": f"r={_r:.2f}, a={_a:.2f}"})
                                  for _r, _a in _th])).mark_line(color=GREY, strokeWidth=1, opacity=0.8).encode(
        x=alt.X("λ:Q", title="wavelength λ (µm)"), y=alt.Y("depth:Q", title="d(λ)"), detail="draw:N", tooltip=["draw"]).properties(
        width=430, height=200, title="12 spectra with θ drawn from the prior")
    alt.hconcat(_tmpl, _zoom, _draws)


@app.cell
def _(mo):
    mo.md(r"""
    ### 0.2 Bins and noise

    For each bin $i$ with edges $[lo_i, hi_i]$:

    $$\bar f_i = \frac{1}{hi_i - lo_i}\int_{lo_i}^{hi_i} f(\lambda)\, d\lambda, \qquad
    y_i = r + a\,\bar f_i + \sigma_i\,\varepsilon_i, \qquad \varepsilon_i \sim N(0, 1)\ \text{independent}$$

    $$\sigma_i = 0.075\,\sqrt{\frac{0.3\ \mu\text{m}}{hi_i - lo_i}}\; m, \qquad \ln m \sim U(\ln 0.5,\ \ln 2)$$

    - **$\bar f_i$: top-hat bin average** (an ideal instrument), computed exactly
    - **photon noise:** $\sigma_i \propto 1/\sqrt{\Delta\lambda_i}$: a wider bin collects more light; independent between bins
    - **exposure $m$:** one per spectrum, scales all $\sigma_i$ together (factor 4 between best and worst); independent of $\theta$
    - **the network gets $(lo_i, hi_i, y_i, \sigma_i)$ for every bin**; it never sees $r$, $a$, $\bar f_i$ or $m$
    """)


@app.cell
def _(GREY, INK, LY, TOY, alt, noise_sd, np, pl):
    _lo, _hi = LY.from_edges(LY.log_edges(1.4, 2.9, 6.0))
    _fb = TOY.fbar(_lo, _hi)
    _sg = noise_sd(_hi - _lo, 1.0)
    _y = 1.0 + _fb + _sg * np.random.default_rng(4).standard_normal(_lo.size)
    _zm = (TOY.grid > 1.35) & (TOY.grid < 2.95)
    _x = alt.X("λ:Q", title="wavelength λ (µm)", scale=alt.Scale(domain=[1.35, 2.95]))
    _curve = alt.Chart(pl.DataFrame({"λ": TOY.grid[_zm][::2], "d": (1.0 + TOY.f[_zm])[::2]})).mark_line(color=GREY, strokeWidth=1).encode(
        x=_x, y=alt.Y("d:Q", title="depth", scale=alt.Scale(zero=False)))
    _b = pl.DataFrame({"lo": _lo, "hi": _hi, "c": 0.5 * (_lo + _hi), "avg": 1.0 + _fb, "y": _y, "ylo": _y - _sg, "yhi": _y + _sg})
    _avg = alt.Chart(_b).mark_rule(color=INK, strokeWidth=2, strokeDash=[5, 3]).encode(x="lo:Q", x2="hi:Q", y="avg:Q")
    _meas = alt.Chart(_b).mark_rule(color="#257de0", strokeWidth=3).encode(x="lo:Q", x2="hi:Q", y="y:Q")
    _err = alt.Chart(_b).mark_rule(color="#257de0", strokeWidth=1.5).encode(x="c:Q", y="ylo:Q", y2="yhi:Q")
    _zoom = (_curve + _avg + _meas + _err).properties(
        width=470, height=240, title="r = a = 1: spectrum (grey) · bin average f̄ (dashed) · measured y ± σ (blue)")
    _w = np.geomspace(0.005, 9.0, 100)
    _sdf = pl.concat([pl.DataFrame({"w": _w, "σ": noise_sd(_w, _m), "m": f"m = {_m}"}) for _m in (0.5, 1.0, 2.0)])
    _sig = alt.Chart(_sdf).mark_line(strokeWidth=2).encode(
        x=alt.X("w:Q", title="bin width Δλ (µm)", scale=alt.Scale(type="log")), y=alt.Y("σ:Q", title="noise σ per bin", scale=alt.Scale(type="log")),
        color=alt.Color("m:N", scale=alt.Scale(range=["#257de0", INK, "#f47230"]), legend=alt.Legend(orient="top", title=None))).properties(
        width=300, height=240, title="noise per bin: σ ∝ 1/√width, × exposure m")
    alt.hconcat(_zoom, _sig).resolve_scale(color="independent")


@app.cell
def _(mo):
    mo.md(r"""
    ### 0.3 Random binnings ("layouts")

    Every training spectrum gets a new random binning:
    1. **range:** the full 0.5–9.5 µm (50 %) or a random sub-range at least 1.5 µm wide
    2. **resolution:** $R = \lambda/\Delta\lambda$ log-uniform in $[R_\text{min}, R_\text{max}]$; log-spaced edges ($\Delta\lambda/\lambda \approx 1/R$)
       → 1 to ≈ 300 bins at $R \le 100$
    3. **jitter:** inner edges moved by up to ±30 % of a neighbouring bin's width
    4. **merges** (50 % of layouts): random neighbours merged into one bin
    5. **dropped bins** (50 %): random bins removed → gaps
    6. **one block gap** (30 %): up to $n/3$ consecutive bins removed

    - training range: **$R \in [0.5, 100]$** for every run here except step 0 ($[0.5, 300]$)
    - pool runs (P, F, L): layouts drawn once into a pool of 1–4 M and reused; *$\theta$, $m$ and the noise are always fresh*
    """)


@app.cell
def _(GREY, LY, TOY, alt, noise_sd, np, pl):
    _rng = np.random.default_rng(21)
    _rows = []
    for _k in range(12):
        _lo, _hi = LY.random_layout(_rng, r_range=(0.5, 100.0))
        _rows += [{"row": f"layout {_k + 1}: {_lo.size} bin{'s' if _lo.size != 1 else ''}", "lo": a, "hi": b} for a, b in zip(_lo, _hi)]
    _order = list(dict.fromkeys(r["row"] for r in _rows))
    _bar = alt.Chart(pl.DataFrame(_rows)).mark_rect(color="#257de0", stroke="white", strokeWidth=1.2).encode(
        x=alt.X("lo:Q", title="wavelength λ (µm)", scale=alt.Scale(domain=[0.5, 9.5])), x2="hi:Q",
        y=alt.Y("row:N", sort=_order, title=None)).properties(width=700, height=20 * len(_order),
                                                              title="12 random training layouts, R in [0.5, 100] (each box = one bin)")
    # what the network sees: six training examples
    _rng = np.random.default_rng(31)
    _charts = []
    for _k in range(6):
        _lo, _hi = LY.random_layout(_rng, r_range=(0.5, 100.0))
        _th = np.array([1.0, 1.0]) + np.array([0.35, 0.45]) * _rng.standard_normal(2)
        _m = float(np.exp(_rng.uniform(np.log(0.5), np.log(2.0))))
        _sg = noise_sd(_hi - _lo, _m)
        _y = _th[0] + _th[1] * TOY.fbar(_lo, _hi) + _sg * _rng.standard_normal(_lo.size)
        _c = pl.DataFrame({"λ": TOY.grid[::12], "d": _th[0] + _th[1] * TOY.f[::12]})
        _b = pl.DataFrame({"lo": _lo, "hi": _hi, "c": 0.5 * (_lo + _hi), "y": _y, "ylo": _y - _sg, "yhi": _y + _sg})
        _x = alt.X("λ:Q", title="λ (µm)", scale=alt.Scale(domain=[0.5, 9.5]))
        _line = alt.Chart(_c).mark_line(color=GREY, strokeWidth=1).encode(x=_x, y=alt.Y("d:Q", title="depth", scale=alt.Scale(zero=False)))
        _h = alt.Chart(_b).mark_rule(color="#257de0", strokeWidth=2.5).encode(x="lo:Q", x2="hi:Q", y="y:Q")
        _v = alt.Chart(_b).mark_rule(color="#257de0", strokeWidth=1).encode(x="c:Q", y="ylo:Q", y2="yhi:Q")
        _charts.append((_line + _h + _v).properties(width=300, height=170, title=f"{_lo.size} bin{'s' if _lo.size != 1 else ''} · r={_th[0]:.2f}, a={_th[1]:.2f} · m={_m:.2f}"))
    alt.vconcat(_bar, alt.hconcat(*_charts[:3]), alt.hconcat(*_charts[3:])).properties(
        title=alt.TitleParams("six training examples: blue = what the network sees (y ± σ per bin), grey = the true spectrum (not seen)",
                              anchor="start", orient="bottom", fontSize=12, fontWeight="normal"))


@app.cell
def _(mo):
    mo.md(r"""
    ### 0.4 Test sets (fixed seeds, never used in training)

    $\theta$ from the prior, fresh noise and exposure; the network's answer is compared with the exact posterior on every spectrum.

    | set | spectra | binning | role |
    |---|---|---|---|
    | **A** | 2000 | random layouts, $R \in [1, 100]$ (training distribution) | 007 pass test |
    | **B fine** | 1000 | fixed layout of plan Fig. 1: 20 bins | 007 pass test |
    | **B coarse** | 1000 | fixed layout of plan Fig. 1: 4 bins (edges 0.5, 2.2, 4.0, 6.0, 9.5 µm) | 007 pass test |
    | C | 1000 | random layouts, $R \in [150, 300]$ (finer than training) | reported |
    | D | 1000 | one bin over 0.5–9.5 µm | reported |
    | E | the spectra of A | neighbouring bins merged ($y$ averaged, $\sigma$ propagated) | reported: merging must not narrow the posterior |
    | C2 | 1000 | random layouts, $R \in [300, 1000]$ | reported (slice 009) |
    | S | 400 per bin number | regular full-range layouts with 1 … 3000 bins, same $\theta$ at every bin number | reported (slice 009) |
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Single spectra up close

    First 50 spectra of each test set (A: random layouts; B fine / coarse: the fixed layouts of plan Fig. 1).

    - **Left:** measured depth $y_i \pm \sigma_i$ per bin (blue), true fine spectrum (grey), true bin averages (black ticks)
    - **Middle:** posterior of $(r, a)$, 68 % contours
      - exact: black dashed · L (ensemble): thick · its 5 members: thin
      - ◆ true $\theta$ (filled) · ○ network estimate (ensemble mean) · □ exact posterior mean
    - **Right:** the same in units of the exact posterior (exact = unit circle at the origin) → *small differences become visible*
    """)


@app.cell
def _(N_EX, mo):
    set_pick = mo.ui.dropdown({"A: random layouts": "A", "B fine (Fig. 1)": "B_fine", "B coarse (Fig. 1)": "B_coarse"},
                              value="A: random layouts", label="Test set")
    idx_pick = mo.ui.slider(0, N_EX - 1, value=0, label=f"Spectrum (0–{N_EX - 1})", show_value=True)
    mo.hstack([set_pick, idx_pick], justify="start", gap=2)
    return idx_pick, set_pick


@app.cell
def _(
    BEST,
    EX,
    GREY,
    INK,
    RUN_COLOR,
    alt,
    ellipse,
    idx_pick,
    marker_key,
    np,
    pl,
    set_pick,
    template,
    whiten,
):
    _s, _i = set_pick.value, idx_pick.value
    _runs = [BEST]
    _a = EX[_runs[0]]
    _m = _a[f"ex_{_s}__M"][_i]
    _lo, _hi = _a[f"ex_{_s}__LO"][_i][_m], _a[f"ex_{_s}__HI"][_i][_m]
    _y, _sg, _fb = _a[f"ex_{_s}__y"][_i][_m], _a[f"ex_{_s}__sigma"][_i][_m], _a[f"ex_{_s}__fbar"][_i][_m]
    _th = _a[f"ex_{_s}__theta"][_i]
    _bins = pl.DataFrame(dict(lo=_lo, hi=_hi, mid=0.5 * (_lo + _hi), y=_y, ylo=_y - _sg, yhi=_y + _sg, true=_th[0] + _th[1] * _fb))
    _lam = np.linspace(0.5, 9.5, 3000)
    _fine = pl.DataFrame(dict(lam=_lam, d=_th[0] + _th[1] * template(_lam)))
    _x = alt.X("lam:Q", title="wavelength λ (µm)", scale=alt.Scale(domain=[0.5, 9.5]))
    _spec = alt.layer(
        alt.Chart(_fine).mark_line(color=GREY, strokeWidth=1).encode(x=_x, y=alt.Y("d:Q", title="depth")),
        alt.Chart(_bins).mark_rect(color="#257de0", opacity=0.25).encode(x="lo:Q", x2="hi:Q", y="ylo:Q", y2="yhi:Q"),
        alt.Chart(_bins).mark_rule(color="#257de0", strokeWidth=1.5).encode(x="lo:Q", x2="hi:Q", y="y:Q",
                                                                             tooltip=["lo", "hi", "y", "true"]),
        alt.Chart(_bins).mark_tick(color=INK, thickness=2, size=8).encode(x="mid:Q", y="true:Q"),
    ).properties(width=520, height=300, title=f"set {_s}, spectrum {_i}: {int(_m.sum())} bins, θ = ({_th[0]:.3f}, {_th[1]:.3f})")

    _em, _ec = _a[f"ex_{_s}__exact_mean"][_i], _a[f"ex_{_s}__exact_cov"][_i]
    _rows, _wrows = [], []
    def _add(rows, run, part, pts):
        rows += [dict(run=run, part=part, k=k, r=float(p[0]), a=float(p[1])) for k, p in enumerate(pts)]
    _add(_rows, "exact", "exact", ellipse(_em, _ec))
    _add(_wrows, "exact", "exact", ellipse(np.zeros(2), np.eye(2)))
    for _r in _runs:
        _d = EX[_r]
        _add(_rows, _r, "ensemble", ellipse(_d[f"ex_{_s}__mix_mean"][_i], _d[f"ex_{_s}__mix_cov"][_i]))
        _add(_wrows, _r, "ensemble", ellipse(*whiten(_d[f"ex_{_s}__mix_mean"][_i], _d[f"ex_{_s}__mix_cov"][_i], _em, _ec)))
        for _k in range(_d[f"ex_{_s}__means"].shape[0]):
            _mk, _ck = _d[f"ex_{_s}__means"][_k, _i], _d[f"ex_{_s}__covs"][_k, _i]
            _add(_rows, _r, f"member {_k}", ellipse(_mk, _ck))
            _add(_wrows, _r, f"member {_k}", ellipse(*whiten(_mk, _ck, _em, _ec)))
    _dom = ["exact"] + _runs
    _rng = [INK] + [RUN_COLOR[r] for r in _runs]
    _tw = whiten(_th, np.eye(2) * 0, _em, _ec)[0]
    # point estimates: the network's (ensemble mean, one per run) and the exact posterior mean (the best estimate the data allow)
    _marks, _wmarks = [], []
    _marks.append(dict(run="exact", what="exact posterior mean", r=float(_em[0]), a=float(_em[1])))
    _wmarks.append(dict(run="exact", what="exact posterior mean", r=0.0, a=0.0))
    for _r in _runs:
        _mm = EX[_r][f"ex_{_s}__mix_mean"][_i]
        _marks.append(dict(run=_r, what="network estimate (ensemble mean)", r=float(_mm[0]), a=float(_mm[1])))
        _wm = whiten(_mm, np.zeros((2, 2)), _em, _ec)[0]
        _wmarks.append(dict(run=_r, what="network estimate (ensemble mean)", r=float(_wm[0]), a=float(_wm[1])))
    _what = ["true θ (to be estimated)", "network estimate (ensemble mean)", "exact posterior mean"]

    def _post(rows, truth, marks, title, xt, yt):
        df = pl.DataFrame(rows).with_columns(pl.col("part").is_in(["exact", "ensemble"]).alias("main"),
                                             (pl.col("run") + " " + pl.col("part")).alias("line"))
        base = alt.Chart(df).encode(x=alt.X("r:Q", title=xt, scale=alt.Scale(zero=False)), y=alt.Y("a:Q", title=yt, scale=alt.Scale(zero=False)),
                                    color=alt.Color("run:N", scale=alt.Scale(domain=_dom, range=_rng), title=None),
                                    detail="line:N", order="k:Q")
        main = base.transform_filter("datum.main").mark_line(strokeWidth=2.2).encode(
            strokeDash=alt.condition("datum.run == 'exact'", alt.value([6, 3]), alt.value([1, 0])))
        mem = base.transform_filter("!datum.main").mark_line(strokeWidth=0.8, opacity=0.5)
        _tdf = pl.DataFrame(dict(r=[float(truth[0])], a=[float(truth[1])], what=["true θ (to be estimated)"], run=["exact"]))
        _mdf = pl.concat([_tdf.select("run", "what", "r", "a"), pl.DataFrame(marks).select("run", "what", "r", "a")])
        tr = alt.Chart(_mdf).mark_point(strokeWidth=2.2, opacity=1).encode(
            x="r:Q", y="a:Q", shape=alt.Shape("what:N", scale=alt.Scale(domain=_what, range=["diamond", "circle", "square"]), legend=None),
            stroke=alt.Stroke("run:N", scale=alt.Scale(domain=_dom, range=_rng), legend=None),
            fill=alt.Fill("what:N", scale=alt.Scale(domain=_what, range=[INK if w.startswith("true θ") else "transparent" for w in _what]), legend=None),
            size=alt.Size("what:N", scale=alt.Scale(domain=_what, range=[200, 150, 130]), legend=None),
            tooltip=["what", "run", alt.Tooltip("r:Q", format=".4f"), alt.Tooltip("a:Q", format=".4f")])
        lab = alt.Chart(_tdf).mark_text(align="left", dx=10, dy=-8, fontSize=12, fontWeight="bold", color=INK).encode(
            x="r:Q", y="a:Q", text=alt.value("true θ"))
        return alt.layer(mem, main, tr, lab).properties(width=300, height=300, title=title)

    _p1 = _post(_rows, _th, _marks, "posterior of (r, a), 68 % contours", "r", "a")
    _p2 = _post(_wrows, _tw, _wmarks, "in units of the exact posterior", "r (exact-posterior units)", "a (exact-posterior units)")
    alt.hconcat(_spec, _p1, _p2, marker_key([(w, s_, w.startswith("true θ")) for w, s_ in zip(_what, ["diamond", "circle", "square"])])
                ).resolve_scale(color="shared")


@app.cell
def _(mo):
    mo.md(r"""
    **True $\theta$, exact posterior, and what the network is trained on**

    How the exact posterior is computed (from the noisy spectrum only, *never from $\theta$*):
    - model: $y_i = r + a\,\bar f_i + \sigma_i\varepsilon_i$ with $\sigma_i$ known → a straight line in $\bar f_i$ with intercept $r$ and slope $a$
    - **weighted straight-line fit** of the depths $y_i$ against the bin averages $\bar f_i$ (weights $1/\sigma_i^2$)
    - **plus the prior** ($r \approx 1.0 \pm 0.35$, $a \approx 1.0 \pm 0.45$), like two extra measurements; matters only for uninformative spectra
    - linear model + Gaussian noise → the posterior is exactly Gaussian, in closed form; its width = how precisely *this* spectrum pins down $(r, a)$

    True $\theta$ vs exact posterior mean:
    - ◆ **true $\theta$**: what the spectrum was simulated with, before the noise
    - □ **exact posterior mean ≈ true $\theta$ + this spectrum's noise passed through the fit** (+ a small pull towards the prior)
    - *$\theta$ is not a function of the spectrum, the posterior mean is*: different $\theta$ can produce the same noisy spectrum
    - chart below: the same $\theta$ and bins with 2000 new noise draws → the exact means scatter around $\theta$ by about the posterior width

    **Training target: the true $\theta$.** The network never sees the exact posterior.
    - loss: how likely the true $\theta$ is under the Gaussian the network predicts (Gaussian NLL)
    - spectra that look alike came from somewhat different $\theta$; for such a spectrum the loss is smallest when
      - the predicted mean = **the average of those $\theta$** = the posterior mean
      - the predicted width = **their spread** = the posterior width
    - → **training on the true $\theta$ teaches the network the exact posterior**; hitting the true $\theta$ itself is impossible, the
      information is not in the spectrum

    **Evaluation: against the exact posterior** (possible only in this toy)
    - separates the network's own error from the error no method can avoid
    - against the true $\theta$, even a perfect network misses by about one posterior width on every spectrum
    - the true $\theta$ is still used for the coverage check: inside the 68 % contour for 68 % of the spectra (L on set A: 0.686)
    - for real spectra only the true $\theta$ and the coverage will be available
    """)


@app.cell
def _(
    BEST,
    EX,
    INK,
    RUN_COLOR,
    alt,
    ellipse,
    exact_posterior,
    idx_pick,
    marker_key,
    mo,
    np,
    pl,
    set_pick,
):
    # the same theta and bins as the chosen spectrum, with new noise: where does the exact posterior mean land?
    _s, _i = set_pick.value, idx_pick.value
    _runs = [BEST]
    _a = EX[_runs[0]]
    _m = _a[f"ex_{_s}__M"][_i]
    _fb, _sg, _th = _a[f"ex_{_s}__fbar"][_i][_m], _a[f"ex_{_s}__sigma"][_i][_m], _a[f"ex_{_s}__theta"][_i]
    _n = 2000
    _Y = _th[0] + _th[1] * _fb[None] + _sg[None] * np.random.default_rng(0).standard_normal((_n, _fb.size))
    _M, _C = exact_posterior(np.repeat(_fb[None], _n, 0), _Y, np.repeat(_sg[None], _n, 0))
    _d = _M - _th
    _inside = float(np.mean(np.einsum("bi,bij,bj->b", _d, np.linalg.inv(_C), _d) <= -2 * np.log(1 - 0.683)))
    _em, _ec = _a[f"ex_{_s}__exact_mean"][_i], _a[f"ex_{_s}__exact_cov"][_i]
    _what = ["exact mean, new noise draw", "true θ", "exact posterior mean", "network estimate"]
    _cloud = pl.DataFrame(dict(r=_M[:, 0], a=_M[:, 1]))
    _cont = pl.DataFrame([dict(k=k, r=float(p[0]), a=float(p[1])) for k, p in enumerate(ellipse(_em, _ec))])
    _pts = [dict(what="true θ", run="exact", r=float(_th[0]), a=float(_th[1])),
            dict(what="exact posterior mean", run="exact", r=float(_em[0]), a=float(_em[1]))]
    _pts += [dict(what="network estimate", run=r, r=float(EX[r][f"ex_{_s}__mix_mean"][_i][0]), a=float(EX[r][f"ex_{_s}__mix_mean"][_i][1]))
             for r in _runs]
    _x = alt.X("r:Q", title="r", scale=alt.Scale(zero=False))
    _y = alt.Y("a:Q", title="a", scale=alt.Scale(zero=False))
    _c1 = alt.Chart(_cloud).mark_circle(size=6, opacity=0.25, color="#9aa0a6").encode(x=_x, y=_y)
    _c2 = alt.Chart(_cont).mark_line(color=INK, strokeDash=[6, 3], strokeWidth=2).encode(x=_x, y=_y, order="k:Q")
    _c3 = alt.Chart(pl.DataFrame(_pts)).mark_point(strokeWidth=2.2, opacity=1).encode(
        x=_x, y=_y,
        shape=alt.Shape("what:N", scale=alt.Scale(domain=_what[1:], range=["diamond", "square", "circle"]), legend=None),
        size=alt.Size("what:N", scale=alt.Scale(domain=_what[1:], range=[220, 140, 150]), legend=None),
        stroke=alt.Stroke("run:N", scale=alt.Scale(domain=["exact"] + _runs, range=[INK] + [RUN_COLOR[r] for r in _runs]), legend=alt.Legend(symbolType="stroke", symbolStrokeWidth=2.5), title=None),
        fill=alt.Fill("what:N", scale=alt.Scale(domain=_what[1:], range=[INK if w.startswith("true θ") else "transparent" for w in _what[1:]]), legend=None),
        tooltip=["what", "run", alt.Tooltip("r:Q", format=".4f"), alt.Tooltip("a:Q", format=".4f")])
    _sd = np.sqrt(np.diag(_ec))
    mo.vstack([
        alt.hconcat(alt.layer(_c1, _c2, _c3).properties(width=440, height=400,
                                                        title=f"set {_s}, spectrum {_i}: the same θ and bins with {_n} new noise draws"),
                    marker_key([("true θ", "diamond", True), ("exact posterior mean", "square", False), ("network estimate", "circle", False)])),
        mo.md(rf"""
    - **grey dots:** exact posterior means for {_n} new noise draws on the same $\theta$ and bins → *they scatter around ◆ the true $\theta$*
      (spread {_M[:, 0].std():.3f} in $r$, {_M[:, 1].std():.3f} in $a$; posterior width {_sd[0]:.3f}, {_sd[1]:.3f})
    - **dashed contour, □:** exact posterior of *this* noise draw (the test spectrum); ○ the networks' estimates *sit on □, not on ◆*
    - ◆ inside the 68 % contour in {_inside:.0%} of the draws
    """),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    All 50 spectra of the chosen set (title: spectrum number, number of bins), in units of the exact posterior:
    - dashed circle and □ at the origin: exact
    - ◆ true $\theta$: about 68 % inside the circle
    - ○ L's estimate: *should sit on* □
    """)


@app.cell
def _(
    BEST,
    EX,
    INK,
    RUN_COLOR,
    alt,
    ellipse,
    marker_key,
    np,
    pl,
    set_pick,
    whiten,
):
    _s = set_pick.value
    _runs = [BEST]
    _a0 = EX[_runs[0]]
    _rows = []
    for _i in range(_a0[f"ex_{_s}__exact_mean"].shape[0]):
        _em, _ec = _a0[f"ex_{_s}__exact_mean"][_i], _a0[f"ex_{_s}__exact_cov"][_i]
        _nb = int(_a0[f"ex_{_s}__M"][_i].sum())
        _lab = f"{_i} ({_nb} bins)"
        _rows += [dict(sp=_lab, run="exact", kind="line", k=k, r=float(p[0]), a=float(p[1])) for k, p in enumerate(ellipse(np.zeros(2), np.eye(2)))]
        _t = whiten(_a0[f"ex_{_s}__theta"][_i], np.zeros((2, 2)), _em, _ec)[0]
        _rows.append(dict(sp=_lab, run="exact", kind="true θ", k=0, r=float(_t[0]), a=float(_t[1])))
        for _r in _runs:
            _d = EX[_r]
            _m, _c = whiten(_d[f"ex_{_s}__mix_mean"][_i], _d[f"ex_{_s}__mix_cov"][_i], _em, _ec)
            _rows += [dict(sp=_lab, run=_r, kind="line", k=k, r=float(p[0]), a=float(p[1])) for k, p in enumerate(ellipse(_m, _c))]
            _rows.append(dict(sp=_lab, run=_r, kind="network estimate", k=0, r=float(_m[0]), a=float(_m[1])))
        _rows.append(dict(sp=_lab, run="exact", kind="exact posterior mean", k=0, r=0.0, a=0.0))
    _df = pl.DataFrame(_rows)
    _dom = ["exact"] + _runs
    _base = alt.Chart().encode(x=alt.X("r:Q", title="r (exact units)", scale=alt.Scale(domain=[-3.5, 3.5])),
                                  y=alt.Y("a:Q", title="a (exact units)", scale=alt.Scale(domain=[-3.5, 3.5])),
                                  color=alt.Color("run:N", scale=alt.Scale(domain=_dom, range=[INK] + [RUN_COLOR[r] for r in _runs]), legend=alt.Legend(symbolType="stroke", symbolStrokeWidth=2.5), title=None))
    _lines = _base.transform_filter("datum.kind == 'line'").mark_line(strokeWidth=1.8, clip=True).encode(
        detail="run:N", order="k:Q", strokeDash=alt.condition("datum.run == 'exact'", alt.value([6, 3]), alt.value([1, 0])))
    _kinds = ["true θ", "network estimate", "exact posterior mean"]
    _pts = _base.transform_filter("datum.kind != 'line'").mark_point(filled=False, strokeWidth=1.6, opacity=1, clip=True).encode(
        fill=alt.Fill("kind:N", scale=alt.Scale(domain=_kinds, range=[INK if w.startswith("true θ") else "transparent" for w in _kinds]), legend=None),
        shape=alt.Shape("kind:N", scale=alt.Scale(domain=_kinds, range=["diamond", "circle", "square"]), legend=None),
        size=alt.Size("kind:N", scale=alt.Scale(domain=_kinds, range=[70, 55, 45]), legend=None))
    alt.hconcat(alt.layer(_lines, _pts, data=_df).properties(width=135, height=135).facet(
        facet=alt.Facet("sp:N", title=None, sort=list(dict.fromkeys(_df["sp"].to_list())), header=alt.Header(labelFontSize=10)), columns=8),
        marker_key([(k, sh, k == "true θ") for k, sh in zip(_kinds, ["diamond", "circle", "square"])]))


@app.cell
def _(mo):
    mo.md(r"""
    Set A, the 50 spectra:
    - **L on top of the exact on almost all**; median KL of the 50: 0.0025
    - the largest misses: few-bin spectra (15, 30, 3: 2 bins; 4: 5 bins; 17: 4 bins; KL 0.016–0.024), shifted means rather than wrong shapes
    - the live notebook can switch set and spectrum; the static HTML shows set A only
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Where do the errors remain?

    - set A: 2000 spectra, random layouts from the training distribution
    - per spectrum: **KL** from the exact to the network posterior (0 = exact; 007 rule: median ≤ 0.05)
    - below: median KL in 10 equal-count groups, against
      - number of bins · median $R = \lambda/\Delta\lambda$ · exposure $m$ (noise $\propto m$) · $\sigma_r^\text{exact}/\sigma_r^\text{prior}$
        (small = informative) · true $a$
    - L s0; L s1 light dashed
    """)


@app.cell
def _(
    A_EXACT_SD_REL,
    BEST,
    BEST_S1,
    DATA,
    RUN_COLOR,
    S1_COLOR,
    alt,
    binned,
    pl,
):
    _runs = [BEST, BEST_S1]
    _a = DATA[BEST]["arr"]
    PROPS = {
        "number of bins": (_a["A__n_bins"].astype(float), True),
        "median R of the bins": (_a["A__R_median"], True),
        "exposure factor m (noise ∝ m)": (_a["A__exposure"], True),
        "exact σᵣ / prior σᵣ": (A_EXACT_SD_REL[:, 0], True),
        "true a": (_a["A__theta"][:, 1], False),
    }
    _charts = []
    for _p, (_x, _log) in PROPS.items():
        _rows = []
        for _r in _runs:
            for _b in binned(_x, DATA[_r]["arr"]["A__kl"]):
                _rows.append(dict(run=_r, **_b))
        _df = pl.DataFrame(_rows)
        _xs = alt.X("x:Q", title=_p, scale=alt.Scale(type="log" if _log else "linear", zero=False, nice=False),
                    axis=alt.Axis(labelOverlap="greedy", tickCount=5))
        _enc = dict(color=alt.Color("run:N", scale=alt.Scale(domain=_runs, range=[RUN_COLOR[BEST], S1_COLOR]), title=None))
        _ys = alt.Y("med:Q", title="median KL (per group)", scale=alt.Scale(type="log", domain=[0.001, 0.02]))
        _line = alt.Chart(_df).mark_line(point=True, strokeWidth=1.8).encode(x=_xs, y=_ys, **_enc,
                                                                             strokeDash=alt.condition("datum.run == 'L s1'", alt.value([4, 2]), alt.value([1, 0])),
                                                                             tooltip=["run", "x", "med", "lo", "hi"])
        _charts.append(_line.properties(width=230, height=230))
    alt.hconcat(*_charts)


@app.cell
def _(mo):
    mo.md(r"""
    - **flat in the number of bins and in $R$** (0.0027–0.0036 in every group); *every earlier run got worse with more bins*
    - **the error depends on the noise:** least noisy tenth 3.5× the KL of the noisiest (0.0087 vs 0.0025)
    - most informative spectra similar (0.0049 vs 0.0026); noise and information correlated (rank corr. 0.64) → *largely one effect*
    - higher at the edges of the prior in $a$ (0.004–0.006)
    """)


@app.cell
def _(BEST, BEST_S1, DATA, alt, kl_split, mo, np, pl):
    _runs = [BEST, BEST_S1]
    _parts = ["position (mean offset)", "shape (widths, correlation)"]
    _rows = []
    for _r in _runs:
        _arr = DATA[_r]["arr"]
        _pos, _shape = kl_split(_arr, "A")
        assert np.allclose(_pos + _shape, _arr["A__kl"], rtol=1e-4, atol=1e-6)
        _rows += [dict(run=_r, part=_parts[0], v=float(np.median(_pos))), dict(run=_r, part=_parts[1], v=float(np.median(_shape)))]
    _ch = alt.Chart(pl.DataFrame(_rows)).mark_point(filled=True, size=90).encode(
        y=alt.Y("run:N", sort=_runs, title=None),
        x=alt.X("v:Q", title="median over set A", scale=alt.Scale(type="log")),
        color=alt.Color("part:N", scale=alt.Scale(domain=_parts, range=["#257de0", "#f47230"]), title=None, legend=alt.Legend(orient="top")),
        shape=alt.Shape("part:N", scale=alt.Scale(domain=_parts, range=["circle", "square"]), legend=None),
        tooltip=["run", "part", alt.Tooltip("v:Q", format=".4f")]).properties(width=420, height=90)
    mo.vstack([
        mo.md(r"""
        **Position or shape?** KL of two Gaussians = *position* part (offset of the means) + *shape* part (widths, correlation).
        Median of each part over set A.
        """),
        _ch,
    ])


@app.cell
def _(mo):
    mo.md(r"""
    - **the position dominates:** 85 % of the summed KL (s1: 82 %); median position part 0.0025, shape part 0.0004
    - typical mean offset: 0.04 exact sd in $r$, 0.045 in $a$ (median)
    - widths: +0.7 % ($\sigma_r$), +0.9 % ($\sigma_a$) (median)
    """)


@app.cell
def _(
    A_EXACT_SD_REL,
    BEST,
    BEST_S1,
    DATA,
    RUN_COLOR,
    S1_COLOR,
    alt,
    binned,
    pl,
):
    _runs = [BEST, BEST_S1]
    _rows = []
    for _r in _runs:
        _sr = DATA[_r]["arr"]["A__sd_ratio"]
        for _j, _nm in enumerate(["σᵣ", "σₐ"]):
            for _b in binned(A_EXACT_SD_REL[:, 0], _sr[:, _j] - 1):
                _rows.append(dict(run=_r, width=_nm, **_b))
    _df = pl.DataFrame(_rows)
    _enc = dict(x=alt.X("x:Q", title="exact σᵣ / prior σᵣ (small = informative spectrum)", scale=alt.Scale(type="log", nice=False)),
                color=alt.Color("run:N", scale=alt.Scale(domain=_runs, range=[RUN_COLOR[BEST], S1_COLOR]), title=None))
    _zero = alt.Chart(pl.DataFrame(dict(y=[0.0]))).mark_rule(color="#555", strokeDash=[3, 3]).encode(y="y:Q")
    _panels = []
    for _nm in ["σᵣ", "σₐ"]:
        _d = _df.filter(pl.col("width") == _nm)
        _band = alt.Chart(_d).mark_area(opacity=0.15).encode(y=alt.Y("lo:Q", axis=alt.Axis(format="+%"), title=f"network {_nm} / exact − 1"), y2="hi:Q", **_enc)
        _line = alt.Chart(_d).mark_line(point=True).encode(y="med:Q", **_enc, tooltip=["run", "x", "med", "lo", "hi"])
        _panels.append(alt.layer(_band, _line, _zero).properties(width=360, height=250, title=_nm))
    alt.hconcat(*_panels)


@app.cell
def _(mo):
    mo.md(r"""
    - **+0.3 to +0.9 % in every group**, informative or not
    - *the 007 problem (too wide on informative spectra, +8 % in the 009 baseline) is gone*
    """)


@app.cell
def _(mo):
    mo.md(r"""
    Width error vs how informative the spectrum is: median (line) and middle 50 % (band) of $\sigma_\text{net}/\sigma_\text{exact} - 1$,
    10 equal-count groups.
    """)


@app.cell
def _(BEST, BEST_S1, DATA, alt, mo, pl):
    from scipy.stats import spearmanr as _spearman

    _k0, _k1 = DATA[BEST]["arr"]["A__kl"], DATA[BEST_S1]["arr"]["A__kl"]
    _rho_seeds = _spearman(_k0, _k1).statistic
    _df = pl.DataFrame(dict(kl_s0=_k0, kl_s1=_k1))
    _sc = alt.Chart(_df).mark_circle(size=10, opacity=0.35, color="#c2185b").encode(
        x=alt.X("kl_s0:Q", title="KL, L seed 0", scale=alt.Scale(type="log", domain=[1e-5, 1]), axis=alt.Axis(values=[1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1])),
        y=alt.Y("kl_s1:Q", title="KL, L seed 1", scale=alt.Scale(type="log", domain=[1e-5, 1]), axis=alt.Axis(values=[1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1])))
    _diag = alt.Chart(pl.DataFrame(dict(x=[1e-5, 1.0], y=[1e-5, 1.0]))).mark_line(color="#555", strokeDash=[3, 3]).encode(x="x:Q", y="y:Q")
    mo.vstack([
        mo.md(rf"""
        **Same spectra in both seeds?** Per-spectrum KL, L seed 0 vs seed 1 (set A). Rank correlation (Spearman):
        - L s0 vs L s1: **{_rho_seeds:.2f}**
        - *high* = the error is a property of the spectrum; *low* = noise of the training
        """),
        alt.layer(_sc, _diag).properties(width=330, height=330),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    - **the seeds largely fail on the same spectra** (0.67) → much of the remaining error is a *property of the spectrum*
    - KL > 0.05: 2 % of the spectra; largest 0.30 (both seeds)
    - 20 worst (both seeds summed): 16 low-noise ($m < 0.7$; 24 % of all), 10 with ≤ 6 bins (30 % of all)
    - their errors: mean offsets of 0.2–0.9 exact sd, some widths +10 to +30 %
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Beyond the training range

    - **set S:** the same 400 $(\theta, m)$ on regular full-range layouts with 1–3000 bins (fresh noise)
    - most bins seen in training (dotted): ≈ 294 (a full-range layout at $R = 100$)
    """)


@app.cell
def _(BEST, BEST_S1, DATA, MAX_BINS_R100, RUN_COLOR, S1_COLOR, alt, np, pl):
    _runs = [BEST, BEST_S1]
    _rows = []
    for _r in _runs:
        _n = DATA[_r]["new"]
        for _j, _nb in enumerate(_n["S__n_bins"]):
            _rows.append(dict(run=_r, n=int(_nb), kl=float(np.median(_n["S__kl"][_j])),
                              sd_r=float(np.median(_n["S__sd_ratio"][_j, :, 0])), sd_a=float(np.median(_n["S__sd_ratio"][_j, :, 1])),
                              off=float(np.median(np.abs(_n["S__mean_err_sd"][_j]))),
                              cov68=float(np.mean(_n["S__in68_net"][_j])), dnll=float(np.mean(_n["S__nll_net"][_j] - _n["S__nll_exact"][_j]))))
    _df = pl.DataFrame(_rows)
    _x = alt.X("n:Q", title="number of bins", scale=alt.Scale(type="log"))
    _c = alt.Color("run:N", scale=alt.Scale(domain=_runs, range=[RUN_COLOR[BEST], S1_COLOR]), title=None)
    _vr = alt.Chart(pl.DataFrame(dict(n=[MAX_BINS_R100]))).mark_rule(color="#555", strokeDash=[2, 3]).encode(x="n:Q")

    def _panel(field, title, scale="linear", fmt=None, ref=None):
        ax = alt.Axis(format=fmt) if fmt else alt.Axis()
        sc = alt.Scale(type="symlog", constant=0.01) if scale == "symlog" else alt.Scale(type=scale)
        line = alt.Chart(_df).mark_line(point=True).encode(
            x=_x, y=alt.Y(f"{field}:Q", title=title, axis=ax, scale=sc), color=_c,
            strokeDash=alt.condition("datum.run == 'L s1'", alt.value([4, 2]), alt.value([1, 0])), tooltip=["run", "n", field])
        layers = [_vr, line]
        if ref is not None:
            layers.append(alt.Chart(pl.DataFrame(dict(y=[ref]))).mark_rule(color="#555", strokeDash=[4, 3]).encode(y="y:Q"))
        return alt.layer(*layers).properties(width=300, height=230)

    alt.vconcat(
        alt.hconcat(_panel("kl", "median KL", scale="log"), _panel("off", "median |mean offset| (exact sd)", scale="log"),
                    _panel("cov68", "68 % coverage of the network", fmt="%", ref=0.683)),
        alt.hconcat(_panel("sd_r", "median σᵣ ratio (network / exact)", scale="log", ref=1.0),
                    _panel("sd_a", "median σₐ ratio (network / exact)", scale="log", ref=1.0),
                    _panel("dnll", "mean NLL of true θ: network − exact", scale="symlog", ref=0.0)),
    ).resolve_scale(color="shared")


@app.cell
def _(BEST, BEST_S1, DATA, RUN_COLOR, S1_COLOR, alt, mo, np, pl):
    _rows = []
    _runs = [BEST, BEST_S1]
    for _r in _runs:
        _n = DATA[_r]["new"]
        _rows += [dict(run=_r, n=int(b), kl=float(k)) for b, k in zip(_n["C2_beyond__n_bins"], _n["C2_beyond__kl"])]
    _df = pl.DataFrame(_rows)
    _ch = alt.Chart(_df).mark_circle(size=12, opacity=0.4).encode(
        x=alt.X("n:Q", title="number of bins", scale=alt.Scale(type="log")),
        y=alt.Y("kl:Q", title="KL per spectrum", scale=alt.Scale(type="log")),
        color=alt.Color("run:N", scale=alt.Scale(domain=_runs, range=[RUN_COLOR[BEST], S1_COLOR]), title=None))
    _med = {r: float(np.median(DATA[r]["new"]["C2_beyond__kl"])) for r in _runs}
    mo.vstack([
        mo.md(r"**Set C2:** random layouts, $R \in [300, 1000]$ (1000 spectra; beyond both training ranges). Median KL: "
              + ", ".join(f"{r} {v:.2f}" for r, v in _med.items()) + "."),
        _ch.properties(width=560, height=320),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    - **beyond the range the model breaks fast:** 500 bins KL 0.03 (+6 % wide) · 800 bins 0.4 (+30 %, means off 0.5 sd) · ≥ 1200 useless (widths ×2–×800,
      means off 2–100 sd; the seeds differ wildly)
    - **coverage hides the failure:** stays ≈ 0.7 up to 1200 bins (the network is off *and* too wide); KL and NLL show it, and so do the
      full calibration curve (section 4.2) and the members' disagreement (section 5)
    - **the bin width breaks it, not the count:**
      - in S, bins and resolution go together: $n$ bins ↔ $R = (n - 0.5)/\ln 19$ (294 bins ↔ $R = 100$)
      - C2 separates them: 139 spectra with < 300 bins but $R \ge 300$ → L fails there too (median KL 2.7 / 1.6)
      - → L tolerates bins only mildly narrower than seen (up to $R \approx 170$)
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Accuracy and calibration

    A posterior can be judged on three things:
    - **accurate:** its mean close to the true $\theta$
    - **sharp:** narrow
    - **calibrated:** its width honest (the true $\theta$ inside the $p$ region for a fraction $p$ of the spectra)

    *Calibration alone says nothing about the first two:* a network that ignores the spectrum and always returns the prior is perfectly calibrated.
    Two references:
    - **prior** = learned nothing (RMSE = 1 prior sd, area = the prior's)
    - **exact posterior** = the best the data allow; *no method can be more accurate on average*

    ### 4.1 Accuracy and sharpness
    - RMSE of the estimate (ensemble mean, □ exact posterior mean) against the true $\theta$, in units of the prior sd ($r$: 0.35, $a$: 0.45)
    - area of the 68 % region relative to the prior's (median over the spectra; $\sqrt{\det\Sigma}/(\sigma_r^\text{prior}\sigma_a^\text{prior})$)
    - grey line at 1: the prior
    """)


@app.cell
def _(BEST, BEST_S1, RUNS, np):
    from source_jax.binning.gauss import kl_gauss as _kl_gauss
    from source_jax.binning.gauss import mixture_moments as _mixture

    def member_feats(z, s, j=None):
        """Per-spectrum quantities of one test set from every member's posterior (runs/2026_12_09_stage0a_best/members.py)."""
        g = {f: (z[f"{s}__{f}"] if j is None else z[f"{s}__{f}"][j]) for f in ("means", "covs", "exact_mean", "exact_cov", "theta", "n_bins")}
        mm, mc = _mixture(g["means"], g["covs"])
        sd_e = np.sqrt(np.einsum("bii->bi", g["exact_cov"]))
        dev = g["means"] - mm
        d_net, d_ex = g["theta"] - mm, g["theta"] - g["exact_mean"]
        return dict(
            kl=_kl_gauss(g["exact_mean"], g["exact_cov"], mm, mc),
            err=np.abs(mm - g["exact_mean"]) / sd_e,  # ensemble mean vs exact mean, in exact sd
            spread=g["means"].std(0) / sd_e,  # sd of the 5 member means, in exact sd
            # network only: rms Mahalanobis distance of the member means from the ensemble mean, average member covariance
            disagree=np.sqrt(np.einsum("mbi,bij,mbj->b", dev, np.linalg.inv(g["covs"].mean(0)), dev) / dev.shape[0]),
            chi2_net=np.einsum("bi,bij,bj->b", d_net, np.linalg.inv(mc), d_net),
            chi2_exact=np.einsum("bi,bij,bj->b", d_ex, np.linalg.inv(g["exact_cov"]), d_ex),
            n_bins=g["n_bins"],
            est=mm, cov_net=mc, theta=g["theta"], exact_mean=g["exact_mean"], exact_cov=g["exact_cov"],
        )

    # every member's posterior on every test set; regenerated on the CPU like eval0a (KL identical to the stored evaluation)
    MEM = {}
    for _r in (BEST, BEST_S1):
        _z = dict(np.load(f"runs/2026_12_09_stage0a_best/out/{'__'.join(RUNS[_r]['dir'].parts[-2:])}.npz"))
        MEM[_r] = {_s: member_feats(_z, _s) for _s in ("A", "B_fine", "B_coarse", "C_finer", "D_one_bin", "C2_beyond")}
        MEM[_r]["S"] = {int(_n): member_feats(_z, "S", _j) for _j, _n in enumerate(_z["S__n_bins_scan"])}
    # warning threshold per run: the member disagreement exceeded by 5 % of the set A spectra (the training distribution)
    FLAG = {_r: float(np.quantile(MEM[_r]["A"]["disagree"], 0.95)) for _r in MEM}
    LEVELS = np.round(np.arange(0.02, 0.99, 0.02), 2)

    def coverage_curve(chi2):
        """Fraction of spectra with the true theta inside the 2-d credible region of level p, for every p in LEVELS."""
        return np.array([np.mean(chi2 <= -2 * np.log(1 - p)) for p in LEVELS])

    return FLAG, LEVELS, MEM, coverage_curve


@app.cell
def _(BEST, GREY, INK, MEM, RUN_COLOR, alt, np, pl):
    from source_jax.binning.toy import PRIOR_SD as _PSD

    def rmse_prior(est, theta):
        """RMSE of an estimate against the true theta, per parameter, in prior sd."""
        return np.sqrt(np.mean((est - theta) ** 2, 0)) / _PSD

    def area_prior(cov):
        """Area of a Gaussian's credible regions relative to the prior's (per spectrum)."""
        return np.sqrt(np.linalg.det(cov)) / np.prod(_PSD)

    ACC_WHO = ["exact posterior (best possible)", BEST]
    ACC_STYLE = dict(shape=alt.Scale(domain=ACC_WHO, range=["square", "circle"]), color=alt.Scale(domain=ACC_WHO, range=[INK, RUN_COLOR[BEST]]))
    _sets = {"A": "A: random layouts", "B_fine": "B fine: 20 bins", "B_coarse": "B coarse: 4 bins", "D_one_bin": "D: one bin",
             "C_finer": "C: finer bins, R 150–300"}
    _rows = []
    for _s, _lab in _sets.items():
        _f = MEM[BEST][_s]
        for _who, _est, _cov in ((ACC_WHO[0], _f["exact_mean"], _f["exact_cov"]), (ACC_WHO[1], _f["est"], _f["cov_net"])):
            _r = rmse_prior(_est, _f["theta"])
            _rows += [dict(set=_lab, who=_who, what="r", v=float(_r[0])), dict(set=_lab, who=_who, what="a", v=float(_r[1])),
                      dict(set=_lab, who=_who, what="area", v=float(np.median(area_prior(_cov))))]
    _df = pl.DataFrame(_rows)

    def _dots(what, title, xt, dom):
        pts = alt.Chart(_df.filter(pl.col("what") == what)).mark_point(filled=False, strokeWidth=2.2, size=120, opacity=1).encode(
            x=alt.X("v:Q", title=xt, scale=alt.Scale(type="log", domain=dom, nice=False),
                      axis=alt.Axis(values=[0.003, 0.01, 0.03, 0.1, 0.3, 1, 3], format="~g")),
            y=alt.Y("set:N", sort=list(_sets.values()), title=None),
            shape=alt.Shape("who:N", scale=ACC_STYLE["shape"], title=None, legend=alt.Legend(orient="top")),
            color=alt.Color("who:N", scale=ACC_STYLE["color"], title=None),
            tooltip=["set", "who", alt.Tooltip("v:Q", format=".4f")])
        prior = alt.Chart(pl.DataFrame(dict(v=[1.0]))).mark_rule(color=GREY, strokeWidth=2).encode(x="v:Q")
        return alt.layer(prior, pts).properties(width=250, height=170, title=title)

    alt.hconcat(_dots("r", "accuracy in r", "RMSE / prior sd", [0.04, 5]), _dots("a", "accuracy in a", "RMSE / prior sd", [0.04, 5]),
                _dots("area", "sharpness", "area of the 68 % region / prior's", [0.002, 1.5]))
    return ACC_STYLE, ACC_WHO, rmse_prior


@app.cell
def _(ACC_STYLE, ACC_WHO, BEST, MAX_BINS_R100, MEM, alt, pl, rmse_prior):
    _rows = []
    for _n, _f in MEM[BEST]["S"].items():
        for _who, _est in ((ACC_WHO[0], _f["exact_mean"]), (ACC_WHO[1], _f["est"])):
            _r = rmse_prior(_est, _f["theta"])
            _rows += [dict(n=_n, who=_who, param="r", v=float(_r[0])), dict(n=_n, who=_who, param="a", v=float(_r[1]))]
    _df = pl.DataFrame(_rows)
    _x = alt.X("n:Q", title="number of bins (set S)", scale=alt.Scale(type="log", domain=[1, 3000], nice=False),
               axis=alt.Axis(values=[1, 3, 10, 30, 100, 300, 1000, 3000], format="~g"))
    _vr = alt.Chart(pl.DataFrame(dict(n=[MAX_BINS_R100]))).mark_rule(color="#555", strokeDash=[2, 3]).encode(x="n:Q")
    _panels = []
    for _p in ["r", "a"]:
        _l = alt.Chart(_df.filter(pl.col("param") == _p)).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=False, size=45)).encode(
            x=_x, y=alt.Y("v:Q", title=f"RMSE in {_p} / prior sd", scale=alt.Scale(type="log", domain=[0.04, 100], clamp=True),
                          axis=alt.Axis(format="~g")),
            color=alt.Color("who:N", scale=ACC_STYLE["color"], title=None, legend=alt.Legend(orient="top", symbolType="stroke", symbolStrokeWidth=2.5)),
            strokeDash=alt.StrokeDash("who:N", scale=alt.Scale(domain=ACC_WHO, range=[[6, 3], [1, 0]]), legend=None),
            shape=alt.Shape("who:N", scale=ACC_STYLE["shape"], legend=None),
            tooltip=["who", "n", alt.Tooltip("v:Q", format=".4f")])
        _panels.append(alt.layer(_vr, _l).properties(width=330, height=230, title=f"accuracy in {_p} against the number of bins"))
    alt.hconcat(*_panels)


@app.cell
def _(mo):
    mo.md(r"""
    Top: the test sets; bottom: set S (same 400 $\theta$ at every bin number; dotted: most bins seen in training).
    - **L is as accurate and as sharp as the data allow:** RMSE and area within 1–3 % of the exact posterior's on A, B fine, B coarse, D;
      on S up to 300 bins (+4 % at 500)
    - *how much the data tell differs a lot between the sets* (RMSE in $r$ / $a$): B fine 0.07 / 0.15 prior sd · A 0.14 / 0.35 · D 0.32 / 0.97
    - **D (one bin): calibrated and as good as possible, but the data say little.** One bin measures only the combination $r + a\bar f$:
      the posterior is a thin ridge (correlation −0.99) → $a$ alone hardly better than the prior (RMSE 0.97 prior sd), $r$ 0.32; the region's
      area still only 3.6 % of the prior's (the ridge is thin)
    - **C (finer bins than in training):** the typical spectrum close to exact (median error +10–30 %), but a few far off → RMSE 1.3 / 3.4 prior sd,
      *worse than the prior*; area 40 % larger than exact
    - beyond 500 bins the error explodes (800 bins: 1.7 / 4.8 prior sd; exact 0.06 / 0.15)
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### 4.2 Calibration: are the credible regions the right size?

    - per spectrum and level $p$: is the true $\theta$ inside the network's $p$ credible region (2-d: $\chi^2$ of the true $\theta$ under the predicted Gaussian)?
    - **calibrated = fraction inside equals $p$ at every level** (so far checked at 68 % and 95 % only)
    - plotted: *fraction inside − $p$* (0 = calibrated; + = regions too large, − = too small)
    - dashed black: the exact posterior on the same spectra, calibrated by construction → its wiggle = chance with 1000–2000 spectra;
      grey band: ±2 standard errors of a perfect method
    """)


@app.cell
def _(
    BEST,
    BEST_S1,
    DATA,
    GREY,
    INK,
    LEVELS,
    MEM,
    RUN_COLOR,
    S1_COLOR,
    alt,
    coverage_curve,
    np,
    pl,
):
    assert np.allclose(MEM[BEST]["A"]["kl"], DATA[BEST]["arr"]["A__kl"]), "member file and stored evaluation differ"
    _sets = {"A": "A: random layouts", "B_fine": "B fine: 20 bins", "B_coarse": "B coarse: 4 bins",
             "D_one_bin": "D: one bin", "C_finer": "C: finer bins, R 150–300"}
    _lines = [BEST, BEST_S1, "exact posterior"]
    _panels = []
    for _s, _title in _sets.items():
        _n = MEM[BEST][_s]["chi2_net"].size
        _rows = []
        for _lab, _chi in ((BEST, MEM[BEST][_s]["chi2_net"]), (BEST_S1, MEM[BEST_S1][_s]["chi2_net"]), ("exact posterior", MEM[BEST][_s]["chi2_exact"])):
            _rows += [dict(line=_lab, p=float(p), dev=float(c - p)) for p, c in zip(LEVELS, coverage_curve(_chi))]
        _se2 = 2 * np.sqrt(LEVELS * (1 - LEVELS) / _n)
        _x = alt.X("p:Q", title="level p", scale=alt.Scale(domain=[0, 1]))
        _band = alt.Chart(pl.DataFrame(dict(p=LEVELS, lo=-_se2, hi=_se2))).mark_area(color=GREY, opacity=0.25).encode(x=_x, y="lo:Q", y2="hi:Q")
        _l = alt.Chart(pl.DataFrame(_rows)).mark_line(strokeWidth=2).encode(
            x=_x, y=alt.Y("dev:Q", title="fraction inside − p", scale=alt.Scale(domain=[-0.07, 0.07], clamp=True), axis=alt.Axis(format="+.2f")),
            color=alt.Color("line:N", scale=alt.Scale(domain=_lines, range=[RUN_COLOR[BEST], S1_COLOR, INK]), title=None,
                            legend=alt.Legend(orient="top", symbolType="stroke", symbolStrokeWidth=2.5)),
            strokeDash=alt.StrokeDash("line:N", scale=alt.Scale(domain=_lines, range=[[1, 0], [4, 2], [6, 3]]), legend=None),
            tooltip=["line", "p", alt.Tooltip("dev:Q", format="+.3f", title="fraction inside − p")])
        _panels.append(alt.layer(_band, _l).properties(width=215, height=220, title=f"{_title} ({_n})"))
    alt.hconcat(*_panels)


@app.cell
def _(mo):
    mo.md(r"""
    - **inside the range (A, B, D): L follows the exact posterior within ≈ 0.01 at every level** → *calibrated at all levels, not only at 68 / 95 %*
    - per parameter as well: $z = (\theta_\text{true} - \mu_\text{net})/\sigma_\text{net}$ on A has mean 0.01, sd 1.00 (exact: 0.01–0.02, 1.01)
    - **C (finer bins than in training):** above the band in the middle (the 30 % region holds 35 %, the 50 % region 55 %) → regions too large,
      means shifted ($z$ mean −0.29 in $r$, +0.22 in $a$)
    """)


@app.cell
def _(BEST, GREY, LEVELS, MEM, alt, coverage_curve, mo, pl):
    _ns = [300, 500, 800, 1200, 2000]
    _ramp = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]  # one-hue ordinal ramp (validated), light = fewer bins
    _dom = [f"S: {n} bins" for n in _ns] + ["C2: R 300–1000"]
    _rows = []
    for _n in _ns:
        _rows += [dict(curve=f"S: {_n} bins", p=float(p), frac=float(c)) for p, c in zip(LEVELS, coverage_curve(MEM[BEST]["S"][_n]["chi2_net"]))]
    _rows += [dict(curve="C2: R 300–1000", p=float(p), frac=float(c)) for p, c in zip(LEVELS, coverage_curve(MEM[BEST]["C2_beyond"]["chi2_net"]))]
    _x = alt.X("p:Q", title="level p of the credible region", scale=alt.Scale(domain=[0, 1]))
    _y = alt.Y("frac:Q", title="fraction of true θ inside", scale=alt.Scale(domain=[0, 1]))
    _diag = alt.Chart(pl.DataFrame(dict(p=[0.0, 1.0], frac=[0.0, 1.0]))).mark_line(color=GREY, strokeDash=[4, 3]).encode(x=_x, y=_y)
    _r68 = alt.Chart(pl.DataFrame(dict(p=[0.683]))).mark_rule(color=GREY, strokeWidth=1).encode(x="p:Q")
    _lab = alt.Chart(pl.DataFrame(dict(p=[0.683], frac=[0.04]))).mark_text(align="left", dx=4, fontSize=11, color="#555").encode(
        x="p:Q", y="frac:Q", text=alt.value("68 %: the level checked so far"))
    _lines = alt.Chart(pl.DataFrame(_rows)).mark_line(strokeWidth=2).encode(
        x=_x, y=_y, color=alt.Color("curve:N", scale=alt.Scale(domain=_dom, range=_ramp + ["#f47230"]), title=None,
                                    legend=alt.Legend(symbolType="stroke", symbolStrokeWidth=2.5)),
        strokeDash=alt.StrokeDash("curve:N", scale=alt.Scale(domain=_dom, range=[[1, 0]] * len(_ns) + [[5, 3]]), legend=None),
        tooltip=["curve", "p", alt.Tooltip("frac:Q", format=".3f")])
    mo.vstack([
        mo.md(r"**Beyond the training range** (L s0; set S at 300–2000 bins, set C2): fraction inside against $p$; dashed diagonal = calibrated."),
        alt.layer(_diag, _r68, _lab, _lines).properties(width=400, height=360),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    - **the curves bend:** at 800 bins the 30 % region holds 39 %, at 2000 bins 81 %, on C2 69 % → *most posteriors much too wide*
    - and the tails too small: the 95 % region holds 90 % at 1200 bins → *a few spectra far off*
    - both effects cancel near 68 %: **0.70–0.74 up to 1200 bins** → a single coverage level hides the failure, the full curve shows it
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Do the members disagree when the model is wrong?

    - the ensemble: 5 networks, same settings, different random starts → *where training pins the answer down they agree, elsewhere nothing forces them to*
    - the ensemble posterior already contains the disagreement: covariance = average member covariance + spread of the member means
    - **why it matters:** the disagreement needs neither the true $\theta$ nor the exact posterior → *available on real spectra* (WASP-39b);
      KL needs the exact posterior, and the 68 % coverage missed the failure (section 3)

    **Is the spread of the members the size of the actual error?**
    - x: standard deviation of the 5 member means · y: $|$ensemble mean − exact posterior mean$|$; both in units of the exact posterior sd
    - dashed: spread = error
    """)


@app.cell
def _(BEST, GREY, MEM, alt, pl):
    _groups = {"A: in range": [MEM[BEST]["A"]], "C: R 150–300": [MEM[BEST]["C_finer"]], "C2: R 300–1000": [MEM[BEST]["C2_beyond"]],
               "S: 500–3000 bins": [MEM[BEST]["S"][n] for n in (500, 800, 1200, 2000, 3000)]}
    _cols = ["#257de0", "#00b894", "#f47230", "#7c4dff"]  # validated categorical slots
    _parts = []
    for _g, _fs in _groups.items():
        for _f in _fs:
            for _j, _p in enumerate(["r", "a"]):
                _parts.append(pl.DataFrame(dict(group=_g, param=_p, spread=_f["spread"][:, _j], err=_f["err"][:, _j], n_bins=_f["n_bins"])))
    _df = pl.concat(_parts).with_columns(pl.col("err").clip(1e-4, None))
    _sc = alt.Scale(type="log", domain=[1e-4, 3e3], clamp=True)
    _ax = alt.Axis(values=[1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100, 1000], format="~g")
    _diag = alt.Chart(pl.DataFrame(dict(spread=[1e-4, 3e3], err=[1e-4, 3e3]))).mark_line(color=GREY, strokeDash=[4, 3]).encode(
        x=alt.X("spread:Q", scale=_sc), y=alt.Y("err:Q", scale=_sc))
    _panels = []
    for _p in ["r", "a"]:
        _pts = alt.Chart(_df.filter(pl.col("param") == _p)).mark_circle(size=12, opacity=0.35).encode(
            x=alt.X("spread:Q", title=f"spread of the member means in {_p} (exact sd)", scale=_sc, axis=_ax),
            y=alt.Y("err:Q", title=f"error of the ensemble mean in {_p} (exact sd)", scale=_sc, axis=_ax),
            color=alt.Color("group:N", scale=alt.Scale(domain=list(_groups), range=_cols), title=None, legend=alt.Legend(orient="top", symbolOpacity=1)),
            tooltip=["group", "n_bins", alt.Tooltip("spread:Q", format=".3g"), alt.Tooltip("err:Q", format=".3g")])
        _panels.append(alt.layer(_pts, _diag).properties(width=380, height=380, title=_p))
    alt.hconcat(*_panels)


@app.cell
def _(mo):
    mo.md(r"""
    - **in the range (A):** spread 0.05, error 0.04 exact sd (median) → *the same size*; per spectrum only loosely related (rank corr. 0.25)
      → the spread gives the typical error, not which spectrum is off
    - **beyond:** spread and error grow together (C2: rank corr. 0.94; spread 23 / 12, error 13 / 6.5 exact sd in $r$ / $a$)
    - the spread is if anything *larger* than the error; the members are not wrong together
    """)


@app.cell
def _(FLAG, mo):
    mo.md(rf"""
    **As a warning signal: the member disagreement $D$** (needs only the network)

    $$D = \sqrt{{\frac{{1}}{{5}}\sum_{{k=1}}^{{5}} (\mu_k - \bar\mu)^\top\, \bar\Sigma^{{-1}} (\mu_k - \bar\mu)}}$$

    - $\mu_k$: mean of member $k$ · $\bar\mu$: ensemble mean · $\bar\Sigma$: average member covariance
    - = how far the member means lie apart, *in units of the predicted width* (0 = identical; 1 = a full width apart)
    - **threshold:** the value exceeded by 5 % of the set A spectra (training distribution): **{FLAG["L s0"]:.2f}** (s1: {FLAG["L s1"]:.2f})
    - set S below. Left: $D$ against the number of bins (median, middle 50 %). Right: fraction of spectra above the threshold, and the fraction actually wrong (KL > 0.05)
    """)


@app.cell
def _(
    BEST,
    BEST_S1,
    FLAG,
    INK,
    MAX_BINS_R100,
    MEM,
    RUN_COLOR,
    S1_COLOR,
    alt,
    np,
    pl,
):
    _ns = sorted(MEM[BEST]["S"])
    _drows, _frows = [], []
    for _n in _ns:
        _d = MEM[BEST]["S"][_n]["disagree"]
        _q = np.quantile(_d, [0.25, 0.5, 0.75])
        _drows.append(dict(n=_n, lo=float(_q[0]), med=float(_q[1]), hi=float(_q[2])))
        for _r in (BEST, BEST_S1):
            _frows.append(dict(n=_n, line=f"flagged, {_r}", frac=float(np.mean(MEM[_r]["S"][_n]["disagree"] > FLAG[_r]))))
        _frows.append(dict(n=_n, line=f"KL > 0.05, {BEST}", frac=float(np.mean(MEM[BEST]["S"][_n]["kl"] > 0.05))))
    _x = alt.X("n:Q", title="number of bins (set S)", scale=alt.Scale(type="log", domain=[1, 3000], nice=False),
               axis=alt.Axis(values=[1, 3, 10, 30, 100, 300, 1000, 3000], format="~g", grid=False))
    _vr = alt.Chart(pl.DataFrame(dict(n=[MAX_BINS_R100]))).mark_rule(color="#555", strokeDash=[2, 3]).encode(x="n:Q")
    _ddf = pl.DataFrame(_drows)
    _band = alt.Chart(_ddf).mark_area(color=RUN_COLOR[BEST], opacity=0.18).encode(
        x=_x, y=alt.Y("lo:Q", title="member disagreement D", scale=alt.Scale(type="log"),
                     axis=alt.Axis(values=[0.03, 0.1, 0.3, 1, 3, 10, 30, 100], format="~g")), y2="hi:Q")
    _med = alt.Chart(_ddf).mark_line(point=alt.OverlayMarkDef(color=RUN_COLOR[BEST], size=40), color=RUN_COLOR[BEST], strokeWidth=2).encode(
        x=_x, y="med:Q", tooltip=["n", alt.Tooltip("lo:Q", format=".3g"), alt.Tooltip("med:Q", format=".3g"), alt.Tooltip("hi:Q", format=".3g")])
    _thr = alt.Chart(pl.DataFrame(dict(y=[FLAG[BEST]]))).mark_rule(color=INK, strokeDash=[5, 3]).encode(y="y:Q")
    _thr_lab = alt.Chart(pl.DataFrame(dict(n=[1.0], y=[FLAG[BEST]]))).mark_text(align="left", dy=-7, fontSize=11, color=INK).encode(
        x="n:Q", y="y:Q", text=alt.value("threshold (5 % of set A above)"))
    _left = alt.layer(_vr, _band, _med, _thr, _thr_lab).properties(width=380, height=280, title=f"D, {BEST}")
    _lines = [f"flagged, {BEST}", f"flagged, {BEST_S1}", f"KL > 0.05, {BEST}"]
    _right = alt.layer(_vr, alt.Chart(pl.DataFrame(_frows)).mark_line(point=True, strokeWidth=2).encode(
        x=_x, y=alt.Y("frac:Q", title="fraction of the 400 spectra", axis=alt.Axis(format="%")),
        color=alt.Color("line:N", scale=alt.Scale(domain=_lines, range=[RUN_COLOR[BEST], S1_COLOR, INK]), title=None,
                        legend=alt.Legend(orient="right", symbolType="stroke", symbolStrokeWidth=2.5)),
        strokeDash=alt.StrokeDash("line:N", scale=alt.Scale(domain=_lines, range=[[1, 0], [4, 2], [2, 2]]), legend=None),
        tooltip=["line", "n", alt.Tooltip("frac:Q", format=".1%")])).properties(width=380, height=280, title="flagged vs actually wrong")
    alt.hconcat(_left, _right)


@app.cell
def _(mo):
    mo.md(r"""
    Dotted: most bins seen in training (≈ 294).
    - **inside the range:** 1–3 % flagged from 8 to 200 bins; more on 1–3 bins (6–19 %) and on B coarse (4 bins, 22 %), where the members
      really differ more (B coarse KL 0.007, twice A's)
    - **at the edge:** 300 bins: 10 % (s1 13 %)
    - **beyond:** 500 bins **89 % flagged, only 32 % wrong yet** → *the flag comes before the failure*; 800–3000 bins 97–100 %;
      C2 97.5 % (s1 91 %); C ($R$ 150–300) 95 %
    - s1: the same picture; at 2000–3000 bins only 82–88 %
    - **single bad spectra inside the range:** weaker: 55 % of the 38 spectra of A with KL > 0.05 are flagged (s1: 60 % of 42)
    - → **a usable warning for spectra outside the training range; not a per-spectrum error bar inside it**
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Comparison with the earlier runs

    Every evaluated run of slices 007 / 009, same test spectra.
    - **spectra seen** = steps × batch
    - **A**: random layouts (training distribution); median KL and coverage of the 68 % / 95 % regions
    - **B fine / coarse**: fixed Fig. 1 layouts; median $\sigma_\text{net}/\sigma_\text{exact} - 1$ for $(\sigma_r, \sigma_a)$ (+ = too wide;
      rule: median of the absolute value ≤ 5 %)
    - **C**: finer bins, $R \in [150, 300]$ (outside training for all but step 0)
    """)


@app.cell
def _(DATA, RUNS, pl, show_table):
    def _pct(v):
        return ", ".join(f"{x - 1:+.1%}" for x in v)

    _rows = []
    for _r in RUNS:
        _d = DATA[_r]
        _s, _t = _d["summ"], _d["meta"]["train_config"]
        _rows.append({
            "run": _r, "spectra seen": f"{_t['steps'] * _t['batch_size'] * _t.get('grad_accum', 1) / 1e6:.0f} M",
            "A: median KL": f"{_s['A']['kl_median']:.4f}",
            "A: coverage 68 / 95 %": f"{_s['A']['coverage']['68.3']['frac']:.3f} / {_s['A']['coverage']['95.4']['frac']:.3f}",
            "B fine: σᵣ, σₐ": _pct(_s["B_fine"]["sd_ratio_median"]), "B coarse: σᵣ, σₐ": _pct(_s["B_coarse"]["sd_ratio_median"]),
            "C: median KL": f"{_s['C_finer']['kl_median']:.3f}",
            "007 rule": "passes" if _s["decision"]["passed"] else "fails",
        })
    show_table(pl.DataFrame(_rows))


@app.cell
def _(ARM_COLORS, DATA, RUNS, alt, mo, pl):
    _rows = []
    for _r, _info in RUNS.items():
        _t = DATA[_r]["meta"]["train_config"]
        _rows.append(dict(run=_r, arm=_info["arm"], seed=f"seed {_info['seed']}",
                          seen=_t["steps"] * _t["batch_size"] * _t.get("grad_accum", 1), kl=DATA[_r]["summ"]["A"]["kl_median"]))
    _df = pl.DataFrame(_rows)
    _enc = dict(x=alt.X("seen:Q", title="spectra seen in training", scale=alt.Scale(type="log"), axis=alt.Axis(format="~s", values=[1e7, 2e7, 5e7, 1e8, 2e8, 5e8, 1e9])),
                y=alt.Y("kl:Q", title="median KL on test set A", scale=alt.Scale(type="log")),
                color=alt.Color("arm:N", scale=alt.Scale(domain=list(ARM_COLORS), range=list(ARM_COLORS.values())), title=None))
    _pts = alt.Chart(_df).mark_point(size=90, filled=True).encode(**_enc, shape=alt.Shape("seed:N", title=None), tooltip=["run", "seen", "kl"])
    _lab = alt.Chart(_df.filter(pl.col("seed") == "seed 0")).mark_text(align="left", dx=8, fontSize=11).encode(**_enc, text="run:N")
    _rule = alt.Chart(pl.DataFrame(dict(y=[0.05]))).mark_rule(color="#555", strokeDash=[4, 3]).encode(y="y:Q")
    mo.vstack([
        mo.md(r"""
        **Quality vs spectra seen:** median KL on A per run (● seed 0, ■ seed 1); dashed: 007 limit 0.05 (all runs meet it on A; the failures are on B fine).
        """),
        alt.layer(_rule, _pts, _lab).properties(width=620, height=360),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    - **quality follows the spectra seen:** runs without extra inputs lie on one line (2b / base 11.5 M → 0.025, D1 35 M → 0.014,
      O2 / P 46 M → 0.012, step 0 128 M → 0.009)
    - **the inputs help on top:** O1, F below that line; L (11× F's spectra) → 0.003
    - **L better everywhere**, not only in the median: worst spectrum on A 0.3 (others 0.7–1.5); on B within ±2.5 %, every run without the
      precision features ≥ +5.8 % in $\sigma_r$ on B fine
    - **beyond the range (set S):** step 0 (trained on $R \le 300$, up to 884 bins) holds to 1200 bins (KL 0.04), L to about 500 →
      *each model extends to about 1.5× the bins it has seen*; on C2 step 0 0.11, L 2.7 / 1.6
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## Summary and questions for you

    1. **inside the training range: L is close to exact.** The remaining error is mostly the mean position, on the least noisy
       spectra; widths within about 1 %; both seeds fail on the same spectra
    2. **calibrated at every level** inside the range, not only at 68 / 95 %
    3. **no extrapolation to narrower bins:** KL 0.03 at 1.7× the trained $R$, 0.4 at 2.7×; the 68 % coverage misses it, the full curve shows it
    4. **the members' disagreement flags it:** with a threshold that flags 5 % of A, 89 % are flagged at 500 bins (where 32 % fail), ≥ 97 % from
       800 bins, 97.5 % of C2; 1–3 % inside the range → *a usable out-of-range warning for real spectra*. Weak for single bad spectra
       inside the range (55 % of them flagged)

    Questions:
    - use $D$ (with the threshold from set A) as the out-of-range check for WASP-39b and Stage 1?
    - next additions? Open: the worst spectra one by one, merge check E in detail, the learning curves
    """)


if __name__ == "__main__":
    app.run()
