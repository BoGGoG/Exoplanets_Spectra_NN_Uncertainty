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

    # run from the repo root regardless of where marimo was started; inference-free where possible, JAX on the CPU (the GPU is shared)
    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from source_jax.atmo import generator as G
    from source_jax.binning.layouts import log_edges, random_layout

    _ = alt.data_transformers.disable_max_rows()

    # run outputs are gitignored and live in the main checkout; a worktree finds them there
    MAIN = REPO if (REPO / "runs/2026_12_12_model_improvements/out_dec200_st_s0").exists() else REPO.parent / "Exoplanets_Marco"
    FIG_DIR = REPO / "notebooks/figures/slice_013"
    PLANS = REPO / "docs/plans"

    # palette (validated reference palette of the earlier notebooks); ink = truth / our data, grey = context
    INK, GREY, BLUE, ORANGE = "#1f2a44", "#9aa0a6", "#257de0", "#f47230"
    PARAMS = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]
    PARAM_LABELS = ["T (K)", "log X H2O", "log X CO2", "log X CH4", "log X CO", "log X NH3"]
    LAM_TICKS = [0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7]

    # the three models of the main text: label -> (output directory, colour)
    MODELS = {
        "Ariel-only specialist (011)": (MAIN / "runs/2026_12_09_atmo_deepsets/out_dec200_sp_s0", ORANGE),
        "Deep Sets (011)": (MAIN / "runs/2026_12_09_atmo_deepsets/out_dec200_g_s0", GREY),
        "Set Transformer (012, final)": (MAIN / "runs/2026_12_12_model_improvements/out_dec200_st_s0", "#c2185b"),
    }
    return (
        BLUE,
        FIG_DIR,
        G,
        GREY,
        INK,
        LAM_TICKS,
        MAIN,
        MODELS,
        ORANGE,
        PARAMS,
        PARAM_LABELS,
        PLANS,
        REPO,
        alt,
        eqx,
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
    def lam_x(title="wavelength λ (µm)", domain=(0.5, 7.8), field="λ:Q"):
        """Log wavelength axis with explicit ticks (log axes need explicit values and nice=False)."""
        return alt.X(field, title=title, scale=alt.Scale(type="log", domain=list(domain), nice=False),
                     axis=alt.Axis(values=LAM_TICKS, format="~g"))

    return (lam_x,)


@app.cell
def _(mo):
    mo.md(r"""
    # One network for any binning: what we did and what came out

    *Slices 007–012 (Dec 2026), evaluation only. Code: `source_jax/binning`, `source_jax/atmo`.*

    - **Question:** published spectra come on *their own* bins (edges, widths, error bars, gaps). Can **one** network read a spectrum on
      **any** binning and return the posterior of the 6 parameters ($T$, $\log X$ of H₂O, CO₂, CH₄, CO, NH₃)?
    - **Answer so far:** yes, on simulated data. The final model (Set Transformer) is as good on the Ariel bins as a network trained only
      for those bins, and it still works on binnings it never saw in training.

    **Two simulators, used one after the other** (both our own; neither is TauREx):

    | | **toy generator** (Part A) | **realistic generator** (Part B) |
    |---|---|---|
    | spectrum | $d(\lambda) = r + a\,f(\lambda)$, one fixed template | isothermal transit formula, made-up molecular bands at the real positions, random planet and star |
    | parameters | 2: $r$ (continuum), $a$ (band strength) | 6, as our data: $T$, $\log X$ of H₂O, CO₂, CH₄, CO, NH₃ |
    | exact posterior | **yes** (linear + Gaussian) | no |
    | question | does the network learn the *correct* posterior on any binning? | how accurate and honest on spectra like ours? |
    | models | L: Deep Sets, 5 members | Deep Sets, **Set Transformer (final)**, Ariel-only specialist; 5 members each |
    | training | 1M steps × 512 spectra | 250k steps × 512 spectra |
    | slices | 007–010 | 011–012 |
    | here | section 2 | sections 3–7 |

    Sections: 0 summary · 1 why · **Part A (toy):** 2 check against an exact answer · **Part B (realistic):** 3 data · 4 models ·
    5 training · 6 results · 7 calibration · 8 limits and open questions · 9 table of all runs

    /// details | Words used throughout
    - **bin:** an interval $[lo, hi]$ of wavelength with one measured depth $y$ and its error bar $\sigma$
    - **layout / binning:** the set of bins of one spectrum (number, edges, widths, gaps)
    - **resolution** $R = \lambda / \Delta\lambda$ (bin centre / bin width): high $R$ = narrow bins. Ariel: $R \approx 10$ / 50 / 15 in its three channels
    - **error metric** $\bar R$ = mean over the 6 parameters of RMSE(prediction) / prior sd. 1 = no better than guessing the prior mean, 0 = perfect
    - **pull** = (true − predicted mean) / predicted sd. Calibrated model: pulls ~ N(0, 1)
    - **coverage 68 %:** fraction of test spectra whose truth lies inside the predicted 68 % interval (should be 0.68)
    - **ensemble:** 5 networks trained from different random starts; prediction = their mixture
    ///
    """)


@app.cell
def _(MODELS, json, np):
    # per model: per-set summaries of the stored evaluation (source_jax.atmo.evaluate; same test spectra for every model)
    SUMMARY = {k: json.loads((d / "eval/summary.json").read_text())["sets"] for k, (d, _c) in MODELS.items()}
    RBAR = {k: {s: float(np.mean(v["rmse_rel_prior"])) for s, v in sets.items()} for k, sets in SUMMARY.items()}
    return (RBAR,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 0. Summary

    1. *(realistic)* **One network reads any binning.** On the Ariel bins it is as accurate as a network trained only for them ($\bar R$ 0.417 vs
       0.415); that specialist fails on every other binning ($\bar R$ 5–1300, worse than guessing). [sections 6.3, 6.4]
    2. *(toy)* **The method is sound:** on a toy with a known exact posterior the network reproduces it (mean, width, correlations) on any
       binning inside the training range, and is calibrated at every level. [section 2]
    3. *(realistic)* **What made the difference:** per-spectrum **input normalization** and **attention between bins** (Set Transformer). More steps,
       more members or a 4.6× bigger model each gain ≤ 1 % → close to a floor. [sections 4.2, 5.1, 6 (collapsed details)]
    4. *(both)* **Beyond the training range** (bins finer than seen) the Set Transformer stays sane; Deep Sets break. The members' disagreement
       warns about unfamiliar binnings (toy: clearly; realistic: weaker). [sections 2, 6.4, 7.1]
    5. *(realistic)* **Error bars roughly honest, not perfect:** molecules' σ 5–20 % too small in the core, tails too wide (non-Gaussian posteriors,
       Gaussian output). [section 7]
    6. **All on simulated data** from our own simplified generators; not yet applied to real spectra. [section 8]

    **Headline (realistic generator):** error of three models on test sets with different binnings. The specialist is trained only on the 52 Ariel bins. The
    other two are trained on random binnings.
    """)


@app.cell
def _(MODELS, RBAR, alt, pl):
    # test sets in reading order: label shown on the axis
    _sets = {"ariel": "Ariel 52 bins", "merged": "Ariel, pairs merged", "A": "random layouts (A)", "F": "random, full range (F)",
             "S5": "5 bins", "S50": "50 bins", "S500": "500 bins (R ≈ 180)", "C2": "R 300–1000 (C2)"}
    _rows = [dict(model=m, set=lab, R=RBAR[m][s]) for m in MODELS for s, lab in _sets.items()]
    _df = pl.DataFrame(_rows)
    _col = alt.Color("model:N", scale=alt.Scale(domain=list(MODELS), range=[c for _d, c in MODELS.values()]),
                     legend=alt.Legend(orient="top", title=None))
    _pts = alt.Chart(_df).mark_point(filled=True, size=90, opacity=0.9).encode(
        x=alt.X("set:N", sort=list(_sets.values()), title=None, axis=alt.Axis(labelAngle=-25)),
        y=alt.Y("R:Q", title="error R̄ (1 = guessing the prior mean)", scale=alt.Scale(type="log", domain=[0.3, 3000], nice=False),
                axis=alt.Axis(values=[0.3, 0.5, 1, 3, 10, 100, 1000])),
        color=_col, shape=alt.Shape("model:N", scale=alt.Scale(domain=list(MODELS), range=["square", "diamond", "circle"]), legend=None),
        xOffset=alt.XOffset("model:N", sort=list(MODELS)),
        tooltip=["model", "set", alt.Tooltip("R:Q", format=".3f")])
    _one = alt.Chart(pl.DataFrame({"y": [1.0]})).mark_rule(color="#888", strokeDash=[4, 3]).encode(y="y:Q")
    _left = (_one + _pts).properties(width=520, height=300, title="all three models (log scale)")

    # right: linear zoom; the specialist only on its own Ariel bins; values above the axis drawn at the top edge with their number
    _top = 1.1
    _z = _df.filter(~((pl.col("model") == list(MODELS)[0]) & (pl.col("set") != _sets["ariel"]))).with_columns(
        off=pl.col("R") > _top, R_plot=pl.min_horizontal(pl.col("R"), pl.lit(_top)))
    _xz = alt.X("set:N", sort=list(_sets.values()), title=None, axis=alt.Axis(labelAngle=-25))
    _enc = dict(x=_xz, xOffset=alt.XOffset("model:N", sort=list(MODELS)), color=_col)
    _yz = alt.Y("R_plot:Q", title="error R̄ (linear)", scale=alt.Scale(domain=[0, _top], nice=False))
    _in = alt.Chart(_z.filter(~pl.col("off"))).mark_point(filled=True, size=90, opacity=0.9).encode(
        y=_yz, shape=alt.Shape("model:N", scale=alt.Scale(domain=list(MODELS), range=["square", "diamond", "circle"]), legend=None),
        tooltip=["model", "set", alt.Tooltip("R:Q", format=".3f")], **_enc)
    _off = alt.Chart(_z.filter(pl.col("off"))).mark_point(shape="triangle-up", filled=True, size=110).encode(
        y=_yz, tooltip=["model", "set", alt.Tooltip("R:Q", format=".1f")], **_enc)
    _off_t = alt.Chart(_z.filter(pl.col("off"))).mark_text(dy=14, fontSize=11).encode(
        y=_yz, text=alt.Text("R:Q", format=".0f"), **_enc)
    _right = (_one + _in + _off + _off_t).properties(width=520, height=300,
                                                    title="zoom (linear): specialist only on its own bins; ▲ = off scale, value below")
    fig_headline = alt.hconcat(_left, _right).properties(title="one network for any binning: error per test set (lower = better)")
    fig_headline
    return (fig_headline,)


@app.cell
def _(RBAR, mo):
    _sp, _g, _st = (RBAR[k] for k in RBAR)
    mo.md(f"""
    - **Ariel bins:** specialist {_sp['ariel']:.3f} · Deep Sets {_g['ariel']:.3f} · Set Transformer {_st['ariel']:.3f}
      → the general model matches the specialist on the specialist's own bins
    - **any other binning:** the specialist breaks ($\\bar R$ {_sp['A']:.0f} on A, {_sp['C2']:.0f} on C2: far worse than guessing)
    - **beyond the training range** (C2, $R$ 300–1000; training had $R \\le 100$): Deep Sets {_g['C2']:.0f}, Set Transformer {_st['C2']:.2f}
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Why: the binning changes the answer of a fixed-grid network

    - our old networks (CNN, 2025) read **one fixed set of 52 bins**
    - real spectra (JWST, Ariel, HST) come on **their own bins** → must be rebinned onto ours
    - there are several "correct" ways to rebin; they differ by tens of ppm

    **WASP-39b, four rebinnings onto our 52 bins** (slice 007):
    """)


@app.cell
def _(BLUE, INK, ORANGE, PLANS, alt, pl):
    _d = pl.read_csv(PLANS / "figures/binning_wasp39b_diagnostic_2026_12_02.csv")
    _long = _d.select(
        pl.col("centre_um").alias("λ"),
        (pl.col("linear_hist") * 1e2).alias("linear interpolation"),
        (pl.col("tophat") * 1e2).alias("top-hat bin average"),
        (pl.col("taurex_simple_reversed") * 1e2).alias("TauREx simple"),
        (pl.col("taurex_flux_reversed") * 1e2).alias("TauREx flux"),
    ).unpivot(index="λ", variable_name="rebinning", value_name="transit depth (%)")
    _dom = ["linear interpolation", "top-hat bin average", "TauREx simple", "TauREx flux"]
    fig_wasp_rebin = alt.Chart(_long).mark_line(point=alt.OverlayMarkDef(size=25), strokeWidth=1.3).encode(
        x=alt.X("λ:Q", title="wavelength λ (µm)", scale=alt.Scale(type="log", domain=[0.5, 12], nice=False), axis=alt.Axis(values=[0.5, 1, 2, 3, 5, 8, 11], format="~g")),
        y=alt.Y("transit depth (%):Q", scale=alt.Scale(zero=False)),
        color=alt.Color("rebinning:N", scale=alt.Scale(domain=_dom, range=[ORANGE, INK, BLUE, "#00b894"]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["rebinning", alt.Tooltip("λ:Q", format=".3f"), alt.Tooltip("transit depth (%):Q", format=".4f")],
    ).properties(width=620, height=260, title="WASP-39b (JWST) rebinned onto our 52 bins, four ways")
    fig_wasp_rebin
    return (fig_wasp_rebin,)


@app.cell
def _(PLANS, json, mo, pl):
    _p = json.loads((PLANS / "figures/wasp39b_predictions_2026_12_02.json").read_text())
    _names = ["T (K)", "log X H2O", "log X CO2", "log X CH4", "log X CO", "log X NH3"]
    _ens = list(_p["ensembles"])[0]
    _rows = [{"rebinning": _reb, **{n: round(x, 2) for n, x in zip(_names, _vals)}} for _reb, _vals in _p["ensembles"][_ens]["predictions"].items()]
    mo.vstack([
        mo.md(f"Predictions of the 2025 CNN ensemble (`{_ens}`) for these rebinnings:"),
        mo.ui.table(pl.DataFrame(_rows), selection=None, show_download=False),
        mo.md(r"""
    - **CO moves by up to 3.9 dex** between rebinnings that differ by tens of ppm
    - a fixed-grid network cannot tell which rebinning is right, nor how much to trust it
    - (old dropout-era ensembles: this shows the *sensitivity*, not current results)

    **The idea:** give the network the bins *as they are*, each bin as a token (λ range, depth, error bar). It returns the posterior for exactly
    that binning: wide for few broad bins, narrow for many fine ones.
    """),
        mo.image(src=str(PLANS / "figures/binning_concept.png"), width=900),
        mo.md("*Fig. 1 of the plan (`docs/plans/BinningIndependent.pdf`): one atmosphere (a), binned two ways (b, c); one network, the right posterior for each (d).*"),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ---
    # Part A: toy generator (Stage 0a, slices 007–010)
    *2 parameters, exact posterior known → does the method learn the **correct** posterior on any binning?*
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Check against an exact answer (toy generator)

    Before the realistic generator: can a set network learn the **correct posterior on any binning** at all? Tested on a toy where the
    exact answer is known (slices 007–010).

    - **toy spectrum:** $d(\lambda) = r + a\,f(\lambda)$, $f$ = fixed template (two bands + unresolved lines); 2 parameters $(r, a)$
    - linear in $(r, a)$ + Gaussian noise + Gaussian prior → **exact posterior in closed form** for every binning
    - **model L:** Deep Sets, Gaussian head, ensemble of 5; trained on random layouts with $R \le 100$ (the same recipe as later for the realistic
      model, section 3); **trained only on the true $\theta$**, never shown the exact posterior
    - **training of L** (slice 009): 1M steps × 512 toy spectra, pool of 4M layouts, cosine 2e-3 → 1e-5; Deep Sets = each bin encoded
      alone, codes summed (section 4.4)
    """)


@app.cell
def _(MAIN, np):
    from source_jax.binning import layouts as LY
    from source_jax.binning.eval0a import run_set
    from source_jax.binning.gauss import mixture_moments
    from source_jax.binning.toy import Toy
    from source_jax.binning.train0a import load as load_0a

    TOY = Toy.make()
    _L_DIR = MAIN / "runs/2026_12_09_stage0a_pool/out_l_s0"
    _models, _, _ = load_0a(_L_DIR)
    # one atmosphere (r, a) = (1.1, 0.9), exposure 1, on three binnings; independent noise per binning
    _lays = {
        "20 bins (plan Fig. 1)": LY.from_edges(LY.FIG1_FINE),
        "4 bins (plan Fig. 1)": LY.from_edges(LY.FIG1_COARSE),
        "1 bin": LY.from_edges(np.array([0.5, 9.5])),
    }
    TOY_EX = {}
    for _k, (_name, _lay) in enumerate(_lays.items()):
        TOY_EX[_name] = run_set(_models, TOY, [_lay], np.random.default_rng(500 + _k), theta=np.array([[1.1, 0.9]]), exposure=np.array([1.0]))

    def _feats(z, s, j=None):
        g = {f: (z[f"{s}__{f}"] if j is None else z[f"{s}__{f}"][j]) for f in ("means", "covs", "exact_mean", "exact_cov", "theta")}
        mm, mc = mixture_moments(g["means"], g["covs"])
        dev = g["means"] - mm
        d_net, d_ex = g["theta"] - mm, g["theta"] - g["exact_mean"]
        return dict(
            est=mm, theta=g["theta"], exact_mean=g["exact_mean"],
            chi2_net=np.einsum("bi,bij,bj->b", d_net, np.linalg.inv(mc), d_net),
            chi2_exact=np.einsum("bi,bij,bj->b", d_ex, np.linalg.inv(g["exact_cov"]), d_ex),
            # member disagreement D: rms Mahalanobis distance of the member means from the ensemble mean (average member covariance)
            D=np.sqrt(np.einsum("mbi,bij,mbj->b", dev, np.linalg.inv(g["covs"].mean(0)), dev) / dev.shape[0]),
        )

    # every member's posterior on the slice 010 test sets (runs/2026_12_09_stage0a_best, saved weights of L s0)
    _z = dict(np.load(MAIN / "runs/2026_12_09_stage0a_best/out/2026_12_09_stage0a_pool__out_l_s0.npz"))
    TOY_SETS = {_s: _feats(_z, _s) for _s in ("A", "B_fine", "B_coarse", "C_finer", "D_one_bin", "C2_beyond")}
    TOY_S = {int(_n): _feats(_z, "S", _j) for _j, _n in enumerate(_z["S__n_bins_scan"])}
    TOY_FLAG = float(np.quantile(TOY_SETS["A"]["D"], 0.95))  # threshold: exceeded by 5 % of set A (the training distribution)
    return TOY, TOY_EX, TOY_FLAG, TOY_S, TOY_SETS


@app.cell
def _(BLUE, GREY, INK, TOY, TOY_EX, alt, np, pl):
    _K68 = float(np.sqrt(-2 * np.log(1 - 0.683)))

    def _ell(mean, cov, n=90):
        t = np.linspace(0, 2 * np.pi, n)
        return mean[None, :] + _K68 * (np.linalg.cholesky(cov) @ np.stack([np.cos(t), np.sin(t)])).T

    _NET = "#c2185b"
    _spec, _post = [], []
    for _name, _r in TOY_EX.items():
        _m = _r["M"][0]
        _lo, _hi = _r["LO"][0][_m], _r["HI"][0][_m]
        _y, _sg = _r["sim"]["y"][0][_m], _r["sim"]["sigma"][0][_m]
        _th = _r["sim"]["theta"][0]
        _g = TOY.grid[::8]
        _line = alt.Chart(pl.DataFrame({"λ": _g, "d": _th[0] + _th[1] * TOY.f[::8]})).mark_line(color=GREY, strokeWidth=0.8).encode(
            x=alt.X("λ:Q", title="wavelength λ (µm)", scale=alt.Scale(domain=[0.5, 9.5])),
            y=alt.Y("d:Q", title="depth", scale=alt.Scale(domain=[0.9, 2.3])))
        _b = pl.DataFrame({"lo": _lo, "hi": _hi, "c": 0.5 * (_lo + _hi), "y": _y, "ylo": _y - _sg, "yhi": _y + _sg})
        _w = alt.Chart(_b).mark_rule(color=BLUE, strokeWidth=2.5).encode(x="lo:Q", x2="hi:Q", y="y:Q")
        _e = alt.Chart(_b).mark_rule(color=BLUE, strokeWidth=1).encode(x="c:Q", y="ylo:Q", y2="yhi:Q")
        _spec.append((_line + _w + _e).properties(width=270, height=170, title=f"{_name}: what the network sees"))
        _rows = [pl.DataFrame({"r": p[:, 0], "a": p[:, 1], "k": np.arange(len(p)), "who": w}) for w, p in
                 [("exact posterior", _ell(_r["exact_mean"][0], _r["exact_cov"][0])), ("network (ensemble)", _ell(_r["mix_mean"][0], _r["mix_cov"][0]))]]
        _rows += [pl.DataFrame({"r": p[:, 0], "a": p[:, 1], "k": np.arange(len(p)), "who": f"member {j + 1}"})
                  for j, p in enumerate(_ell(_r["means"][j, 0], _r["covs"][j, 0]) for j in range(_r["means"].shape[0]))]
        _df = pl.concat(_rows)
        _x = alt.X("r:Q", title="r (continuum)", scale=alt.Scale(domain=[0.3, 1.8]))
        _yy = alt.Y("a:Q", title="a (band strength)", scale=alt.Scale(domain=[-0.2, 2.2]))
        _mem = alt.Chart(_df.filter(pl.col("who").str.starts_with("member"))).mark_line(color=_NET, strokeWidth=0.6, opacity=0.5).encode(
            x=_x, y=_yy, order="k:Q", detail="who:N")
        # two layers so that the exact posterior (dashed) is drawn on top of the network
        _main = alt.layer(*[alt.Chart(_df.filter(pl.col("who") == _w)).mark_line(strokeWidth=2.2).encode(
            x=_x, y=_yy, order="k:Q",
            color=alt.Color("who:N", scale=alt.Scale(domain=["network (ensemble)", "exact posterior"], range=[_NET, INK]),
                            legend=alt.Legend(orient="top", title=None, symbolType="stroke")),
            strokeDash=alt.StrokeDash("who:N", scale=alt.Scale(domain=["network (ensemble)", "exact posterior"], range=[[1, 0], [4, 4]]), legend=None))
            for _w in ("network (ensemble)", "exact posterior")])
        _true = alt.Chart(pl.DataFrame({"r": [_th[0]], "a": [_th[1]]})).mark_point(shape="diamond", filled=True, size=90, color=INK).encode(x=_x, y=_yy)
        _post.append((_mem + _main + _true).properties(width=270, height=220, title="68 % region of (r, a)"))
    fig_toy_examples = alt.vconcat(alt.hconcat(*_spec), alt.hconcat(*_post)).properties(
        title="one toy atmosphere (◆ true r, a), three binnings: the same network gives the right posterior for each")
    fig_toy_examples
    return (fig_toy_examples,)


@app.cell
def _(mo):
    mo.md(r"""
    - black dashed (exact) lies on the red line (network) in all three panels
    - **20 bins:** small, round region · **4 bins:** larger, tilted ($r$ and $a$ correlated) · **1 bin:** a thin ridge (one number measures
      only $r + a\bar f$) → the network reproduces all three, **including the correlations**
    - thin lines: the 5 members (they agree here)
    """)


@app.cell
def _(GREY, INK, TOY_FLAG, TOY_S, TOY_SETS, alt, np, pl):
    from source_jax.binning.toy import PRIOR_SD as _PSD

    _NET = "#c2185b"
    _MAXB = 294  # most bins of a training layout (full range at R = 100)
    _rows = []
    for _n, _f in TOY_S.items():
        for _who, _est in (("network", _f["est"]), ("exact posterior (best possible)", _f["exact_mean"])):
            _r = np.sqrt(np.mean((_est - _f["theta"]) ** 2, 0)) / _PSD
            _rows.append(dict(n=_n, who=_who, v=float(_r.mean())))
    _x = alt.X("n:Q", title="number of bins (regular, full range)", scale=alt.Scale(type="log", domain=[1, 3000], nice=False),
               axis=alt.Axis(values=[1, 3, 10, 30, 100, 300, 1000, 3000], format="~g"))
    _train = alt.Chart(pl.DataFrame({"a": [1], "b": [_MAXB]})).mark_rect(color="#2e7d32", opacity=0.07).encode(x="a:Q", x2="b:Q")
    _lab = alt.Chart(pl.DataFrame({"n": [1.3], "y": [40.0]})).mark_text(align="left", fontSize=11, color="#2e7d32").encode(
        x="n:Q", y="y:Q", text=alt.value("inside training range"))
    _accdf = pl.DataFrame(_rows)
    _acc = alt.layer(*[alt.Chart(_accdf.filter(pl.col("who") == _w)).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=35, filled=False)).encode(
        x=_x, y=alt.Y("v:Q", title="error (mean RMSE / prior sd of r, a)", scale=alt.Scale(type="log", domain=[0.05, 60], clamp=True),
                      axis=alt.Axis(values=[0.05, 0.1, 0.3, 1, 3, 10, 30], format="~g")),
        color=alt.Color("who:N", scale=alt.Scale(domain=["network", "exact posterior (best possible)"], range=[_NET, INK]),
                        legend=alt.Legend(orient="top", title=None, symbolType="stroke")),
        strokeDash=alt.StrokeDash("who:N", scale=alt.Scale(domain=["network", "exact posterior (best possible)"], range=[[1, 0], [4, 4]]), legend=None),
        tooltip=["who", "n", alt.Tooltip("v:Q", format=".3f")]) for _w in ("network", "exact posterior (best possible)")])
    _left = (_train + _lab + _acc).properties(width=330, height=250, title="accuracy vs number of bins (400 spectra each)")

    # warning: fraction of spectra flagged by the member disagreement D
    _fr = [dict(n=_n, frac=float(np.mean(_f["D"] > TOY_FLAG))) for _n, _f in TOY_S.items()]
    _flag = alt.Chart(pl.DataFrame(_fr)).mark_line(color=_NET, strokeWidth=2, point=alt.OverlayMarkDef(size=35, color=_NET)).encode(
        x=_x, y=alt.Y("frac:Q", title="spectra flagged by D", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=["n", alt.Tooltip("frac:Q", format=".0%")])
    _right = (_train + _flag).properties(width=330, height=250, title="warning: members disagree (D above threshold)")

    # calibration: fraction of true θ inside the p region, inside and beyond the training range
    _lv = np.round(np.arange(0.02, 0.99, 0.02), 2)
    _curves = {"random layouts (A, in range)": TOY_SETS["A"]["chi2_net"], "4 bins (in range)": TOY_SETS["B_coarse"]["chi2_net"],
               "800 bins (beyond)": TOY_S[800]["chi2_net"], "R 300–1000 (beyond)": TOY_SETS["C2_beyond"]["chi2_net"]}
    _cr = []
    for _lab2, _chi in _curves.items():
        _cr += [dict(curve=_lab2, p=float(p), frac=float(np.mean(_chi <= -2 * np.log(1 - p)))) for p in _lv]
    _cx = alt.X("p:Q", title="level p of the credible region", scale=alt.Scale(domain=[0, 1]))
    _cy = alt.Y("frac:Q", title="fraction of true θ inside", scale=alt.Scale(domain=[0, 1]))
    _diag = alt.Chart(pl.DataFrame({"p": [0.0, 1.0], "frac": [0.0, 1.0]})).mark_line(color=GREY, strokeDash=[4, 3]).encode(x=_cx, y=_cy)
    _cal = alt.Chart(pl.DataFrame(_cr)).mark_line(strokeWidth=2).encode(
        x=_cx, y=_cy, color=alt.Color("curve:N", scale=alt.Scale(domain=list(_curves), range=[_NET, "#f2a6c4", "#257de0", "#f47230"]),
                                      legend=alt.Legend(orient="bottom", title=None, columns=2, symbolType="stroke")),
        tooltip=["curve", "p", alt.Tooltip("frac:Q", format=".3f")])
    _calc = (_diag + _cal).properties(width=270, height=250, title="calibration (diagonal = calibrated)")
    fig_toy_summary = alt.hconcat(_left, _right, _calc).resolve_scale(color="independent")
    fig_toy_summary
    return (fig_toy_summary,)


@app.cell
def _(TOY_FLAG, TOY_S, TOY_SETS, mo, np):
    _f = lambda n: 100 * np.mean(TOY_S[n]["D"] > TOY_FLAG)
    _rm = lambda est, th: float(np.sqrt(np.mean((est - th) ** 2)))
    _x800 = _rm(TOY_S[800]["est"], TOY_S[800]["theta"]) / _rm(TOY_S[800]["exact_mean"], TOY_S[800]["theta"])
    _inA = 100 * np.mean(TOY_SETS["A"]["D"] > TOY_FLAG)
    mo.md(f"""
    - **inside the training range: as good as the exact posterior** (RMSE within ≈ 1 % of the exact posterior's) and **calibrated at every level** (curves on the diagonal)
    - **beyond it (bins narrower than seen in training): it breaks fast** (800 bins: RMSE {_x800:.0f}× the exact posterior's); the calibration curve bends,
      while the 68 % coverage alone still looks fine (≈ 0.7) → check the full curve, not one level
    - **the members notice:** $D$ = how far the 5 member means lie apart in units of the predicted width (needs no truth → usable on real
      data); threshold = exceeded by 5 % of the in-range set A. Flagged: {_inA:.0f} % in range (set A), {_f(500):.0f} % at 500 bins,
      {_f(800):.0f} % at 800 bins
    - **lesson for the real model:** keep test spectra inside the training range of $R$, or check $D$ (details: slice 010 notebook)
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ---
    # Part B: realistic generator (slices 011–012)
    *6 parameters like our data, no exact posterior → how accurate and how honest on spectra like ours? Everything from here to section 7.*
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Data: the realistic generator

    No real simulator on arbitrary bins was available → **our own fast generator** (slice 011), in the ballpark of our 105,887 ABC spectra
    (TauREx, Ariel bins).

    - **same 6 parameters, same prior** as our data: $T$ 100–5500 K (distribution of our labels), $\log X$ uniform
      (H₂O, CH₄: −9…−3; CO₂, NH₃: −9…−4; CO: −6…−3)
    - **nuisance** (drawn, not predicted): planet size ($R_0/R_\star$ from our data, given $T$), star radius, mass → gravity, exposure
    - **spectrum:** isothermal transit formula (Heng & Kitzmann 2017) with **made-up molecular bands at the real band positions**
    - **bins:** top-hat average over each bin; **noise** $\sigma_i \propto$ depth of one scale height × stellar photon noise × $1/\sqrt{\text{width}}$
    - **fresh on the GPU every batch** (≈ 2 ms per 512 spectra): the network never sees the same spectrum twice
    - not a real simulator: good enough to develop the networks, **not for conclusions about real planets**
    """)


@app.cell
def _(G, jax, jnp, np):
    # one generator draw, binned four ways (same atmosphere, same planet; independent noise per binning)
    GEN = G.make()
    ARIEL_LO, ARIEL_HI = G.ariel_layout()
    # seed 48: picked among 60 prior draws for clearly visible bands (all five molecules between 1e-6 and 1e-4)
    _key = jax.random.PRNGKey(48)
    EX_THETA = G.sample_theta(_key, GEN, 1)
    EX_NU = G.sample_nuisance(jax.random.fold_in(_key, 1), EX_THETA, GEN)

    def bin_example(lo, hi, seed):
        """Noise-free bin averages, sigma and one noisy measurement of the example atmosphere on the bins (lo, hi)."""
        _lo, _hi = jnp.asarray(np.asarray(lo)[None], jnp.float32), jnp.asarray(np.asarray(hi)[None], jnp.float32)
        mu = np.asarray(G.binned_depth(GEN, EX_THETA, EX_NU, _lo, _hi))[0]
        sg = np.asarray(G.noise_sd(EX_THETA, EX_NU, _lo, _hi))[0]
        return mu, sg, mu + sg * np.random.default_rng(seed).standard_normal(mu.size)

    return ARIEL_HI, ARIEL_LO, EX_THETA, GEN, bin_example


@app.cell
def _(
    ARIEL_HI,
    ARIEL_LO,
    BLUE,
    EX_THETA,
    GREY,
    INK,
    alt,
    bin_example,
    lam_x,
    log_edges,
    np,
    pl,
    random_layout,
):
    _e = log_edges(0.5, 7.8, 300)
    _fine, _, _ = bin_example(_e[:-1], _e[1:], 0)
    _fine_df = pl.DataFrame({"λ": np.sqrt(_e[1:] * _e[:-1]), "d": 1e6 * _fine})
    _e100, _e10 = log_edges(0.5, 7.8, 100), log_edges(0.5, 7.8, 8)
    _rl = random_layout(np.random.default_rng(5), r_range=(20.0, 60.0), lam_range=(0.5, 7.8))
    _lays = [
        ("Ariel: 52 bins", ARIEL_LO, ARIEL_HI),
        (f"R = 100: {_e100.size - 1} bins", _e100[:-1], _e100[1:]),
        (f"R = 8: {_e10.size - 1} bins", _e10[:-1], _e10[1:]),
        (f"a random training layout: {_rl[0].size} bins", _rl[0], _rl[1]),
    ]
    _panels = []
    for _i, (_name, _lo, _hi) in enumerate(_lays):
        _mu, _sg, _y = bin_example(_lo, _hi, 100 + _i)
        _b = pl.DataFrame({"lo": _lo, "hi": _hi, "λ": np.sqrt(_lo * _hi), "y": 1e6 * _y, "ylo": 1e6 * (_y - _sg), "yhi": 1e6 * (_y + _sg)})
        _base = alt.Chart(_fine_df).mark_line(color=GREY, strokeWidth=0.8).encode(x=lam_x(), y=alt.Y("d:Q", title="depth (ppm)", scale=alt.Scale(zero=False)))
        _wid = alt.Chart(_b).mark_rule(color=BLUE, strokeWidth=1.5, opacity=0.6).encode(x="lo:Q", x2="hi:Q", y="y:Q")
        _err = alt.Chart(_b).mark_rule(color=INK, strokeWidth=1).encode(x="λ:Q", y="ylo:Q", y2="yhi:Q")
        _pt = alt.Chart(_b).mark_point(color=INK, size=14, filled=True).encode(x="λ:Q", y="y:Q")
        _panels.append((_base + _wid + _err + _pt).properties(width=400, height=200, title=_name))
    _t = np.asarray(EX_THETA)[0]
    fig_binnings = alt.vconcat(alt.hconcat(*_panels[:2]), alt.hconcat(*_panels[2:])).properties(
        title=f"one simulated planet, four binnings (T = {_t[0]:.0f} K, chosen for visible bands; grey: noise-free at R = 300; blue: bin width; black: y ± σ)")
    fig_binnings
    return (fig_binnings,)


@app.cell
def _(mo):
    mo.md(r"""
    - **what the network gets per bin:** $(lo_i, hi_i, y_i, \sigma_i)$; any number of bins, any order
    - wider bins → smaller $\sigma$ (more light) but features washed out; the red end is noisier (fewer stellar photons)

    ### Random binnings in training
    Random layout per training example: $R$ log-uniform in 0.5–100, full range (50 %) or a sub-range ≥ 1.5 µm, jittered edges,
    random merges, dropped bins, one gap.

    - **the 12 below are only examples** of the distribution
    - **training:** a **pool of 1,000,000 layouts**, drawn once before training (seed 4000), kept on the GPU; each spectrum takes a random
      layout from the pool, with fresh θ, planet and noise → 250k steps × 512 = 128M spectra → **each layout seen ≈ 128×**
    - **test:** every set draws its **own layouts with its own seed** (A: 201, F: 206, …) → no test layout is in the training pool
      (A: same *distribution* as training; F, S, C, C2, Ariel: different distributions)
    - pool instead of fresh layouts: drawing layouts in Python was slower than the training step; in the toy (slice 009) a 1M pool was
      about as good as fresh layouts (KL 0.0125–0.0131 vs 0.0118). **To try:** more layouts (larger pool, or fresh ones) for the realistic model
    """)


@app.cell
def _(INK, alt, np, pl, random_layout):
    _rng = np.random.default_rng(7)
    _rows = []
    for _j in range(12):
        _lo, _hi = random_layout(_rng, r_range=(0.5, 100.0), lam_range=(0.5, 7.8))
        _rows.append(pl.DataFrame({"lo": _lo, "hi": _hi, "row": f"layout {_j + 1} ({_lo.size} bins)"}))
    _df = pl.concat(_rows)
    _order = _df["row"].unique(maintain_order=True).to_list()
    _lay = alt.Chart(_df).mark_bar(color=INK, opacity=0.8, stroke="white", strokeWidth=0.6, height=12).encode(
        x=alt.X("lo:Q", title="wavelength λ (µm)", scale=alt.Scale(type="log", domain=[0.5, 7.8], nice=False),
                axis=alt.Axis(values=[0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7], format="~g")),
        x2="hi:Q", y=alt.Y("row:N", sort=_order, title=None)).properties(width=520, height=20 * 12, title="12 random training layouts (examples; training uses a pool of 1M)")

    # distribution of the number of bins over 20,000 training layouts
    _n = np.array([random_layout(_rng, r_range=(0.5, 100.0), lam_range=(0.5, 7.8))[0].size for _ in range(20000)])
    _edges = np.unique(np.round(np.geomspace(1, 400, 40)))
    _c, _ = np.histogram(_n, _edges)
    _hist = alt.Chart(pl.DataFrame({"lo": _edges[:-1], "hi": _edges[1:], "f": _c / _c.sum(), "zero": 0.0})).mark_rect(
        color=INK, opacity=0.7, stroke="white", strokeWidth=0.5).encode(
        x=alt.X("lo:Q", title="number of bins", scale=alt.Scale(type="log", domain=[1, 400], nice=False), axis=alt.Axis(values=[1, 3, 10, 30, 100, 300])),
        x2="hi:Q", y=alt.Y("f:Q", title="fraction of layouts"), y2="zero:Q").properties(width=300, height=240,
        title=f"bins per training layout (median {int(np.median(_n))}, max {_n.max()})")
    fig_layouts = alt.hconcat(_lay, _hist)
    fig_layouts
    return (fig_layouts,)


@app.cell
def _(mo):
    mo.md(r"""
    - half the training layouts have **≤ 11 bins** → set A (layouts like training) is hard on purpose: many spectra carry little information

    ### In the ballpark of our data?
    Shape of the spectra on the Ariel bins, noise-free: generator (20,000 draws) vs our 105,887 ABC spectra. Shape $s = (d - \min d)/(\max d - \min d)$.
    """)


@app.cell
def _(ARIEL_HI, ARIEL_LO, G, GEN, jax, jnp, np):
    DATA_D = np.load("data/cleaned_up_version/cache/spectra.npy")
    _n = 20000
    _LO = jnp.asarray(np.tile(ARIEL_LO, (_n, 1)), jnp.float32)
    _HI = jnp.asarray(np.tile(ARIEL_HI, (_n, 1)), jnp.float32)
    GEN_D = np.asarray(G.simulate(jax.random.PRNGKey(0), GEN, _LO, _HI, jnp.ones_like(_LO, bool))["mu"], np.float64)
    return DATA_D, GEN_D


@app.cell
def _(ARIEL_HI, ARIEL_LO, DATA_D, GEN_D, INK, ORANGE, alt, lam_x, np, pl):
    _c = np.sqrt(ARIEL_LO * ARIEL_HI)
    _col = alt.Color("source:N", scale=alt.Scale(domain=["our data (ABC)", "generator"], range=[INK, ORANGE]), legend=alt.Legend(orient="top", title=None))
    _rng = np.random.default_rng(1)
    _ex, _rows = [], []
    for _src, _d in (("our data (ABC)", DATA_D), ("generator", GEN_D)):
        _s = (_d - _d.min(1, keepdims=True)) / (_d.max(1) - _d.min(1))[:, None]
        _p = np.percentile(_s, [25, 50, 75], axis=0)
        _rows.append(pl.DataFrame({"λ": _c, "lo": _p[0], "med": _p[1], "hi": _p[2], "source": _src}))
        for _i in _rng.choice(_d.shape[0], 10, replace=False):
            _ex.append(pl.DataFrame({"λ": _c, "rel": 100 * (_d[_i] / _d[_i].mean() - 1), "source": _src, "id": f"{_src}{_i}"}))
    _df = pl.concat(_rows)
    _band = alt.Chart(_df).mark_area(opacity=0.18).encode(x=lam_x(), y=alt.Y("lo:Q", title="shape s"), y2="hi:Q", color=_col)
    _line = alt.Chart(_df).mark_line(strokeWidth=2).encode(x=lam_x(), y="med:Q", color=_col)
    _shape = (_band + _line).properties(width=420, height=240, title="shape: median and 25–75 %")
    _exs = alt.Chart(pl.concat(_ex)).mark_line(strokeWidth=1, opacity=0.7).encode(
        x=lam_x(), y=alt.Y("rel:Q", title="depth / mean − 1 (%)", scale=alt.Scale(domain=[-30, 40], clamp=True)), color=_col, detail="id:N",
    ).properties(width=420, height=240, title="10 random spectra each")
    fig_ballpark = alt.hconcat(_exs, _shape)
    fig_ballpark
    return (fig_ballpark,)


@app.cell
def _(mo):
    mo.md(r"""
    - same depth levels (by construction), same band positions (1.4, 1.9, 2.7, 3.3, 4.3 µm), same overall shape
    - differences in the details: our data have a higher red end, smoother band systems; generator bands ≈ 1.4× too strong
    - details: slice 011 notebook, section 2

    ### Test sets
    Fixed seeds, never used in training; every model is evaluated on **the same spectra**.
    """)


@app.cell
def _(mo, pl):
    _rows = [
        ("ariel", "5000", "the 52 Ariel bins", "the target instrument; specialist's home turf"),
        ("merged", "5000", "Ariel bins merged in pairs (26 bins)", "consistency: coarser bins must not help"),
        ("A", "5000", "random layouts as in training (R 0.5–100)", "the training distribution (many near-empty layouts)"),
        ("F", "5000", "random layouts over the full range, ≥ 35 bins", "informative layouts"),
        ("S1 … S1200", "500 each", "regular log bins over the full range, 1 to 1200 bins", "error vs number of bins (> 288 bins: beyond training)"),
        ("C", "2000", "random layouts, R 150–300", "beyond training (finer bins)"),
        ("C2", "2000", "random layouts, R 300–1000", "far beyond training"),
    ]
    mo.ui.table(pl.DataFrame(_rows, schema=["set", "spectra", "binning", "tests"], orient="row"), selection=None, show_download=False)


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Models (realistic generator)

    **Idea: a spectrum is a *set* of bins.** The network must accept any number of bins, in any order, and give the same answer for the
    same bins. All our models share this pipeline; only the **encoder** (the part that turns $n$ bins into one fixed-size vector) differs.
    """)


@app.cell
def _(BLUE, GREY, INK, MAIN, ORANGE, eqx, jax, json):
    from source_jax.binning.model import DeepSetsGaussian, SetConfig

    def _count(tree):
        return int(sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(tree, eqx.is_array))))

    def _build(run_dir):
        _cfg = SetConfig(**json.loads((run_dir / "meta.json").read_text())["set_config"])
        _m = DeepSetsGaussian(_cfg, key=jax.random.PRNGKey(0))
        _enc = _m.phi if _m.enc is None else _m.enc
        return dict(cfg=_cfg, enc=_count(_enc), rho=_count(_m.rho), total=_count(_m))

    # parameter counts of one member, read off freshly built models with each run's own config
    N_PAR = {
        "Deep Sets (011)": _build(MAIN / "runs/2026_12_09_atmo_deepsets/out_dec200_g_s0"),
        "Set Transformer (012, final)": _build(MAIN / "runs/2026_12_12_model_improvements/out_dec200_st_s0"),
        "flat MLP, Ariel bins only (012)": _build(MAIN / "runs/2026_12_12_model_improvements/out_flatnorm_s0"),
        "big Set Transformer (012, control)": _build(MAIN / "runs/2026_12_12_model_improvements/out_stbig_s0"),
    }

    # ---- SVG diagram: the shared pipeline (top row) and the three encoders (rows below)
    _svg = []

    def _t(x, y, s, size=12, weight="normal", color=INK, anchor="middle", italic=False):
        _svg.append(f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' font-weight='{weight}' fill='{color}' text-anchor='{anchor}'"
                    + (" font-style='italic'" if italic else "") + f">{s}</text>")

    def _box(x, y, w, h, title, lines, kind="fixed", color=INK):
        """kind: data (solid ink), fixed (dashed grey: a formula, nothing learned), learned (filled colour)."""
        if kind == "learned":
            _style = f"fill='{color}' fill-opacity='0.12' stroke='{color}' stroke-width='2'"
        elif kind == "data":
            _style = f"fill='white' stroke='{INK}' stroke-width='1.5'"
        else:
            _style = f"fill='white' stroke='{GREY}' stroke-width='1.5' stroke-dasharray='6 4'"
        _svg.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='8' {_style}/>")
        _t(x + w / 2, y + 20, title, 13, "bold", color if kind == "learned" else INK)
        for _k, _line in enumerate(lines):
            _t(x + w / 2, y + 40 + 17 * _k, _line, 11.5)
        return x + w

    def _arrow(x1, y1, x2, y2, label="", below=""):
        _svg.append(f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{INK}' stroke-width='1.4' marker-end='url(#arr)'/>")
        if label:
            _t((x1 + x2) / 2, min(y1, y2) - 6, label, 10.5, color="#555")
        if below:
            _t((x1 + x2) / 2, max(y1, y2) + 15, below, 10.5, color="#555")

    _st, _ds, _fl = N_PAR["Set Transformer (012, final)"], N_PAR["Deep Sets (011)"], N_PAR["flat MLP, Ariel bins only (012)"]
    _c = _st["cfg"]
    _y0, _h, _g = 40, 120, 46
    _x = 10
    _x = _box(_x, _y0, 130, _h, "spectrum", ["n bins, any n,", "any order", "per bin:", "(lo, hi, y, σ)"], "data")
    _arrow(_x + 2, _y0 + _h / 2, _x + _g - 2, _y0 + _h / 2)
    _x = _box(_x + _g, _y0, 150, _h, "normalize", ["c = mean depth", "s = spread of y/c − 1", "(both per spectrum)", "→ 3.2"])
    _arrow(_x + 2, _y0 + _h / 2, _x + _g - 2, _y0 + _h / 2)
    _x = _box(_x + _g, _y0, 150, _h, "token per bin", [f"{_c.n_token} numbers:", "position, width,", "(y/c − 1)/s, ln σ/(cs),", "sin/cos, precision → 3.3"])
    _arrow(_x + 2, _y0 + _h / 2, _x + _g - 2, _y0 + _h / 2, "n × 26")
    _xe = _x + _g
    _x = _box(_xe, _y0, 170, _h, "ENCODER", ["n tokens → one vector h", "(fixed size)", "learned; 3 options ↓", ""], "learned", BLUE)
    _arrow(_x + 2, _y0 + _h / 2, _x + _g - 2, _y0 + _h / 2, "h", "+ln c, s")
    _x = _box(_x + _g, _y0, 150, _h, "ρ: MLP", [f"{_c.rho_depth} hidden layers × {_c.rho_width}", "once per spectrum", f"{_st['rho']:,} parameters", ""], "learned", ORANGE)
    _arrow(_x + 2, _y0 + _h / 2, _x + _g - 2, _y0 + _h / 2, "6 + 21")
    _x = _box(_x + _g, _y0, 160, _h, "Gaussian over θ", ["mean μ (6 numbers)", "covariance Σ = L Lᵀ", "(21 numbers in L)", "6 params jointly"])
    _arrow(_x + 2, _y0 + _h / 2, _x + _g - 2, _y0 + _h / 2)
    _x = _box(_x + _g, _y0, 150, _h, "ensemble", ["5 members,", "own random starts", "→ mixture of", "5 Gaussians"])
    _W = _x + 10
    # encoder options
    _rows = [
        ("Deep Sets (011)", f"{_ds['enc']:,} parameters", [
            ("φ: MLP on each bin alone", [f"{_ds['cfg'].phi_depth} layers × {_ds['cfg'].phi_width}", f"→ code of {_ds['cfg'].code_dim} per bin", "same weights for all bins"], "learned"),
            ("sum over bins", ["Σ codes, then", "sign · ln(1 + |·|)", "order and n drop out"], "fixed"),
        ], "bins never see each other: only the sum mixes them"),
        ("Set Transformer (012, final)", f"{_st['enc']:,} parameters", [
            ("embed", [f"linear 26 → {_c.d_model}", "per bin", ""], "learned"),
            (f"{_c.n_layers} × self-attention", ["every bin looks at", f"every other bin ({_c.n_heads} heads)", "+ MLP per bin → 3.4"], "learned"),
            ("pool by attention", [f"{_c.n_seeds} learned 'questions',", "each a weighted mean", f"over bins → {_c.n_seeds}×{_c.d_model}"], "learned"),
        ], "bins compare with each other before pooling"),
        ("flat MLP (012; Ariel bins only)", f"{_fl['enc']:,} parameters", [
            ("52 values in a row", ["(y/c − 1)/s of the", "52 Ariel bins", "+ ln c, ln s"], "fixed"),
            ("MLP", [f"{_fl['cfg'].phi_depth} layers × {_fl['cfg'].rho_width}", "position = input slot", "(no λ, no σ given)"], "learned"),
        ], "a control: works only on the one fixed binning"),
    ]
    _yr = _y0 + _h + 70
    _t(_xe, _yr - 22, "the three encoders:", 13, "bold", BLUE, anchor="start")
    _svg.append(f"<path d='M{_xe + 85},{_y0 + _h + 4} V{_yr - 36}' stroke='{BLUE}' stroke-width='1.4' stroke-dasharray='4 3' marker-end='url(#arrb)'/>")
    _hr, _wb = 92, 175
    for _i, (_name, _npar, _boxes, _note) in enumerate(_rows):
        _yy = _yr + _i * (_hr + 22)
        _t(10, _yy + 30, _name, 13, "bold", BLUE, anchor="start")
        _t(10, _yy + 50, _npar, 11.5, anchor="start")
        _t(10, _yy + 68, _note, 11, color="#555", anchor="start", italic=True)
        _xx = 330
        for _j, (_title, _lines, _kind) in enumerate(_boxes):
            if _j:
                _arrow(_xx + 2, _yy + _hr / 2, _xx + _g - 2, _yy + _hr / 2)
                _xx += _g
            _xx = _box(_xx, _yy, _wb, _hr, _title, _lines, _kind, BLUE)
        _arrow(_xx + 2, _yy + _hr / 2, _xx + _g - 2, _yy + _hr / 2, "h")
    _H = _yr + 3 * (_hr + 22) + 10
    # legend
    _svg.append(f"<rect x='10' y='8' width='26' height='14' rx='3' fill='{BLUE}' fill-opacity='0.25' stroke='{BLUE}'/>")
    _t(42, 20, "learned (trained weights)", 12, anchor="start")
    _svg.append(f"<rect x='220' y='8' width='26' height='14' rx='3' fill='white' stroke='{GREY}' stroke-dasharray='5 3'/>")
    _t(252, 20, "fixed formula (nothing learned)", 12, anchor="start")
    _t(_W - 10, 20, f"top row = final model; one member: {_st['total']:,} parameters, the ensemble of 5: {5 * _st['total'] / 1e6:.1f}M", 12, anchor="end")
    MODEL_SVG = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {_W} {_H}' width='{_W}' height='{_H}' style='font-family:sans-serif'>"
                 f"<rect width='100%' height='100%' fill='white'/>"
                 f"<defs><marker id='arr' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'>"
                 f"<path d='M0,0 L10,5 L0,10 z' fill='{INK}'/></marker>"
                 f"<marker id='arrb' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'>"
                 f"<path d='M0,0 L10,5 L0,10 z' fill='{BLUE}'/></marker></defs>{''.join(_svg)}</svg>")
    return MODEL_SVG, N_PAR


@app.cell
def _(MODEL_SVG, mo):
    mo.vstack([
        mo.md("### 4.1 Overview"),
        mo.Html(f"<div style='overflow-x:auto'>{MODEL_SVG}</div>"),
        mo.md(r"""
    - top row = the final model; the 011 Deep Sets normalized by $c$ only (plain mean, no $s$)
    - **output:** a full Gaussian over the 6 parameters (in prior-standardized units): mean + covariance (correlations, e.g. $T$ vs abundances)
    - **loss:** Gaussian negative log-likelihood of the true $\theta$ → the network learns both a best guess and its uncertainty
    - **permutation invariant by construction:** shuffling the bins does not change the output; padding bins are masked out
    """),
    ])


@app.cell
def _(N_PAR, mo, pl):
    _rows = [dict(model=k, encoder=v["enc"], rho=v["rho"], **{"one member": v["total"], "ensemble (5)": 5 * v["total"]}) for k, v in N_PAR.items()]
    mo.vstack([mo.md("Parameters (read off the built models):"),
               mo.ui.table(pl.DataFrame(_rows), selection=None, show_download=False, format_mapping={c: "{:,}" for c in ["encoder", "rho", "one member", "ensemble (5)"]})])


@app.cell
def _(mo):
    mo.md(r"""
    ### 4.2 Input normalization (the step that mattered most besides attention)

    Depths differ by **orders of magnitude** between planets (planet / star size), the features by another factor ≈ 20. A network learns
    poorly from inputs spread over such ranges. Per spectrum, from its own bins (fixed formulas):

    - $c$ = mean depth (weighted by bin width in $\ln\lambda$, so densely binned regions do not dominate)
    - $s$ = spread of $y/c - 1$ over the bins (feature size)
    - token gets $(y_i/c - 1)/s$ (shape, always of order 1) and $\ln\big(\sigma_i / (c\,s)\big)$ (noise relative to the feature size)
    - $\ln c$ and $\ln s$ are **not thrown away**: they go to ρ next to h (the feature size carries information on $T$ and $\mu$)
    """)


@app.cell
def _(G, GEN, jax, np, random_layout):
    from source_jax.atmo.train import simulate_layouts

    # 3000 spectra on random training layouts (fixed seed): raw and normalized token values
    _rng = np.random.default_rng(31)
    _lays = [random_layout(_rng, r_range=(0.5, 100.0), lam_range=(0.5, 7.8)) for _ in range(3000)]
    NORM_SIM = simulate_layouts(GEN, _lays, jax.random.PRNGKey(31))
    # three Ariel-bin spectra with very different depth levels (1 %, 50 %, 99 % quantile of c over 3000 prior draws)
    _lo, _hi = G.ariel_layout()
    NORM_ARIEL = simulate_layouts(GEN, [(_lo, _hi)] * 3000, jax.random.PRNGKey(32))
    return NORM_ARIEL, NORM_SIM


@app.cell
def _(BLUE, INK, NORM_ARIEL, NORM_SIM, ORANGE, alt, lam_x, np, pl):
    def _norm(lo, hi, y, m):
        """c (width-weighted mean), s (spread) and the normalized values, as in the model (S_FLOOR 1e-3)."""
        w = np.where(m, np.log(hi / lo), 0.0)
        c = (w * y).sum(-1) / w.sum(-1)
        r = np.where(m, y / c[:, None] - 1, 0.0)
        s = np.sqrt((w * r * r).sum(-1) / w.sum(-1) + 1e-6)
        return c, s, r, r / s[:, None]

    _A = NORM_ARIEL
    _c, _s, _r, _z = _norm(_A["LO"], _A["HI"], _A["y"], _A["M"])
    _pick = [int(np.argsort(_c)[int(q * (len(_c) - 1))]) for q in (0.02, 0.5, 0.98)]
    _nb = int(_A["M"][0].sum())  # the 52 real bins (the rest is padding)
    _lam = np.sqrt(_A["LO"][0, :_nb] * _A["HI"][0, :_nb])
    _cols = [BLUE, INK, ORANGE]
    _rows = []
    for _k, _i in enumerate(_pick):
        _lab = f"planet {'abc'[_k]}: c = {1e6 * _c[_i]:,.0f} ppm, s = {100 * _s[_i]:.1f} %"
        _rows.append(pl.DataFrame({"λ": _lam, "raw": 1e6 * _A["y"][_i, :_nb], "rel": 100 * _r[_i, :_nb], "norm": _z[_i, :_nb], "planet": _lab}))
    _df = pl.concat(_rows)
    _col = alt.Color("planet:N", scale=alt.Scale(range=_cols), legend=alt.Legend(orient="top", title=None, columns=1))

    def _panel(field, title, ytitle, log=False):
        _y = alt.Y(f"{field}:Q", title=ytitle, scale=alt.Scale(type="log") if log else alt.Scale(zero=False))
        return alt.Chart(_df).mark_line(strokeWidth=1.4, point=alt.OverlayMarkDef(size=10)).encode(
            x=lam_x(), y=_y, color=_col).properties(width=280, height=200, title=title)

    _p = alt.hconcat(_panel("raw", "raw depth y", "ppm (log)", log=True), _panel("rel", "y / c − 1", "%"),
                     _panel("norm", "token: (y / c − 1) / s", "units of s"))

    # spread of the depth token within each spectrum, 3000 spectra on random layouts (≥ 5 bins):
    # 011 (plain mean c, fixed scale 0.1) vs 012 (width-weighted c, own s); 012 is 1 by construction
    _S = NORM_SIM
    _m = _S["M"].astype(bool)
    _keep = _m.sum(-1) >= 5
    _cp = np.where(_m, _S["y"], 0).sum(-1) / _m.sum(-1)
    _old_tok = np.where(_m, (_S["y"] / _cp[:, None] - 1) / 0.1, np.nan)
    _new_tok = np.where(_m, _norm(_S["LO"], _S["HI"], _S["y"], _m)[3], np.nan)
    _sd_old, _sd_new = np.nanstd(_old_tok, -1)[_keep], np.nanstd(_new_tok, -1)[_keep]
    _edges = np.geomspace(1e-3, 30, 61)
    _h = []
    for _lab, _v in (("011: (y/c − 1) / 0.1", _sd_old), ("012: (y/c − 1) / s", _sd_new)):
        _cnt, _ = np.histogram(np.clip(_v, 1.01e-3, 29.9), _edges)
        _h.append(pl.DataFrame({"lo": _edges[:-1], "hi": _edges[1:], "f": _cnt / _cnt.sum(), "zero": 0.0, "token": _lab}))
    _hist = alt.Chart(pl.concat(_h)).mark_rect(opacity=0.6).encode(
        x=alt.X("lo:Q", title="spread (sd) of the depth token within one spectrum", scale=alt.Scale(type="log", domain=[1e-3, 30], nice=False),
                axis=alt.Axis(values=[0.001, 0.01, 0.1, 1, 10], format="~g")),
        x2="hi:Q", y=alt.Y("f:Q", title="fraction of spectra"), y2="zero:Q",
        color=alt.Color("token:N", scale=alt.Scale(range=["#9aa0a6", "#c2185b"]), legend=alt.Legend(orient="top", title=None, columns=1)),
    ).properties(width=420, height=200, title="3000 spectra on random layouts: how big the token's wiggles are")
    fig_norm = alt.vconcat(_p, _hist).resolve_scale(color="independent")
    NORM_Q = dict(old=np.percentile(_sd_old, [5, 50, 95]), new=np.percentile(_sd_new, [5, 50, 95]))
    fig_norm
    return NORM_Q, fig_norm


@app.cell
def _(NORM_Q, RBAR, mo):
    _ = RBAR
    mo.md(f"""
    - top: three planets on the Ariel bins → after normalization all three shapes live on the same scale
    - bottom: with a fixed scale (011) the token's wiggles span **{NORM_Q['old'][2] / NORM_Q['old'][0]:.0f}×** between spectra
      (5–95 %: {NORM_Q['old'][0]:.3f} … {NORM_Q['old'][2]:.2f}): for flat spectra every token ≈ 0. With its own $s$ (012) the spread is ≈ 1 for every spectrum
    - **effect** (slice 012): normalization alone −2.5 % error on the Ariel bins; for the flat MLP on the Ariel bins raw depths 0.427 →
      normalized 0.416, i.e. as good as the Set Transformer trained on the Ariel bins only (0.415) → on a *fixed* binning, the normalization is the whole gain
    """)


@app.cell
def _(N_PAR, mo, pl):
    _c = N_PAR["Set Transformer (012, final)"]["cfg"]
    _rows = [
        ("1", "position", "2u − 1, u = ln(λ/0.5 µm) / ln(7.8/0.5)", "where the bin is (−1 … 1)"),
        ("2", "relative width", "(ln(Δλ/λ) + 3) / 2", "how wide (≈ −ln R)"),
        ("3", "depth", "(y/c − 1) / s", "the measurement, normalized (3.2)"),
        ("4", "error bar", "ln(σ / (c s) / 0.165)", "noise relative to the feature size"),
        (f"5–{4 + 2 * _c.n_freq}", "fine position", f"sin, cos(2π k u), k = 1, 2, 4, …, {2 ** (_c.n_freq - 1)}", "lets the net tell nearby λ apart"),
        (f"{5 + 2 * _c.n_freq}–{6 + 2 * _c.n_freq}", "precision", "w = (0.165 / (σ/(cs)))², capped; w · depth", "inverse-variance weight, ready-made"),
    ]
    mo.vstack([
        mo.md(f"### 4.3 One token per bin ({_c.n_token} numbers, fixed formulas)"),
        mo.ui.table(pl.DataFrame(_rows, schema=["#", "feature", "formula", "why"], orient="row"), selection=None, show_download=False),
        mo.md("- no learned lookup table: the first learned layer (embed / φ) maps these numbers into the network's own space"),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ### 4.4 Attention, shown on the trained model

    **Deep Sets** (011): every bin $i$ is encoded *alone*, $c_i = \phi(t_i)$ ($t_i$ = token of 4.3), then summed, $h = \sum_i c_i$.
    A bin cannot know what its neighbours look like ("band or continuum?") before the sum.

    **Self-attention** (one head; vectors $x_i \in \mathbb{R}^{128}$ per bin, after the embedding $x_i = W_e t_i$):

    $$q_i = W_Q x_i, \quad k_j = W_K x_j, \quad v_j = W_V x_j \qquad (\text{query, key, value}; W \text{ learned}, 32 \times 128)$$

    $$a_{ij} = \frac{\exp(q_i \cdot k_j / \sqrt{32})}{\sum_{j'} \exp(q_i \cdot k_{j'} / \sqrt{32})}, \qquad
      x_i \leftarrow x_i + W_O \Big[\textstyle\sum_j a_{ij}\, v_j\Big]_{\text{4 heads}}$$

    - $a_{ij}$ = **how much bin $i$ looks at bin $j$**; $\sum_j a_{ij} = 1$ (a weighted average over all bins)
    - the weights depend on the data: large if $i$'s query matches $j$'s key → each bin collects information from the bins that matter for it
    - **4 heads** = 4 independent sets $(W_Q, W_K, W_V)$ in parallel, outputs concatenated; then a small MLP per bin; LayerNorm before each
      part (pre-LN); **2 such layers**
    - permutation invariant: no bin order enters, only the token contents (λ, width, y, σ)

    **Pooling by attention** (from $n$ bins to a fixed-size summary): the same formula, but the queries are **4 learned vectors**
    $s_1, \dots, s_4$ ("seeds"), the same for every spectrum:

    $$b_{kj} = \operatorname{softmax}_j\!\big(W_Q s_k \cdot W_K x_j / \sqrt{32}\big), \qquad z_k = W_O \Big[\textstyle\sum_j b_{kj}\, W_V x_j\Big]_{\text{4 heads}}$$

    - **"learned query $k$" in the plot = $s_k$**: a fixed probe that asks every bin "how relevant are you to me?"; the answer
      $b_{kj}$ depends on the bin's content, so different spectra get different weights
    - $h = (z_1, z_2, z_3, z_4)$, $4 \times 128 = 512$ numbers → MLP head → mean and covariance of θ
    - with 1 query and equal weights this would be a plain mean (≈ Deep Sets)

    Below: the final model (member 1) on the planet of section 3, Ariel bins. Heatmaps: $a_{ij}$ (row $i$ = bin looking, column $j$ = bin
    looked at) per layer and head; line plot: $b_{kj}$ averaged over the 4 heads, one line per learned query $k$.
    """)


@app.cell
def _(ARIEL_HI, ARIEL_LO, MODELS, bin_example, eqx, jax, jnp, np):
    from source_jax.atmo.train import load as load_ensemble

    ST_MODELS, _scfg, _tcfg = load_ensemble(MODELS["Set Transformer (012, final)"][0])
    _m = jax.tree_util.tree_map(lambda x: x[0] if eqx.is_array(x) else x, ST_MODELS)

    def _weights(att, q_in, k_in, mask_k):
        """Attention weights [heads, queries, keys] of an equinox MultiheadAttention (as inside it: softmax(q k / sqrt(d)))."""
        q = jax.vmap(att.query_proj)(q_in).reshape(q_in.shape[0], att.num_heads, -1)
        k = jax.vmap(att.key_proj)(k_in).reshape(k_in.shape[0], att.num_heads, -1)
        lg = jnp.einsum("qhd,khd->hqk", q, k) / jnp.sqrt(q.shape[-1])
        return jax.nn.softmax(jnp.where(mask_k[None, None, :], lg, -jnp.inf), -1)

    def attention_maps(lo, hi, y, sg):
        """Self-attention weights of every block [layers, heads, n, n] and pooling weights [heads, seeds, n] of member 1."""
        lo, hi, y, sg = (jnp.asarray(a, jnp.float32) for a in (lo, hi, y, sg))
        mask = jnp.ones(lo.shape[0], bool)
        t, _ = _m._tokens_v2(lo, hi, y, sg, mask)
        x = jax.vmap(_m.enc.embed)(t)
        selfw = []
        for b in _m.enc.blocks:
            h = jax.vmap(b.ln1)(x)
            selfw.append(np.asarray(_weights(b.att, h, h, mask)))
            x = b(x, mask)
        pool = np.asarray(_weights(_m.enc.pma, _m.enc.seeds, jax.vmap(_m.enc.ln)(x), mask))
        return np.stack(selfw), pool

    _, _sg, _y = bin_example(ARIEL_LO, ARIEL_HI, 100)
    ATT_SELF, ATT_POOL = attention_maps(ARIEL_LO, ARIEL_HI, _y, _sg)
    ATT_Y = _y
    return ATT_POOL, ATT_SELF, ATT_Y


@app.cell
def _(ARIEL_HI, ARIEL_LO, ATT_POOL, ATT_SELF, ATT_Y, INK, alt, lam_x, np, pl):
    _lam = np.sqrt(ARIEL_LO * ARIEL_HI)
    _n = _lam.size
    _lab = [f"{v:.2f}" for v in _lam]
    _rows = []
    for _l in range(ATT_SELF.shape[0]):
        for _hd in range(ATT_SELF.shape[1]):
            _w = ATT_SELF[_l, _hd]
            _qi, _ki = np.meshgrid(np.arange(_n), np.arange(_n), indexing="ij")
            _rows.append(pl.DataFrame({"query": _qi.ravel(), "key": _ki.ravel(), "w": np.round(_w.ravel(), 4),
                                       "panel": f"layer {_l + 1}, head {_hd + 1}"}))
    _df = pl.concat(_rows)
    _ticks = [int(i) for i in np.searchsorted(_lam, [1, 2, 3, 4, 6])]
    _ax = dict(values=_ticks, labelExpr=f"{_lab}[datum.value]")
    _heat = alt.Chart(_df).mark_rect().encode(
        x=alt.X("key:O", title="bin looked at (λ, µm)", axis=alt.Axis(**_ax, labelAngle=0)),
        y=alt.Y("query:O", title="bin looking (λ, µm)", axis=alt.Axis(**_ax)),
        color=alt.Color("w:Q", title="weight", scale=alt.Scale(scheme="blues", type="sqrt", domain=[0, 0.3], clamp=True)),
        tooltip=["panel", "query", "key", "w"],
    ).properties(width=190, height=190).facet(facet=alt.Facet("panel:N", title=None), columns=4)

    # pooling: weight of each bin for each learned question (heads averaged), with the measured spectrum on top
    _pw = ATT_POOL.mean(0)
    _pdf = pl.concat([pl.DataFrame({"λ": _lam, "w": _pw[_k], "query": f"learned query {_k + 1}"}) for _k in range(_pw.shape[0])])
    _spec = alt.Chart(pl.DataFrame({"λ": _lam, "y": 1e6 * ATT_Y})).mark_line(color=INK, point=alt.OverlayMarkDef(size=12)).encode(
        x=lam_x(title=None), y=alt.Y("y:Q", title="depth (ppm)", scale=alt.Scale(zero=False))).properties(width=640, height=110,
        title="the measured spectrum (Ariel bins)")
    _pool = alt.Chart(_pdf).mark_line(strokeWidth=1.6, point=alt.OverlayMarkDef(size=10)).encode(
        x=lam_x(), y=alt.Y("w:Q", title="pooling weight"), color=alt.Color("query:N", scale=alt.Scale(scheme="tableau10"),
                                                                              legend=alt.Legend(orient="right", title=None)),
    ).properties(width=640, height=170, title="pooling weights b_kj: how much each bin counts for each of the 4 learned queries (heads averaged)")
    _uni = alt.Chart(pl.DataFrame({"y": [1 / _n]})).mark_rule(color="#888", strokeDash=[4, 3]).encode(y="y:Q")
    fig_attention = alt.vconcat(_heat.properties(title="self-attention weights a_ij: each row sums to 1"), alt.vconcat(_spec, _pool + _uni))
    fig_attention
    return (fig_attention,)


@app.cell
def _(ATT_POOL, ATT_SELF, mo, np):
    _iu = np.triu_indices(ATT_POOL.shape[1], 1)
    _pc = np.corrcoef(ATT_POOL.mean(0))[_iu]
    _ph = np.concatenate([np.corrcoef(_w)[_iu] for _w in ATT_POOL])  # per head
    _ent = -(ATT_SELF * np.log(ATT_SELF + 1e-12)).sum(-1)  # [layers, heads, queries]
    _eff = np.exp(_ent).mean(-1)
    mo.md(f"""
    - each heatmap row: where one bin looks (bins in index order: 10 below 2 µm, 32 in the dense channel 2–4 µm, 10 above)
    - vertical stripes: many bins look at the **same few bins** (e.g. the 4.3 µm CO₂ band, the photometers below 1 µm)
    - pooling: broad bins below 2 µm and the 4–5 µm region get the most weight *per bin*; in the dense 2–4 µm channel many bins share it;
      dashed line = equal weight $1/52$ (= a plain mean)
    - averaged over heads the 4 queries look **similar** (correlation of their weights {_pc.min():.2f}–{_pc.max():.2f}); per head they differ
      more ({_ph.min():.2f}–{_ph.max():.2f}). $W_V$ is shared by all queries, so the 4 summaries $z_k$ differ *only* through these weights
    - effective number of bins a bin looks at (exp of the entropy, mean over bins): layer 1 heads
      {", ".join(f"{v:.0f}" for v in _eff[0])}; layer 2 {", ".join(f"{v:.0f}" for v in _eff[1])} (of 52)
    - read with care: attention maps show *where* information flows, not *what* it is used for
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Training (realistic generator)

    - **data:** fresh spectra from the generator every step (θ, planet, noise); layouts from a pool of 1M random layouts → **no epochs**,
      no overfitting to a fixed training set
    - **loss:** Gaussian NLL of the true θ (standardized by the prior), per member; very large Mahalanobis distances capped (q > 50 → log growth)
    - **optimizer:** AdamW, weight decay 1e-4, gradient clip 100; batch 512 spectra (4 × 128); 5 members trained side by side
    - **schedule (final recipe):** warmup 500 steps → cosine from 2e-3 (planned over 1M steps, **stopped at 200k**) → **linear decay to 1e-5
      over 50k** = 250k steps ≈ 128M spectra
    - **validation:** 2048 spectra on random layouts every 5k steps; reported model = the one with the best validation NLL
    """)


@app.cell
def _(MAIN, json, np, pl):
    def _hist(d):
        return [json.loads(l) for l in (d / "history.jsonl").read_text().splitlines() if l.strip()]

    _R = MAIN / "runs"
    # parent run (cosine, stopped at 200k) + decay branch (200k -> 250k)
    _runs = {
        "Deep Sets (011)": (_R / "2026_12_09_atmo_deepsets/out_g_s0", _R / "2026_12_09_atmo_deepsets/out_dec200_g_s0"),
        "Set Transformer (012, final)": (_R / "2026_12_12_model_improvements/out_long_st_s0", _R / "2026_12_12_model_improvements/out_dec200_st_s0"),
    }
    _rows, _mem = [], []
    TRAIN_TIME = {}
    for _name, (_p, _b) in _runs.items():
        _hp = [h for h in _hist(_p) if h["step"] <= 200000]
        _hb = _hist(_b)
        TRAIN_TIME[_name] = (_hp[-1]["time_s"] + _hb[-1]["time_s"]) / 3600
        for _h in _hp + _hb:
            _rows.append(dict(model=_name, step=_h["step"], lr=_h["lr"], train_nll=float(np.mean(_h["train_nll_members"])),
                              val_nll=_h["nll_ensemble"], val_rbar=float(np.mean(_h["rmse_rel_prior"]))))
            for _k, _v in enumerate(_h["nll_members"]):
                _mem.append(dict(model=_name, step=_h["step"], member=str(_k + 1), val_nll=_v))
    TRAIN_DF, MEMBER_DF = pl.DataFrame(_rows), pl.DataFrame(_mem)
    return MEMBER_DF, TRAIN_DF, TRAIN_TIME


@app.cell
def _(GREY, INK, MEMBER_DF, TRAIN_DF, alt, np, pl):
    _dom = ["Deep Sets (011)", "Set Transformer (012, final)"]
    _col = alt.Color("model:N", scale=alt.Scale(domain=_dom, range=[GREY, "#c2185b"]), legend=alt.Legend(orient="top", title=None))
    _x = alt.X("step:Q", title="step", axis=alt.Axis(format="~s"), scale=alt.Scale(domain=[0, 250000]))
    _dec = alt.Chart(pl.DataFrame({"x": [200000]})).mark_rule(color="#bbb", strokeDash=[3, 3]).encode(x="x:Q")

    def _clip(col, df=TRAIN_DF):
        """y range: from the minimum to the maximum after the first 20k steps (the first evaluations are off scale)."""
        v = df[col].to_numpy()
        lo, hi = float(v.min()), float(df.filter(pl.col("step") >= 20000)[col].max())
        return [lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)]

    # learning rate: the exact schedule (warmup, cosine over 1M stopped at 200k, linear decay); the logged values are every 5k only
    _s = np.arange(0, 250001, 500)
    _cos = 1e-5 + 0.5 * (2e-3 - 1e-5) * (1 + np.cos(np.pi * np.clip((_s - 500) / (1e6 - 500), 0, 1)))
    _lr200 = 1e-5 + 0.5 * (2e-3 - 1e-5) * (1 + np.cos(np.pi * (200000 - 500) / (1e6 - 500)))
    _lr = np.where(_s < 500, 2e-3 * _s / 500, np.where(_s <= 200000, _cos, _lr200 + (1e-5 - _lr200) * (_s - 200000) / 50000))
    _lrc = alt.Chart(pl.DataFrame({"step": _s, "lr": _lr})).mark_line(color=INK, strokeWidth=1.8).encode(
        x=_x, y=alt.Y("lr:Q", title="learning rate", axis=alt.Axis(format=".1e"))).properties(width=300, height=200, title="learning rate (both models)")
    _tr = alt.Chart(TRAIN_DF).transform_fold(["train_nll", "val_nll"], as_=["which", "nll"]).mark_line(strokeWidth=1.6).encode(
        x=_x, y=alt.Y("nll:Q", title="NLL (lower = better)", scale=alt.Scale(domain=[min(_clip("train_nll")[0], _clip("val_nll")[0]), max(_clip("train_nll")[1], _clip("val_nll")[1])], clamp=True)), color=_col,
        strokeDash=alt.StrokeDash("which:N", scale=alt.Scale(domain=["train_nll", "val_nll"], range=[[1, 0], [5, 3]]),
                                  legend=alt.Legend(orient="top", title=None, labelExpr="datum.label == 'train_nll' ? 'train (mean of members)' : 'validation (ensemble)'")),
    ).properties(width=300, height=200, title="loss")
    _rb = alt.Chart(TRAIN_DF).mark_line(strokeWidth=1.6, point=alt.OverlayMarkDef(size=12)).encode(
        x=_x, y=alt.Y("val_rbar:Q", title="validation R̄", scale=alt.Scale(domain=_clip("val_rbar"), clamp=True)), color=_col,
    ).properties(width=300, height=200, title="error R̄ on validation (random layouts)")
    _mm = alt.Chart(MEMBER_DF).mark_line(strokeWidth=1, opacity=0.8).encode(
        x=_x, y=alt.Y("val_nll:Q", title="validation NLL per member", scale=alt.Scale(domain=_clip("val_nll", MEMBER_DF), clamp=True)),
        color=_col, detail="member:N").properties(width=300, height=200, title="the 5 members (all alive)")
    fig_training = alt.vconcat(alt.hconcat(_lrc, _dec + _tr), alt.hconcat(_dec + _rb, _dec + _mm)).resolve_scale(strokeDash="independent")
    fig_training
    return (fig_training,)


@app.cell
def _(TRAIN_DF, TRAIN_TIME, mo, pl):
    _last = TRAIN_DF.filter(pl.col("step") == 250000)
    _v = {r["model"]: r for r in _last.iter_rows(named=True)}
    _ds, _st = _v["Deep Sets (011)"], _v["Set Transformer (012, final)"]
    mo.md(f"""
    - y axes start at 20k steps (the first evaluations are off scale); dotted vertical line: start of the decay (200k)
    - the cosine was planned over 1M steps, so up to 200k the learning rate barely drops; the decay does the rest
    - train and validation NLL stay together → **no overfitting** (fresh data every step)
    - the **decay** gives a last drop in both models; at 250k: validation R̄ Deep Sets {_ds['val_rbar']:.3f}, Set Transformer {_st['val_rbar']:.3f}
    - members: no dead or diverging member in either final run (dead members happened in other runs; slice 012 lessons)
    - wall time (GPU shared with other runs): Deep Sets ≈ {TRAIN_TIME['Deep Sets (011)']:.1f} h, Set Transformer ≈ {TRAIN_TIME['Set Transformer (012, final)']:.1f} h
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### 5.1 Would longer training help?

    - the drop at the decay is what a falling learning rate does (less gradient noise), not by itself a sign of too few steps
    - test: the **same model trained 2.5× shorter** (100k steps, cosine to 1e-5 within the 100k; slice 012, `out_st_s{0,1}`) vs the final
      250k-step runs (`out_dec200_st_s{0,1}`); 250k is the longest stable training we have (the 490k Deep Sets runs of 011 diverged)
    - added in slice 014: **warm restarts** of the 100k model (fresh Adam, cosine 1e-3 → 1e-5 over 50k, then 5e-4 → 1e-5 over 50k;
      `runs/2026_12_14_warm_restart`): after restart 1 = 150k steps, after restart 2 = 200k steps
    """)


@app.cell
def _(INK, MAIN, REPO, json, np, pl):
    _R = MAIN / "runs/2026_12_12_model_improvements"
    # warm restarts (slice 014): outputs in this checkout or in the main checkout
    _W = next(p for p in (REPO, MAIN) if (p / "runs/2026_12_14_warm_restart/out_s0/meta.json").exists()) / "runs/2026_12_14_warm_restart"
    _ST = "#c2185b"
    _RS1, _RS2 = "100k + restart 1 (150k)", "100k + restarts 1, 2 (200k)"
    LEN_RUNS = {"100k steps": (_R / "out_st_s0", _R / "out_st_s1"), _RS1: (_W / "out_s0_c1", _W / "out_s1_c1"),
                _RS2: (_W / "out_s0", _W / "out_s1"), "250k steps (final)": (_R / "out_dec200_st_s0", _R / "out_dec200_st_s1")}

    def _h(d):
        return [json.loads(l) for l in (d / "history.jsonl").read_text().splitlines() if l.strip()]

    # learning curves (seed 0): the 250k run = parent up to 200k + decay branch; the restarts continue the 100k run (steps + 100k):
    # restart 1 = 100k-150k (starts at the parent's last point, lr 1e-3), restart 2 = 150k-200k (starts at the end of restart 1, lr 5e-4)
    def _row(name, x, lr=None):
        return dict(run=name, step=x["step"], lr=x["lr"] if lr is None else lr, val_nll=x["nll_ensemble"],
                    val_rbar=float(np.mean(x["rmse_rel_prior"])))

    _p, _w0 = _h(_R / "out_st_s0"), [{**x, "step": x["step"] + 100000} for x in _h(_W / "out_s0")]
    _end1 = next(x for x in _w0 if x["step"] == 150000)
    _rows = [_row("100k steps", x) for x in _p]
    _rows += [_row(_RS1, _p[-1], 1e-3)] + [_row(_RS1, x, 1e-5 if x is _end1 else None) for x in _w0 if x["step"] <= 150000]
    _rows += [_row(_RS2, x) for x in _w0 if x["step"] >= 150000]
    _rows += [_row("250k steps (final)", x) for x in [x for x in _h(_R / "out_long_st_s0") if x["step"] <= 200000] + _h(_R / "out_dec200_st_s0")]
    LEN_CURVES = pl.DataFrame(_rows)

    # test sets: R̄ (mean RMSE / prior sd) and NLL of the ensemble, both seeds
    _t = []
    for _name, _dirs in LEN_RUNS.items():
        for _s, _d in enumerate(_dirs):
            _S = json.loads((_d / "eval/summary.json").read_text())["sets"]
            for _set in ("ariel", "A", "F", "C", "C2"):
                _t.append(dict(run=_name, seed=_s, set=_set, rbar=float(np.mean(_S[_set]["rmse_rel_prior"])), nll=_S[_set]["nll"]))
    LEN_TEST = pl.DataFrame(_t)
    LEN_COLORS = (["100k steps", _RS1, _RS2, "250k steps (final)"], ["#f2a6c4", "#7cb342", "#2e7d32", _ST], INK)
    return LEN_COLORS, LEN_CURVES, LEN_TEST


@app.cell
def _(LEN_COLORS, LEN_CURVES, LEN_TEST, alt, mo, pl):
    _dom, _rng, _ = LEN_COLORS
    _col = alt.Color("run:N", scale=alt.Scale(domain=_dom, range=_rng), legend=alt.Legend(orient="top", title=None))
    _x = alt.X("step:Q", title="step", axis=alt.Axis(format="~s"), scale=alt.Scale(domain=[0, 250000]))
    _late = LEN_CURVES.filter(pl.col("step") >= 20000)
    _lr = alt.Chart(LEN_CURVES).mark_line(strokeWidth=1.8).encode(x=_x, y=alt.Y("lr:Q", title="learning rate", axis=alt.Axis(format=".1e")),
                                                                  color=_col).properties(width=260, height=190, title="learning rate (logged every 5k)")
    _nll = alt.Chart(_late).mark_line(strokeWidth=1.8, point=alt.OverlayMarkDef(size=10)).encode(
        x=_x, y=alt.Y("val_nll:Q", title="validation NLL (ensemble)", scale=alt.Scale(zero=False)), color=_col).properties(
        width=260, height=190, title="validation NLL (seed 0)")
    _rb = alt.Chart(_late).mark_line(strokeWidth=1.8, point=alt.OverlayMarkDef(size=10)).encode(
        x=_x, y=alt.Y("val_rbar:Q", title="validation R̄", scale=alt.Scale(zero=False)), color=_col).properties(
        width=260, height=190, title="validation R̄ (seed 0)")
    fig_train_length = alt.hconcat(_lr, _nll, _rb)

    _tab = (LEN_TEST.group_by("run", "set").agg(pl.col("rbar").mean().round(3).alias("R̄ (mean of 2 seeds)"),
                                                 pl.col("nll").mean().round(2).alias("NLL"))
            .with_columns(pl.col("set").replace_strict({"ariel": 0, "A": 1, "F": 2, "C": 3, "C2": 4}).alias("_o"))
            .sort("_o", "run").drop("_o"))
    mo.vstack([fig_train_length, mo.md("Test sets (5000 spectra; C, C2 2000):"),
               mo.ui.table(_tab, selection=None, show_download=False, pagination=False)])
    return (fig_train_length,)


@app.cell
def _(LEN_COLORS, LEN_TEST, mo, pl):
    _dom = LEN_COLORS[0]
    _w = LEN_TEST.group_by("run", "set").agg(pl.col("rbar").mean()).pivot(on="run", index="set", values="rbar")
    _d = {r: 100 * (_w[r] / _w["100k steps"] - 1) for r in _dom[1:]}
    _main = _w["set"].is_in(["ariel", "A", "F"])
    # seed-to-seed difference of R̄ (|s1 / s0 − 1|), largest over sets and runs
    _sd = LEN_TEST.pivot(on="seed", index=["run", "set"], values="rbar")
    _seed = float((100 * (_sd["1"] / _sd["0"] - 1).abs()).max())
    _n = LEN_TEST.group_by("run", "set").agg(pl.col("nll").mean()).pivot(on="run", index="set", values="nll")
    _dn = _n["250k steps (final)"] - _n["100k steps"]

    def _rng(x, m=None):
        x = x.filter(m) if m is not None else x
        return f"{x.min():+.2f} to {x.max():+.2f} %"

    mo.md(f"""
    - both runs reach about the same level once their learning rate has decayed: **2.5× more steps changes R̄ by {_rng(_d[_dom[3]])}**
      on the test sets (seed-to-seed differences up to {_seed:.1f} %); NLL {_dn.min():+.2f} to {_dn.max():+.2f}
    - **warm restarts (slice 014):** each restart first makes the model worse (lr back up), then better as the lr decays again;
      against the 100k model, R̄ on ariel / A / F: restart 1 {_rng(_d[_dom[1]], _main)}, restart 2 {_rng(_d[_dom[2]], _main)}
      → **restart 2 ≈ the 250k model**, far below the 1 % gain fixed before the runs; the largest change is on C2
      (R 300–1000, beyond the training range: {_d[_dom[2]].filter(_w["set"] == "C2")[0]:+.1f} %)
    - → we are close to what this model + data can reach; longer training (straight or with restarts) is not where the next gain is
      (→ floor by MCMC, slice 015); also more layouts (section 3)
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Results on the realistic generator

    Three models, all ensembles of 5, all trained 200k + 50k steps (section 5), evaluated on the **same test spectra** (section 3):
    - **Deep Sets (011)**, **Set Transformer (012, final)**: trained on random binnings
    - **Ariel-only specialist (011)**: the same Deep Sets, trained only on the 52 Ariel bins (the "fixed-grid" approach)
    """)


@app.cell
def _(G, GEN, MODELS, jax, jnp, json, np):
    from functools import lru_cache as _lru_cache

    from source_jax.atmo.evaluate import SEEDS as _SEEDS
    from source_jax.atmo.train import mixture_z, nll_z
    from source_jax.binning.layouts import full_layout as _full_layout
    from source_jax.binning.layouts import merge_pairs as _merge_pairs
    from source_jax.binning.layouts import pad as _pad
    from source_jax.binning.layouts import random_layout as _random_layout

    _meta = json.loads((MODELS["Set Transformer (012, final)"][0] / "meta.json").read_text())
    M0, S0 = np.array(_meta["prior_mean"]), np.array(_meta["prior_sd"])
    SP_KEY, DS_KEY, ST_KEY = list(MODELS)

    def _post(a, name):
        """Ensemble Gaussian (moment-matched mixture of the 5 members) per spectrum: mean, sd (θ units), pull, NLL."""
        mm, mc = mixture_z(a[f"{name}__mu"].astype(np.float64), a[f"{name}__L"].astype(np.float64))
        z = (a[f"{name}__theta"] - M0) / S0
        sdz = np.sqrt(np.einsum("bii->bi", mc))
        return dict(mean=M0 + S0 * mm, sd=S0 * sdz, pull=(mm - z) / sdz, nll=nll_z(z, mm, mc), theta=a[f"{name}__theta"],
                    n_bins=a[f"{name}__n_bins"], D=a[f"{name}__D"])

    POST = {}
    for _k, (_d, _c) in MODELS.items():
        _a = np.load(_d / "eval/arrays.npz")
        POST[_k] = {_s: _post(_a, _s) for _s in (("ariel", "merged") if _k == SP_KEY else ("A", "ariel", "merged", "F", "C2"))}
    for _k in POST:  # every model was evaluated on the same regenerated test spectra
        for _s in POST[_k]:
            assert np.allclose(POST[_k][_s]["theta"], POST[ST_KEY][_s]["theta"]), (_k, _s)

    _CHUNK = 256  # chunk of simulate_layouts in evaluate.build_sets: a spectrum's key is fold_in(set key, start of its chunk)

    @_lru_cache(maxsize=None)
    def _padded_set(name):
        """Padded layouts LO, HI, M of a test set, drawn exactly as in evaluate.build_sets."""
        if name == "ariel":
            return _pad([G.ariel_layout()] * 5000)
        rng = np.random.default_rng(_SEEDS[name])
        if name == "F":
            return _pad([_full_layout(rng, r_range=(0.5, 100.0), lam_range=(G.LAM_MIN, G.LAM_MAX)) for _ in range(5000)])
        rr, n = {"A": ((0.5, 100.0), 5000), "C2": ((300.0, 1000.0), 2000)}[name]
        return _pad([_random_layout(rng, r_range=rr, lam_range=(G.LAM_MIN, G.LAM_MAX)) for _ in range(n)])

    @_lru_cache(maxsize=None)
    def _chunk_sim(src, c):
        LO, HI, M = _padded_set(src)
        sl = slice(c, c + _CHUNK)
        return G.simulate(jax.random.fold_in(jax.random.PRNGKey(_SEEDS[src]), c), GEN, jnp.asarray(LO[sl], jnp.float32),
                          jnp.asarray(HI[sl], jnp.float32), jnp.asarray(M[sl]))

    def test_spectra(name, idx):
        """Spectra idx of a test set (A, ariel, merged, F, C2), regenerated as in evaluate.build_sets (same θ, planet, noise)."""
        src = "ariel" if name == "merged" else name
        LO, HI, M = _padded_set(src)
        out = []
        for b in idx:
            c = (b // _CHUNK) * _CHUNK
            sim = _chunk_sim(src, c)
            j, n = b - c, int(M[b].sum())
            lo, hi = LO[b, :n].astype(np.float64), HI[b, :n].astype(np.float64)
            y, sg = np.asarray(sim["y"][j, :n], np.float64), np.asarray(sim["sigma"][j, :n], np.float64)
            if name == "merged":  # neighbouring Ariel bins merged in pairs, noise propagated (evaluate.merge_set)
                lo, hi, B = _merge_pairs(*G.ariel_layout())
                y, sg = B @ y, np.sqrt((B**2) @ sg**2)
            th = np.asarray(sim["theta"][j], np.float64)
            assert np.allclose(th, POST[ST_KEY][name]["theta"][b], rtol=1e-4, atol=1e-3), (name, b)
            out.append(dict(set=name, index=int(b), lo=lo, hi=hi, y=y, sigma=sg, theta=th,
                            nuis={k: sim[k][j:j + 1] for k in ("r0", "g", "rstar", "exposure")}))
        return out

    T_Q = np.load("source_jax/atmo/t_quantiles.npy")
    PRIOR_RANGE = [(float(T_Q[0]), float(T_Q[-1]))] + [(float(a), float(b)) for a, b in G.LOGX_RANGES]
    return DS_KEY, M0, POST, PRIOR_RANGE, S0, SP_KEY, ST_KEY, test_spectra


@app.cell
def _(
    G,
    GEN,
    GREY,
    INK,
    LAM_TICKS,
    MODELS,
    PARAM_LABELS,
    POST,
    PRIOR_RANGE,
    alt,
    jnp,
    log_edges,
    np,
    pl,
):
    _E300 = log_edges(0.5, 7.8, 300)

    def _true_curve(spec):
        """Noise-free spectrum of a test spectrum in R = 300 bins (ppm)."""
        d = G.binned_depth(GEN, jnp.asarray(spec["theta"][None], jnp.float32), spec["nuis"],
                           jnp.asarray(_E300[None, :-1], jnp.float32), jnp.asarray(_E300[None, 1:], jnp.float32))
        return {"λ": np.round(np.sqrt(_E300[1:] * _E300[:-1]), 4), "ppm": np.round(1e6 * np.asarray(d, np.float64)[0], 2)}

    def _col(models):
        # "true value" (black line in the marginals) is part of the colour scale, so it gets a legend entry
        return alt.Color("model:N", scale=alt.Scale(domain=list(models) + ["true value"], range=[MODELS[k][1] for k in models] + [INK]),
                         legend=alt.Legend(orient="top", title=None))

    def _spectrum_chart(spec, title):
        # values rounded: the chart data are embedded in the output (marimo limits the output size per cell)
        bins = pl.DataFrame({"lo": spec["lo"], "hi": spec["hi"], "c": np.sqrt(spec["lo"] * spec["hi"]), "y": 1e6 * spec["y"],
                             "y_lo": 1e6 * (spec["y"] - spec["sigma"]), "y_hi": 1e6 * (spec["y"] + spec["sigma"])}).with_columns(
            pl.col("lo", "hi", "c").round(4), pl.col("y", "y_lo", "y_hi").round(2))
        x = alt.X("λ:Q", title="wavelength λ (µm)", scale=alt.Scale(type="log", domain=[0.5, 7.8], nice=False),
                  axis=alt.Axis(values=LAM_TICKS, format="~g"))
        line = alt.Chart(pl.DataFrame(_true_curve(spec))).mark_line(color=GREY, strokeWidth=1).encode(
            x=x, y=alt.Y("ppm:Q", title="depth (ppm)", scale=alt.Scale(zero=False)))
        hbar = alt.Chart(bins).mark_rule(color=INK, strokeWidth=2).encode(x="lo:Q", x2="hi:Q", y="y:Q")
        vbar = alt.Chart(bins).mark_rule(color=INK, strokeWidth=1).encode(x="c:Q", y="y_lo:Q", y2="y_hi:Q")
        return (line + hbar + vbar).properties(width=340, height=190, title=title)

    def _marginal_chart(spec, models, j):
        lo, hi = PRIOR_RANGE[j]
        rows = []
        for k in models:
            m, s = POST[k][spec["set"]]["mean"][spec["index"], j], POST[k][spec["set"]]["sd"][spec["index"], j]
            x = np.concatenate([np.linspace(lo, hi, 100), m + s * np.linspace(-4, 4, 41)])
            x = np.sort(x[(x >= lo) & (x <= hi)])
            rows.append(pl.DataFrame({"x": x, "density": np.exp(-0.5 * ((x - m) / s) ** 2) / s, "model": k}))
        df = pl.concat(rows).with_columns((pl.col("density") / pl.col("density").max()).round(4), pl.col("x").round(2 if j == 0 else 4))
        dens = alt.Chart(df).mark_line(strokeWidth=1.8).encode(
            x=alt.X("x:Q", title=PARAM_LABELS[j], scale=alt.Scale(domain=[lo, hi], nice=False),
                    axis=alt.Axis(values=[1000, 3000, 5000], format="~s") if j == 0 else alt.Axis(tickCount=4, format="~g")),
            y=alt.Y("density:Q", axis=None), color=_col(models), detail="model:N")
        truth = alt.Chart(pl.DataFrame({"x": [float(spec["theta"][j])], "model": ["true value"]})).mark_rule(strokeWidth=1.8).encode(
            x="x:Q", color=_col(models))
        return (dens + truth).properties(width=125, height=62)

    def _example_row(spec, label, models):
        models = [k for k in models if spec["set"] in POST[k]]
        n = spec["lo"].size
        R = float(np.median(np.sqrt(spec["lo"] * spec["hi"]) / (spec["hi"] - spec["lo"])))
        panels = [_marginal_chart(spec, models, j) for j in range(6)]
        grid = alt.vconcat(alt.hconcat(*panels[:3], spacing=4), alt.hconcat(*panels[3:], spacing=4), spacing=2)
        return alt.hconcat(_spectrum_chart(spec, f"{label}: {n} bin{'s' if n > 1 else ''}, R ≈ {R:.0f}"), grid)

    def example_block(specs, labels, models):
        """One row per spectrum: input (left) and the predicted marginals of every model over the full prior range (right)."""
        return alt.vconcat(*[_example_row(s, l, models) for s, l in zip(specs, labels)]).resolve_scale(color="shared")

    return (example_block,)


@app.cell
def _(POST, ST_KEY, np):
    # random examples (fixed seeds, not picked): 5 Ariel spectra, 5 of set F, 5 of set A
    _rng = np.random.default_rng(13)
    EX_IDX = {"ariel": [int(i) for i in _rng.choice(5000, 5, replace=False)],
              "F": [int(i) for i in _rng.choice(5000, 5, replace=False)],
              "A": [int(i) for i in _rng.choice(POST[ST_KEY]["A"]["n_bins"].size, 5, replace=False)]}
    return (EX_IDX,)


@app.cell
def _(DS_KEY, EX_IDX, SP_KEY, ST_KEY, example_block, mo, test_spectra):
    _sp = test_spectra("ariel", EX_IDX["ariel"])
    fig_examples_ariel = example_block(_sp, [f"Ariel #{s['index']}" for s in _sp], [SP_KEY, DS_KEY, ST_KEY])
    mo.vstack([
        mo.md(r"""
    ### 6.1 Input → output: 15 random test spectra (not picked)
    - **left (input):** the bins as the network gets them: bar = bin width, vertical line = ±1σ; grey = noise-free spectrum (not seen)
    - **right (output):** predicted distribution of each parameter over its **full prior range** (wide = little information);
      **black line = true value**

    **Ariel 52 bins** (all three models):
    """),
        fig_examples_ariel,
    ])
    return (fig_examples_ariel,)


@app.cell
def _(DS_KEY, EX_IDX, ST_KEY, example_block, mo, test_spectra):
    _sp = test_spectra("F", EX_IDX["F"])
    fig_examples_f = example_block(_sp, [f"F #{s['index']}" for s in _sp], [DS_KEY, ST_KEY])
    mo.vstack([mo.md("**Set F: random binnings over the full range** (the specialist cannot read these):"), fig_examples_f])
    return (fig_examples_f,)


@app.cell
def _(DS_KEY, EX_IDX, ST_KEY, example_block, mo, test_spectra):
    _sp = test_spectra("A", EX_IDX["A"])
    fig_examples_a = example_block(_sp, [f"A #{s['index']}" for s in _sp], [DS_KEY, ST_KEY])
    mo.vstack([mo.md("**Set A: random binnings as in training** (often few bins → wide predictions, as they should be):"), fig_examples_a])
    return (fig_examples_a,)


@app.cell
def _(mo):
    mo.md(r"""
    - wide predictions where the data say little (few bins, small abundances), narrow where they say much
    - the two general models mostly agree; the Set Transformer is a bit sharper on the Ariel bins

    ### 6.2 Predicted vs true (Set Transformer, Ariel bins, 5000 spectra)
    """)


@app.cell
def _(INK, M0, PARAMS, PARAM_LABELS, POST, PRIOR_RANGE, ST_KEY, alt, np, pl):
    _p = POST[ST_KEY]["ariel"]
    _sel = np.random.default_rng(0).choice(_p["theta"].shape[0], 1500, replace=False)

    def _panel(j):
        lo, hi = PRIOR_RANGE[j]
        th, mu = _p["theta"][:, j], _p["mean"][:, j]
        edges = np.quantile(th, np.linspace(0, 1, 21))
        k = np.clip(np.digitize(th, edges[1:-1]), 0, 19)
        band = pl.DataFrame({"x": [float(np.median(th[k == b])) for b in range(20)],
                             "q16": [float(np.quantile(mu[k == b], 0.16)) for b in range(20)],
                             "q50": [float(np.median(mu[k == b])) for b in range(20)],
                             "q84": [float(np.quantile(mu[k == b], 0.84)) for b in range(20)]})
        sc = alt.Scale(domain=[lo, hi], nice=False)
        pts = alt.Chart(pl.DataFrame({"true": th[_sel], "pred": mu[_sel]}).with_columns(pl.all().round(3))).mark_circle(
            size=5, opacity=0.25, color=INK).encode(x=alt.X("true:Q", scale=sc, title=f"true {PARAM_LABELS[j]}"),
                                                     y=alt.Y("pred:Q", scale=sc, title=f"predicted {PARAM_LABELS[j]}"))
        area = alt.Chart(band).mark_area(opacity=0.25, color="#c2185b").encode(x="x:Q", y="q16:Q", y2="q84:Q")
        med = alt.Chart(band).mark_line(color="#c2185b", strokeWidth=2).encode(x="x:Q", y="q50:Q")
        diag = alt.Chart(pl.DataFrame({"x": [lo, hi]})).mark_line(color="#d62728", strokeDash=[4, 3]).encode(x="x:Q", y="x:Q")
        prior = alt.Chart(pl.DataFrame({"y": [float(M0[j])]})).mark_rule(color="#9aa0a6", strokeDash=[2, 2]).encode(y="y:Q")
        return alt.layer(pts, area, med, diag, prior).properties(width=210, height=210, title=PARAMS[j])

    fig_pred_true = alt.vconcat(alt.hconcat(*[_panel(j) for j in range(3)]), alt.hconcat(*[_panel(j) for j in range(3, 6)]))
    fig_pred_true
    return (fig_pred_true,)


@app.cell
def _(mo):
    mo.md(r"""
    - dots: 1500 spectra; red line + band: median and 16–84 % of the prediction; red dashed: perfect; grey dotted: prior mean (no information)
    - **T:** follows the diagonal over the whole range
    - **molecules: good above ≈ −6 dex, flat below:** too little of the molecule leaves no trace in the spectrum → the model returns the mean of
      the undetectable range with a wide σ, i.e. an **upper limit**. Physics, not a model failure; it dominates the RMSE of H₂O, CH₄, NH₃

    ### 6.3 Error per parameter
    """)


@app.cell
def _(MODELS, PARAMS, RBAR, alt, json, np, pl):
    _ = RBAR
    _sets = {"ariel": "Ariel 52 bins", "A": "set A (random, as training)", "F": "set F (random, full range)"}
    _rows = []
    for _k, (_d, _c) in MODELS.items():
        _summ = json.loads((_d / "eval/summary.json").read_text())["sets"]
        for _s, _lab in _sets.items():
            if _k.startswith("Ariel-only") and _s != "ariel":
                continue
            _rows += [dict(model=_k, set=_lab, param=p, v=float(v)) for p, v in zip(PARAMS, _summ[_s]["rmse_rel_prior"])]
    _df = pl.DataFrame(_rows)
    fig_err_param = alt.Chart(_df).mark_point(filled=True, size=80).encode(
        x=alt.X("param:N", sort=PARAMS, title=None),
        y=alt.Y("v:Q", title="RMSE / prior sd (1 = no information)", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", scale=alt.Scale(domain=list(MODELS), range=[c for _d, c in MODELS.values()]), legend=alt.Legend(orient="top", title=None)),
        shape=alt.Shape("model:N", scale=alt.Scale(domain=list(MODELS), range=["square", "diamond", "circle"]), legend=None),
        xOffset=alt.XOffset("model:N", sort=list(MODELS)),
        tooltip=["model", "set", "param", alt.Tooltip("v:Q", format=".3f")],
    ).properties(width=260, height=220).facet(column=alt.Column("set:N", sort=list(_sets.values()), title=None))
    _ = np
    fig_err_param
    return (fig_err_param,)


@app.cell
def _(DS_KEY, PARAM_LABELS, POST, S0, SP_KEY, ST_KEY, mo, np, pl):
    def _rmse(k, s):
        p = POST[k][s]
        return np.sqrt(np.mean((p["mean"] - p["theta"]) ** 2, 0))

    _rows = [dict(quantity=PARAM_LABELS[j], **{"prior sd": round(float(S0[j]), 2 if j else 0),
                                               "specialist": round(float(_rmse(SP_KEY, "ariel")[j]), 2 if j else 0),
                                               "Deep Sets": round(float(_rmse(DS_KEY, "ariel")[j]), 2 if j else 0),
                                               "Set Transformer": round(float(_rmse(ST_KEY, "ariel")[j]), 2 if j else 0)}) for j in range(6)]
    mo.vstack([
        mo.md("RMSE in physical units on the Ariel bins (T in K, log X in dex; prior sd = error of always guessing the prior mean):"),
        mo.ui.table(pl.DataFrame(_rows), selection=None, show_download=False),
        mo.md(r"""
    - on the Ariel bins all three within ≈ 5 % of each other; Set Transformer ≈ specialist, Deep Sets slightly worse (T: −12 % for the ST)
    - **set A is much harder** (median 10 bins, often a sub-range): less information, larger errors; this is the data, not the model
    - set F (full range, ≥ 35 bins): about as good as the Ariel bins
    """),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ### 6.4 Error vs number of bins, and beyond the training range
    Same 500 atmospheres (θ, planet) on regular full-range binnings with 1 … 1200 bins; training saw up to ≈ 280 bins ($R \le 100$).
    """)


@app.cell
def _(DS_KEY, MODELS, RBAR, ST_KEY, alt, np, pl):
    _rows = []
    for _k in (DS_KEY, ST_KEY):
        for _s, _v in RBAR[_k].items():
            if _s.startswith("S"):
                _rows.append(dict(model=_k, n=int(_s[1:]), R=_v))
    _df = pl.DataFrame(_rows)
    _col = alt.Color("model:N", scale=alt.Scale(domain=[DS_KEY, ST_KEY], range=[MODELS[DS_KEY][1], MODELS[ST_KEY][1]]),
                     legend=alt.Legend(orient="top", title=None))
    _x = alt.X("n:Q", title="number of bins (regular, full range)", scale=alt.Scale(type="log", domain=[1, 1300], nice=False),
               axis=alt.Axis(values=[1, 3, 10, 30, 100, 300, 1000], format="~g"))
    _train = alt.Chart(pl.DataFrame({"a": [1], "b": [280]})).mark_rect(color="#2e7d32", opacity=0.07).encode(x="a:Q", x2="b:Q")
    _lab = alt.Chart(pl.DataFrame({"n": [1.3], "y": [2.5]})).mark_text(align="left", fontSize=11, color="#2e7d32").encode(
        x="n:Q", y="y:Q", text=alt.value("inside training range"))
    _one = alt.Chart(pl.DataFrame({"y": [1.0]})).mark_rule(color="#888", strokeDash=[4, 3]).encode(y="y:Q")
    _l = alt.Chart(_df).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=35, filled=True)).encode(
        x=_x, y=alt.Y("R:Q", title="error R̄", scale=alt.Scale(type="log", domain=[0.3, 3], nice=False), axis=alt.Axis(values=[0.3, 0.5, 1, 2, 3], format="~g")),
        color=_col, tooltip=["model", "n", alt.Tooltip("R:Q", format=".3f")])
    _left = (_train + _lab + _one + _l).properties(width=420, height=260, title="error vs number of bins")
    _c = pl.DataFrame([dict(model=k, set=lab, R=RBAR[k][s], base=0.3) for k in (DS_KEY, ST_KEY)
                       for s, lab in (("F", "F: R ≤ 100 (in range)"), ("C", "C: R 150–300"), ("C2", "C2: R 300–1000"))])
    _right = alt.Chart(_c).mark_bar().encode(
        x=alt.X("set:N", sort=["F: R ≤ 100 (in range)", "C: R 150–300", "C2: R 300–1000"], title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("model:N", sort=[DS_KEY, ST_KEY]),
        y=alt.Y("R:Q", title="error R̄ (log)", scale=alt.Scale(type="log", domain=[0.3, 100], nice=False), axis=alt.Axis(values=[0.3, 1, 3, 10, 30, 100], format="~g")),
        y2="base:Q", color=_col, tooltip=["model", "set", alt.Tooltip("R:Q", format=".3f")]).properties(width=300, height=260, title="random binnings: finer than in training")
    fig_err_bins = alt.hconcat(_left, _right + _one)
    _ = np
    fig_err_bins
    return (fig_err_bins,)


@app.cell
def _(DS_KEY, RBAR, ST_KEY, mo):
    _d, _s = RBAR[DS_KEY], RBAR[ST_KEY]
    mo.md(f"""
    - more bins → smaller error, levelling off from ≈ 50 bins (the bands are resolved; noise per bin grows as bins narrow)
    - 1–3 bins: little better than the prior (one number per broad band)
    - **beyond the training range:** Deep Sets break (1200 bins: {_d['S1200']:.2f}; C2: {_d['C2']:.0f}), the **Set Transformer stays sane**
      (1200 bins: {_s['S1200']:.2f}; C2: {_s['C2']:.2f}). Unlike the toy (section 2), attention generalizes to finer bins here
    """)


@app.cell
def _(DS_KEY, MODELS, PARAMS, ST_KEY, alt, json, mo, pl):
    _rows = []
    for _k in (DS_KEY, ST_KEY):
        _summ = json.loads((MODELS[_k][0] / "eval/summary.json").read_text())["sets"]
        for _s, _lab in (("ariel", "52 Ariel bins"), ("merged", "pairs merged (26 bins)")):
            _rows += [dict(model=_k, set=_lab, param=p, v=float(v)) for p, v in zip(PARAMS, _summ[_s]["rmse_rel_prior"])]
    fig_merge = alt.Chart(pl.DataFrame(_rows)).mark_bar().encode(
        x=alt.X("param:N", sort=PARAMS, title=None), xOffset=alt.XOffset("set:N", sort=["52 Ariel bins", "pairs merged (26 bins)"]),
        y=alt.Y("v:Q", title="RMSE / prior sd"),
        color=alt.Color("set:N", scale=alt.Scale(range=["#c2185b", "#f2a6c4"]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["model", "set", "param", alt.Tooltip("v:Q", format=".3f")],
    ).properties(width=300, height=200).facet(column=alt.Column("model:N", sort=[DS_KEY, ST_KEY], title=None))
    mo.vstack([
        mo.md(r"""
    ### 6.5 Consistency check: merging bins must never help
    Same Ariel spectra, neighbouring bins merged in pairs (depths averaged, noise propagated). Merging throws information away → the error must
    not drop. A fixed-grid network cannot even be asked this.
    """),
        fig_merge,
        mo.md("- passes for both models and every parameter: the merged spectra give slightly larger errors (≈ +6 % on average)"),
    ])
    return (fig_merge,)


@app.cell
def _(MAIN, alt, json, mo, np, pl):
    # all 100k variants of slice 012 (2 seeds each) against their 100k baseline; plus the longer and bigger runs
    _R = MAIN / "runs/2026_12_12_model_improvements"
    _variants = {"base": "baseline (011 Deep Sets)", "norm": "input normalization", "ds2ab": "residual Deep Sets + multi pooling",
                 "ds2d": "wide Deep Sets (same size as ST)", "gru": "bidirectional GRU", "st": "Set Transformer"}
    _rb = {}
    for _v in _variants:
        for _sd in (0, 1):
            _f = _R / f"out_{_v}_s{_sd}/eval/summary.json"
            if _f.exists():
                _rb[(_v, _sd)] = {s: float(np.mean(x["rmse_rel_prior"])) for s, x in json.loads(_f.read_text())["sets"].items()
                                  if s in ("ariel", "A", "F", "merged")}
    _base = {s: np.mean([_rb[("base", sd)][s] for sd in (0, 1)]) for s in ("ariel", "A", "F", "merged")}
    _rows = [dict(variant=_variants[v], seed=str(sd), set=s, delta=100 * (x[s] / _base[s] - 1)) for (v, sd), x in _rb.items() for s in x]
    _order = list(_variants.values())
    _df = pl.DataFrame(_rows)
    _zero = alt.Chart(pl.DataFrame({"x": [0.0]})).mark_rule(color="#888", strokeDash=[4, 3]).encode(x="x:Q")

    def _vpanel(set_name, first):
        pts = alt.Chart(_df.filter(pl.col("set") == set_name)).mark_point(size=80, filled=True, color="#c2185b").encode(
            y=alt.Y("variant:N", sort=_order, title=None, axis=alt.Axis(labels=first)),
            x=alt.X("delta:Q", title=f"Δ R̄ (%), {set_name}"),
            shape=alt.Shape("seed:N", title="seed"), tooltip=["variant", "seed", "set", alt.Tooltip("delta:Q", format="+.2f")])
        return alt.layer(_zero, pts).properties(width=200, height=180)

    fig_variants = alt.hconcat(*[_vpanel(s, i == 0) for i, s in enumerate(("ariel", "A", "F", "merged"))]).properties(
        title="change of the error R̄ against the 100k baseline (negative = better)")
    mo.accordion({"Details: all model variants of slice 012 (100k steps, 2 seeds each)": mo.vstack([
        fig_variants,
        mo.md(r"""
    - **Set Transformer best** (ariel −5 %, A −1.4 %); GRU second; normalization alone −2.5 % on ariel
    - **wide Deep Sets with the Set Transformer's parameter count: −3 %** → the gain is attention, not size
    - longer training (250k vs 100k): −0.1 to −0.2 % on ariel / A (section 5.1); 1 → 20 ensemble members: ≤ 0.4 %; a **4.6× bigger Set Transformer: ≤ 0.5 %**
      → close to a floor (whether it is the information floor: slice 015, MCMC)
    - flat MLP on the 52 normalized Ariel values: 0.416 vs Ariel-only Set Transformer 0.415 → on a fixed binning the normalization is the gain
    """)])})
    return (fig_variants,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. Calibration (realistic generator): are the error bars honest?

    - **pull** = (predicted mean − true) / predicted σ, per parameter. Honest error bars → pulls follow a standard normal
    - pulls narrower than normal → σ too large (cautious); wider → σ too small (over-confident)
    - **w** = median |pull| / 0.6745 (1 = calibrated; robust to outliers)
    """)


@app.cell
def _(DS_KEY, INK, MODELS, PARAMS, POST, ST_KEY, alt, np, pl):
    _edges = np.linspace(-5, 5, 51)
    _xg = np.linspace(-5, 5, 201)
    _normal = pl.DataFrame({"x": _xg.round(3), "density": (np.exp(-0.5 * _xg**2) / np.sqrt(2 * np.pi)).round(5)})
    _models = [DS_KEY, ST_KEY]
    _col = alt.Color("model:N", scale=alt.Scale(domain=_models, range=[MODELS[k][1] for k in _models]), legend=alt.Legend(orient="top", title=None))

    def _panel(s, j):
        _rows = []
        for _k in _models:
            _h, _ = np.histogram(np.clip(POST[_k][s]["pull"][:, j], -4.999, 4.999), bins=_edges, density=True)
            _rows.append(pl.DataFrame({"x": np.repeat(_edges, 2)[1:-1], "density": np.repeat(_h, 2).round(5), "model": _k}))
        _hist = alt.Chart(pl.concat(_rows)).mark_line(strokeWidth=1.6).encode(
            x=alt.X("x:Q", title=f"pull {PARAMS[j]}", scale=alt.Scale(domain=[-5, 5], nice=False)),
            y=alt.Y("density:Q", title=None, axis=alt.Axis(labels=False, ticks=False)), color=_col, detail="model:N")
        _ref = alt.Chart(_normal).mark_line(color=INK, strokeDash=[3, 2], strokeWidth=1.2).encode(x="x:Q", y="density:Q")
        return (_ref + _hist).properties(width=150, height=110, title=PARAMS[j])

    fig_pulls = alt.vconcat(*[alt.hconcat(*[_panel(s, j) for j in range(6)]).properties(title=lab)
                              for s, lab in (("ariel", "Ariel 52 bins"), ("A", "set A (random binnings)"))])
    fig_pulls
    return (fig_pulls,)


@app.cell
def _(DS_KEY, MODELS, PARAMS, POST, ST_KEY, json, mo, np, pl):
    _rows = []
    for _k in (DS_KEY, ST_KEY):
        _summ = json.loads((MODELS[_k][0] / "eval/summary.json").read_text())["sets"]
        for _s in ("ariel", "A", "F"):
            _p = POST[_k][_s]["pull"]
            _rows.append({"model": _k.split(" (")[0], "set": _s,
                          **{f"w {p}": round(float(np.median(np.abs(_p[:, j])) / 0.6745), 2) for j, p in enumerate(PARAMS)},
                          **{f"cov68 {p}": round(float(_summ[_s]["cov68"][j]), 2) for j, p in enumerate(PARAMS)}})
    mo.vstack([
        mo.md("w per parameter (1 = calibrated) and 68 % coverage (should be 0.68):"),
        mo.ui.table(pl.DataFrame(_rows), selection=None, show_download=False),
    ])


@app.cell
def _(DS_KEY, MODELS, PARAMS, ST_KEY, alt, json, pl):
    # coverage curve per parameter: fraction of true values inside the central p interval, minus p
    _rows = []
    for _k in (DS_KEY, ST_KEY):
        _c = json.loads((MODELS[_k][0] / "eval/summary.json").read_text())["sets"]["ariel"]["curve"]
        for _j, _p in enumerate(PARAMS):
            _rows += [dict(model=_k, param=_p, p=float(lv), dev=float(cv - lv)) for lv, cv in zip(_c["levels"], _c["coverage"][_j])]
    _df = pl.DataFrame(_rows)
    _zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="#888", strokeDash=[4, 3]).encode(y="y:Q")

    def _cpanel(param):
        return alt.layer(_zero, alt.Chart(_df.filter(pl.col("param") == param)).mark_line(strokeWidth=1.8, point=alt.OverlayMarkDef(size=20)).encode(
        x=alt.X("p:Q", title="level p of the central interval", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("dev:Q", title="fraction inside − p", axis=alt.Axis(format="+.2f"), scale=alt.Scale(domain=[-0.1, 0.1], clamp=True)),
        color=alt.Color("model:N", scale=alt.Scale(domain=[DS_KEY, ST_KEY], range=[MODELS[DS_KEY][1], MODELS[ST_KEY][1]]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["model", "param", "p", alt.Tooltip("dev:Q", format="+.3f")])).properties(width=150, height=150, title=param)

    fig_cov_curve = alt.hconcat(*[_cpanel(p) for p in PARAMS]).properties(title="coverage of the central intervals, Ariel bins")
    fig_cov_curve
    return (fig_cov_curve,)


@app.cell
def _(MODELS, ST_KEY, json, mo):
    _tau = json.loads((MODELS[ST_KEY][0] / "eval/summary.json").read_text())["D_flag"]
    mo.md(r"""
    - coverage at every level (Ariel bins; 0 = calibrated, + = intervals too wide, − = too narrow)
    - **roughly calibrated, not perfect** (Set Transformer):
      - T slightly cautious (w 0.93–0.96)
      - molecules: σ too small at the median by ≈ 5–10 % on Ariel / F (w 1.02–1.10), ≈ 15–20 % on set A (w 1.14–1.20)
      - but the 95 % intervals hold ≈ 97 % → **too narrow in the core, too wide in the tails** (flat-topped pull histograms on A)
    - why: the true posteriors are **not Gaussian** (bounded prior ranges, upper limits: flat over the undetectable range), the model has
      only a Gaussian head; the Deep Sets show the same pattern
    - calibration was **not** optimized so far (slice 012: accuracy first); options: Gaussianized targets, mixture or flow heads

    ### 7.1 Do the members warn about unfamiliar binnings? (the same check as for the toy, section 2)

    Idea: inside the training range the 5 members agree; on unfamiliar input they extrapolate differently → their **disagreement** warns,
    without knowing the truth (usable on real data).

    Member $m$ predicts mean $\mu_m$ and covariance $\Sigma_m$ (standardized θ, 6 numbers); ensemble mean $\bar\mu = \frac{1}{5}\sum_m \mu_m$,
    mean covariance $\bar\Sigma = \frac{1}{5}\sum_m \Sigma_m$:

    $$D = \sqrt{\frac{1}{5} \sum_{m=1}^{5} (\mu_m - \bar\mu)^\top\, \bar\Sigma^{-1} (\mu_m - \bar\mu)}$$

    - = how far the member means lie apart, **in units of the predicted error bars** (rms Mahalanobis distance)
    - $D \ll 1$: members agree well within their error bars; $D \gtrsim 1$: they disagree by about one error bar
    - **warning** = $D > \tau$; threshold $\tau$ = 95 % quantile of $D$ on set A (layouts as in training) → by construction 5 % of set A is flagged
      (Set Transformer: $\tau$ = TAU_PLACEHOLDER)
    - **it works if** the flagged fraction stays ≈ 5 % inside the training range and rises to ≈ 100 % outside
    """.replace("TAU_PLACEHOLDER", f"{_tau:.2f}"))


@app.cell
def _(DS_KEY, INK, MODELS, ST_KEY, alt, json, np, pl):
    # left: fraction of spectra with D > tau vs number of regular bins (both models)
    _rows = []
    for _k in (DS_KEY, ST_KEY):
        _summ = json.loads((MODELS[_k][0] / "eval/summary.json").read_text())["sets"]
        _rows += [dict(model=_k, n=int(s[1:]), frac=float(v["D_frac_flagged"])) for s, v in _summ.items() if s.startswith("S")]
    _x = alt.X("n:Q", title="number of bins (regular, full range)", scale=alt.Scale(type="log", domain=[1, 1300], nice=False),
               axis=alt.Axis(values=[1, 3, 10, 30, 100, 300, 1000], format="~g"))
    _train = alt.Chart(pl.DataFrame({"a": [1], "b": [280]})).mark_rect(color="#2e7d32", opacity=0.07).encode(x="a:Q", x2="b:Q")
    _tlab = alt.Chart(pl.DataFrame({"n": [1.3], "y": [0.9]})).mark_text(align="left", fontSize=11, color="#2e7d32").encode(
        x="n:Q", y="y:Q", text=alt.value("inside training range"))
    _five = alt.Chart(pl.DataFrame({"y": [0.05]})).mark_rule(color="#888", strokeDash=[4, 3]).encode(y="y:Q")
    _fivelab = alt.Chart(pl.DataFrame({"n": [1.3], "y": [0.05]})).mark_text(align="left", dy=-7, fontSize=10, color="#666").encode(
        x="n:Q", y="y:Q", text=alt.value("5 % (false alarms on set A, by construction)"))
    _left = (_train + _tlab + _five + _fivelab + alt.Chart(pl.DataFrame(_rows)).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=35)).encode(
        x=_x, y=alt.Y("frac:Q", title="spectra flagged (D > τ)", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", scale=alt.Scale(domain=[DS_KEY, ST_KEY], range=[MODELS[DS_KEY][1], MODELS[ST_KEY][1]]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["model", "n", alt.Tooltip("frac:Q", format=".1%")])).properties(width=380, height=250,
        title="warning rate vs number of bins (warns where the curve rises)")

    # right: the distribution of D per test set (Set Transformer), with the threshold tau
    _d = MODELS[ST_KEY][0] / "eval"
    _tau = json.loads((_d / "summary.json").read_text())["D_flag"]
    _sets = [("A", "A: as training", "in"), ("F", "F: full range, ≥ 35 bins", "in"), ("ariel", "Ariel 52 bins", "in"),
             ("S300", "300 regular bins", "edge"), ("S500", "500 regular bins", "beyond"), ("S800", "800 regular bins", "beyond"),
             ("S1200", "1200 regular bins", "beyond"), ("C", "C: R 150–300", "beyond"), ("C2", "C2: R 300–1000", "beyond")]
    _q = []
    with np.load(_d / "arrays.npz") as _z:
        for _s, _lab, _w in _sets:
            _v = _z[f"{_s}__D"]
            _p = np.percentile(_v, [5, 25, 50, 75, 95])
            _q.append(dict(set=_lab, where=_w, p5=_p[0], p25=_p[1], p50=_p[2], p75=_p[3], p95=_p[4], flagged=float(np.mean(_v > _tau))))
    _qdf = pl.DataFrame(_q)
    _order = [l for _, l, _ in _sets]
    _wcol = alt.Color("where:N", scale=alt.Scale(domain=["in", "edge", "beyond"], range=["#2e7d32", "#9aa0a6", "#f47230"]),
                      legend=alt.Legend(orient="top", title="binning", labelExpr="datum.label == 'in' ? 'inside training range' : datum.label == 'edge' ? 'at the edge' : 'beyond'"))
    _y = alt.Y("set:N", sort=_order, title=None)
    _xd = alt.X("p5:Q", title="D (member spread / predicted error bar)", scale=alt.Scale(type="log", domain=[0.01, 10], nice=False, clamp=True),
                axis=alt.Axis(values=[0.01, 0.03, 0.1, 0.3, 1, 3, 10], format="~g"))
    _whisk = alt.Chart(_qdf).mark_rule(strokeWidth=1.2).encode(x=_xd, x2="p95:Q", y=_y, color=_wcol)
    _box = alt.Chart(_qdf).mark_bar(size=11, opacity=0.8).encode(x="p25:Q", x2="p75:Q", y=_y, color=_wcol,
                                                                 tooltip=["set", alt.Tooltip("p50:Q", format=".2f"), alt.Tooltip("flagged:Q", format=".0%", title="flagged")])
    _med = alt.Chart(_qdf).mark_tick(color="white", thickness=2, size=11).encode(x="p50:Q", y=_y)
    _thr = alt.Chart(pl.DataFrame({"x": [_tau]})).mark_rule(color=INK, strokeDash=[5, 3], strokeWidth=1.5).encode(x="x:Q")
    _thrlab = alt.Chart(pl.DataFrame({"x": [_tau]})).mark_text(align="left", dx=4, dy=-118, fontSize=10, color=INK).encode(
        x="x:Q", text=alt.value(f"τ = {_tau:.2f}: right of it = warning"))
    _pct = alt.Chart(_qdf).mark_text(align="left", dx=6, fontSize=10, color="#444").encode(
        x=alt.value(392), y=_y, text=alt.Text("flagged:Q", format=".0%"))
    _right = (_whisk + _box + _med + _thr + _thrlab + _pct).properties(width=380, height=250,
        title="D per test set (Set Transformer; box 25–75 %, line 5–95 %, white = median; right: % flagged)")
    fig_flag = alt.hconcat(_left, _right).resolve_scale(color="independent")
    fig_flag
    return (fig_flag,)


@app.cell
def _(MODELS, ST_KEY, json, mo):
    _s = json.loads((MODELS[ST_KEY][0] / "eval/summary.json").read_text())["sets"]
    mo.md(f"""
    - **how to read:** left, the fraction of spectra with $D > \\tau$; a good warning stays near the dashed 5 % line in the green region and
      jumps up outside it. Right: the whole distribution of $D$; the further right of the dashed $\\tau$ line, the stronger the warning
    - Set Transformer: flagged {100 * _s['F']['D_frac_flagged']:.0f} % on set F, {100 * _s['ariel']['D_frac_flagged']:.0f} % on the Ariel bins,
      {100 * _s['S800']['D_frac_flagged']:.0f} % at 800 bins, {100 * _s['S1200']['D_frac_flagged']:.0f} % at 1200 bins,
      {100 * _s['C2']['D_frac_flagged']:.0f} % on C2
    - **weaker than in the toy:** the Set Transformer also *degrades* much less beyond the range (6.4), so there is less to flag; the
      Ariel bins are flagged more often than random layouts (a fixed layout the members treat a bit differently), not a failure
    - → D is a usable **out-of-range warning**, not a per-spectrum error bar
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. Limits and open questions

    **Limits of what is shown**
    - **simplified generator:** made-up molecular bands at the real positions, isothermal, clear sky → the numbers are about the *method*,
      not about real atmospheres
    - **noise model:** one simple shape (σ ∝ signal, photon noise, independent bins); real instruments differ (correlated noise, systematics)
    - **training range:** $R \le 100$, 0.5–7.8 µm; JWST spectra have $R \approx 100$–3000 and reach 12 µm
    - **output:** one Gaussian per spectrum → cannot represent upper limits or multimodal posteriors exactly (section 7)

    **Open questions / next steps**
    - **how good could it be?** reference posteriors by MCMC on the generator → the floor per parameter and the gap to it (slice 015)
    - **does σ carry information** beyond its overall level? (slice 015)
    - **calibration:** Gaussianized targets or a flow / mixture head
    - **real simulator:** train on TauREx spectra (our ABC data come from it; planet parameters are public) → Stage 1 of the plan
    - **real data:** WASP-39b needs its error bars, $R > 100$ and λ > 7.8 µm → wider training range first
    - **warning signal:** member disagreement D works out of range, but also flags 17 % of the Ariel spectra → threshold per layout type?
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 9. All runs (slices 007–012)

    - every training run of the binning-independent work, read from the run folders (`runs/<folder>/out_*`; outputs live in the main checkout)
    - **toy:** metric = median KL(network ‖ exact posterior) on test set A (lower = better); **realistic:** $\bar R$ on the test sets
      (section 3; 1 = guessing the prior mean)
    - **val (last):** the validation metric at the last logged step (toy: median KL; realistic: $\bar R$ on 2048 random-layout spectra)
    - empty test columns: not evaluated on that set (or a fixed-binning model on other binnings); runs without `meta.json` (parents of
      decay branches, diverged runs) show only what their history has
    - ★ = shown in this notebook
    """)


@app.cell
def _(MAIN, json, mo, np, pl):
    # run folder -> (generator, slice)
    _GROUPS = {
        "2026_12_03_stage0a": ("toy", "007"), "2026_12_08_stage0a_long": ("toy", "009"), "2026_12_08_stage0a_lr": ("toy", "009"),
        "2026_12_08_stage0a_restarts": ("toy", "009"), "2026_12_08_stage0a_steps12": ("toy", "009"), "2026_12_09_stage0a_pool": ("toy", "009"),
        "2026_12_09_atmo_deepsets": ("realistic", "011"), "2026_12_12_model_improvements": ("realistic", "012"),
    }
    # short notes per run name (prefix match on the part after "out_"; first match wins)
    _NOTES = [
        ("90k_rmin05_died", "crashed at 15k (2026-12-04)"),
        ("diag_wide", "007 diagnostic"), ("diag_270k", "D1: 270k steps"), ("90k_rmin05", "2b: 90k, R from 0.5"),
        ("90k", "90k steps"),
        ("lr", "peak lr test (cosine, 90k)"), ("r2_", "warm restarts"), ("r4_", "warm restarts"),
        ("o1_", "O1: oracle bin average as a feature"), ("o2_", "O2: batch 512 (4 × 128)"),
        ("p_s", "layout pool 1M"), ("f_s", "pool + precision features"), ("l_s0", "★ L: final toy model (pool 4M, precision features)"),
        ("l_s1", "L, seed 1"),
        ("v0_first", "first try (before stability fixes)"), ("v1_first", "second try (before stability fixes)"),
        ("first_sp", "specialist (Ariel bins only), 100k"), ("first_g", "general, 100k"),
        ("diverged", "1M cosine, diverged from ≈ 80k (dying members) → stability fixes"),
        ("dec200_g_s0", "★ Deep Sets (011) of record: 200k + 50k decay"), ("dec200_g", "Deep Sets (011), 200k + 50k decay"),
        ("dec200_sp", "★ Ariel-only specialist (011) of record"),
        ("dec200_stsp", "Set Transformer, Ariel bins only, 200k + 50k"),
        ("dec200_st_s0", "★ final model: Set Transformer 200k + 50k"), ("dec200_st", "final recipe, seed 1"),
        ("g_s0", "★ parent of dec200_g (cosine over 1M, stopped at 200k)"), ("g_s", "parent of dec200_g (stopped at 200k)"),
        ("sp_s", "parent of dec200_sp (stopped at 200k)"),
        ("long_stsp", "parent of dec200_stsp (stopped at 200k)"),
        ("long_st_s0", "★ parent of dec200_st (cosine over 1M, stopped at 200k)"), ("long_st", "parent of dec200_st, seed 1"),
        ("base", "011 inputs, Deep Sets (012 baseline)"), ("norm", "input normalization (Deep Sets)"),
        ("ds2ab", "norm + residual MLP + multi pooling"), ("ds2d", "norm, wide Deep Sets (control)"),
        ("gru", "bidirectional GRU, bins sorted by λ"), ("stbig", "bigger Set Transformer (2.8M parameters)"),
        ("st_s", "★ Set Transformer, 100k (section 5.1)"),
        ("flatsig2", "MLP on 52 depths + ln σ (fixed scaling)"), ("flatsig", "MLP on 52 depths + ln σ (scaling bug)"),
        ("flatnorm", "MLP on the Set Transformer's normalized inputs"), ("flat", "MLP on the 52 depths only"),
        ("probe", "1.5k-step speed probe"),
    ]

    _NOTE_EXACT = {("2026_12_03_stage0a", "out"): "first Stage 0a run (30k)", ("2026_12_08_stage0a_long", "out"): "1M steps, R up to 300"}

    def _note(group, name):
        if (group, name) in _NOTE_EXACT:
            return _NOTE_EXACT[(group, name)]
        _n = name.removeprefix("out_")
        return next((t for k, t in _NOTES if _n.startswith(k)), "")

    _rows = []
    for _g, (_gen, _sl) in _GROUPS.items():
        for _d in sorted((MAIN / "runs" / _g).glob("out*")):
            _hf = _d / "history.jsonl"
            if not _hf.exists() or _d.name.startswith(("out_code", "out_sysmon")):
                continue
            _h = [json.loads(l) for l in _hf.read_text().splitlines() if l.strip()]
            if not _h:
                continue
            _m = json.loads((_d / "meta.json").read_text()) if (_d / "meta.json").exists() else {}
            _t, _c = _m.get("train_config", {}), _m.get("set_config", {})
            if _c:
                _model = _c.get("encoder", "deepsets") + (" (Ariel bins only)" if _t.get("layout_set") == "ariel" else "")
            else:  # no meta.json: model from the run name (011 = Deep Sets; "st" = Set Transformer; "sp" = Ariel bins only)
                _n = _d.name.removeprefix("out_")
                _model = ("settransformer" if "_st" in f"_{_n}" else "deepsets") + (" (Ariel bins only)" if "sp_s" in _n else "")
            _sched = ""
            if _t:
                _sched = f"cosine, peak {_t['lr']:.0e}" + (f", {_t['restarts']} restarts ×{_t['restart_decay']}" if _t.get("restarts") else "")
                if _t.get("branch_from"):
                    _sched = f"linear decay branch (+{_t['branch_steps'] // 1000}k)"
            _last = _h[-1]
            _val = _last.get("kl_median_ensemble") if _gen == "toy" else (float(np.mean(_last["rmse_rel_prior"])) if "rmse_rel_prior" in _last else None)
            _row = {"generator": _gen, "slice": _sl, "folder": _g, "run": _d.name, "model": _model,
                    "R range": f"{_t['r_min']:g}–{_t['r_max']:g}" if "r_min" in _t and _t.get("layout_set") != "ariel" else ("Ariel" if _t.get("layout_set") == "ariel" else ""),
                    "steps": int(_last["step"]), "batch": (_t.get("batch_size") or 0) * (_t.get("grad_accum") or 1) or None,
                    "schedule": _sched, "GPU h": round(_m["train_time_s"] / 3600, 1) if _m.get("train_time_s") else None,
                    "val (last)": None if _val is None or not np.isfinite(_val) else round(float(_val), 4),
                    "toy KL A": None, "R̄ ariel": None, "R̄ A": None, "R̄ F": None, "R̄ C2": None, "note": _note(_g, _d.name)}
            _ev = _d / "eval/summary.json"
            if _ev.exists():
                _s = json.loads(_ev.read_text())
                if _gen == "toy" and "kl_median" in _s.get("A", {}):
                    _row["toy KL A"] = round(_s["A"]["kl_median"], 4)
                for _k in ("ariel", "A", "F", "C2"):
                    if _gen == "realistic" and _k in _s.get("sets", {}):
                        _row[f"R̄ {_k}"] = round(float(np.mean(_s["sets"][_k]["rmse_rel_prior"])), 3)
            _rows.append(_row)
    ALL_RUNS = pl.DataFrame(_rows, infer_schema_length=None)
    mo.ui.table(ALL_RUNS, selection=None, page_size=40, show_download=True,
                label=f"{ALL_RUNS.height} runs ({(ALL_RUNS['generator'] == 'toy').sum()} toy, {(ALL_RUNS['generator'] == 'realistic').sum()} realistic)")


@app.cell
def _(mo):
    export_button = mo.ui.run_button(label="save all figures as PNG + PDF (notebooks/figures/slice_013/)")
    export_button
    return (export_button,)


@app.cell
def _(
    FIG_DIR,
    MODEL_SVG,
    export_button,
    fig_attention,
    fig_ballpark,
    fig_binnings,
    fig_cov_curve,
    fig_err_bins,
    fig_err_param,
    fig_examples_a,
    fig_examples_ariel,
    fig_examples_f,
    fig_flag,
    fig_headline,
    fig_layouts,
    fig_merge,
    fig_norm,
    fig_pred_true,
    fig_pulls,
    fig_toy_examples,
    fig_toy_summary,
    fig_train_length,
    fig_training,
    fig_variants,
    fig_wasp_rebin,
    mo,
):
    mo.stop(not export_button.value, mo.md("*(figures are written only on click; needs `vl-convert-python`)*"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _figs = {
        "00_headline": fig_headline,
        "01_wasp39b_rebinnings": fig_wasp_rebin,
        "03_four_binnings": fig_binnings,
        "03_layouts": fig_layouts,
        "03_ballpark": fig_ballpark,
        "04_normalization": fig_norm,
        "04_attention": fig_attention,
        "05_training": fig_training,
        "05_train_length": fig_train_length,
        "02_toy_examples": fig_toy_examples,
        "02_toy_summary": fig_toy_summary,
        "06_examples_ariel": fig_examples_ariel,
        "06_examples_F": fig_examples_f,
        "06_examples_A": fig_examples_a,
        "06_pred_vs_true": fig_pred_true,
        "06_error_per_param": fig_err_param,
        "06_error_vs_bins": fig_err_bins,
        "06_merge_check": fig_merge,
        "06_variants": fig_variants,
        "07_pulls": fig_pulls,
        "07_coverage_curve": fig_cov_curve,
        "07_D_flag": fig_flag,
    }
    for _name, _fig in _figs.items():
        _fig.save(str(FIG_DIR / f"{_name}.png"), scale_factor=2)
        _fig.save(str(FIG_DIR / f"{_name}.pdf"))
    import vl_convert as _vlc

    (FIG_DIR / "04_model.svg").write_text(MODEL_SVG)
    (FIG_DIR / "04_model.png").write_bytes(_vlc.svg_to_png(MODEL_SVG, scale=2))
    (FIG_DIR / "04_model.pdf").write_bytes(_vlc.svg_to_pdf(MODEL_SVG))
    mo.md(f"saved {len(_figs) + 1} figures to `{FIG_DIR.relative_to(FIG_DIR.parents[2])}`")


if __name__ == "__main__":
    app.run()
