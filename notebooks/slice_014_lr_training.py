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

    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))

    from source_jax.atmo import bands as BD

    _ = alt.data_transformers.disable_max_rows()

    # run outputs are gitignored; the 012 runs live in the main checkout, this slice's runs in its worktree (later moved to the main checkout)
    MAIN = REPO if (REPO / "runs/2026_12_12_model_improvements/out_dec200_st_s0").exists() else REPO.parent / "Exoplanets_Marco"
    IG_DIR = next(d for d in (REPO / "runs/2026_12_14_integrated_gradients/out", MAIN / "runs/2026_12_14_integrated_gradients/out")
                  if d.exists())
    STEP2_DIR = next(d for d in (REPO / "runs/2026_12_14_constant_lr", MAIN / "runs/2026_12_14_constant_lr") if (d / "out_s0").exists())
    PARENT_DIR = MAIN / "runs/2026_12_12_model_improvements"
    INK, GREY, BLUE, ORANGE = "#1f2a44", "#9aa0a6", "#257de0", "#f47230"
    PARAMS = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]
    PARAM_LABELS = ["T", "log X H2O", "log X CO2", "log X CH4", "log X CO", "log X NH3"]
    LAM_TICKS = [0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7]
    # what every plot of this notebook shows (stated in each plot's subtitle)
    MODEL_LABEL = "model: Set Transformer, final model of slice 012 (out_dec200_st_s0; 5 members; 250k steps)"
    SIM_LABEL = "simulator: more realistic toy (slice 011 generator: transit formula, made-up bands at the real positions; not the ABC data)"
    return (
        BD,
        BLUE,
        GREY,
        IG_DIR,
        INK,
        LAM_TICKS,
        MAIN,
        MODEL_LABEL,
        ORANGE,
        PARAMS,
        PARAM_LABELS,
        PARENT_DIR,
        SIM_LABEL,
        STEP2_DIR,
        alt,
        json,
        mo,
        np,
        pl,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Slice 014: learning rate and training

    - Step 1 (warm restarts of the 100k model): **no gain**; plots and table in the 013 notebook, section 5.1.
    - Step 2 (long constant low lr after the 250k model): **no gain** (section 1).
    - Step 2b (smaller batches, first pair): **no gain**; then stopped (section 1b).
    - Step 4: **integrated gradients**: which bins drive which prediction (section 2); w.r.t. the error bars: **the model reads the planet from the noise level** (section 3).
    - **WASP-39b** (first look, assumed σ and bin edges): abundances stable, T 1200–1800 K depending on the assumed σ; T and CO2 read from the 4.3 µm CO2 feature (section 4).
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### Test sets (of slices 011 / 012)

    - All from the training simulator (same priors, planets, noise model), fixed seeds: every run sees the same spectra.
    - **Only the binning (layout) differs** between the sets.

    | set | spectra | binning | tests |
    |---|---|---|---|
    | **A** | 5000 | training distribution: random layouts, R 0.5–100 | the main in-distribution score |
    | **ariel** | 5000 | always the fixed Ariel 52 bins | the realistic fixed-instrument case |
    | **F** | 5000 | as A, but full 0.5–7.8 µm, no holes, ≥ 35 bins (median 92) | A without the uninformative spectra |
    | **merged** | 5000 | the ariel spectra, neighbouring bins merged in pairs → 26 bins | coarser binning, same θ as ariel |
    | **C** | 2000 | R 150–300 | finer than training (just outside) |
    | **C2** | 2000 | R 300–1000 | much finer than training (extrapolation) |

    - **A is messy:** only half its layouts span the full range (else a sub-range ≥ 1.5 µm); bins merged, up to 30 % dropped, sometimes one gap; R down to 0.5 → a few bins only. All models are about equally bad there, which **dilutes model differences** → **F** (added in 012) shows the informative case.
    - **R̄** = mean over the 6 parameters of RMSE / prior sd (1 = no better than the prior mean; lower is better). Plots show the **% change vs a reference run**.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Step 2: long constant low lr after the final model

    - Start: the final Set Transformer of 012 (250k steps, `out_dec200_st_s{0,1}`), its last weights, fresh Adam.
    - Then: 1e-4 **constant** for 80k steps, linear to 1e-5 at 100k. Seeds 0 and 1; mean of the two below.
    - Rule (fixed before): gain = R̄ on A and F better by **> 1 %**. Result: **at most −0.1 % → no gain**; NLL a little better.
    """)


@app.cell
def _(PARENT_DIR, SIM_LABEL, STEP2_DIR, json, mo, np, pl):
    def _rbar(path, st):
        return float(np.mean(json.loads(path.read_text())["sets"][st]["rmse_rel_prior"]))

    def _nll(path, st):
        return float(json.loads(path.read_text())["sets"][st]["nll"])

    _cols = {"250k (start)": [PARENT_DIR / f"out_dec200_st_s{s}/eval/summary.json" for s in (0, 1)],
             "+ 80k constant 1e-4": [STEP2_DIR / f"out_s{s}_h80/eval/summary.json" for s in (0, 1)],
             "+ 100k (with decay)": [STEP2_DIR / f"out_s{s}/eval/summary.json" for s in (0, 1)]}
    _rows = []
    for _st in ("ariel", "A", "F", "merged", "C", "C2"):
        _base = np.mean([_rbar(f, _st) for f in _cols["250k (start)"]])
        _row = {"test set": _st}
        for _k, _fs in _cols.items():
            _v = np.mean([_rbar(f, _st) for f in _fs])
            _row[f"R̄ {_k}"] = f"{_v:.4f}" + ("" if _k.startswith("250k") else f" ({100 * (_v / _base - 1):+.1f} %)")
        for _k, _fs in _cols.items():
            _row[f"NLL {_k}"] = round(np.mean([_nll(f, _st) for f in _fs]), 3)
        _rows.append(_row)
    mo.vstack([mo.md(f"**Test sets of 012** (R̄ = mean over the 6 parameters of RMSE / prior sd; lower is better).  \n"
                     f"*model: Set Transformer of 012 and its two continuations (step 2), 5 members each, mean of seeds 0 and 1 · {SIM_LABEL}*"),
               pl.DataFrame(_rows)])


@app.cell
def _(PARAMS, PARENT_DIR, STEP2_DIR, json, np, pl):
    def _hist(d):
        return [json.loads(l) for l in (d / "history.jsonl").read_text().splitlines() if l.strip()]

    # validation curves of the EMA weights (the ensembles are EMA weights); the continuation's steps are counted on from 250k
    def _curve_row(run, seed, x, offset=0):
        v = x.get("ema", x)
        return dict(run=run, seed=f"seed {seed}", step=x["step"] + offset, lr=x["lr"], val_nll=v["nll_ensemble"],
                    val_rbar=float(np.mean(v["rmse_rel_prior"])))

    _rows = []
    for _s in (0, 1):
        _parent = [x for x in _hist(PARENT_DIR / f"out_long_st_s{_s}") if x["step"] <= 200000] + _hist(PARENT_DIR / f"out_dec200_st_s{_s}")
        _rows += [_curve_row("250k (012, final model)", _s, x) for x in _parent]
        _rows += [_curve_row("+ 100k: constant 1e-4, then decay", _s, x, 250000) for x in [_parent[-1] | {"step": 0}] + _hist(STEP2_DIR / f"out_s{_s}")]
    STEP2_CURVES = pl.DataFrame(_rows)

    # test sets: R̄ per parameter, relative change vs the 250k start, per seed
    _models = {"+ 80k constant 1e-4": "out_s{}_h80", "+ 100k (with decay)": "out_s{}"}
    _t = []
    for _s in (0, 1):
        _base = json.loads((PARENT_DIR / f"out_dec200_st_s{_s}/eval/summary.json").read_text())["sets"]
        for _name, _pat in _models.items():
            _new = json.loads((STEP2_DIR / _pat.format(_s) / "eval/summary.json").read_text())["sets"]
            for _st in ("ariel", "A", "F"):
                _b, _n = np.array(_base[_st]["rmse_rel_prior"]), np.array(_new[_st]["rmse_rel_prior"])
                _t += [dict(model=_name, seed=f"seed {_s}", set=_st, parameter=p, change=100 * (_n[j] / _b[j] - 1))
                       for j, p in enumerate(PARAMS)]
                _t.append(dict(model=_name, seed=f"seed {_s}", set=_st, parameter="R̄", change=100 * (_n.mean() / _b.mean() - 1)))
                _t.append(dict(model=_name, seed=f"seed {_s}", set=_st, parameter="NLL", change=_new[_st]["nll"] - _base[_st]["nll"]))
    STEP2_TEST = pl.DataFrame(_t)
    return STEP2_CURVES, STEP2_TEST


@app.cell
def _(GREY, INK, ORANGE, STEP2_CURVES, alt, mo, pl):
    _col = alt.Color("run:N", scale=alt.Scale(domain=["250k (012, final model)", "+ 100k: constant 1e-4, then decay"], range=[INK, ORANGE]),
                     legend=alt.Legend(orient="top", title=None))
    _x = alt.X("step:Q", title="step (continuation counted on from 250k)", axis=alt.Axis(format="~s"), scale=alt.Scale(domain=[150000, 350000]))
    _late = STEP2_CURVES.filter(pl.col("step") >= 150000)
    _sel = alt.Chart(alt.Data(values=[dict(step=330000, label="end of the constant phase (80k)")])).mark_rule(
        color=GREY, strokeDash=[2, 2]).encode(x="step:Q", tooltip=["label:N"])

    def _panel(y, title, ytitle, log=False, fmt=None):
        line = alt.Chart(_late).mark_line(strokeWidth=1.6, point=alt.OverlayMarkDef(size=12)).encode(
            x=_x, y=alt.Y(f"{y}:Q", title=ytitle, scale=alt.Scale(type="log") if log else alt.Scale(zero=False),
                          axis=alt.Axis(format=fmt) if fmt else alt.Axis()),
            color=_col, detail="seed:N", tooltip=["run", "seed", "step", alt.Tooltip(f"{y}:Q", format=".4g")])
        # seed labels at the left end (the two seeds sit at different levels)
        label = alt.Chart(_late.filter(pl.col("step") == 150000)).mark_text(align="left", dx=4, dy=-8, fontSize=10, color=INK).encode(
            x=_x, y=f"{y}:Q", text="seed:N")
        return (line + _sel + (alt.layer() if y == "lr" else label)).properties(width=300, height=200, title=title)

    fig_step2_curves = alt.hconcat(_panel("lr", "learning rate", "lr", log=True, fmt=".0e"),
                                   _panel("val_nll", "validation NLL (ensemble, EMA)", "NLL"),
                                   _panel("val_rbar", "validation R̄ (ensemble, EMA)", "R̄")).properties(
        title=alt.TitleParams("Learning curves: the final model of 012 and its continuation (step 2)", anchor="start",
                              subtitle="Set Transformer, 5 members; validation set of 012; dotted: end of the constant phase (80k); ensembles = EMA weights at the best validation NLL (seed 0: 90k, seed 1: 100k)",
                              subtitleColor=GREY))
    mo.vstack([fig_step2_curves,
               mo.md("- Validation NLL falls slowly over the whole continuation: −0.013 (seed 0), −0.014 (seed 1). Validation R̄ flat (−0.03 %).")])


@app.cell
def _(BLUE, GREY, ORANGE, PARAMS, SIM_LABEL, STEP2_TEST, alt, mo, pl):
    _order = ["R̄"] + PARAMS
    _col = alt.Color("model:N", scale=alt.Scale(domain=["+ 80k constant 1e-4", "+ 100k (with decay)"], range=[BLUE, ORANGE]),
                     legend=alt.Legend(orient="top", title=None))
    _band = alt.Chart(alt.Data(values=[dict(lo=-1, hi=1)])).mark_rect(color=GREY, opacity=0.15).encode(y="lo:Q", y2="hi:Q")
    _zero = alt.Chart(alt.Data(values=[dict(z=0)])).mark_rule(color=GREY).encode(y="z:Q")

    def _set_panel(st):
        d = STEP2_TEST.filter((pl.col("set") == st) & (pl.col("parameter") != "NLL"))
        pts = alt.Chart(d).mark_point(filled=True, size=55, opacity=0.85).encode(
            x=alt.X("parameter:N", sort=_order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("model:N"),
            y=alt.Y("change:Q", title="change of RMSE / prior sd (%)", scale=alt.Scale(domain=[-1.5, 1.5], nice=False)),
            color=_col, shape=alt.Shape("seed:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=["model", "seed", "parameter", alt.Tooltip("change:Q", format="+.2f")])
        return (_band + _zero + pts).properties(width=280, height=200, title=f"test set {st}")

    _nll = alt.Chart(STEP2_TEST.filter(pl.col("parameter") == "NLL")).mark_point(filled=True, size=55, opacity=0.85).encode(
        x=alt.X("set:N", sort=["ariel", "A", "F"], title="test set", axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("model:N"),
        y=alt.Y("change:Q", title="change of NLL"), color=_col, shape=alt.Shape("seed:N"),
        tooltip=["model", "seed", "set", alt.Tooltip("change:Q", format="+.3f")])
    fig_step2_test = alt.hconcat(*[_set_panel(s) for s in ("ariel", "A", "F")], (_zero + _nll).properties(width=150, height=200, title="NLL")).properties(
        title=alt.TitleParams("Test sets of 012: change vs the 250k model, per parameter and seed", anchor="start",
                              subtitle=["grey band: ±1 % (the rule; outside = better / worse); lower is better",
                                        f"model: Set Transformer of 012 and its two continuations, 5 members each · {SIM_LABEL}"],
                              subtitleColor=GREY))
    mo.vstack([fig_step2_test,
               mo.md("- All changes between **−0.23 % and +0.16 %**, far inside ±1 %. NLL after the decay lower by 0.006–0.017; after 80k constant mixed (seed 1 up to +0.009).")])


@app.cell
def _(mo):
    mo.md(r"""
    ## 1b. Step 2b: smaller batches (first pair; then stopped)

    - Base: the **100k** Set Transformer of 012 (`out_st_s*`, batch 512 = 128 × 4, lr 2e-3, cosine to 1e-5). lr = 2e-3 · √(B / 512).
    - **Same steps:** b128 100k vs b512 100k (b128 sees 1/4 of the spectra). **Same spectra seen** (12.8M): b128 100k vs b512 25k.
    - Seed 0 only. Rule (fixed before): better / worse = R̄ on A and F lower / higher by **> 1 %**.
    - Result: **equal in both** → no gain; at the same steps b128 is consistently a little worse (+0.5 %, NLL worse). 2b stopped here (b256, b64 not run).

    **The three runs (colours in the plots)**

    | colour | run | batch | lr | steps | spectra seen | what it is |
    |---|---|---|---|---|---|---|
    | black | b512, 100k (012) | 512 | 2e-3 | 100k | 51.2M | the **reference**: the 100k model of 012, not retrained |
    | orange | b128, 100k | 128 | 1e-3 | 100k | 12.8M | the **test**: 4× smaller batch, same steps |
    | blue | b512, 25k | 512 | 2e-3 | 25k | 12.8M | the **control**: same batch as black, but 4× shorter → same spectra as orange |

    - **Black and blue are both b512; they differ only in the training length** (100k vs 25k steps).
    - Blue is **not** black stopped at 25k: it is a separate run whose whole lr schedule (warmup 500, cosine to 1e-5) is squeezed into 25k steps, so it ends fully decayed (black at step 25k still has a high lr).
    - Why blue: a smaller batch at the same steps also means fewer spectra. Blue separates the two effects:
        - orange vs black (**same steps**): batch size *and* data amount differ.
        - orange vs blue (**same spectra**): only the batch size differs.
    - Top row (x = spectra seen): orange and blue lie on top of each other → **only the number of spectra seen matters**, not the batch size; black goes on to 51M.
    - Bottom row (x = step): same data, plotted per step; orange lags behind black.
    """)


@app.cell
def _(PARENT_DIR, STEP2_DIR, json, np, pl):
    _B = STEP2_DIR.parent / "2026_12_14_batch_size"
    # name: (run dir, batch size); spectra seen = step · batch
    BATCH_RUNS = {"b512, 100k steps (012)": (PARENT_DIR / "out_st_s0", 512), "b128, 100k steps": (_B / "out_b128_s0", 128),
                  "b512, 25k steps": (_B / "out_b512_25k_s0", 512)}

    def _hist(d):
        return [json.loads(l) for l in (d / "history.jsonl").read_text().splitlines() if l.strip()]

    # validation curves of the raw weights (the EMA of the 25k run never settles; the trainer selected raw there and for b128)
    BATCH_CURVES = pl.DataFrame([dict(run=_n, step=x["step"], spectra_M=x["step"] * _bs / 1e6, val_nll=x["nll_ensemble"],
                                      val_rbar=float(np.mean(x["rmse_rel_prior"])))
                                 for _n, (_d, _bs) in BATCH_RUNS.items() for x in _hist(_d)])

    # test sets: R̄ and NLL; seed 1 of the reference for the seed scatter
    _runs = {**{n: d for n, (d, _) in BATCH_RUNS.items()}, "b512, 100k steps (012), seed 1": PARENT_DIR / "out_st_s1"}
    BATCH_TEST = pl.DataFrame([dict(run=_n, set=_st, rbar=float(np.mean(_S[_st]["rmse_rel_prior"])), nll=float(_S[_st]["nll"]))
                               for _n, _d in _runs.items() for _S in [json.loads((_d / "eval/summary.json").read_text())["sets"]]
                               for _st in ("ariel", "A", "F", "C", "C2")])
    return BATCH_CURVES, BATCH_RUNS, BATCH_TEST


@app.cell
def _(
    BATCH_CURVES,
    BATCH_RUNS,
    BATCH_TEST,
    BLUE,
    GREY,
    INK,
    ORANGE,
    SIM_LABEL,
    alt,
    mo,
    pl,
):
    _dom = list(BATCH_RUNS)
    _col = alt.Color("run:N", scale=alt.Scale(domain=_dom, range=[INK, ORANGE, BLUE]), legend=alt.Legend(orient="top", title=None))
    _late = BATCH_CURVES.filter(pl.col("spectra_M") >= 2)

    def _panel(x, xtitle, y, ytitle, title):
        return alt.Chart(_late).mark_line(strokeWidth=1.6, point=alt.OverlayMarkDef(size=12)).encode(
            x=alt.X(f"{x}:Q", title=xtitle, axis=alt.Axis(format="~s")),
            y=alt.Y(f"{y}:Q", title=ytitle, scale=alt.Scale(zero=False)), color=_col,
            tooltip=["run", "step", alt.Tooltip("spectra_M:Q", format=".1f"), alt.Tooltip(f"{y}:Q", format=".4f")]).properties(
            width=300, height=200, title=title)

    _sub = ["Set Transformer, 5 members, seed 0; validation set of 012; raw weights (the 25k run's EMA never settles)", SIM_LABEL]
    fig_batch_curves = alt.vconcat(
        alt.hconcat(_panel("spectra_M", "spectra seen (millions)", "val_rbar", "R̄", "validation R̄ vs spectra seen"),
                    _panel("spectra_M", "spectra seen (millions)", "val_nll", "NLL", "validation NLL vs spectra seen")),
        alt.hconcat(_panel("step", "step", "val_rbar", "R̄", "validation R̄ vs step"),
                    _panel("step", "step", "val_nll", "NLL", "validation NLL vs step"))).properties(
        title=alt.TitleParams("Step 2b: learning curves of the batch sizes", anchor="start", subtitle=_sub, subtitleColor=GREY))

    _ref = BATCH_TEST.filter(pl.col("run") == _dom[0]).select("set", pl.col("rbar").alias("ref"))
    _t = (BATCH_TEST.join(_ref, on="set").with_columns((100 * (pl.col("rbar") / pl.col("ref") - 1)).alias("change"))
          .filter(pl.col("run") != _dom[0]))
    _band = alt.Chart(alt.Data(values=[dict(lo=-1, hi=1)])).mark_rect(color=GREY, opacity=0.15).encode(y="lo:Q", y2="hi:Q")
    _zero = alt.Chart(alt.Data(values=[dict(z=0)])).mark_rule(color=GREY).encode(y="z:Q")
    _pts = alt.Chart(_t).mark_point(filled=True, size=70).encode(
        x=alt.X("set:N", sort=["ariel", "A", "F", "C", "C2"], title="test set", axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("run:N"),
        y=alt.Y("change:Q", title="R̄ change vs b512 100k (%)"),
        color=alt.Color("run:N", scale=alt.Scale(domain=_dom[1:] + ["b512, 100k steps (012), seed 1"], range=[ORANGE, BLUE, GREY]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["run", "set", alt.Tooltip("change:Q", format="+.2f")])
    fig_batch_test = (_band + _zero + _pts).properties(width=420, height=220, title=alt.TitleParams(
        "Test sets of 012: R̄ change vs b512 100k (seed 0)", anchor="start", subtitleColor=GREY,
        subtitle=["grey band: ±1 % (the rule, on A and F); grey points: seed 1 of the reference = seed scatter; lower is better", SIM_LABEL]))

    _tab = (BATCH_TEST.with_columns(pl.format("{} ({})", pl.col("rbar").round(4), pl.col("nll").round(2)).alias("v"))
            .pivot(on="run", index="set", values="v"))
    mo.vstack([fig_batch_curves,
               mo.md("- At the **same spectra seen**, b128 and b512 25k lie on top of each other; at the **same step**, b128 lags behind b512 100k."),
               fig_batch_test,
               mo.md("Test R̄ (NLL); 5000 spectra per set (C, C2 2000):"),
               mo.ui.table(_tab, selection=None, show_download=False, pagination=False)])


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Integrated gradients (IG) w.r.t. the depths

    - **Depth** = transit depth = fraction of the starlight the planet blocks, $(R(\lambda)/R_\star)^2$, one value per bin = the spectrum.
        - Where a molecule absorbs, the atmosphere is opaque higher up → the planet looks bigger → larger depth: these bumps are the bands.
        - ≈ 1 % for a hot Jupiter; the molecular signal is a small ripple on top (≈ δ_H, the depth of one scale height).
        - Notation: $y_i$ = depth in bin $i$ (the model's input, with $\sigma_i$); $c$ = mean depth of the spectrum; $y_t = (y/c - 1)/s$ = the normalized spectrum the model sees ($s$ = amplitude).
    - **Model** (all plots): Set Transformer, the final model of slice 012 (`out_dec200_st_s0`, 5 members, 250k steps); outputs = ensemble mean and log sd per parameter, in prior-standardized units z.
    - **Simulator** (all plots): the **more realistic toy** (slice 011 generator: isothermal transit formula, made-up molecular bands at the real positions, random planet and star). Not the toy of slices 007–010, not the real (ABC) data.
    - $\mathrm{IG}_i = (y_i - b_i)\int_0^1 \partial f/\partial y_i\,(b + \alpha(y-b))\,d\alpha$ for bin $i$; **sum over bins = $f(y) - f(b)$** (completeness).
    - Baseline $b$: the spectrum **flat at its mean depth** (same layout, same σ). So IG answers: *how much does the feature in bin $i$ move the prediction away from "featureless"?*
    - The model normalizes each spectrum (mean depth c, amplitude s). Held fixed at the spectrum's values along the path ("frozen"); else the amplitude collapses to its floor near the baseline. Per-bin maps almost the same as with c, s recomputed (correlation 0.98–0.996 on 8 spectra), 4× cheaper.
    - σ fixed (no attribution to the error bars). Bands marked below are the generator's **made-up** bands (`bands.py`): positions real, strengths made up.
    - Spectra: the first 1000 of the 012 test sets ariel and A (64 steps each).
    - Caveat (found in section 4): the flat baseline is **outside the training range** (member disagreement flagged for 100 % of ariel, 63 % of A). Completeness holds, but the reference "featureless" is a spectrum the model never saw.
    """)


@app.cell
def _(IG_DIR, mo, np):
    def _load(name):
        f = IG_DIR / f"ig_{name}_frozen.npz"
        if not f.exists():
            return None
        with np.load(f) as z:
            return {k: z[k] for k in z.files}

    ig_sets = {k: _load(k) for k in ("ariel", "A")}
    mo.stop(ig_sets["ariel"] is None, mo.md(f"No IG output in `{IG_DIR}`: run `bash runs/2026_12_14_integrated_gradients/run.sh`."))
    return (ig_sets,)


@app.cell
def _(MODEL_LABEL, PARAM_LABELS, SIM_LABEL, ig_sets, mo, np, pl):
    def _check(name, r):
        err = np.abs(r["err"])
        rel = err / np.maximum(np.abs(r["f"] - r["f0"]), 0.1)
        return dict(set=name, spectra=r["f"].shape[0], **{"max |err| (z)": float(err.max()), "99 % |err| (z)": float(np.quantile(err, 0.99)),
                    "max |err| / max(|f−f0|, 0.1)": float(rel.max())})

    _rows = [_check(k, r) for k, r in ig_sets.items() if r is not None]
    _r = ig_sets["ariel"]
    _df0 = pl.DataFrame(dict(parameter=PARAM_LABELS,
                             **{"median |f(y) − f(b)|, mean": np.median(np.abs(_r["f"] - _r["f0"])[:, :6], 0).round(2),
                                "median |f(y) − f(b)|, log sd": np.median(np.abs(_r["f"] - _r["f0"])[:, 6:], 0).round(2)}))
    mo.vstack([mo.md("**Check: completeness** (sum of IG vs f(y) − f(b)) and the size of what IG distributes (ariel).  \n"
                     f"*{MODEL_LABEL} · {SIM_LABEL} · spectra: the first 1000 of the 012 test sets ariel and A*"),
               pl.DataFrame(_rows), _df0])


@app.cell
def _(
    BD,
    BLUE,
    GREY,
    INK,
    LAM_TICKS,
    MODEL_LABEL,
    ORANGE,
    PARAMS,
    PARAM_LABELS,
    SIM_LABEL,
    alt,
    np,
    pl,
):
    OUTPUTS = {"mean": 0, "log sd": 6}  # offset of the output block in the 12 IG outputs
    GREEN = "#2e9e5b"  # IG of the log sd in the density plots
    SPEC = "mean |y_t| (spectrum)"  # label of the mean |y_t| curve

    def abs_yt(r):
        """|y_t| per bin, y_t = (y / c - 1) / s: the normalized spectrum the model sees (IG ∝ y_t - 0, the flat baseline); 0 in padding."""
        return np.where(r["M"], np.abs((r["y"] / r["c"][:, None] - 1.0) / r["s"][:, None]), 0.0)

    def density_grid(n_grid=80):
        return np.linspace(np.log(0.5), np.log(7.8), n_grid + 1)

    def overlap(r, g):
        """Length (in ln λ) of the overlap of every bin with every grid cell [B, N, G]; 0 for padding."""
        lo, hi = np.log(r["LO"]), np.log(r["HI"])
        ov = np.clip(np.minimum(hi[..., None], g[1:]) - np.maximum(lo[..., None], g[:-1]), 0, None)
        return np.where(r["M"][..., None], ov, 0.0)

    def spectrum_profile(r, g):
        """Mean |y_t| per grid cell over the spectra that cover it (each bin's value over its range, weighted by the overlap)."""
        ov = overlap(r, g)
        return np.einsum("bn,bng->g", abs_yt(r), ov) / np.maximum(ov.sum((0, 1)), 1e-12)

    def ig_density(r, k, g):
        """Mean |IG| of output k per ln λ (each bin's |IG| spread over its range), area 1."""
        ov = overlap(r, g) / np.maximum(np.log(r["HI"] / r["LO"]), 1e-12)[..., None]
        dens = np.einsum("bn,bng->g", np.abs(r["ig"][:, k]), ov) / np.diff(g)
        return dens / (dens * np.diff(g)).sum()

    def band_rules(mol):
        """Vertical rules at the generator's bands of molecule mol (the 3 strongest labelled); None for T."""
        if mol not in BD.BANDS:
            return None
        rows = sorted(BD.BANDS[mol], key=lambda b: -b[1])
        data = [dict(λ=c, label=f"{c:g}" if i < 3 else "") for i, (c, a, w) in enumerate(rows)]
        base = alt.Chart(alt.Data(values=data))
        x = alt.X("λ:Q", scale=alt.Scale(type="log", domain=[0.5, 7.8]))  # same log scale as the data layer (else the axis widens)
        rule = base.mark_rule(color=GREY, strokeDash=[3, 3]).encode(x=x)
        text = base.mark_text(color=GREY, dy=-4, fontSize=9, baseline="bottom").encode(x=x, y=alt.value(0), text="label:N")
        return rule + text

    def _with_bands(ch, j):
        rules = band_rules(PARAMS[j])
        return ch if rules is None else ch + rules

    def _x_bins():
        return alt.X("lo:Q", scale=alt.Scale(type="log", domain=[0.5, 7.8]), axis=alt.Axis(values=LAM_TICKS, title="wavelength λ (µm)"))

    def bins_chart(r, output, j, width=520, split=True, title=""):
        """Ariel bins: mean |IG| per ln λ of parameter j, output "mean" / "log sd"; split = by the true value (upper / lower third)."""
        n = int(r["M"][0].sum())
        lo, hi = r["LO"][0, :n], r["HI"][0, :n]
        val = np.abs(r["ig"][:, OUTPUTS[output] + j, :n] / np.log(hi / lo))
        if split:
            th = r["theta"][:, j]
            q1, q2 = np.quantile(th, [1 / 3, 2 / 3])
            d = pl.concat([pl.DataFrame(dict(group=g, lo=lo, hi=hi, λ=np.sqrt(lo * hi), value=val[sel].mean(0)))
                           for g, sel in (("upper third", th >= q2), ("lower third", th < q1))])
            groups, colors = ["upper third", "lower third"], [BLUE, ORANGE]
        else:
            d = pl.DataFrame(dict(group="all", lo=lo, hi=hi, λ=np.sqrt(lo * hi), value=val.mean(0)))
            groups, colors = ["all"], [BLUE]
        # one colour scale for the bars and the spectrum line, so the line is in the legend too
        color = alt.Color("group:N", scale=alt.Scale(domain=[*groups, SPEC], range=[*colors, INK]),
                          legend=alt.Legend(title="IG, true value in the", orient="top"))
        bars = alt.Chart(d).mark_rect(opacity=0.55 if split else 0.7).encode(
            x=_x_bins(), x2="hi:Q", y=alt.Y("value:Q", title="mean |IG| per ln λ"), y2=alt.datum(0), color=color,
            tooltip=["group", alt.Tooltip("λ:Q", format=".3f"), alt.Tooltip("value:Q", format=".4f")])
        # mean |y_t| of all spectra (not split), on its own axis (right)
        ds = pl.DataFrame(dict(group=SPEC, λ=np.sqrt(lo * hi), spec=abs_yt(r)[:, :n].mean(0)))
        spec = alt.Chart(ds).mark_line(strokeWidth=1.2, point=alt.OverlayMarkDef(color=INK, size=8)).encode(
            x=alt.X("λ:Q", scale=alt.Scale(type="log", domain=[0.5, 7.8])), color=color,
            y=alt.Y("spec:Q", title="mean |y_t|", scale=alt.Scale(zero=False), axis=alt.Axis(orient="right", titleColor=INK)),
            tooltip=[alt.Tooltip("λ:Q", format=".3f"), alt.Tooltip("spec:Q", format=".3f", title="mean |y_t|")])
        return _with_bands(alt.layer(bars, spec).resolve_scale(y="independent"), j).properties(
            width=width, height=110, title=title or f"{PARAM_LABELS[j]} ({output})")

    def density_chart(r, j, width=760, n_grid=80):
        """Random layouts: each bin's |IG| spread over its range, per ln λ, averaged over spectra, normalized to area 1;
        posterior mean (blue) and log sd (green) of parameter j in one panel; the mean |y_t| (dashed black) on its own axis (right)."""
        g = density_grid(n_grid)
        lam = np.exp(0.5 * (g[1:] + g[:-1]))
        parts = [pl.DataFrame(dict(output=o, λ=lam, density=ig_density(r, OUTPUTS[o] + j, g))) for o in OUTPUTS]
        x = alt.X("λ:Q", scale=alt.Scale(type="log", domain=[0.5, 7.8]), axis=alt.Axis(values=LAM_TICKS, title="wavelength λ (µm)"))
        color = alt.Color("output:N", scale=alt.Scale(domain=[*OUTPUTS, SPEC], range=[BLUE, GREEN, INK]),
                          legend=alt.Legend(orient="top", title=None))
        tip = ["output", alt.Tooltip("λ:Q", format=".2f"), alt.Tooltip("density:Q", format=".3f")]
        area = alt.Chart(pl.concat(parts)).mark_area(opacity=0.35, line=True).encode(
            x=x, y=alt.Y("density:Q", title="per ln λ (area 1)", stack=None), color=color, tooltip=tip)
        spec = alt.Chart(pl.DataFrame(dict(output=SPEC, λ=lam, density=spectrum_profile(r, g)))).mark_line(
            strokeWidth=1.4, strokeDash=[5, 3]).encode(
            x=x, y=alt.Y("density:Q", title="mean |y_t|", scale=alt.Scale(zero=False), axis=alt.Axis(orient="right", titleColor=INK)),
            color=color, tooltip=tip)
        return _with_bands(alt.layer(area, spec).resolve_scale(y="independent"), j).properties(
            width=width, height=110, title=PARAM_LABELS[j])

    def profile_corr(r, fixed_layout):
        """Pearson correlation of the averaged profiles over wavelength, per parameter: IG of the mean, IG of the log sd, mean |y_t|.
        fixed_layout (ariel): per bin, IG per ln λ (as in bins_chart); else (random layouts) on the density grid (as in density_chart)."""
        if fixed_layout:
            n = int(r["M"][0].sum())
            w = np.log(r["HI"][0, :n] / r["LO"][0, :n])
            prof = {k: np.abs(r["ig"][:, k, :n]).mean(0) / w for k in range(12)}
            spec = abs_yt(r)[:, :n].mean(0)
        else:
            g = density_grid()
            prof = {k: ig_density(r, k, g) for k in range(12)}
            spec = spectrum_profile(r, g)

        def corr(a, b):
            return round(float(np.corrcoef(a, b)[0, 1]), 2)

        return pl.DataFrame(dict(parameter=PARAM_LABELS, **{
            "IG mean vs IG log sd": [corr(prof[j], prof[6 + j]) for j in range(6)],
            "IG mean vs |spectrum|": [corr(prof[j], spec) for j in range(6)],
            "IG log sd vs |spectrum|": [corr(prof[6 + j], spec) for j in range(6)]}))

    def source_title(text, spectra):
        """Plot title with the model, the simulator and the spectra as subtitle lines."""
        return alt.TitleParams(text, subtitle=[MODEL_LABEL, SIM_LABEL, f"spectra: {spectra}"], anchor="start", fontSize=14,
                               subtitleColor=GREY)

    def grid(make, columns, title, spectra):
        """Rows = the 6 parameters, columns = make(j, column) for each column; title + model / simulator / spectra."""
        return alt.vconcat(*[alt.hconcat(*[make(j, c) for c in columns]) for j in range(6)]).resolve_scale(
            y="independent", color="shared").properties(title=source_title(title, spectra))

    return (
        band_rules,
        bins_chart,
        density_chart,
        grid,
        profile_corr,
        source_title,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ### Ariel bins: IG per unit ln λ, averaged over 1000 spectra

    - Left: the posterior **mean**; right: the **log sd** (the predicted uncertainty).
    - IG of each bin **divided by its width in ln λ**, so wide bins (the photometers) do not win by width alone.
    - Why ln(λ_hi / λ_lo) ≈ Δλ / λ and not Δλ in µm:
        - Ariel bins ≈ constant R = λ / Δλ → equally wide in ln λ; per µm, red bins would shrink ≈ 10× just by position
        - generator bands are Gaussians in ln λ → equally strong bands give equal peaks at any λ
        - log λ axis → **area under the curve = summed IG** of that range
    - Bars = bins. Dashed = the generator's bands of that molecule (3 strongest labelled, µm).
    - **Colour = upper / lower third:** the 1000 spectra split by the **true value** of the panel's parameter, the bars averaged over each group separately (≈ 333 spectra each; the middle third not shown).
        - Upper third = the 1/3 of the spectra with the highest true value (e.g. log X H2O panel: the most H2O; T panel: the hottest planets); lower third = the lowest.
        - Cut at the terciles of the 1000 true values. log X priors are uniform → ≈ thirds of the prior range (H2O −9 … −3: lower third below ≈ −7, upper above ≈ −5). T (empirical prior): below ≈ 815 K / above ≈ 1320 K.
        - Why: shows *where the model looks* when there is a lot of the molecule (upper: its bands are strong) vs little (lower: ≈ not detectable, so the IG shows where the model looks to conclude "absent / upper limit").
        - Overlapping bars mix to brown: both groups use that bin.
    - **Black line (right axis): the mean |spectrum|**, mean of |y_t| over the same 1000 spectra (all, not split). y_t = (y / c − 1) / s = the normalized spectrum the model sees (c mean depth, s amplitude).
        - Why: IG_i = (y_t,i − 0) × averaged gradient, so IG is large where the spectrum deviates from flat. If the gradient were the same everywhere, every IG map would just copy |y_t| → mean and log sd would look alike for a trivial reason.
        - Table below the plots: correlation of the profiles over wavelength.
    - **Reading:** IG mean vs IG log sd correlate 0.90–0.99 for every parameter, but each with |y_t| far less (≈ 0.3–0.65 for T, CO2, CH4, CO; ≈ 0 for H2O, NH3). So the similarity is **not** the spectrum shape; it comes from the gradients.
        - Likely (not tested): the bins that move a parameter's estimate also set how sure the model is about it (a visible band shifts the mean *and* narrows the sd).
        - |IG| has no sign: these plots cannot separate "pushes up" from "pushes down".
    """)


@app.cell
def _(bins_chart, grid, ig_sets, mo, profile_corr):
    mo.vstack([
        grid(lambda j, out: bins_chart(ig_sets["ariel"], out, j), ["mean", "log sd"],
             "IG w.r.t. the depths, per ln λ, Ariel bins (left: posterior mean, right: log sd; black: mean |y_t|)",
             "the first 1000 of the 012 test set ariel (52 Ariel bins)"),
        mo.md("**Correlation of the profiles over the 52 bins** (IG per ln λ, mean |y_t|; ariel, 1000 spectra):"),
        profile_corr(ig_sets["ariel"], fixed_layout=True)])


@app.cell
def _(mo):
    mo.md(r"""
    ### Random layouts (set A): IG density over wavelength

    - Each bin's |IG| spread over its wavelength range, per unit ln λ, then averaged over 1000 spectra (R 0.5–100, any coverage).
    - Where the model looks, independent of the Ariel binning. Blue = posterior **mean**, green = **log sd**; each curve area 1.
    - Dashed black (right axis) = **mean |y_t|** (as above) at each λ, over the spectra whose bins cover that λ.
    """)


@app.cell
def _(density_chart, grid, ig_sets, mo, profile_corr):
    mo.stop(ig_sets["A"] is None, mo.md("Set A: no IG output yet."))
    mo.vstack([
        grid(lambda j, _: density_chart(ig_sets["A"], j), ["mean and log sd"],
             "IG w.r.t. the depths, density per ln λ, random layouts (blue: posterior mean, green: log sd, dashed: mean |y_t|)",
             "the first 1000 of the 012 test set A (random layouts, R 0.5–100)"),
        mo.md("**Correlation of the profiles over λ** (80 grid cells in ln λ; set A, 1000 spectra):"),
        profile_corr(ig_sets["A"], fixed_layout=False)])


@app.cell
def _(mo):
    mo.md(r"""
    ### Single spectra (ariel, the first 15)

    - Left: depth − c (ppm) with 1σ error bars. Right: IG per ln λ of the posterior **mean** of each parameter. Blue = pushes up, orange = down.
    - Title of each panel: truth → prediction (z units).
    """)


@app.cell
def _(
    BLUE,
    INK,
    LAM_TICKS,
    ORANGE,
    PARAMS,
    PARAM_LABELS,
    alt,
    band_rules,
    ig_sets,
    mo,
    np,
    pl,
    source_title,
):
    def _example(r, i):
        n = int(r["M"][i].sum())
        lo, hi = r["LO"][i, :n], r["HI"][i, :n]
        d = pl.DataFrame(dict(lo=lo, hi=hi, λ=np.sqrt(lo * hi), dev=1e6 * (r["y"][i, :n] - r["c"][i]), err=1e6 * r["sigma"][i, :n]))
        d = d.with_columns((pl.col("dev") - pl.col("err")).alias("lo_e"), (pl.col("dev") + pl.col("err")).alias("hi_e"))
        x_pt = alt.X("λ:Q", scale=alt.Scale(type="log", domain=[0.5, 7.8]), axis=alt.Axis(values=LAM_TICKS, title="λ (µm)"))
        spec = (alt.Chart(d).mark_rule(color=INK).encode(x=x_pt, y=alt.Y("lo_e:Q", title="depth − c (ppm)"), y2="hi_e:Q")
                + alt.Chart(d).mark_point(color=INK, filled=True, size=15).encode(x=x_pt, y="dev:Q")
                ).properties(width=420, height=330)
        panels = []
        for j in range(6):
            dj = d.with_columns(pl.Series("ig", r["ig"][i, j, :n] / np.log(hi / lo)))
            bars = alt.Chart(dj).mark_rect().encode(
                x=alt.X("lo:Q", scale=alt.Scale(type="log", domain=[0.5, 7.8]), axis=alt.Axis(values=LAM_TICKS, title="λ (µm)")),
                x2="hi:Q", y=alt.Y("ig:Q", title="IG per ln λ"), y2=alt.datum(0),
                color=alt.condition("datum.ig > 0", alt.value(BLUE), alt.value(ORANGE)),
                tooltip=[alt.Tooltip("λ:Q", format=".3f"), alt.Tooltip("ig:Q", format=".4f")])
            rules = band_rules(PARAMS[j])
            z_true = (r["theta"][i, j] - r["prior_mean"][j]) / r["prior_sd"][j]
            panels.append((bars if rules is None else bars + rules).properties(
                width=260, height=120, title=f"{PARAM_LABELS[j]}: {z_true:+.2f} → {r['f'][i, j]:+.2f}"))
        return alt.hconcat(spec, alt.vconcat(alt.hconcat(*panels[:3]), alt.hconcat(*panels[3:]))).resolve_scale(y="independent").properties(
            title=source_title(f"ariel test spectrum {i}: the spectrum and the IG of the posterior mean of each parameter",
                               f"spectrum {i} of the 012 test set ariel"))

    mo.vstack([_example(ig_sets["ariel"], _i) for _i in range(15)])


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. The error bars σ: the model reads the planet from the noise level

    - Planned: IG w.r.t. $\ln\sigma_i$ (depths fixed), "whose noise makes the uncertainty". **Not usable**: every baseline that changes only σ is a spectrum the model never saw (table below).
    - Why: in the simulator $\sigma_i \propto \delta_H \cdot m$ (δ_H = depth of one **scale height**, exposure m only 0.5–2) with a **fixed shape** over λ. So σ is not independent noise: its level tells the scale height (∝ T / μ).
    - Direct test (plots below): scale **only σ** by a factor **k**.
        - **k** = one number per run, the same for every bin and every spectrum: the model gets **σ_i × k** as its error bars instead of σ_i. k = 0.5, 0.71, 1, 1.41, 2 (steps of √2); **k = 1 = the real σ** (the reference, shift 0).
        - The **depths stay exactly the same** (same noisy y): only the *stated* error bars change, not the actual scatter. k = 2 = "this spectrum is twice as noisy as it is".
        - Same 1000 spectra (ariel, A) at every k; plotted: median change of each prediction vs k = 1.
    - Pure noise would leave the means in place. Instead **T rises with σ** (≈ −75 … +110 K for k = 0.5 … 2) and **CO falls** (via μ). The uncertainty also grows with σ, as it should.
    - Consequence: on real error bars (WASP-39b) the model may read a wrong T. Fix ideas in IDEAS (noise level independent of the planet).
    """)


@app.cell
def _(IG_DIR, MAIN, MODEL_LABEL, SIM_LABEL, json, mo, np, pl):
    _d_flag = json.loads((MAIN / "runs/2026_12_12_model_improvements/out_dec200_st_s0/eval/summary.json").read_text())["D_flag"]
    _runs = {"ariel_sigma_scaled": ("ariel", "σ / 2"), "A_sigma_scaled": ("A", "σ / 2"), "ariel_sigma_flat": ("ariel", "flat σ (mean ln σ)")}
    _rows = []
    for _k, (_set, _base) in _runs.items():
        _f = IG_DIR / f"ig_{_k}.npz"
        if not _f.exists():
            continue
        with np.load(_f) as _z:
            _rows.append({"test set": _set, "baseline": _base, "spectra": int(_z["D"].size),
                          "flagged at the real σ": int((_z["D"] > _d_flag).sum()), "flagged at the baseline": int((_z["D0"] > _d_flag).sum()),
                          "median D real σ": round(float(np.median(_z["D"])), 2), "median D baseline": round(float(np.median(_z["D0"])), 2),
                          "completeness max |err| (z)": float(f"{np.abs(_z['err']).max():.1e}")})
    mo.vstack([mo.md(f"**Member disagreement D** at the real σ and at the IG baseline (flagged = D > {_d_flag:.3f}, the 95 % of set A). "
                     "A first try with σ / 4 was worse (two members predicted T at +10 and +22 z).  \n"
                     f"*{MODEL_LABEL} · {SIM_LABEL} · spectra: the first 1000 of the 012 test sets ariel and A*"),
               pl.DataFrame(_rows)])


@app.cell
def _(
    BLUE,
    GREY,
    IG_DIR,
    INK,
    ORANGE,
    PARAM_LABELS,
    alt,
    mo,
    np,
    pl,
    source_title,
):
    _f = IG_DIR / "sigma_scan.npz"
    mo.stop(not _f.exists(), mo.md("No σ scan yet: `runs/2026_12_14_integrated_gradients/sigma_scan.py`."))
    with np.load(_f) as _z:
        _scan = {k: _z[k] for k in _z.files}
    _ks = _scan["ks"]
    _i1 = int(np.argmin(np.abs(_ks - 1.0)))
    _rows = []
    for _set in ("ariel", "A"):
        for _j, _p in enumerate(PARAM_LABELS):
            for _ik, _k in enumerate(_ks):
                _rows.append(dict(set=_set, parameter=_p, k=float(_k),
                                  shift=float(np.median(_scan[f"{_set}__mean"][_ik, :, _j] - _scan[f"{_set}__mean"][_i1, :, _j])),
                                  dlogsd=float(np.median(_scan[f"{_set}__logsd"][_ik, :, _j] - _scan[f"{_set}__logsd"][_i1, :, _j])),
                                  flagged=int((_scan[f"{_set}__D"][_ik] > _scan["d_flag"]).sum())))
    _df = pl.DataFrame(_rows)
    _pcol = alt.Color("parameter:N", scale=alt.Scale(domain=PARAM_LABELS, range=[INK, BLUE, "#2e9e6a", "#9b59b6", ORANGE, GREY]))
    _x = alt.X("k:Q", scale=alt.Scale(type="log", domain=[0.5, 2]), axis=alt.Axis(values=[0.5, 0.71, 1, 1.41, 2], title="k (model gets σ × k; depths unchanged)"))

    def _panel(_set, field, ytitle, title):
        _d = _df.filter(pl.col("set") == _set)
        return alt.Chart(_d).mark_line(point=True).encode(
            x=_x, y=alt.Y(f"{field}:Q", title=ytitle), color=_pcol,
            tooltip=["parameter", alt.Tooltip("k:Q", format=".2f"), alt.Tooltip(f"{field}:Q", format=".3f")]).properties(
            width=330, height=220, title=title)

    _flag = alt.Chart(_df.filter(pl.col("parameter") == PARAM_LABELS[0])).mark_line(point=True, color=INK).encode(
        x=_x, y=alt.Y("flagged:Q", title="spectra flagged (of 1000)"), strokeDash=alt.StrokeDash("set:N", title="test set"),
        tooltip=["set", alt.Tooltip("k:Q", format=".2f"), "flagged"]).properties(width=330, height=220, title="member disagreement: flagged spectra")
    alt.vconcat(
        alt.hconcat(_panel("ariel", "shift", "median shift of the mean (z)", "ariel: posterior mean"),
                    _panel("A", "shift", "median shift of the mean (z)", "A: posterior mean"), _flag),
        alt.hconcat(_panel("ariel", "dlogsd", "median change of log sd", "ariel: log sd"),
                    _panel("A", "dlogsd", "median change of log sd", "A: log sd")),
    ).resolve_scale(color="shared").properties(
        title=source_title("Error bars σ × k, depths unchanged: change of the prediction vs the real σ (k = 1) (T: 1 z = 666 K)",
                           "the first 1000 of the 012 test sets ariel and A"))


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. WASP-39b: prediction and IG on the real spectrum

    - **First look only.** Out of the generator's domain: real molecules (incl. SO2, not in the model), real noise, made-up bands in training. The numbers are **not** a retrieval.
    - Input `data/observation_wasp39b.npy`: 233 points (λ, depth), **no error bars, no bin edges** → three assumptions:
        - **Range:** the 217 points inside 0.5–7.8 µm (MIRI point at 5.125 µm dropped, it overlaps a NIRSpec point).
        - **Bin edges:** geometric midpoints between neighbouring points. Two layouts: **native** (R median 135, up to 260: finer than training, R ≤ 100) and **pairs** (neighbours merged in pairs → 109 bins, R median 66: inside training).
        - **σ:** the generator's own formula with WASP-39b's values (M_p 0.28 M_J, R_⋆ 0.895 R_☉, T_eq 1116 K; Faedi et al. 2011; exposure m = 1) → median ≈ 330 ppm (native). Since the model reads T from σ (section 3), **this σ already hints at ≈ 1100 K**. Hence every prediction is repeated with **σ × k, k = 0.25 … 4**.
    - IG as in section 2 (flat baseline, frozen normalization, 64 steps), at k = 0.5, 1, 2. Completeness error ≤ 1.1e-3 z.
    - Script `runs/2026_12_15_wasp39b_ig/wasp39b_ig.py` (CPU, ≈ 3 min).
    """)


@app.cell
def _(mo, np):
    _f = mo.notebook_dir().parent / "runs/2026_12_15_wasp39b_ig/out/wasp39b_ig.npz"
    mo.stop(not _f.exists(), mo.md("No WASP-39b output: run `runs/2026_12_15_wasp39b_ig/wasp39b_ig.py`."))
    with np.load(_f) as _z:
        wasp = {k: _z[k] for k in _z.files}
    _fb = mo.notebook_dir().parent / "runs/2026_12_15_wasp39b_ig/out/baseline_check.npz"
    if _fb.exists():
        with np.load(_fb) as _z:
            wasp_base = {k: _z[k] for k in _z.files}
    else:
        wasp_base = None
    return wasp, wasp_base


@app.cell
def _(MODEL_LABEL, PARAM_LABELS, mo, np, pl, wasp):
    _i1 = int(np.argmin(np.abs(wasp["ks"] - 1.0)))
    _rows = []
    for _lay in ("native", "pairs"):
        _D = float(wasp[f"{_lay}__D"][_i1])
        _row = {"layout": _lay, "bins": int(wasp[f"{_lay}__lo"].size),
                "D (flag > %.3f)" % wasp["d_flag"]: f"{_D:.3f}" + (" flagged" if _D > wasp["d_flag"] else "")}
        for _j, _p in enumerate(PARAM_LABELS):
            _fmt = "{:.0f} ± {:.0f}" if _j == 0 else "{:.2f} ± {:.2f}"
            _row[_p] = _fmt.format(wasp[f"{_lay}__mean"][_i1, _j], wasp[f"{_lay}__sd"][_i1, _j])
        _rows.append(_row)
    mo.vstack([mo.md("**WASP-39b at the generator's σ (k = 1):** ensemble mean ± sd (T in K, log X in dex; prior log X: −9 … −3, CO2 / NH3 −9 … −4, CO −6 … −3).  \n"
                     f"*{MODEL_LABEL} · input: real WASP-39b spectrum, σ from the generator's formula (assumed)*"),
               pl.DataFrame(_rows)])


@app.cell
def _(BLUE, GREY, ORANGE, PARAM_LABELS, alt, pl, source_title, wasp):
    _rows = []
    for _lay in ("native", "pairs"):
        for _ik, _k in enumerate(wasp["ks"]):
            for _j, _p in enumerate(PARAM_LABELS):
                _m, _s = wasp[f"{_lay}__mean"][_ik, _j], wasp[f"{_lay}__sd"][_ik, _j]
                _rows.append(dict(layout=_lay, k=float(_k), parameter=_p, mean=_m, lo=_m - _s, hi=_m + _s,
                                  D=float(wasp[f"{_lay}__D"][_ik])))
    _df = pl.DataFrame(_rows)
    _x = alt.X("k:Q", scale=alt.Scale(type="log", domain=[0.25, 4]), axis=alt.Axis(values=[0.25, 0.5, 1, 2, 4], title="k (model gets σ × k)"))
    _col = alt.Color("layout:N", scale=alt.Scale(domain=["native", "pairs"], range=[BLUE, ORANGE]), legend=alt.Legend(orient="top"))

    def _panel(p):
        _d = _df.filter(pl.col("parameter") == p)
        _band = alt.Chart(_d).mark_area(opacity=0.15).encode(x=_x, y=alt.Y("lo:Q", title=p, scale=alt.Scale(zero=False)), y2="hi:Q", color=_col)
        _line = alt.Chart(_d).mark_line(point=True).encode(
            x=_x, y="mean:Q", color=_col,
            tooltip=["layout", alt.Tooltip("k:Q", format=".2f"), alt.Tooltip("mean:Q", format=".2f"), alt.Tooltip("lo:Q", format=".2f"),
                     alt.Tooltip("hi:Q", format=".2f")])
        return (_band + _line).properties(width=250, height=150, title=f"{p} (mean ± sd)")

    _flag = float(wasp["d_flag"])
    _dd = _df.filter(pl.col("parameter") == PARAM_LABELS[0])
    _dpanel = (alt.Chart(_dd).mark_line(point=True).encode(x=_x, y=alt.Y("D:Q", title="member disagreement D", scale=alt.Scale(type="log")),
                                                           color=_col, tooltip=["layout", alt.Tooltip("k:Q", format=".2f"), alt.Tooltip("D:Q", format=".3f")])
               + alt.Chart(pl.DataFrame(dict(D=[_flag]))).mark_rule(color=GREY, strokeDash=[4, 3]).encode(y="D:Q")
               ).properties(width=250, height=150, title=f"D (dashed: flag {_flag:.3f})")
    alt.vconcat(alt.hconcat(*[_panel(p) for p in PARAM_LABELS[:3]]), alt.hconcat(*[_panel(p) for p in PARAM_LABELS[3:]]),
                _dpanel).resolve_scale(color="shared").properties(
        title=source_title("WASP-39b: prediction vs the assumed error bars σ × k (k = 1: generator's formula)",
                           "the real WASP-39b spectrum (0.5–7.8 µm), two layouts"))


@app.cell
def _(mo):
    wasp_layout = mo.ui.radio(options=["native", "pairs"], value="native", label="layout")
    wasp_k = mo.ui.radio(options=["0.5", "1.0", "2.0"], value="1.0", label="σ × k")
    mo.hstack([wasp_layout, wasp_k], justify="start", gap=2)
    return wasp_k, wasp_layout


@app.cell
def _(
    BLUE,
    INK,
    LAM_TICKS,
    ORANGE,
    PARAMS,
    PARAM_LABELS,
    alt,
    band_rules,
    np,
    pl,
    source_title,
    wasp,
    wasp_k,
    wasp_layout,
):
    _lay = wasp_layout.value
    _ik = int(np.argmin(np.abs(wasp["ks_ig"] - float(wasp_k.value))))
    _k = float(wasp["ks_ig"][_ik])
    _lo, _hi, _y = wasp[f"{_lay}__lo"], wasp[f"{_lay}__hi"], wasp[f"{_lay}__y"]
    _n = _lo.size
    _c = wasp[f"{_lay}__ig_c"][_ik]
    _d = pl.DataFrame(dict(lo=_lo, hi=_hi, λ=np.sqrt(_lo * _hi), dev=1e6 * (_y - _c), err=1e6 * _k * wasp[f"{_lay}__sigma"]))
    _d = _d.with_columns((pl.col("dev") - pl.col("err")).alias("lo_e"), (pl.col("dev") + pl.col("err")).alias("hi_e"))
    _xs = alt.Scale(type="log", domain=[0.5, 7.8])
    _x_pt = alt.X("λ:Q", scale=_xs, axis=alt.Axis(values=LAM_TICKS, title="λ (µm)"))
    _spec = (alt.Chart(_d).mark_rule(color=INK, opacity=0.4).encode(x=_x_pt, y=alt.Y("lo_e:Q", title="depth − c (ppm)"), y2="hi_e:Q")
             + alt.Chart(_d).mark_point(color=INK, filled=True, size=12).encode(
                 x=_x_pt, y="dev:Q", tooltip=[alt.Tooltip("λ:Q", format=".3f"), alt.Tooltip("dev:Q", format=".0f"), alt.Tooltip("err:Q", format=".0f")])
             ).properties(width=420, height=330, title=f"spectrum (c = {1e6 * _c:.0f} ppm), error bars = assumed σ × {_k:g}")
    _f, _f0 = wasp[f"{_lay}__ig_f"][_ik], wasp[f"{_lay}__ig_f0"][_ik]
    _panels = []
    for _j in range(6):
        _dj = _d.with_columns(pl.Series("ig", wasp[f"{_lay}__ig_ig"][_ik, _j, :_n] / np.log(_hi / _lo)))
        _bars = alt.Chart(_dj).mark_rect().encode(
            x=alt.X("lo:Q", scale=_xs, axis=alt.Axis(values=LAM_TICKS, title="λ (µm)")), x2="hi:Q",
            y=alt.Y("ig:Q", title="IG per ln λ"), y2=alt.datum(0),
            color=alt.condition("datum.ig > 0", alt.value(BLUE), alt.value(ORANGE)),
            tooltip=[alt.Tooltip("λ:Q", format=".3f"), alt.Tooltip("ig:Q", format=".4f")])
        _rules = band_rules(PARAMS[_j])
        _panels.append((_bars if _rules is None else _bars + _rules).properties(
            width=260, height=120, title=f"{PARAM_LABELS[_j]}: baseline {_f0[_j]:+.2f} → {_f[_j]:+.2f} z"))
    alt.hconcat(_spec, alt.vconcat(alt.hconcat(*_panels[:3]), alt.hconcat(*_panels[3:]))).resolve_scale(y="independent").properties(
        title=source_title(f"WASP-39b ({_lay} layout, σ × {_k:g}): the spectrum and the IG of the posterior mean of each parameter (blue: pushes up, orange: down)",
                           "the real WASP-39b spectrum (0.5–7.8 µm)"))


@app.cell
def _(PARAM_LABELS, mo, np, pl, wasp, wasp_base):
    _regions = [(0.5, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 7.8)]
    _rows = []
    for _lay in ("native", "pairs"):
        _lo, _hi = wasp[f"{_lay}__lo"], wasp[f"{_lay}__hi"]
        _lam, _n = np.sqrt(_lo * _hi), _lo.size
        _ik = int(np.argmin(np.abs(wasp["ks_ig"] - 1.0)))
        for _j, _p in enumerate(PARAM_LABELS):
            _w = np.abs(wasp[f"{_lay}__ig_ig"][_ik, _j, :_n])
            _maps = [wasp[f"{_lay}__ig_ig"][_i, _j, :_n] for _i in range(len(wasp["ks_ig"]))]
            _rows.append({"layout": _lay, "parameter": _p,
                          **{f"{a:g}–{b:g} µm": f"{_w[(_lam >= a) & (_lam < b)].sum() / _w.sum():.0%}" for a, b in _regions},
                          "corr. of the map, k 0.5 / 2 vs 1": f"{np.corrcoef(_maps[0], _maps[1])[0, 1]:.2f} / {np.corrcoef(_maps[2], _maps[1])[0, 1]:.2f}"})
    _out = [mo.md("**Share of |IG| (posterior mean) per wavelength range** at k = 1, and how much the IG map changes with σ:"), pl.DataFrame(_rows)]
    _flag = float(wasp["d_flag"])
    _b = [{"spectra": "WASP-39b " + _lay, "D at the spectrum (k = 1)": f"{wasp[f'{_lay}__ig_D'][1]:.3f}",
           "D0 at the flat baseline (k = 1)": f"{wasp[f'{_lay}__ig_D0'][1]:.3f}"} for _lay in ("native", "pairs")]
    if wasp_base is not None:
        for _s in ("ariel", "A"):
            _b.append({"spectra": f"012 test set {_s}, first 300 (median; flagged)",
                       "D at the spectrum (k = 1)": f"{np.median(wasp_base[f'{_s}__D']):.3f}; {(wasp_base[f'{_s}__D'] > _flag).mean():.0%}",
                       "D0 at the flat baseline (k = 1)": f"{np.median(wasp_base[f'{_s}__D0']):.3f}; {(wasp_base[f'{_s}__D0'] > _flag).mean():.0%}"})
    _out += [mo.md(f"**Is the IG baseline in range?** Member disagreement D (flag > {_flag:.3f}); reference: simulated spectra "
                   "(`runs/2026_12_15_wasp39b_ig/baseline_check.py`):"), pl.DataFrame(_b)]
    mo.vstack(_out)


@app.cell
def _(mo):
    mo.md(r"""
    ### Reading (WASP-39b)

    - **Abundances barely depend on the assumed σ:** log X H2O ≈ −5.4, CO2 ≈ −6.7 … −7.0, CH4 ≈ −6.5 … −6.9, CO ≈ −5.3 (−4.9 at k ≤ 0.35) at every k and in both layouts; mainly the sd changes with σ.
    - **T does depend on σ:** 1200–1800 K over k = 0.25 … 4, ≈ 1400 ± 350 K at k = 1; broad and above T_eq ≈ 1100 K. Expected from section 3: without real error bars T is not pinned down.
    - **In range only near k ≈ 1–2:** D below the flag at k = 1.4–2 (native; k = 1 just at the flag) and 1–2 (pairs); k ≤ 0.71 is flagged (k = 0.25: D ≈ 4.4, members disagree strongly). The **pairs** layout (inside training R) is a little less flagged; the predictions are almost the same.
        - The generator's σ grows to the red (≈ 1000 ppm per bin at 4–5 µm, native). Real JWST error bars there are probably much smaller (to check with the data products) → **k well below 1, where the model is out of range**.
    - **Where the model looks** (stable over k, map correlation ≥ 0.93):
        - **T and CO2: the 4.3 µm bins** (the strong real CO2 feature of WASP-39b) + the optical (< 1 µm).
        - **CO: 4.5–4.8 µm** (generator CO band 4.6 µm; in the real spectrum this range also carries CO2 / SO2 wings).
        - **H2O: mostly < 1 µm** (photometer-like continuum region, as on ariel: section 2) and 1–2 µm; hardly the 2.7 µm band.
        - CH4: 1.6–1.7, 2.2, 3.2 µm; NH3: 2.9–3.05 µm.
    - **Caveat: the flat baseline is out of range everywhere,** also for simulated spectra (ariel: 100 % flagged). IG still adds up exactly (completeness), but "featureless spectrum" is a reference the model never saw: true for every IG map of this notebook.
    - **Next:** before trusting any WASP-39b number: the noise slice (σ independent of the planet), real error bars and bin edges of the observation (Rustamkulov 2023 / Powell 2024 data products).
    """)


if __name__ == "__main__":
    app.run()
