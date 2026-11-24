import marimo

__generated_with = "0.24.2"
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
    from scipy.stats import norm, rankdata

    # run from the repo root regardless of where marimo was started
    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))

    from source_jax.eval.metrics import (
        LABEL_NAMES,
        calibration_curve,
        combine,
        reliability,
        sliced,
        summary,
    )
    from source_jax.eval.report import variant_kwargs

    # all data passed to altair is pre-aggregated; some tables still exceed the default 5000 rows
    _ = alt.data_transformers.disable_max_rows()  # assigned so the cell shows no output
    return (
        LABEL_NAMES,
        Path,
        alt,
        calibration_curve,
        combine,
        json,
        mo,
        norm,
        np,
        pl,
        rankdata,
        reliability,
        sliced,
        summary,
        variant_kwargs,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Slice 002: JAX ensembles compared — accuracy and uncertainties

    This notebook compares all ensembles trained with the new JAX code. It has no selectors: every plot shows
    every run at once (or every run that is not broken, see below), so it can be exported to HTML as is.
    The PyTorch baseline is in `slice_002_repulsive_ensembles.py`; the JAX ensemble with β = 0 reproduces it
    (same RMSE and calibration).

    **Setup in brief.** A CNN reads a 51-bin transmission spectrum (noise-free simulations) and predicts for each of six
    targets (temperature T in K; log₁₀ mixing ratios of H₂O, CO₂, CH₄, CO, NH₃ in dex) a mean $\mu_i$ and a variance
    $\sigma_i^2$. An ensemble of M = 10 such networks $i = 1 \dots M$ is trained **jointly**. The ensemble prediction is
    $\overline{\mu} = M^{-1}\sum_i \mu_i$, with two uncertainty parts (naming of Bahl et al. 2025, 2026):

    - $\sigma^2_{\mathrm{syst}} = M^{-1}\sum_i \sigma_i^2$: what the networks themselves predict (aleatoric);
    - $\sigma^2_{\mathrm{stat}} = \mathrm{Var}_i\,\mu_i$: how much the networks disagree (epistemic);
    - $\sigma^2_{\mathrm{tot}} = \sigma^2_{\mathrm{syst}} + \sigma^2_{\mathrm{stat}}$.

    **What is varied between runs.**

    - **β, the repulsion strength.** An extra loss term pushes the members' predictions apart (function-space kernel
      repulsion, D'Angelo & Fortuin 2021). With the right β the ensemble should behave like samples from the Bayesian
      posterior, so that $\sigma_{\mathrm{stat}}$ becomes a meaningful uncertainty. β = 0 is a plain deep ensemble.
    - **The repulsion space**, i.e. in which quantity the members are pushed apart: `mu` (the predicted means),
      `mu_logs2` (means and log variances), `loglik` (the log-likelihood of the training labels).
    - **+head:** an extra network trained jointly with the ensemble that predicts the uncertainty of $\overline{\mu}$
      directly for each spectrum (the "global $\sigma_{\mathrm{syst}}$ head", Bahl et al. 2026).
    - **The seed.** The random seed; runs that differ only in the seed show the run-to-run scatter.

    All runs: 67,768 training spectra, 123 epochs, best epoch per member chosen on the validation set.
    All numbers are on the **test set** (21,178 spectra) in original units. New runs show up automatically when they
    finish (re-run the notebook).
    """)
    return


@app.cell
def _(
    LABEL_NAMES,
    alt,
    broken_runs,
    calibration_curve,
    combined,
    finished_runs,
    member_nll,
    metrics_long,
    mo,
    np,
    pl,
    preds,
):
    # Summary figure: the two main results of slice 002 in one chart (export via the chart's "..." menu).
    _variants = {"a mean": "standard ensemble (a)", "a+d scaled": "+ validation rescaling (a+d)", "c+d": "+ global σ head (c+d)"}
    _var_colors = alt.Scale(domain=list(_variants.values()), range=["#8a8a8a", "#e08a1e", "#6f42a8"])
    _head_run = next(_r["run"] for _r in finished_runs if _r["beta"] == 0 and _r["head"] and _r["M"] > 1)
    _y = preds[_head_run][1]

    # (A) coverage of central intervals: mean over the six targets, band = range over targets
    _rows = []
    for _v, _name in _variants.items():
        _c = combined[(_head_run, _v)]
        _gam, _emp = calibration_curve(_c["mu"], _c["s2_tot"], _y)
        _rows += [
            {"variant": _name, "nominal": float(_g), "observed": float(_e.mean()), "lo": float(_e.min()), "hi": float(_e.max())}
            for _g, _e in zip(_gam, _emp)
        ]
    _cov = pl.DataFrame(_rows)
    _diag = alt.Chart(pl.DataFrame({"x": [0.0, 1.0]})).mark_line(color="#bbbbbb", strokeDash=[4, 3]).encode(x="x:Q", y="x:Q")
    _cov_base = alt.Chart(_cov).encode(
        x=alt.X("nominal:Q", title="nominal coverage of the ±kσ interval", scale=alt.Scale(domain=[0, 1])),
    )
    _panel_a = alt.layer(
        _diag,
        _cov_base.mark_area(opacity=0.15).encode(y="lo:Q", y2="hi:Q", fill=alt.Fill("variant:N", scale=_var_colors, legend=None)),
        _cov_base.mark_line(strokeWidth=2.5).encode(
            color=alt.Color("variant:N", scale=_var_colors, sort=list(_variants.values()), title=None,
                            legend=alt.Legend(orient="bottom", direction="vertical", symbolStrokeWidth=3)),
            y=alt.Y("observed:Q", title="observed coverage (test set)", scale=alt.Scale(domain=[0, 1])),
            tooltip=["variant", alt.Tooltip("nominal:Q", format=".2f"), alt.Tooltip("observed:Q", format=".3f"),
                     alt.Tooltip("lo:Q", format=".3f", title="min over targets"), alt.Tooltip("hi:Q", format=".3f", title="max over targets")],
        ),
    ).properties(width=300, height=300, title=alt.Title("A. Are the error bars the right size?",
                 subtitle=["on the diagonal = calibrated; above = too wide", "line: mean over 6 targets, band: range"]))

    # (B) per-spectrum calibration: ENCE per target
    _ence = metrics_long.filter(
        pl.col("run") == _head_run, pl.col("metric") == "ence", pl.col("variant").is_in(list(_variants))
    ).with_columns(pl.col("variant").replace(_variants))
    _panel_b = alt.Chart(_ence).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("target:N", sort=LABEL_NAMES, title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("variant:N", sort=list(_variants.values())),
        y=alt.Y("value:Q", title="ENCE (0 = ideal)"),
        color=alt.Color("variant:N", scale=_var_colors, sort=list(_variants.values()), legend=None),
        tooltip=["target", "variant", alt.Tooltip("value:Q", format=".3f", title="ENCE")],
    ).properties(width=330, height=300, title=alt.Title("B. Is σ right for each spectrum?",
                 subtitle=["expected normalized calibration error", "(15 bins sorted by predicted σ)"]))

    # (C) repulsion: change of the members' validation NLL vs β, per repulsion space
    _ens = [_r for _r in finished_runs if _r["M"] > 1 and not _r["head"]]
    _ref = np.mean([np.mean(member_nll[_r["run"]]) for _r in _ens if _r["beta"] == 0])
    _space_names = {"mu": "μ", "mu_logs2": "μ, log σ²", "loglik": "log-likelihood"}
    _spaces = [_s for _s in _space_names if any(_r["space"] == _s for _r in _ens)]
    _rows = []
    for _r in _ens:
        _d = float(np.mean(member_nll[_r["run"]]) - _ref)
        for _s in (_spaces if _r["beta"] == 0 else [_r["space"]]):
            _rows.append({"run": _r["run"], "beta": _r["beta"], "β": _r["beta_label"], "space": _space_names[_s],
                          "seed": _r["seed"], "dnll": _d,
                          "status": "broken (outlier members)" if _r["run"] in broken_runs else "healthy"})
    _rep = pl.DataFrame(_rows)
    _lo, _hi = -0.2, 0.5
    _rep = _rep.with_columns(pl.col("dnll").clip(_lo, _hi).alias("dnll_plot"))
    _beta_sort = [_b for _, _b in sorted({(_r["beta"], _r["beta_label"]) for _r in _ens})]
    _x = alt.X("β:O", sort=_beta_sort, title="repulsion strength β", axis=alt.Axis(labelAngle=0))
    _space_colors = alt.Color("space:N", title="repulsion space",
                              scale=alt.Scale(domain=list(_space_names.values()), range=["#2f6db5", "#e08a1e", "#c0396b"]),
                              legend=alt.Legend(orient="bottom", direction="vertical"))
    _ytitle = ["Δ validation NLL per spectrum vs β = 0 (lower = better)", "mean over members, sum over targets (standardized)"]
    _yc = alt.Y("dnll_plot:Q", title=_ytitle, scale=alt.Scale(domain=[_lo, _hi]))
    _panel_c = alt.layer(
        alt.Chart().mark_rule(color="#bbbbbb", strokeDash=[4, 3]).encode(y=alt.datum(0)),
        alt.Chart(_rep).mark_line(strokeWidth=2).encode(x=_x, y=alt.Y("mean(dnll_plot):Q", title=_ytitle), color=_space_colors),
        alt.Chart(_rep).mark_point(size=80, filled=True, strokeWidth=2).encode(
            x=_x, y=_yc, color=_space_colors,
            shape=alt.Shape("status:N", title=None, scale=alt.Scale(domain=["healthy", "broken (outlier members)"], range=["circle", "cross"]),
                            legend=alt.Legend(orient="bottom", direction="vertical")),
            tooltip=["run", "space", "β", "seed", alt.Tooltip("dnll:Q", format="+.3f", title="Δ val NLL"), "status"],
        ),
        # off-scale points: one note in the empty top-left corner (true values)
        alt.Chart(
            _rep.filter(pl.col("dnll") > _hi).group_by("space", "β").agg(pl.col("dnll").max()).sort("dnll", descending=True)
            .select(pl.concat_str(pl.format("{} (β = {}): +{}", "space", "β", pl.col("dnll").round(1)), separator="").alias("t"))
            .select(pl.concat_str(pl.lit("off scale: "), pl.col("t").str.join("; ")).alias("label"))
        ).mark_text(align="left", baseline="top", fontSize=11, color="#444").encode(
            x=alt.value(6), y=alt.value(6), text="label:N"
        ),
    ).properties(width=330, height=300, title=alt.Title("C. Does repulsion help?",
                 subtitle=["points = runs (loglik β = 1e4: 3 seeds), line = mean", "members' validation NLL; values above +0.5 drawn at the top edge"]))

    summary_chart = alt.hconcat(_panel_a, _panel_b, _panel_c, spacing=40).properties(
        title=alt.Title("Slice 002: uncertainty calibration and repulsive ensembles (M = 10, test set unless noted)", fontSize=15, anchor="start")
    ).resolve_scale(color="independent", shape="independent").resolve_legend(color="independent").configure_view(
        stroke=None
    ).configure_axis(gridColor="#eeeeee")

    _ence_wide = dict(
        _ence.group_by("variant").agg(pl.col("value").min().alias("lo"), pl.col("value").max().alias("hi")).select(
            "variant", pl.concat_list("lo", "hi")
        ).iter_rows()
    )
    _ll = _rep.filter(pl.col("space") == "log-likelihood", pl.col("β") == "1e4")["dnll"]
    mo.vstack(
        [
            mo.md("## Summary figure"),
            summary_chart,
            mo.md(
                f"""
    **A, B** (β = 0 ensemble with global σ head, run `{_head_run}`). The standard deep-ensemble uncertainty
    $\\sigma^2_{{\\mathrm{{tot}}}} = \\overline{{\\sigma_i^2}} + \\mathrm{{Var}}_i\\,\\mu_i$ is 2–3.5× too wide (grey curve far above the
    diagonal). One scale factor per target fitted on the validation set (orange) fixes the average width but not the
    per-spectrum calibration (ENCE {_ence_wide[_variants['a+d scaled']][0]:.2f}–{_ence_wide[_variants['a+d scaled']][1]:.2f}).
    A jointly trained head that predicts σ of the ensemble mean directly, plus the same rescaling (purple), is
    calibrated on average **and** per spectrum (ENCE {_ence_wide[_variants['c+d']][0]:.2f}–{_ence_wide[_variants['c+d']][1]:.2f}).

    **C.** Function-space repulsion between the members: in μ and (μ, log σ²) space it does nothing up to β = 1e3 and
    then breaks (a few members predict absurd values). In log-likelihood space, β = 1e4 lowers the members' validation
    NLL by {-_ll.max():.2f}–{-_ll.min():.2f} in all {_ll.len()} seeds (all other weakly repulsive runs lie within 0.02 of β = 0),
    with small but consistent test gains (RMSE ≈ −1% for H₂O, CH₄, NH₃). The ensemble spread barely changes, so it acts as a
    regularizer rather than adding diversity. Caveat: β = 0 has only one seed so far.
    """
            ),
        ]
    )
    return (summary_chart,)


@app.cell
def _(Path, mo, summary_chart):
    # Write the summary figure to docs/figures/ on every run (PNG at 2x for e-mail/slides, PDF for LaTeX).
    # Needs vl-convert-python in the environment (altair uses it for static export).
    _out = Path("docs/figures")
    _out.mkdir(parents=True, exist_ok=True)
    try:
        summary_chart.save(_out / "slice_002_summary.png", scale_factor=2)
        summary_chart.save(_out / "slice_002_summary.pdf")
        _msg = f"Summary figure written to `{_out}/slice_002_summary.png` and `.pdf`."
    except Exception as _e:  # missing vl-convert must not break the notebook
        _msg = f"**Summary figure not exported** ({type(_e).__name__}: {_e}). Install `vl-convert-python` to enable it."
    mo.md(_msg)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## The network

    Every ensemble member is the same network (`source_jax/models/cnn.py`, a port of the PyTorch
    `CNNTimeSeriesRegressor`). It reads one spectrum and has two branches, whose outputs are **added**:

    - a **convolutional branch**: three 1-D convolution blocks (kernel 7, stride 2, dilation 1/2/4, 64/128/256 channels,
      each followed by batch normalization, SiLU and dropout), then the average and the maximum over the wavelength
      axis, concatenated to 512 numbers;
    - a **dense branch** on the normalized spectrum itself: 51 → 450 (ELU, dropout) → 512.

    The 512-dimensional encoding feeds **six separate heads**, one per target (512 → 300 → 500 → 400 → 2, ELU and
    dropout between the layers). Each head outputs the mean μ and, through a softplus that keeps it positive, the
    variance σ² of its target. Dropout is 0.1 everywhere. 3.58 M parameters per network, 85% of them in the heads.
    """)
    return


@app.cell
def _(mo):
    def _box(x, y, w, h, lines, fill, stroke, bold_first=True, dashed=False):
        _dash = ' stroke-dasharray="6 4"' if dashed else ""
        _out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{_dash}/>']
        _y0 = y + h / 2 - 8 * (len(lines) - 1)
        for _i, _t in enumerate(lines):
            _w = "600" if (_i == 0 and bold_first) else "400"
            _sz = 13 if _i == 0 else 11.5
            _out.append(
                f'<text x="{x + w / 2}" y="{_y0 + 16 * _i + 4}" text-anchor="middle" font-size="{_sz}" font-weight="{_w}">{_t}</text>'
            )
        return "".join(_out)

    def _arrow(x1, y1, x2, y2, dashed=False):
        _dash = ' stroke-dasharray="5 4"' if dashed else ""
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#555" stroke-width="1.4" marker-end="url(#arr)"{_dash}/>'

    def _path(d):
        return f'<path d="{d}" fill="none" stroke="#555" stroke-width="1.4" marker-end="url(#arr)"/>'

    def _svg(w, h, body):
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;'
            f'font-family:Helvetica,Arial,sans-serif">'
            '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            '<path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>' + body + "</svg>"
        )

    def _sub(t):
        """Subscript in SVG text (unicode subscript characters render unreliably in some fonts)."""
        return f'<tspan baseline-shift="sub" font-size="75%">{t}</tspan>'

    _io = ("#f2f2f2", "#888")
    _conv = ("#dbe9f6", "#4c78a8")
    _dense = ("#fde6cf", "#f58518")
    _head = ("#e3f1dc", "#54a24b")
    _comb = ("#efe3f3", "#b279a2")

    # ---------------- one network ----------------
    _b = []
    # input with a small schematic spectrum
    _b.append(_box(10, 165, 120, 90, ["Spectrum", "51 bins", "0.6–7 μm"], *_io))
    _b.append(_box(160, 175, 135, 70, ["Normalize", "(x − mean) / std", "per spectrum"], *_io))
    _b.append(_arrow(130, 210, 158, 210))
    # convolutional branch
    _cx = [340, 500, 660]
    for _i, (_x, _c, _l, _d) in enumerate(zip(_cx, [64, 128, 256], [26, 13, 7], [1, 2, 4])):
        _b.append(_box(_x, 30, 140, 92, [f"Conv block {_i + 1}", f"{_c} channels × {_l}", f"k 7, stride 2, dil {_d}", "BatchNorm · SiLU · Dropout"], *_conv))
    _b.append(_path("M295,200 L318,200 L318,76 L338,76"))
    _b.append(_arrow(480, 76, 498, 76))
    _b.append(_arrow(640, 76, 658, 76))
    _b.append(_box(820, 40, 130, 72, ["Global pooling", "mean ‖ max over λ", "→ 512"], *_conv))
    _b.append(_arrow(800, 76, 818, 76))
    # dense branch
    _b.append(_box(400, 300, 160, 70, ["Dense 51 → 450", "ELU · Dropout"], *_dense))
    _b.append(_box(640, 300, 160, 70, ["Dense 450 → 512", "linear"], *_dense))
    _b.append(_path("M295,220 L318,220 L318,335 L398,335"))
    _b.append(_arrow(560, 335, 638, 335))
    # sum and encoding
    _b.append('<circle cx="1000" cy="210" r="17" fill="white" stroke="#555" stroke-width="1.5"/>')
    _b.append('<text x="1000" y="216" text-anchor="middle" font-size="20">+</text>')
    _b.append(_path("M950,76 L1000,76 L1000,191"))
    _b.append(_path("M800,335 L1000,335 L1000,229"))
    _b.append(_box(1040, 170, 105, 80, ["Encoding", "512"], *_io))
    _b.append(_arrow(1017, 210, 1038, 210))
    # heads
    _targets = ["T", f"H{_sub(2)}O", f"CO{_sub(2)}", f"CH{_sub(4)}", "CO", f"NH{_sub(3)}"]
    for _i, _t in enumerate(_targets):
        _y = 18 + 66 * _i
        _b.append(_box(1205, _y, 210, 54, [f"head {_t}", "512 → 300 → 500 → 400 → 2"], *_head))
        _b.append(_path(f"M1145,210 C1175,210 1175,{_y + 27} 1203,{_y + 27}"))
        _b.append(_arrow(1415, _y + 27, 1440, _y + 27))
        _b.append(f'<text x="1446" y="{_y + 31}" font-size="13">μ, σ²</text>')
    _b.append('<text x="1205" y="425" font-size="11" fill="#555">ELU · Dropout between layers; σ² = softplus(output 2)</text>')
    _b.append('<text x="340" y="160" font-size="12" fill="#4c78a8">convolutional branch (0.29 M parameters)</text>')
    _b.append('<text x="400" y="292" font-size="12" fill="#f58518">dense branch (0.25 M parameters)</text>')
    _b.append('<text x="1205" y="12" font-size="12" fill="#54a24b">six heads (3.03 M parameters)</text>')
    _net = _svg(1510, 435, "".join(_b))

    # ---------------- the ensemble ----------------
    _e = []
    _e.append(_box(10, 125, 120, 70, ["Spectrum"], *_io))
    _members = [("network 1", 20), ("network 2", 85), ("⋮", None), ("network M = 10", 175)]
    for _name, _y in _members:
        if _y is None:
            _e.append('<text x="290" y="160" text-anchor="middle" font-size="18">⋮</text>')
            continue
        _e.append(_box(210, _y, 160, 50, [_name, "same architecture"], *_head))
        _e.append(_path(f"M130,160 C170,160 170,{_y + 25} 208,{_y + 25}"))
        _e.append(_arrow(370, _y + 25, 443, _y + 25))
        _e.append(f'<text x="380" y="{_y + 19}" font-size="12">μ{_sub("i")}, σ{_sub("i")}²</text>')
    _e.append(_box(210, 255, 160, 50, ["global σ head", "same architecture"], "#ffffff", "#b279a2", dashed=True))
    _e.append(_path("M130,170 C170,170 170,280 208,280"))
    _e.append(_arrow(370, 280, 443, 280, dashed=True))
    _e.append(f'<text x="380" y="274" font-size="12">σ{_sub("global")}²</text>')
    _e.append('<rect x="195" y="10" width="190" height="230" rx="10" fill="none" stroke="#999" stroke-dasharray="3 3"/>')
    _e.append(_box(448, 20, 340, 300, [], *_comb))
    _mi, _si = f"μ{_sub('i')}", f"σ{_sub('i')}²"
    _stat, _syst, _tot = f"σ{_sub('stat')}²", f"σ{_sub('syst')}²", f"σ{_sub('tot')}²"
    _txt = [
        ("Combine the members", 600, 13),
        (f"μ{_sub('ens')} = mean of the {_mi}", 400, 12.5),
        (f"{_stat} = variance of the {_mi}  (spread)", 400, 12.5),
        (f"{_syst} =", 400, 12.5),
        (f"  (a) mean of the {_si}", 400, 12),
        (f"  (b) 1 / Σ (1/{_si})  (inverse-variance)", 400, 12),
        (f"  (c) σ{_sub('global')}² from the head", 400, 12),
        ("  (d) × one factor per target,", 400, 12),
        ("       fitted on the validation set", 400, 12),
        (f"{_tot} = {_stat} + {_syst}", 600, 12.5),
    ]
    for _i, (_t, _w, _sz) in enumerate(_txt):
        _e.append(f'<text x="463" y="{50 + 27 * _i}" font-size="{_sz}" font-weight="{_w}" xml:space="preserve">{_t}</text>')
    _e.append(_arrow(788, 170, 828, 170))
    _e.append(_box(833, 130, 200, 80, ["Prediction per target", f"Gaussian N(μ{_sub('ens')}, {_tot})"], *_io))
    _e.append('<text x="200" y="335" font-size="11.5" fill="#555">All networks are trained jointly (same batches). Repulsion (β &gt; 0) adds a term that pushes</text>')
    _e.append('<text x="200" y="351" font-size="11.5" fill="#555">the networks\' predictions apart. The dashed global head exists only in the "+head" runs.</text>')
    _ens = _svg(1045, 360, "".join(_e))

    mo.vstack(
        [
            mo.Html(_net),
            mo.md(r"**The ensemble.** M = 10 copies of this network, with different random initializations, and how their outputs are combined (section 4). $\mu_{\mathrm{ens}}$ is the ensemble mean written $\overline{\mu}$ in the text."),
            mo.Html(_ens),
        ]
    )
    return


@app.cell
def _(Path, json, np):
    # discover all JAX runs (finished: predictions_test.npz exists; still training: only history.jsonl)
    _run_dirs = [Path("runs/2026_11_11_jax_single/out/seed0")] + sorted(
        _d for _d in Path("runs/2026_11_11_jax_ensemble/out").glob("*/") if not _d.name.startswith("_")
    )

    def beta_label(beta):
        if beta == 0:
            return "0"
        _e = np.log10(beta)
        if beta >= 1000 and np.isclose(_e, round(_e)):
            return f"1e{round(_e)}"
        return f"{beta:g}"

    SPACE_ORDER = ["none", "mu", "mu_logs2", "loglik"]

    def describe_run(d):
        _cfg = json.loads((d / "config_resolved.json").read_text())["train"]
        _beta = float(_cfg["beta"])
        _space = _cfg["repulsion_space"] if _beta > 0 else "none"
        _head = bool(_cfg.get("global_sigma", False))
        _m = int(_cfg["n_members"])
        if _m == 1:
            _label = "single network"
        elif _beta == 0:
            _label = "β=0"
        else:
            _label = f"β={beta_label(_beta)} {_space}"
        if _head:
            _label += " +head"
        _label += f" (s{_cfg['seed']})"
        _hist = d / "history.jsonl"
        _epochs_done = len(_hist.read_text().splitlines()) if _hist.exists() else 0
        return {
            "run": _label,
            "dir": d.name,
            "path": str(d),
            "M": _m,
            "beta": _beta,
            "beta_label": beta_label(_beta),
            "space": _space,
            "head": _head,
            "seed": int(_cfg["seed"]),
            "epochs": int(_cfg["epochs"]),
            "epochs_done": _epochs_done,
            "finished": (d / "predictions_test.npz").exists() and (d / "meta.json").exists(),
        }

    all_runs = sorted(
        (describe_run(_d) for _d in _run_dirs if (_d / "config_resolved.json").exists()),
        key=lambda r: (r["M"] > 1, SPACE_ORDER.index(r["space"]), r["beta"], r["head"], r["seed"]),
    )
    finished_runs = [_r for _r in all_runs if _r["finished"]]
    run_order = [_r["run"] for _r in all_runs]
    beta_order = [beta_label(_b) for _b in sorted({_r["beta"] for _r in all_runs})]
    return SPACE_ORDER, all_runs, beta_order, finished_runs, run_order


@app.cell
def _(LABEL_NAMES, alt, run_order):
    # one fixed colour per run in every plot, also when a plot shows only a subset
    run_color = alt.Color("run:N", title="run", scale=alt.Scale(domain=run_order, scheme="tableau20"), sort=run_order)
    family_order = ["none", "mu", "mu_logs2", "loglik", "+head"]
    family_color = alt.Color(
        "family:N",
        title="repulsion space",
        scale=alt.Scale(domain=family_order, range=["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2"]),
    )
    UNITS = {"T": "K"}

    def hrule(y, color="grey"):
        """Horizontal dashed reference line at a constant y (works inside layered/faceted charts)."""
        return alt.Chart().mark_rule(color=color, strokeDash=[4, 3]).encode(y=alt.datum(y))

    PANEL_W = 265  # width of one per-target panel: six panels fill one row of the HTML page

    def target_row(panel, title=None, spacing=4):
        """One row with one panel per target. panel(target, first) builds a panel; first = leftmost (gets the y title)."""
        _row = alt.hconcat(*[panel(_t, _j == 0) for _j, _t in enumerate(LABEL_NAMES)], spacing=spacing)
        return _row.properties(title=title) if title else _row

    def legend_top(chart, columns=5):
        """Legends above the plots (saves the horizontal space a legend on the right would take)."""
        return chart.configure_legend(orient="top", direction="horizontal", columns=columns)

    return (
        PANEL_W,
        UNITS,
        family_color,
        hrule,
        legend_top,
        run_color,
        target_row,
    )


@app.cell
def _(json, np, pl):
    # load predictions; per run: val/test npz (members x spectra x targets x (mu, sigma^2)) and meta.json
    def load_run(path):
        _val = np.load(f"{path}/predictions_val.npz")
        _test = np.load(f"{path}/predictions_test.npz")
        _meta = json.loads(open(f"{path}/meta.json").read())
        return _val, _test, _meta

    def runs_frame(runs):
        return pl.DataFrame(runs).select(
            "run", "dir", "M", "beta", "beta_label", "space", "head", "seed", "epochs", "epochs_done", "finished"
        )

    return load_run, runs_frame


@app.cell
def _(all_runs, mo, pl, runs_frame):
    _df = runs_frame(all_runs).with_columns(
        pl.when(pl.col("finished"))
        .then(pl.lit("finished"))
        .otherwise(pl.format("training: epoch {}/{}", pl.col("epochs_done"), pl.col("epochs")))
        .alias("status")
    )
    mo.vstack(
        [
            mo.md("## The runs\nAll JAX runs found on disk. Runs still training appear only in the training curves (section 11)."),
            _df.select("run", "dir", "M", "beta", "space", "head", "seed", "status"),
        ]
    )
    return


@app.cell
def _(
    LABEL_NAMES,
    combine,
    finished_runs,
    load_run,
    np,
    pl,
    rankdata,
    summary,
    variant_kwargs,
):
    # Evaluate every finished run with every combination variant (test set; variance scales fitted on validation).
    combined = {}  # (run, variant) -> dict(mu, s2_stat, s2_syst, s2_tot), each [N, 6]
    preds = {}  # run -> (test predictions [M, N, 6, 2] float64, labels [N, 6] float64)
    meta = {}
    member_nll = {}  # run -> [M] best validation NLL per member (without the head)
    _rows, _extra = [], []
    for _r in finished_runs:
        _val, _test, meta[_r["run"]] = load_run(_r["path"])
        # best validation NLL of the M members only; runs with a global head store the head as an extra last entry
        member_nll[_r["run"]] = np.asarray(meta[_r["run"]]["best_val_nll"][: _r["M"]], dtype=float)
        _p, _y = _test["predictions"].astype(np.float64), _test["labels"].astype(np.float64)
        preds[_r["run"]] = (_p, _y)
        for _variant, _kw in variant_kwargs(_val, _test):
            combined[(_r["run"], _variant)] = combine(_p, **_kw)
            for _m, _v in summary(_p, _y, **_kw).items():
                _rows += [
                    {"run": _r["run"], "variant": _variant, "metric": _m, "target": _t, "value": float(_x)}
                    for _t, _x in _v.items()
                ]
        _abs = np.abs(_p[..., 0].mean(0) - _y)
        _extra += [
            {"run": _r["run"], "variant": "a mean", "metric": "median_abs_err", "target": _t, "value": float(np.median(_abs[:, _j]))}
            for _j, _t in enumerate(LABEL_NAMES)
        ]
        # member-error correlation (Spearman, robust against the heavy tails): mean over member pairs
        if _p.shape[0] > 1:
            _err = _p[..., 0] - _y[None]
            _iu = np.triu_indices(_p.shape[0], 1)
            for _j, _t in enumerate(LABEL_NAMES):
                _rho = np.corrcoef(rankdata(_err[:, :, _j], axis=1))[_iu].mean()
                _extra.append({"run": _r["run"], "variant": "members", "metric": "err_corr", "target": _t, "value": float(_rho)})

    metrics_long = pl.DataFrame(_rows + _extra)
    return combined, member_nll, meta, metrics_long, preds


@app.cell
def _(LABEL_NAMES, finished_runs, metrics_long, np, pl, preds):
    # Reference = beta = 0 ensembles without head (median over seeds); "healthy" = RMSE within 1.5x of it on all targets.
    _ref_runs = [_r["run"] for _r in finished_runs if _r["beta"] == 0 and _r["M"] > 1 and not _r["head"]]
    ref_rmse = (
        metrics_long.filter(
            pl.col("run").is_in(_ref_runs), pl.col("variant") == "a mean", pl.col("metric") == "rmse"
        )
        .group_by("target")
        .agg(pl.col("value").median())
    )
    _ref = dict(ref_rmse.iter_rows())
    _ref_vec = np.array([_ref[_t] for _t in LABEL_NAMES])

    # catastrophic member errors: |mu_i - y| > 10 x reference RMSE of the target
    _rows = []
    for _run, (_p, _y) in preds.items():
        _bad = np.abs(_p[..., 0] - _y[None]) > 10 * _ref_vec
        for _i in range(_p.shape[0]):
            for _j, _t in enumerate(LABEL_NAMES):
                _rows.append({"run": _run, "member": _i, "target": _t, "outlier_frac": float(_bad[_i, :, _j].mean())})
    member_outliers = pl.DataFrame(_rows)

    _rmse = metrics_long.filter(pl.col("variant") == "a mean", pl.col("metric") == "rmse")
    healthy_runs = [
        _r["run"]
        for _r in finished_runs
        if all(
            _v < 1.5 * _ref[_t]
            for _t, _v in _rmse.filter(pl.col("run") == _r["run"]).select("target", "value").iter_rows()
        )
    ]
    broken_runs = [_r["run"] for _r in finished_runs if _r["run"] not in healthy_runs]
    return broken_runs, healthy_runs, member_outliers, ref_rmse


@app.cell
def _(alt, finished_runs, healthy_runs):
    # Key runs for the crowded per-spectrum plots: beta = 0 (with and without head) and, per repulsion space,
    # the strongest repulsion that is still healthy (all seeds). The other healthy runs overlap with beta = 0.
    _ens = [_r for _r in finished_runs if _r["M"] > 1 and _r["run"] in healthy_runs]
    _keep = {_r["run"] for _r in _ens if _r["beta"] == 0}
    for _s in {_r["space"] for _r in _ens if _r["beta"] > 0}:
        _bmax = max(_r["beta"] for _r in _ens if _r["space"] == _s)
        _keep |= {_r["run"] for _r in _ens if _r["space"] == _s and _r["beta"] == _bmax}
    key_runs = [_r["run"] for _r in _ens if _r["run"] in _keep]
    key_color = alt.Color("run:N", title="run", scale=alt.Scale(domain=key_runs, scheme="category10"), sort=key_runs)
    return key_color, key_runs


@app.cell
def _(broken_runs, key_runs, mo, ref_rmse):
    _ref = ", ".join(
        f"{_t} {_v:.3g}" for _t, _v in ref_rmse.sort("target").iter_rows()
    )
    mo.md(f"""
    **Broken runs.** A run counts as *broken* if its ensemble RMSE on any target is more than 1.5 times that of the
    β = 0 ensemble (reference RMSE: {_ref}). In these runs single members send a few percent of the spectra to absurd
    values (e.g. T ≈ 10⁶ K), which makes RMSE, σ_stat and the pulls meaningless. They are included in the overview
    plots (sections 1–3, log scales) but left out of the detailed plots so that those stay readable.
    Currently broken: **{", ".join(broken_runs) if broken_runs else "none"}**.

    **Key runs.** Most healthy runs give practically the same predictions as β = 0, so their curves lie on top of each
    other. The per-spectrum plots (sections 6–10) therefore show only the *key runs*: β = 0, β = 0 with head, and for
    each repulsion space the strongest repulsion that is still healthy. Currently: **{", ".join(key_runs)}**.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## At a glance

    One row per finished run. Accuracy is the RMSE of $\overline{\mu}$ (simple mean over members); the calibration columns use the best
    available combination of the members (section 4: `c+d` for runs with a head, `a+d scaled` otherwise) and are averaged over the six targets.

    | column | meaning | ideal |
    |---|---|---|
    | `member val NLL` | validation loss of the members (standardized units, mean over members) | low |
    | `RMSE …` | test RMSE of $\overline{\mu}$ (K for T, dex otherwise) | low |
    | `outlier %` | percentage of (member, spectrum) pairs with an error > 10× the reference RMSE, max over targets | 0 (β = 0: ~0.1) |
    | `σ_stat/σ_syst` | ensemble spread relative to the predicted σ, mean over targets | – |
    | `stat pull std` | does the spread explain a single member's error? mean over targets | 1 |
    | `cov68`, `ENCE`, `NLL` | coverage of the ±1σ interval, per-spectrum calibration error, Gaussian NLL (sum over targets) | 0.683, 0, low |
    """)
    return


@app.cell
def _(
    LABEL_NAMES,
    finished_runs,
    member_nll,
    member_outliers,
    metrics_long,
    np,
    pl,
):
    def _best_variant(run):
        _has_head = metrics_long.filter(pl.col("run") == run, pl.col("variant") == "c+d").height > 0
        return "c+d" if _has_head else "a+d scaled"

    def _vals(run, variant, metric):
        _d = metrics_long.filter(pl.col("run") == run, pl.col("variant") == variant, pl.col("metric") == metric)
        return dict(_d.select("target", "value").iter_rows())

    _rows = []
    for _r in finished_runs:
        _run = _r["run"]
        _bv = _best_variant(_run)
        _rmse = _vals(_run, "a mean", "rmse")
        _row = {"run": _run, "member val NLL": float(np.mean(member_nll[_run]))}
        for _t in LABEL_NAMES:
            _row[f"RMSE {_t}"] = _rmse[_t]
        _row["outlier %"] = 100 * member_outliers.filter(pl.col("run") == _run).group_by("target").agg(
            pl.col("outlier_frac").mean()
        )["outlier_frac"].max()
        if _r["M"] > 1:
            _row["σ_stat/σ_syst"] = float(np.mean(list(_vals(_run, "a mean", "sig_stat/sig_syst").values())))
            _row["stat pull std"] = float(np.mean(list(_vals(_run, "a mean", "pull_stat_std").values())))
        _row["calibration variant"] = _bv
        _row["cov68"] = float(np.mean(list(_vals(_run, _bv, "cov0.683").values())))
        _row["ENCE"] = float(np.mean(list(_vals(_run, _bv, "ence").values())))
        _row["NLL"] = float(np.sum(list(_vals(_run, _bv, "nll").values())))
        _rows.append(_row)
    glance = pl.DataFrame(_rows)
    glance.with_columns(
        pl.col(pl.Float64).exclude("RMSE T").round_sig_figs(3), pl.col("RMSE T").round(2)
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. The β scan: what does repulsion change?

    Each column is one target, each row one quantity, the x-axis the repulsion strength β (β = 0: no repulsion).
    Colour = repulsion space; the β = 0 runs are the common starting point of all lines. Points are single runs
    (several points at the same β and colour = several seeds); the line connects the means.

    1. **RMSE relative to β = 0** (log scale): accuracy. 1 = unchanged.
    2. **Median absolute error relative to β = 0**: accuracy on the bulk of the spectra, insensitive to a few outliers.
    3. **Outlier members %**: percentage of (member, spectrum) pairs with an error larger than 10× the reference RMSE.
       This is the failure mode at large β (symlog scale).
    4. **σ_stat / σ_syst**: how large the ensemble spread is compared with the networks' own σ. Repulsion should raise it.
    5. **Stat pull width** $\mathrm{std}\big[(\mu_i - y)/\sigma_{\mathrm{stat}}\big]$ (Bahl et al. 2025, Eq. 36): is a single member's
       error consistent with the spread of the ensemble? Ideal 1 (grey line); the members of a posterior sample would give 1.
    6. **Member error correlation**: mean Spearman correlation of the errors $\mu_i - y$ between pairs of members.
       1 = all members make the same error, so averaging does not help. Repulsion should lower it.
    7. **NLL (a+d) − NLL(β = 0)**: Gaussian NLL of the truth after the validation-fitted rescaling (section 4), relative to
       β = 0. Negative = better.
    """)
    return


@app.cell
def _(
    PANEL_W,
    SPACE_ORDER,
    alt,
    beta_order,
    family_color,
    finished_runs,
    hrule,
    legend_top,
    member_outliers,
    metrics_long,
    pl,
    ref_rmse,
    target_row,
):
    _ens = [_r for _r in finished_runs if _r["M"] > 1]
    _info = pl.DataFrame(_ens).select("run", "beta", "beta_label", "space", "head", "seed")
    _ref = ref_rmse.rename({"value": "ref"})

    def _metric(variant, metric):
        return metrics_long.filter(pl.col("variant") == variant, pl.col("metric") == metric).select(
            "run", "target", "value"
        )

    _nll = _metric("a+d scaled", "nll").join(_info, on="run")
    _nll0 = (
        _nll.filter(pl.col("beta") == 0, ~pl.col("head")).group_by("target").agg(pl.col("value").mean().alias("v0"))
    )
    _med = _metric("a mean", "median_abs_err").join(_info, on="run")
    _med0 = _med.filter(pl.col("beta") == 0, ~pl.col("head")).group_by("target").agg(pl.col("value").mean().alias("m0"))
    _quantities = {
        "RMSE / RMSE(β=0)": _metric("a mean", "rmse").join(_ref, on="target").with_columns(pl.col("value") / pl.col("ref")).drop("ref"),
        "median |error| / median |error|(β=0)": _metric("a mean", "median_abs_err").join(_med0, on="target").with_columns(pl.col("value") / pl.col("m0")).drop("m0"),
        "outlier members %": member_outliers.group_by("run", "target").agg((100 * pl.col("outlier_frac").mean()).alias("value")),
        "σ_stat / σ_syst": _metric("a mean", "sig_stat/sig_syst"),
        "stat pull width": _metric("a mean", "pull_stat_std"),
        "member error correlation": _metric("members", "err_corr"),
        "NLL(a+d) − NLL(β=0)": _nll.join(_nll0, on="target").with_columns(pl.col("value") - pl.col("v0")).select("run", "target", "value"),
    }
    _scales = {
        "RMSE / RMSE(β=0)": alt.Scale(type="log"),
        "median |error| / median |error|(β=0)": alt.Scale(zero=False),
        "outlier members %": alt.Scale(type="symlog", constant=0.1),
        "σ_stat / σ_syst": alt.Scale(type="log"),
        "stat pull width": alt.Scale(type="log"),
        "member error correlation": alt.Scale(zero=False),
        "NLL(a+d) − NLL(β=0)": alt.Scale(type="symlog", constant=0.05),
    }
    _ideal = {"RMSE / RMSE(β=0)": 1.0, "median |error| / median |error|(β=0)": 1.0, "stat pull width": 1.0, "NLL(a+d) − NLL(β=0)": 0.0}

    # β = 0 runs without head start every repulsion line; head runs form their own family
    _spaces = [_s for _s in SPACE_ORDER[1:] if any(_r["space"] == _s for _r in _ens)] or ["none"]

    def _with_family(df):
        df = df.join(_info, on="run")
        _base = df.filter(pl.col("beta") == 0, ~pl.col("head"))
        _parts = [_base.with_columns(pl.lit(_s).alias("family")) for _s in _spaces]
        _parts.append(df.filter(pl.col("beta") > 0, ~pl.col("head")).with_columns(pl.col("space").alias("family")))
        _parts.append(df.filter(pl.col("head")).with_columns(pl.lit("+head").alias("family")))
        return pl.concat(_parts)

    _x = alt.X("beta_label:O", title="β", sort=beta_order)

    def _panel(q, d, target, top):
        # the row title names the quantity, so no y-axis titles; target names only above the first row
        _d = d.filter(pl.col("target") == target)
        _layers = [
            alt.Chart().mark_line(opacity=0.7).encode(x=_x, y=alt.Y("mean(value):Q", title=None), color=family_color),
            alt.Chart()
            .mark_point(filled=True, size=50)
            .encode(
                x=_x,
                y=alt.Y("value:Q", title=None, scale=_scales[q]),
                color=family_color,
                tooltip=["run", "target", alt.Tooltip("value:Q", format=".4g")],
            ),
        ]
        if q in _ideal:
            _layers.insert(0, hrule(_ideal[q]))
        return alt.layer(*_layers, data=_d).properties(width=PANEL_W, height=150, title=target if top else "")

    _rows = []
    for _i, (_q, _df) in enumerate(_quantities.items()):
        _d = _with_family(_df)
        _rows.append(target_row(lambda t, first, q=_q, d=_d, top=(_i == 0): _panel(q, d, t, top), title=_q))
    legend_top(alt.vconcat(*_rows, spacing=14))
    return


@app.cell
def _(mo):
    mo.md(r"""
    **How to read it.** If repulsion works as intended, σ_stat/σ_syst goes up, the stat pull width moves towards 1 and the
    member error correlation goes down, **without** the RMSE or the outlier fraction going up. A rise in σ_stat that
    comes together with outlier members (mu and mu_logs2 at β ≥ 1e4) is not a useful spread: a few members predict
    absurd values for a few percent of the spectra while agreeing everywhere else.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Members: who is responsible for the outliers?

    Left: validation NLL of each member (the training loss; lower is better). Right: percentage of test spectra for which
    the member's error is more than 10× the reference RMSE (maximum over the six targets). Each dot is one member.
    In healthy runs all members look alike; in the broken runs a few members fail on a few percent of the spectra.
    """)
    return


@app.cell
def _(alt, member_nll, member_outliers, meta, pl, run_color, run_order):
    _nll = pl.DataFrame(
        [
            {"run": _run, "member": _i, "val_nll": float(_v)}
            for _run, _m in member_nll.items()
            for _i, _v in enumerate(_m)
        ]
    )
    _out = member_outliers.group_by("run", "member").agg((100 * pl.col("outlier_frac").max()).alias("outlier_pct"))
    _df = _nll.join(_out, on=["run", "member"])
    _sort = [_r for _r in run_order if _r in meta]
    _y = alt.Y("run:N", sort=_sort, title=None)
    _base = alt.Chart(_df).encode(y=_y, color=run_color.legend(None), tooltip=["run", "member", alt.Tooltip("val_nll:Q", format=".3f"), alt.Tooltip("outlier_pct:Q", format=".3f")])
    alt.hconcat(
        _base.mark_tick(thickness=2, size=14).encode(
            x=alt.X("val_nll:Q", title="member validation NLL (standardized units)", scale=alt.Scale(zero=False))
        ).properties(width=380, height=22 * len(_sort)),
        _base.mark_tick(thickness=2, size=14).encode(
            x=alt.X("outlier_pct:Q", title="spectra with error > 10× ref. RMSE [%]", scale=alt.Scale(type="symlog", constant=0.1))
        ).properties(width=380, height=22 * len(_sort)),
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Accuracy per target (healthy runs)

    Change of the error of $\overline{\mu}$ relative to the β = 0 ensemble, in percent (negative = more accurate), for the
    RMSE and for the median absolute error (robust against outliers). The tooltip gives the absolute values.
    The median error is 20–30 times smaller than the RMSE (T: ≈ 2.4 K vs 69 K): the error distribution has a narrow core
    and heavy tails, i.e. most spectra are retrieved very precisely and a few are badly off. Differences of about ±1%
    are within the run-to-run scatter we expect (to be measured with more seeds).
    """)
    return


@app.cell
def _(
    LABEL_NAMES,
    PANEL_W,
    alt,
    finished_runs,
    healthy_runs,
    metrics_long,
    pl,
    run_color,
    run_order,
):
    _ref_runs = [_r["run"] for _r in finished_runs if _r["beta"] == 0 and _r["M"] > 1 and not _r["head"]]
    _names = {"rmse": "RMSE", "median_abs_err": "median |error|"}
    _df = metrics_long.filter(
        pl.col("variant") == "a mean", pl.col("metric").is_in(list(_names)), pl.col("run").is_in(healthy_runs)
    ).select("run", "metric", "target", "value")
    _ref = _df.filter(pl.col("run").is_in(_ref_runs)).group_by("metric", "target").agg(pl.col("value").mean().alias("ref"))
    _df = _df.join(_ref, on=["metric", "target"]).with_columns(
        (100 * (pl.col("value") / pl.col("ref") - 1)).alias("change %"),
        pl.col("metric").replace(_names),
    )
    _sort = [_r for _r in run_order if _r in healthy_runs]
    alt.Chart(_df).mark_bar().encode(
        y=alt.Y("run:N", sort=_sort, title=None),
        x=alt.X("change %:Q", title="change vs β=0 [%]"),
        color=run_color.legend(None),
        tooltip=["run", "metric", "target", alt.Tooltip("value:Q", format=".4g", title="value (K / dex)"), alt.Tooltip("change %:Q", format="+.2f")],
    ).properties(width=PANEL_W - 20, height=18 * len(_sort)).facet(
        column=alt.Column("target:N", sort=LABEL_NAMES, title=None),
        row=alt.Row("metric:N", title=None, sort=["RMSE", "median |error|"]),
        spacing={"column": 4, "row": 14},
    ).properties(title="Accuracy of the ensemble mean relative to β = 0")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Calibration of the combined prediction: all runs × combination variants

    There are several ways to turn the M members into one Gaussian $\mathcal{N}(\overline{\mu}, \sigma^2_{\mathrm{tot}})$ (Bahl et al. 2026):

    - **a mean**: $\sigma^2_{\mathrm{syst}} = M^{-1}\sum_i\sigma_i^2$ (the standard deep-ensemble recipe);
    - **b ivw**: inverse-variance weighting, $\sigma^2_{\mathrm{syst}} = 1/\sum_i\sigma_i^{-2} \approx \sigma^2/M$; correct only if the members' errors are independent;
    - **a+d scaled**: (a) with one factor per target that rescales $\sigma^2_{\mathrm{tot}}$, fitted on the **validation** set;
    - **c global head**, **c+d**: $\sigma_{\mathrm{syst}}$ from the extra head network, without / with the validation rescaling (only runs with "+head").

    Each heatmap: rows = runs, columns = targets, one panel per variant. The colour shows the distance from the ideal
    value (white = ideal, dark = far off); the number is the value itself.

    - **pull width** $\mathrm{std}[(\overline{\mu}-y)/\sigma_{\mathrm{tot}}]$: ideal 1; below 1 = error bars too wide, above 1 = too narrow;
    - **68% coverage**: fraction of test spectra with the truth inside $\overline{\mu} \pm \sigma_{\mathrm{tot}}$; ideal 0.683;
    - **ENCE** (expected normalized calibration error, section 7): is σ right *for each spectrum*? ideal 0;
    - **NLL**: Gaussian negative log-likelihood of the truth; rewards calibration and sharp error bars at once. Shown as the
      difference to the best entry of the same target (0 = best).

    **What to look for.** Compare the *columns* (variants) first, then the rows (runs) within a column.
    Currently: (a) is far off for every run (pull width 0.3–0.5, coverage 0.93–1.00); (b) is close for T, CO₂ and CH₄
    but over-confident for H₂O, CO and NH₃ (pull width 1.3–1.5); (a+d) has the right width (≈ 1) but 68% coverage 0.71–0.79,
    the signature of heavy tails; (c+d) is close to ideal everywhere and has the best ENCE and NLL. Within a column, the
    rows are nearly identical except β = 1e5 loglik: better ENCE for H₂O, CO and NH₃, worse for T, and worse NLL.
    """)
    return


@app.cell
def _(LABEL_NAMES, alt, healthy_runs, metrics_long, np, pl, run_order):
    _variants = ["a mean", "b ivw", "a+d scaled", "c global head", "c+d"]
    _specs = {
        "pull_tot_std": ("pull width (ideal 1)", lambda v: np.abs(np.log2(v)), ".2f"),
        "cov0.683": ("68% coverage (ideal 0.683)", lambda v: np.abs(v - 0.683), ".2f"),
        "ence": ("ENCE (ideal 0)", lambda v: v, ".2f"),
        "nll": ("NLL − best NLL of the target (0 = best)", None, ".2f"),
    }
    _sort = [_r for _r in run_order if _r in healthy_runs]
    _charts = []
    for _m, (_title, _dist, _fmt) in _specs.items():
        _d = metrics_long.filter(
            pl.col("metric") == _m, pl.col("run").is_in(healthy_runs), pl.col("variant").is_in(_variants)
        )
        if _m == "nll":
            _d = _d.with_columns((pl.col("value") - pl.col("value").min().over("target")).alias("value"))
            _d = _d.with_columns(pl.col("value").alias("dist"))
        else:
            _d = _d.with_columns(pl.Series("dist", _dist(_d["value"].to_numpy())))
        _base = alt.Chart().encode(
            x=alt.X("target:N", sort=LABEL_NAMES, title=None, axis=alt.Axis(orient="top", labelAngle=0)),
            y=alt.Y("run:N", sort=_sort, title=None),
        )
        _heat = alt.layer(
            _base.mark_rect().encode(
                color=alt.Color("dist:Q", scale=alt.Scale(domainMin=0, range=["#ffffff", "#c0392b"], interpolate="rgb"), legend=None),
                tooltip=["run", "variant", "target", alt.Tooltip("value:Q", format=".4g")],
            ),
            _base.mark_text(fontSize=10).encode(
                text=alt.Text("value:Q", format=_fmt),
                color=alt.condition(f"datum.dist > {float(np.quantile(_d['dist'], 0.75))}", alt.value("white"), alt.value("black")),
            ),
            data=_d,
        ).properties(width=6 * 38, height=20 * len(_sort))
        _charts.append(
            _heat.facet(column=alt.Column("variant:N", sort=_variants, title=None)).properties(title=_title)
        )
    alt.vconcat(*_charts).resolve_scale(color="independent")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Why are the error bars too wide? Members vs ensemble

    The standard recipe (a) gives error bars 2–3.5 times too wide. A natural explanation would be that averaging
    M members cancels part of their errors (error of $\overline{\mu}$ ≈ $\sigma/\sqrt{M}$ for independent errors) while
    averaging their $\sigma^2$ does not. This plot tests that explanation:

    - **ensemble gain** = RMSE($\overline{\mu}$) / mean RMSE of a single member. For M = 10 members with independent errors this
      would be $1/\sqrt{10} \approx 0.32$ (lower grey line); for identical members 1 (upper grey line).
    - **member pull width** = $\mathrm{std}[(\mu_i - y)/\sigma_i]$: is each member's own σ right for its own error? Ideal 1.
    - **ensemble pull width (a)** = $\mathrm{std}[(\overline{\mu} - y)/\sigma_{\mathrm{tot}}]$ for comparison.

    **Result:** the ensemble gain is ≈ 0.99, i.e. averaging barely helps (consistent with the member error correlation
    of 0.8–0.9 in section 1), and each member's own σ is already 2–3.5 times too large (member pull width 0.3–0.5).
    The over-wide error bars are therefore **not** caused by averaging: every single network over-estimates its own
    error. A likely cause (to be tested) is dropout: the networks learn $\sigma$ from training residuals with dropout
    switched on, which are larger than the residuals at evaluation, with dropout off.
    That inverse-variance weighting (b) roughly calibrates T is then a coincidence: its factor ≈ 1/M happens to be
    close to the over-estimate.
    """)
    return


@app.cell
def _(LABEL_NAMES, alt, healthy_runs, hrule, metrics_long, pl, run_color):
    _ens = metrics_long.filter(pl.col("run").is_in(healthy_runs), pl.col("variant") == "a mean")
    _wide = _ens.filter(pl.col("metric").is_in(["rmse", "member_rmse_mean", "pull_member_std", "pull_tot_std"])).pivot(
        on="metric", index=["run", "target"], values="value"
    ).filter(pl.col("member_rmse_mean").is_not_null(), ~pl.col("run").str.starts_with("single"))
    _wide = _wide.with_columns((pl.col("rmse") / pl.col("member_rmse_mean")).alias("ensemble gain"))
    _long = _wide.unpivot(
        index=["run", "target"],
        on=["ensemble gain", "pull_member_std", "pull_tot_std"],
        variable_name="quantity",
    ).with_columns(
        pl.col("quantity").replace({"pull_member_std": "member pull width", "pull_tot_std": "ensemble pull width (a)"})
    )
    _x = alt.X("target:N", sort=LABEL_NAMES, title=None)
    _pts = alt.Chart().mark_point(filled=True, size=55, opacity=0.8).encode(
        x=_x,
        xOffset=alt.XOffset("run:N"),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1.1])),
        color=run_color,
        tooltip=["run", "target", "quantity", alt.Tooltip("value:Q", format=".3f")],
    )
    _gain = alt.layer(hrule(1.0), hrule(10**-0.5), _pts, data=_long.filter(pl.col("quantity") == "ensemble gain")).properties(
        width=330, height=220, title="ensemble gain: RMSE(ensemble) / RMSE(member)"
    )
    _pull = alt.layer(
        hrule(1.0), _pts, data=_long.filter(pl.col("quantity") != "ensemble gain")
    ).properties(width=330, height=220).facet(
        column=alt.Column("quantity:N", title=None, sort=["member pull width", "ensemble pull width (a)"])
    ).properties(title="pull widths (ideal 1)")
    alt.hconcat(_gain, _pull)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Pull distributions compared with a Gaussian

    A **pull** is the error in units of the predicted uncertainty, e.g. $(\overline{\mu} - y)/\sigma$. If σ is right, the pulls of
    all test spectra follow a standard normal distribution (grey dashed curve): width 1, 68% within ±1.
    A histogram **narrower and taller** than the grey curve means σ is **too large**; **wider and flatter** means σ is
    **too small**; a shifted peak means a bias. The x-axis is ±3 for rows 1, 2, 4 (zoomed, because these pulls are
    very narrow) and ±6 for the others; pulls beyond the axis range are put into the outermost bins.

    One row per kind of pull (all key runs overlaid, one column per target):

    1. **member, own σ**: $(\mu_i - y)/\sigma_i$ for every member $i$: is a single network's σ right for its own error?
    2. **syst**: $(\overline{\mu} - y)/\sigma_{\mathrm{syst}}$: does the networks' σ explain the error of the average? (Bahl et al. 2025, Eq. 33)
    3. **stat, per member**: $(\mu_i - y)/\sigma_{\mathrm{stat}}$: does the ensemble spread explain a single member's error?
       This is the test of whether the members behave like samples from a posterior (Eq. 36).
    4. **total (a mean)**: $(\overline{\mu} - y)/\sigma_{\mathrm{tot}}$ with the standard combination, the uncertainty we would quote so far.
    5. **total (a+d scaled)**: the same after the validation-fitted rescaling.
    6. **total (c+d)**: with the global head (only runs with a head).

    **What to look for.** Rows 1, 2 and 4 are much narrower than the grey curve for all runs: σ is 2–3.5× too large already
    for the single networks (section 5). Row 3 is much wider: the members agree with each other far more than with the
    truth, so σ_stat is too small; a working repulsion would bring this row closer to the grey curve (only β = 1e5 loglik
    moves noticeably). Row 5 has the right overall width, but the peak is higher and the tails heavier than Gaussian
    (more mass near 0 and beyond ±2): a narrow core with heavy tails, see also section 8. Row 6 (the head) is the
    closest to the grey curve.
    """)
    return


@app.cell
def _(
    LABEL_NAMES,
    PANEL_W,
    alt,
    combined,
    key_color,
    key_runs,
    legend_top,
    norm,
    np,
    pl,
    preds,
    target_row,
):
    _gauss_x = np.linspace(-6, 6, 241)
    _kinds = [
        "1. member, own σ",
        "2. syst (a)",
        "3. stat, per member",
        "4. total (a mean)",
        "5. total (a+d scaled)",
        "6. total (c+d)",
    ]
    # x-range per row: the far too narrow pulls (rows 1, 2, 4) get a zoomed axis with finer bins
    _xmax = {_k: (3.0 if _k[0] in "124" else 6.0) for _k in _kinds}
    _rows = []
    for _run in key_runs:
        _p, _y = preds[_run]
        _mus = _p[..., 0]
        _ca = combined[(_run, "a mean")]
        _sig_stat = np.sqrt(_mus.var(0, ddof=1))
        _pulls = {
            _kinds[0]: (_mus - _y[None]) / np.sqrt(_p[..., 1]),
            _kinds[1]: (_ca["mu"] - _y) / np.sqrt(_ca["s2_syst"]),
            _kinds[2]: (_mus - _y[None]) / _sig_stat[None],
            _kinds[3]: (_ca["mu"] - _y) / np.sqrt(_ca["s2_tot"]),
        }
        for _k, _v in [(_kinds[4], "a+d scaled"), (_kinds[5], "c+d")]:
            if (_run, _v) in combined:
                _c = combined[(_run, _v)]
                _pulls[_k] = (_c["mu"] - _y) / np.sqrt(_c["s2_tot"])
        for _k, _v in _pulls.items():
            _v = _v.reshape(-1, len(LABEL_NAMES))  # members x spectra flattened for the per-member pulls
            for _j, _t in enumerate(LABEL_NAMES):
                _m = _xmax[_k]
                _bins = np.linspace(-_m, _m, 61)
                _centres = 0.5 * (_bins[1:] + _bins[:-1])
                _h, _ = np.histogram(np.clip(_v[:, _j], -0.999 * _m, 0.999 * _m), bins=_bins, density=True)
                _rows += [
                    {"run": _run, "kind": _k, "target": _t, "x": float(_x), "density": float(_d), "std": float(_v[:, _j].std())}
                    for _x, _d in zip(_centres, _h)
                ]
    _df = pl.DataFrame(_rows)
    _gauss = (
        alt.Chart(pl.DataFrame({"x": _gauss_x, "density": norm.pdf(_gauss_x)}))
        .mark_line(color="grey", strokeDash=[4, 3], strokeWidth=2)
        .encode(x="x:Q", y="density:Q")
    )
    _hist = alt.Chart(_df).mark_line(interpolate="step", strokeWidth=1.6).encode(
        x=alt.X("x:Q", title="pull"),
        y=alt.Y("density:Q", title="density"),
        color=key_color,
        tooltip=["run", "kind", "target", alt.Tooltip("x:Q", format=".1f"), alt.Tooltip("density:Q", format=".3f"), alt.Tooltip("std:Q", format=".2f", title="pull std")],
    )
    def _panel(kind, target, first, top):
        # y-axis title only on the leftmost panel of each row (shared by the Gaussian and the histogram layer)
        _y = alt.Y("density:Q", title="density" if first else None)
        _x = alt.X("x:Q", title="pull", scale=alt.Scale(domain=[-_xmax[kind], _xmax[kind]], nice=False))
        return alt.layer(
            _gauss.encode(x=_x, y=_y).transform_filter(f"abs(datum.x) <= {_xmax[kind]}"),
            _hist.encode(x=_x, y=_y).transform_filter((alt.datum.kind == kind) & (alt.datum.target == target)),
        ).properties(width=PANEL_W, height=170, title=target if top else "")

    _kinds_present = [_k for _k in _kinds if _df.filter(pl.col("kind") == _k).height > 0]
    _rows_charts = [
        target_row(lambda t, first, k=_k, top=(_i == 0): _panel(k, t, first, top), title=_k)
        for _i, _k in enumerate(_kinds_present)
    ]
    legend_top(alt.vconcat(*_rows_charts, spacing=14))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. Is σ right for each spectrum? Reliability diagrams

    The pulls and coverages check whether σ is right **on average**. The reliability diagram (Levi et al. 2019) checks
    whether the model knows **which** spectra are hard: sort the test spectra by predicted $\sigma_{\mathrm{tot}}$, split them
    into 15 equal-size bins and plot, per bin, the predicted σ (x) against the actual RMSE of $\overline{\mu}$ (y).
    Calibrated = on the grey diagonal in every bin. Below the diagonal: σ too large; above: too small.

    Solid: variant (a+d scaled); dashed: (c+d) for runs with a head. Key runs only.
    The ENCE (tooltip) is the mean over bins of |predicted − actual| / predicted.

    **What to look for.** The *slope*. A curve **steeper** than the diagonal means the model ranks the spectra correctly
    but not strongly enough: easy spectra (left) get too large a σ (below the diagonal), hard spectra (right) too small a σ
    (above). This is the case for (a+d) on all abundances, e.g. NH₃: the easiest bin has an actual error about 3× smaller
    than predicted. The head (c+d, dashed) follows the diagonal much more closely, i.e. it learned which spectra are hard.
    Repulsion (β = 1e5 loglik) does not change the slope.
    """)
    return


@app.cell
def _(
    LABEL_NAMES,
    PANEL_W,
    UNITS,
    alt,
    combined,
    key_color,
    key_runs,
    legend_top,
    pl,
    preds,
    reliability,
    target_row,
):
    _rows = []
    for (_run, _variant), _c in combined.items():
        if _run not in key_runs or _variant not in ("a+d scaled", "c+d"):
            continue
        _y = preds[_run][1]
        for _j, _t in enumerate(LABEL_NAMES):
            _r = reliability(_c["mu"][:, _j], _c["s2_tot"][:, _j], _y[:, _j], n_bins=15)
            _rows += [
                {"run": _run, "variant": _variant, "target": f"{_t} [{UNITS.get(_t, 'dex')}]", "predicted": float(_a), "actual": float(_b), "ence": _r["ence"]}
                for _a, _b in zip(_r["rmv"], _r["rmse"])
            ]
    _df = pl.DataFrame(_rows)
    _diag = _df.group_by("target").agg(
        pl.min_horizontal(pl.col("predicted").min(), pl.col("actual").min()).alias("lo"),
        pl.max_horizontal(pl.col("predicted").max(), pl.col("actual").max()).alias("hi"),
    ).unpivot(index="target", value_name="v").select("target", "v")
    _log = alt.Scale(type="log")
    _curves = alt.Chart(_df).mark_line(point=alt.OverlayMarkDef(size=25), strokeWidth=1.8).encode(
        x=alt.X("predicted:Q", title="predicted σ_tot in bin", scale=_log),
        y=alt.Y("actual:Q", title="actual RMSE in bin", scale=_log),
        color=key_color,
        strokeDash=alt.StrokeDash("variant:N", scale=alt.Scale(domain=["a+d scaled", "c+d"], range=[[1, 0], [5, 3]]), title="combination", legend=alt.Legend(symbolType="stroke", symbolStrokeColor="black")),
        tooltip=["run", "variant", "target", alt.Tooltip("predicted:Q", format=".4g"), alt.Tooltip("actual:Q", format=".4g"), alt.Tooltip("ence:Q", format=".3f", title="ENCE")],
    )
    _d = alt.Chart(_diag).mark_line(color="grey", strokeDash=[4, 3])

    def _panel(target, first):
        _t = f"{target} [{UNITS.get(target, 'dex')}]"
        _yt = "actual RMSE in bin" if first else None
        return alt.layer(
            _d.encode(x=alt.X("v:Q", scale=_log, title="predicted σ_tot in bin"), y=alt.Y("v:Q", scale=_log, title=_yt)).transform_filter(alt.datum.target == _t),
            _curves.encode(y=alt.Y("actual:Q", title=_yt, scale=_log)).transform_filter(alt.datum.target == _t),
        ).properties(width=PANEL_W, height=PANEL_W, title=_t)

    legend_top(target_row(_panel))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. Shape of the error distribution: Q-Q plots of the pulls

    Quantiles of the pulls $(y - \overline{\mu})/\sigma_{\mathrm{tot}}$ against those of a standard normal (solid: a+d scaled;
    dashed: c+d). Calibrated = on the grey diagonal. This shows the *tails* of the histograms in section 6 more clearly.

    **What to look for.** The curves follow the diagonal between about −2 and +2 (the rescaling fixed the width) but bend
    away beyond: at the ends the actual pulls reach ±4 to ±6 (T: +8) where a Gaussian gives ±3.5. These are the **heavy tails**:
    a few spectra are much worse than their σ says. Flat middle + steep ends cannot be fixed by one scale factor; only
    a σ that changes from spectrum to spectrum can. The head (dashed) is closer to the diagonal in the tails for T.
    """)
    return


@app.cell
def _(
    LABEL_NAMES,
    PANEL_W,
    alt,
    combined,
    key_color,
    key_runs,
    legend_top,
    norm,
    np,
    pl,
    preds,
    target_row,
):
    _z = np.linspace(-3.5, 3.5, 57)
    _rows = []
    for (_run, _variant), _c in combined.items():
        if _run not in key_runs or _variant not in ("a+d scaled", "c+d"):
            continue
        _y = preds[_run][1]
        _pulls = (_y - _c["mu"]) / np.sqrt(_c["s2_tot"])
        _q = np.quantile(_pulls, norm.cdf(_z), axis=0)
        for _j, _t in enumerate(LABEL_NAMES):
            _rows += [
                {"run": _run, "variant": _variant, "target": _t, "normal": float(_a), "pull": float(_b)}
                for _a, _b in zip(_z, _q[:, _j])
            ]
    _diag = alt.Chart(pl.DataFrame({"x": [-3.5, 3.5]})).mark_line(color="grey", strokeDash=[4, 3])
    _curves = alt.Chart(pl.DataFrame(_rows)).mark_line(strokeWidth=1.8).encode(
        x=alt.X("normal:Q", title="standard normal quantile"),
        y=alt.Y("pull:Q", title="pull quantile", scale=alt.Scale(domain=[-8, 8], clamp=True)),
        color=key_color,
        strokeDash=alt.StrokeDash("variant:N", scale=alt.Scale(domain=["a+d scaled", "c+d"], range=[[1, 0], [5, 3]]), title="combination", legend=alt.Legend(symbolType="stroke", symbolStrokeColor="black")),
        tooltip=["run", "variant", "target", alt.Tooltip("normal:Q", format=".2f"), alt.Tooltip("pull:Q", format=".2f")],
    )
    def _panel(target, first):
        _yt = "pull quantile" if first else None
        _xt = "standard normal quantile"
        return alt.layer(
            _diag.encode(x=alt.X("x:Q", title=_xt), y=alt.Y("x:Q", title=_yt)),
            _curves.encode(y=alt.Y("pull:Q", title=_yt, scale=alt.Scale(domain=[-8, 8], clamp=True))).transform_filter(
                alt.datum.target == target
            ),
        ).properties(width=PANEL_W, height=PANEL_W, title=target)

    legend_top(target_row(_panel))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 9. Where in parameter space? Spread and calibration vs temperature

    The test spectra are binned by their **true temperature** (250 K bins; bins with fewer than 50 spectra dropped).
    Only 2% of the planets are hotter than 3000 K, so the training data are sparse there. Key runs only.

    - **First chart: σ_stat**, the ensemble spread (variant a). A meaningful epistemic uncertainty should **grow** where
      data are sparse.
    - **Second chart: σ_tot / RMSE** in the bin (solid: a+d scaled; dashed: c+d). Ideal 1 (grey line): the predicted
      uncertainty matches the actual error in that region. Above 1 = too cautious there, below 1 = over-confident.

    (For the target T itself, binning on the true T biases the edge bins; for the abundances it is unbiased.)

    **What to look for.** σ_stat already grows towards hot planets for β = 0 (for T from ≈ 1 K at 900 K to ≈ 40 K above
    3000 K), so the plain ensemble does see the sparse region. β = 1e5 loglik raises σ_stat for H₂O by ×3–5 at all
    temperatures, for CH₄ and NH₃ mostly above 1000 K (up to ×5–6), and for T in the coolest bins.
    In the second chart, (a+d) with one scale per target cannot fit all regions: for T it is too cautious between 1000
    and 2200 K (≈ 1.4) and over-confident above 2800 K (≈ 0.45); for the abundances it is mostly below 1 (0.4–0.9).
    (The overall pull width is still ≈ 1 because the RMSE in a bin is dominated by the few spectra in the heavy tails.)
    The head (c+d) stays much closer to 1 everywhere, including the hot planets.
    """)
    return


@app.cell
def _(
    LABEL_NAMES,
    PANEL_W,
    alt,
    combined,
    hrule,
    key_color,
    key_runs,
    legend_top,
    np,
    pl,
    preds,
    sliced,
    target_row,
):
    _bins = np.arange(0, 5001, 250)
    _rows = []
    for (_run, _variant), _c in combined.items():
        if _run not in key_runs or _variant not in ("a mean", "a+d scaled", "c+d"):
            continue
        _p, _y = preds[_run]
        for _j, _t in enumerate(LABEL_NAMES):
            for _s in sliced(_p, _y, target=_j, bins=_bins, slice_on=0, combined=_c):
                if _s["n"] < 50:
                    continue
                _rows.append(
                    {"run": _run, "variant": _variant, "target": _t, "T_true": 0.5 * (_s["lo"] + _s["hi"]), "n": _s["n"],
                     "sig_stat": _s["sig_stat"], "ratio": _s["sig_tot"] / _s["rmse"]}
                )
    _df = pl.DataFrame(_rows)
    _x = alt.X("T_true:Q", title="true T [K]")
    _stat = alt.Chart(_df.filter(pl.col("variant") == "a mean")).mark_line(point=alt.OverlayMarkDef(size=18), strokeWidth=1.8).encode(
        x=_x, y=alt.Y("sig_stat:Q", title="σ_stat", scale=alt.Scale(type="log")), color=key_color,
        tooltip=["run", "target", "T_true", "n", alt.Tooltip("sig_stat:Q", format=".4g")],
    )
    _ratio = alt.Chart(_df.filter(pl.col("variant") != "a mean")).mark_line(point=alt.OverlayMarkDef(size=18), strokeWidth=1.8).encode(
        x=_x, y=alt.Y("ratio:Q", title="σ_tot / RMSE", scale=alt.Scale(type="log", domain=[0.2, 5], clamp=True)), color=key_color,
        strokeDash=alt.StrokeDash("variant:N", scale=alt.Scale(domain=["a+d scaled", "c+d"], range=[[1, 0], [5, 3]]), title="combination", legend=alt.Legend(symbolType="stroke", symbolStrokeColor="black")),
        tooltip=["run", "variant", "target", "T_true", "n", alt.Tooltip("ratio:Q", format=".3f")],
    )
    _h = 200

    def _stat_panel(target, first):
        return (
            _stat.encode(y=alt.Y("sig_stat:Q", title="σ_stat" if first else None, scale=alt.Scale(type="log")))
            .transform_filter(alt.datum.target == target)
            .properties(width=PANEL_W, height=_h, title=target)
        )

    def _ratio_panel(target, first):
        _y = alt.Y("ratio:Q", title="σ_tot / RMSE" if first else None, scale=alt.Scale(type="log", domain=[0.2, 5], clamp=True))
        return alt.layer(hrule(1.0), _ratio.encode(y=_y).transform_filter(alt.datum.target == target)).properties(
            width=PANEL_W, height=_h, title=target
        )

    legend_top(
        alt.vconcat(
            target_row(_stat_panel, title="σ_stat vs true T (variant a)"),
            target_row(_ratio_panel, title="σ_tot / RMSE vs true T (ideal 1)"),
            spacing=18,
        )
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 10. Calibration vs sharpness

    Calibration alone is not enough: huge error bars for every spectrum can be calibrated and still useless. The second
    goal is **sharpness**: error bars as small as possible. Each point is one key run (shape) combined with one
    variant (colour). x = median predicted $\sigma_{\mathrm{tot}}$ (further left = sharper error bars);
    y = ENCE (lower = σ right for each spectrum). **The best point is the one furthest bottom left.**

    **What to look for.** The colours form clusters: the variant matters much more than the run.
    (a mean, blue) sits top right: error bars 2–3× too wide and poorly matched to the spectra. (b ivw) and (a+d) move
    left and down. (c+d, purple) is bottom left for every target except CO, where it ties with (a+d): the sharpest error
    bars *and* the best per-spectrum calibration (for H₂O, CH₄, NH₃ the ENCE drops from 0.38–0.50 to 0.16–0.21).
    Within a colour, β = 1e5 loglik (diamond) lies to the right (wider error bars, e.g. T 5.6 K vs 3.9 K for a+d); its
    ENCE is lower for H₂O and NH₃ but higher for T.
    """)
    return


@app.cell
def _(PANEL_W, UNITS, alt, key_runs, legend_top, metrics_long, pl, target_row):
    _variants = ["a mean", "b ivw", "a+d scaled", "c global head", "c+d"]
    _df = (
        metrics_long.filter(pl.col("run").is_in(key_runs), pl.col("metric").is_in(["sig_tot_median", "ence"]))
        .pivot(on="metric", index=["run", "variant", "target"], values="value")
    )
    _base = alt.Chart(_df).mark_point(filled=True, size=140, opacity=0.9, stroke="black", strokeWidth=0.4).encode(
        x=alt.X("sig_tot_median:Q", title="median predicted σ_tot (sharper ←)", scale=alt.Scale(type="log")),
        y=alt.Y("ence:Q", title="ENCE (better ↓)", scale=alt.Scale(domainMin=0)),
        color=alt.Color("variant:N", title="combination", sort=_variants, scale=alt.Scale(domain=_variants, scheme="category10")),
        shape=alt.Shape("run:N", title="run", sort=key_runs, scale=alt.Scale(domain=key_runs)),
        tooltip=["run", "variant", "target", alt.Tooltip("sig_tot_median:Q", format=".4g"), alt.Tooltip("ence:Q", format=".3f")],
    )
    def _panel(target, first):
        return (
            _base.encode(y=alt.Y("ence:Q", title="ENCE (better ↓)" if first else None, scale=alt.Scale(domainMin=0)))
            .transform_filter(alt.datum.target == target)
            .properties(width=PANEL_W, height=PANEL_W, title=f"{target} [{UNITS.get(target, 'dex')}]")
        )

    legend_top(target_row(_panel))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 11. Training curves (all runs, also those still training)

    Per epoch: validation NLL (mean over members without the head, standardized units; y-axis cut at −14, the early epochs are higher),
    the ensemble spread $\sigma_{\mathrm{stat}}$ on the validation set (standardized units, mean over targets),
    the repulsion term and the kernel bandwidth h of the repulsion (median heuristic, log scale).
    The saw-tooth comes from the learning-rate schedule (cosine with restarts). An exploding h means that the
    repulsion kernel follows a few outlier predictions and stops constraining the bulk of the spectra.
    """)
    return


@app.cell
def _(all_runs, alt, json, np, pl, run_color):
    _rows = []
    for _r in all_runs:
        _h = f"{_r['path']}/history.jsonl"
        try:
            _lines = open(_h).read().splitlines()
        except FileNotFoundError:
            continue
        for _line in _lines:
            _e = json.loads(_line)
            _rows.append(
                {
                    "run": _r["run"],
                    "epoch": _e["epoch"],
                    "val NLL": float(np.mean(_e["val_nll"][: _r["M"]])),
                    "val σ_stat": float(_e["val_sigma_stat"]) if _r["M"] > 1 else None,
                    "repulsion term": float(_e.get("rep", np.nan)),
                    "bandwidth h": float(_e.get("h", np.nan)),
                    "beta": _r["beta"],
                }
            )
    _hist = pl.DataFrame(_rows, infer_schema_length=None)
    _base = alt.Chart(_hist).encode(x=alt.X("epoch:Q"), color=run_color, tooltip=["run", "epoch", alt.Tooltip("val NLL:Q", format=".3f"), alt.Tooltip("val σ_stat:Q", format=".4f"), alt.Tooltip("bandwidth h:Q", format=".3g")])
    _w, _hgt = 330, 200
    alt.vconcat(
        alt.hconcat(
            _base.mark_line().encode(y=alt.Y("val NLL:Q", scale=alt.Scale(domain=[-18.0, -14.0], clamp=True))).properties(width=_w, height=_hgt),
            _base.transform_filter("isValid(datum['val σ_stat'])").mark_line().encode(y=alt.Y("val σ_stat:Q", scale=alt.Scale(type="log"))).properties(width=_w, height=_hgt),
        ),
        alt.hconcat(
            _base.transform_filter(alt.datum.beta > 0).mark_line().encode(y=alt.Y("repulsion term:Q")).properties(width=_w, height=_hgt),
            _base.transform_filter(alt.datum.beta > 0).mark_line().encode(y=alt.Y("bandwidth h:Q", scale=alt.Scale(type="log"))).properties(width=_w, height=_hgt),
        ),
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Findings so far (2026-11-13; seed 0, plus seeds 1, 2 for loglik β = 1e4; details in docs/RESULTS.md)

    1. **The JAX deep ensemble (β = 0) reproduces the PyTorch one**: same accuracy (RMSE T ≈ 69 K) and the same
       over-wide error bars with the standard recipe (68% coverage 0.93–1.00 instead of 0.683).
    2. **The over-wide error bars come from the single networks, not from averaging.** The members' errors are strongly
       correlated (ensemble RMSE ≈ member RMSE), and each member's own σ is already 2–3.5× too large (section 5).
       Cause: dropout during training (confirmed 2026-11-24: with dropout on, the pulls of the same networks have
       width 1; see `slice_005_no_dropout_repulsion.py`).
    3. **Repulsion in mu space** has no effect up to β = 1000 and breaks at β ≥ 1e4 (a few members predict absurd values
       for a few percent of spectra). **mu_logs2** behaves the same at β = 1e5. **loglik** stays healthy up to β = 1e5,
       where the spread grows clearly (σ_stat/σ_syst up to ×3–5 for H₂O, CH₄, NH₃, stat pull width closer to 1, lower error
       correlation), but at a cost in accuracy: RMSE +1–6%, and the median error of T, H₂O and NH₃ +20–30%.
       The extra spread is real, but so far it costs more accuracy than it gains in calibration (NLL is worse).
    4. **loglik at β = 1e4 is the first setting that helps, in all 3 seeds**: member validation NLL −17.88 ± 0.01
       vs −17.746 at β = 0, while all runs with negligible repulsion lie within −17.746 … −17.765. The test gains are
       small (NLL −0.13 to −0.14 on the test set; compared with the scatter of the 7 runs without or with weak repulsion,
       the RMSE is clearly better only for CH₄, see RESULTS 2026-11-24). The spread σ_stat barely changes, so the repulsion acts as a regularizer of the members' fit rather
       than adding diversity. Caveat: β = 0 has only one seed so far.
    5. **The global head (c+d)** gives the best per-spectrum uncertainties (lowest ENCE and NLL on all targets). It still
       needs the validation rescaling (d).
    6. All runs have heavy-tailed errors (median error ≪ RMSE), so a single rescaling cannot calibrate every interval
       size; a per-spectrum σ is needed.

    **Open:** seeds 1, 2 of β = 0 (baseline scatter); loglik at β = 3e3, 3e4 (optimum); repulsion combined with the
    global head. **2026-11-24:** all runs here use dropout 0.1, which made the repulsion act mostly on dropout noise; the
    scan is repeated without dropout in slice 005 (`slice_005_no_dropout_repulsion.py`), which replaces these open points.
    """)
    return


if __name__ == "__main__":
    app.run()
