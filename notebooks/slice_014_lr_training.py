import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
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

    IG_DIR = REPO / "runs/2026_12_14_integrated_gradients/out"
    INK, GREY, BLUE, ORANGE = "#1f2a44", "#9aa0a6", "#257de0", "#f47230"
    PARAMS = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]
    PARAM_LABELS = ["T", "log X H2O", "log X CO2", "log X CH4", "log X CO", "log X NH3"]
    LAM_TICKS = [0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7]
    return (
        BD,
        BLUE,
        GREY,
        IG_DIR,
        INK,
        LAM_TICKS,
        ORANGE,
        PARAMS,
        PARAM_LABELS,
        alt,
        mo,
        np,
        pl,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Slice 014: learning rate and training

    - Step 1 (warm restarts): **no gain**; plots and table in the 013 notebook, section 5.1.
    - Step 2b (batch sizes): runs pending (GPU busy).
    - Step 4 (this notebook): **integrated gradients**: which bins drive which prediction.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## Integrated gradients (IG)

    - Model: final Set Transformer of 012 (`out_dec200_st_s0`, 5 members); outputs = ensemble mean and log sd per parameter, in prior-standardized units z.
    - $\mathrm{IG}_i = (y_i - b_i)\int_0^1 \partial f/\partial y_i\,(b + \alpha(y-b))\,d\alpha$ for bin $i$; **sum over bins = $f(y) - f(b)$** (completeness).
    - Baseline $b$: the spectrum **flat at its mean depth** (same layout, same σ). So IG answers: *how much does the feature in bin $i$ move the prediction away from "featureless"?*
    - The model normalizes each spectrum (mean depth c, amplitude s). Held fixed at the spectrum's values along the path ("frozen"); else the amplitude collapses to its floor near the baseline. Per-bin maps almost the same as with c, s recomputed (correlation 0.98–0.996 on 8 spectra), 4× cheaper.
    - σ fixed (no attribution to the error bars). Bands marked below are the generator's **made-up** bands (`bands.py`): positions real, strengths made up.
    - Spectra: the first 1000 of the 012 test sets ariel and A (64 steps each).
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
def _(PARAM_LABELS, ig_sets, mo, np, pl):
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
    mo.vstack([mo.md("**Check: completeness** (sum of IG vs f(y) − f(b)) and the size of what IG distributes (ariel):"),
               pl.DataFrame(_rows), _df0])


@app.cell
def _(mo):
    output_kind = mo.ui.radio(["mean", "log sd"], value="mean", label="output", inline=True)
    statistic = mo.ui.radio(["mean |IG|", "mean IG (signed)"], value="mean |IG|", label="statistic", inline=True)
    mo.hstack([output_kind, statistic], justify="start", gap=2)
    return output_kind, statistic


@app.cell
def _(BD, GREY, alt):
    def band_rules(mol, y_max):
        """Vertical rules at the generator's bands of molecule mol (the 3 strongest labelled)."""
        if mol not in BD.BANDS:
            return None
        rows = sorted(BD.BANDS[mol], key=lambda b: -b[1])
        data = [dict(λ=c, label=f"{c:g}" if i < 3 else "") for i, (c, a, w) in enumerate(rows)]
        base = alt.Chart(alt.Data(values=data))
        rule = base.mark_rule(color=GREY, strokeDash=[3, 3]).encode(x="λ:Q")
        text = base.mark_text(color=GREY, dy=-4, fontSize=9, baseline="bottom").encode(x="λ:Q", y=alt.value(0), text="label:N")
        return rule + text

    return (band_rules,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Ariel bins: IG per unit ln λ, averaged over 1000 spectra

    - IG of each bin **divided by its width in ln λ**, so wide bins (the photometers) do not win by width alone.
    - Bars = bins (width = bin). Dashed = the generator's bands of that molecule (3 strongest labelled, µm).
    - Colour: true value in the **upper** vs **lower** third of the prior range (T: by quantile). Lower third of a log X ≈ not detectable.
    """)


@app.cell
def _(PARAMS, PARAM_LABELS, ig_sets, np, output_kind, pl, statistic):
    def _ariel_table(r, kind, stat):
        n = int(r["M"][0].sum())
        lo, hi = r["LO"][0, :n], r["HI"][0, :n]
        off = 0 if kind == "mean" else 6
        ig = r["ig"][:, off:off + 6, :n]
        ig = ig / np.log(hi / lo)  # per unit ln lambda
        val = np.abs(ig) if stat == "mean |IG|" else ig
        th = r["theta"]
        rows = []
        for j, p in enumerate(PARAMS):
            edges = np.quantile(th[:, j], [1 / 3, 2 / 3])
            groups = {"lower third": th[:, j] < edges[0], "upper third": th[:, j] >= edges[1], "all": np.ones(th.shape[0], bool)}
            for g, sel in groups.items():
                v = val[sel, j].mean(0)
                rows.append(pl.DataFrame(dict(param=PARAM_LABELS[j], group=g, lo=lo, hi=hi, λ=np.sqrt(lo * hi), value=v)))
        return pl.concat(rows)

    ariel_tab = _ariel_table(ig_sets["ariel"], output_kind.value, statistic.value)
    return (ariel_tab,)


@app.cell
def _(
    BLUE,
    LAM_TICKS,
    ORANGE,
    PARAMS,
    PARAM_LABELS,
    alt,
    ariel_tab,
    band_rules,
    output_kind,
    pl,
    statistic,
):
    def _panel(j):
        d = ariel_tab.filter((pl.col("param") == PARAM_LABELS[j]) & (pl.col("group") != "all"))
        bars = alt.Chart(d).mark_rect(opacity=0.55).encode(
            x=alt.X("lo:Q", scale=alt.Scale(type="log", domain=[0.5, 7.8]), axis=alt.Axis(values=LAM_TICKS, title="wavelength λ (µm)")),
            x2="hi:Q",
            y=alt.Y("value:Q", title=f"{statistic.value} per ln λ (z)"),
            y2=alt.datum(0),
            color=alt.Color("group:N", scale=alt.Scale(domain=["upper third", "lower third"], range=[BLUE, ORANGE]), title="true value"),
            tooltip=["group", alt.Tooltip("λ:Q", format=".3f"), alt.Tooltip("value:Q", format=".4f")],
        )
        rules = band_rules(PARAMS[j], None)
        ch = bars if rules is None else bars + rules
        return ch.properties(width=900, height=130, title=f"{PARAM_LABELS[j]} ({output_kind.value})")

    alt.vconcat(*[_panel(j) for j in range(6)]).resolve_scale(y="independent")


@app.cell
def _(mo):
    mo.md(r"""
    ### Random layouts (set A): IG density over wavelength

    - Each bin's |IG| spread over its wavelength range, per unit ln λ, then averaged over 1000 spectra (R 0.5–100, any coverage).
    - Shows where the model looks independent of the Ariel binning. Normalized per output (area = 1), so the curves of the parameters compare.
    """)


@app.cell
def _(PARAM_LABELS, ig_sets, mo, np, output_kind, pl):
    def _density(r, kind, n_grid=80):
        g = np.linspace(np.log(0.5), np.log(7.8), n_grid + 1)
        lo, hi, m = np.log(r["LO"]), np.log(r["HI"]), r["M"]
        ov = np.clip(np.minimum(hi[..., None], g[1:]) - np.maximum(lo[..., None], g[:-1]), 0, None)  # [N, n, grid]
        ov = np.where(m[..., None], ov / np.maximum(hi - lo, 1e-12)[..., None], 0.0)
        off = 0 if kind == "mean" else 6
        dens = np.einsum("bkn,bng->kg", np.abs(r["ig"][:, off:off + 6]), ov) / (r["ig"].shape[0] * np.diff(g))
        dens = dens / (dens * np.diff(g)).sum(1, keepdims=True)
        lam = np.exp(0.5 * (g[1:] + g[:-1]))
        return pl.concat([pl.DataFrame(dict(param=PARAM_LABELS[j], λ=lam, density=dens[j])) for j in range(6)])

    mo.stop(ig_sets["A"] is None, mo.md("Set A: no IG output yet."))
    dens_tab = _density(ig_sets["A"], output_kind.value)
    return (dens_tab,)


@app.cell
def _(
    LAM_TICKS,
    PARAMS,
    PARAM_LABELS,
    alt,
    band_rules,
    dens_tab,
    output_kind,
    pl,
):
    def _panel_a(j):
        d = dens_tab.filter(pl.col("param") == PARAM_LABELS[j])
        line = alt.Chart(d).mark_area(opacity=0.5, line=True).encode(
            x=alt.X("λ:Q", scale=alt.Scale(type="log", domain=[0.5, 7.8]), axis=alt.Axis(values=LAM_TICKS, title="wavelength λ (µm)")),
            y=alt.Y("density:Q", title="|IG| per ln λ (area 1)"),
            tooltip=[alt.Tooltip("λ:Q", format=".2f"), alt.Tooltip("density:Q", format=".3f")],
        )
        rules = band_rules(PARAMS[j], None)
        ch = line if rules is None else line + rules
        return ch.properties(width=900, height=110, title=f"{PARAM_LABELS[j]} ({output_kind.value}), set A")

    alt.vconcat(*[_panel_a(j) for j in range(6)]).resolve_scale(y="independent")


@app.cell
def _(mo):
    mo.md(r"""
    ### Single spectra (ariel, the first 15)

    - Left: depth − c (ppm) with 1σ error bars. Right: IG per ln λ of each parameter (output above). Blue = pushes up, orange = down.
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
    output_kind,
    pl,
):
    def _example(r, i, off):
        n = int(r["M"][i].sum())
        lo, hi = r["LO"][i, :n], r["HI"][i, :n]
        d = pl.DataFrame(dict(lo=lo, hi=hi, λ=np.sqrt(lo * hi), dev=1e6 * (r["y"][i, :n] - r["c"][i]), err=1e6 * r["sigma"][i, :n]))
        d = d.with_columns((pl.col("dev") - pl.col("err")).alias("lo_e"), (pl.col("dev") + pl.col("err")).alias("hi_e"))
        x_pt = alt.X("λ:Q", scale=alt.Scale(type="log", domain=[0.5, 7.8]), axis=alt.Axis(values=LAM_TICKS, title="λ (µm)"))
        spec = (alt.Chart(d).mark_rule(color=INK).encode(x=x_pt, y=alt.Y("lo_e:Q", title="depth − c (ppm)"), y2="hi_e:Q")
                + alt.Chart(d).mark_point(color=INK, filled=True, size=15).encode(x=x_pt, y="dev:Q")
                ).properties(width=420, height=330, title=f"ariel spectrum {i}")
        panels = []
        for j in range(6):
            dj = d.with_columns(pl.Series("ig", r["ig"][i, off + j, :n] / np.log(hi / lo)))
            bars = alt.Chart(dj).mark_rect().encode(
                x=alt.X("lo:Q", scale=alt.Scale(type="log", domain=[0.5, 7.8]), axis=alt.Axis(values=LAM_TICKS, title="λ (µm)")),
                x2="hi:Q", y=alt.Y("ig:Q", title="IG per ln λ"), y2=alt.datum(0),
                color=alt.condition("datum.ig > 0", alt.value(BLUE), alt.value(ORANGE)),
                tooltip=[alt.Tooltip("λ:Q", format=".3f"), alt.Tooltip("ig:Q", format=".4f")])
            rules = band_rules(PARAMS[j], None)
            z_true = (r["theta"][i, j] - r["prior_mean"][j]) / r["prior_sd"][j]
            title = f"{PARAM_LABELS[j]}: {z_true:+.2f} → {r['f'][i, off + j]:+.2f}" if off == 0 else f"{PARAM_LABELS[j]}: log sd {r['f'][i, off + j]:+.2f}"
            panels.append((bars if rules is None else bars + rules).properties(width=260, height=120, title=title))
        grid = alt.vconcat(alt.hconcat(*panels[:3]), alt.hconcat(*panels[3:]))
        return alt.hconcat(spec, grid).resolve_scale(y="independent")

    _off = 0 if output_kind.value == "mean" else 6
    mo.vstack([_example(ig_sets["ariel"], _i, _off) for _i in range(15)])


if __name__ == "__main__":
    app.run()
