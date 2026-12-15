import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from datetime import date, datetime, timedelta
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import polars as pl

    # small tracked tables written by docs/overview/extract.py and extract_plots.py (the run outputs themselves are not needed)
    DATA = Path(__file__).resolve().parents[1] / "docs/overview/data"
    INK = "#191919"
    # one color per theme (Part 1)
    THEMES = {"error bars": "#257de0", "any binning": "#f47230", "setup": "#9aa0a6"}
    return DATA, INK, THEMES, alt, date, datetime, mo, pl, timedelta


@app.cell
def _(date, pl):
    # one row per slice: dates from docs/slices/*.md, question and answer condensed from the Outcome sections
    slices = pl.DataFrame(
        [
            ("001", "refactor", "setup", date(2026, 11, 11), date(2026, 11, 11),
             "Clean code, same results?", "Yes; 11 bugs fixed on the way"),
            ("002", "repulsive ensembles", "error bars", date(2026, 11, 11), date(2026, 11, 13),
             "Does repulsion fix our error bars?", "**No**, they stay far too wide. Moved to JAX: 10 networks at once"),
            ("005", "no dropout", "error bars", date(2026, 11, 24), date(2026, 11, 26),
             "Why are they too wide?", "**Dropout.** Without it: calibrated networks, errors 15–62 % smaller"),
            ("006", "hold-out test", "error bars", date(2026, 11, 26), date(2026, 12, 7),
             "Honest away from the training data?", "**No**: typically 2× too small for hot planets, 4× for *T* in a gap"),
            ("007", "binning plan, toy", "any binning", date(2026, 12, 2), date(2026, 12, 8),
             "One network for any binning?", "Idea works on a toy, not yet accurate enough"),
            ("008", "repulsion where we predict", "error bars", date(2026, 12, 2), date(2026, 12, 8),
             "Repulsion at the new spectra instead?", "**Helps**: hot planets nearly honest; gap only borderline"),
            ("009", "toy, trained better", "any binning", date(2026, 12, 8), date(2026, 12, 9),
             "Why does the toy learn slowly?", "Too few spectra seen; cheap spectra on the GPU → **test passed**"),
            ("010", "toy, close look", "any binning", date(2026, 12, 9), date(2026, 12, 9),
             "As good as the exact answer?", "**Yes**, inside the training range; outside, the members disagree = warning"),
            ("011", "realistic generator", "any binning", date(2026, 12, 9), date(2026, 12, 11),
             "Works on realistic spectra?", "Yes, on any binning; error bars not right yet"),
            ("012", "better model", "any binning", date(2026, 12, 12), date(2026, 12, 14),
             "Better network?", "**Set Transformer + normalized input**: as good as an Ariel-only network"),
            ("013", "evaluation", "any binning", date(2026, 12, 14), date(2026, 12, 14),
             "Where do we stand?", "Overview notebook for the binning part"),
            ("014", "training, WASP-39b look", "any binning", date(2026, 12, 14), date(2026, 12, 15),
             "Does other training help?", "No, converged. Found: network reads *T* from the **noise level**"),
            ("015", "noise", "any binning", date(2026, 12, 15), date(2026, 12, 15),
             "Noise independent of the planet", "*running now*"),
        ],
        schema=["slice", "name", "theme", "start", "end", "question", "answer"],
        orient="row",
    )
    return (slices,)


@app.cell
def _(DATA, datetime, pl, slices, timedelta):
    runs = pl.read_csv(DATA / "runs.csv", schema_overrides={"slice": pl.String})

    # networks = completed runs only; hours = everything, also crashed, diverged and test runs
    cost = (
        runs.group_by("slice")
        .agg(
            networks=pl.col("networks").filter(pl.col("kind") == "complete").sum(),
            runs=(pl.col("kind") == "complete").sum(),
            hours=pl.col("hours").sum(),
        )
        .join(slices.select("slice", "name", "theme"), on="slice", how="left")
        .with_columns(label=pl.col("slice") + " " + pl.col("name"))
        .sort("slice")
    )

    # time the GPU was in use: union of the run intervals, so parallel runs count once
    ends = [datetime.fromisoformat(e) for e in runs["end"]]
    spans = sorted((end - timedelta(hours=h), end) for end, h in zip(ends, runs["hours"]))
    busy_seconds, covered_until = 0.0, spans[0][0]
    for span_start, span_end in spans:
        busy_seconds += max(0.0, (span_end - max(span_start, covered_until)).total_seconds())
        covered_until = max(covered_until, span_end)
    busy_hours = busy_seconds / 3600
    return busy_hours, cost


@app.cell
def _(mo):
    mo.md(r"""
    # Exoplanet retrieval with neural networks: what we have done so far

    - **Goal:** spectrum in → temperature and 5 molecule abundances (H₂O, CO₂, CH₄, CO, NH₃) out, **with honest error bars**
    - **Two questions:** can we trust the error bars? · can one network read *any* binning?
    - Everything on **simulated spectra**; WASP-39b only as a first look

    # Part 1: what we did
    """)


@app.cell
def _(busy_hours, cost, mo, slices):
    mo.hstack(
        [
            mo.stat(str(slices.height), label="slices", caption="5 weeks, Nov 11 – Dec 15"),
            mo.stat(f"≈ {round(cost['networks'].sum(), -1):,}", label="networks trained", caption=f"in {cost['runs'].sum()} completed runs"),
            mo.stat(f"≈ {busy_hours:.0f} h", label="GPU in use", caption=f"{cost['hours'].sum():.0f} h if parallel runs are added up"),
        ],
        widths="equal",
    )


@app.cell
def _(INK, THEMES, alt, pl, slices, timedelta):
    timeline_data = slices.with_columns(
        until=pl.col("end") + timedelta(days=1), label=pl.col("slice") + "  " + pl.col("name")
    )
    order = timeline_data["label"].to_list()
    timeline_base = alt.Chart(timeline_data).encode(y=alt.Y("label:N", sort=order, axis=None))
    timeline_bars = timeline_base.mark_bar(height=15, cornerRadius=4).encode(
        x=alt.X("start:T", title=None, axis=alt.Axis(format="%b %d", tickCount="week"),
                scale=alt.Scale(domain=[{"year": 2026, "month": 11, "date": 9}, {"year": 2026, "month": 12, "date": 27}])),
        x2="until:T",
        color=alt.Color("theme:N", scale=alt.Scale(domain=list(THEMES), range=list(THEMES.values())),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["label", alt.Tooltip("start:T", format="%b %d"), alt.Tooltip("end:T", format="%b %d"), "question"],
    )
    timeline_names = timeline_base.mark_text(align="left", dx=6, fontSize=13, color=INK).encode(x="until:T", text="label:N")
    fig_timeline = (
        (timeline_bars + timeline_names)
        .properties(width=760, height=330, title="First the error bars, then one network for any binning")
        .configure_axis(labelFontSize=13, gridColor="#e6e6e6")
        .configure_legend(labelFontSize=13)
        .configure_title(fontSize=16, anchor="start")
        .configure_view(stroke=None)
    )
    fig_timeline


@app.cell
def _(cost, mo, slices):
    cost_by_slice = {row["slice"]: row for row in cost.iter_rows(named=True)}


    def table_row(s):
        c = cost_by_slice.get(s["slice"])
        if s["slice"] == "015":
            numbers = "… | …"
        elif c is None:
            numbers = "– | –"
        else:
            numbers = f"{c['networks']} | {c['hours']:.0f}"
        return f"| {s['slice']} | {s['question']} | {s['answer']} | {numbers} |"


    mo.md(
        "## Slice by slice\n\n| | question | answer | networks | hours |\n|:--|:--|:--|--:|--:|\n"
        + "\n".join(table_row(s) for s in slices.iter_rows(named=True))
        + "\n\n- **networks:** completed runs only (014 also trained 20 existing networks further) · **hours:** all runs added up, also crashed and stopped ones"
        + "\n- Not done: 003 (quantum comparison, parked), 004 (paper, later)"
    )


@app.cell
def _(INK, THEMES, alt, cost):
    cost_order = cost["label"].to_list()


    def cost_bars(field, number_format, title, show_names):
        base = alt.Chart(cost).encode(
            y=alt.Y("label:N", sort=cost_order, title=None, axis=alt.Axis(labelLimit=260, ticks=False, domain=False) if show_names else None),
            x=alt.X(f"{field}:Q", title=None, axis=None, scale=alt.Scale(domain=[0, cost[field].max() * 1.15])),
        )
        bars = base.mark_bar(height=16, cornerRadiusEnd=4).encode(
            color=alt.Color("theme:N", scale=alt.Scale(domain=list(THEMES)[:2], range=list(THEMES.values())[:2]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["label", "runs", "networks", alt.Tooltip("hours:Q", format=".1f")],
        )
        numbers = base.mark_text(align="left", dx=5, fontSize=13, color=INK).encode(text=alt.Text(f"{field}:Q", format=number_format))
        return (bars + numbers).properties(width=300, height=250, title=title)


    fig_cost = (
        alt.hconcat(cost_bars("networks", ",.0f", "networks trained", True), cost_bars("hours", ".0f", "training time (hours, all runs)", False))
        .configure_axis(labelFontSize=13)
        .configure_legend(labelFontSize=13)
        .configure_title(fontSize=14, anchor="start")
        .configure_view(stroke=None)
    )
    fig_cost


@app.cell
def _(mo):
    mo.md(r"""
    - Error bars: **many small networks** (ensembles of 10, ≈ 30 min per ensemble)
    - Any binning: **few, longer runs** (ensembles of 5; final model ≈ 10 h per ensemble)

    ## The story in short

    **Honest error bars** · 001, 002, 005

    - Start: error bars far too wide (93–100 % of the truths inside 1σ, should be 68 %)
    - Repulsion between the networks did not fix it
    - Cause was **dropout**; without it single networks are calibrated *and* more accurate

    **Away from the training data** · 006, 008

    - Hide all planets above 2000 K, or a gap at 1000–1200 K (where WASP-39b lies), then predict them
    - Errors grow much more than the error bars
    - Repulsion on the training spectra: no effect. **At the new spectra: helps** (hot: clearly, CO still too narrow; gap: from 4× too small to 2× too large)

    **One network for any binning** · 007, 009–014

    - Why: the same WASP-39b data, rebinned in two ways, moved CO by up to 3.9 dex
    - Toy with a known exact answer first → network matches it
    - Then realistic spectra → **Set Transformer**, on the Ariel bins within 1 % of a network trained only for them
    - More steps, bigger model, other learning rates: ≤ 1 % → close to a floor

    **Noise** · 015, *running*

    - Our generator ties the noise to the planet, so the network reads *T* from the error bars → make the noise independent
    """)


@app.cell
def _(DATA, INK, alt, pl):
    # Part 2: one look for all charts
    BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9aa0a6"
    PARAMS = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]
    NAMES = {"T": "Temperature", "H2O": "H2O", "CO2": "CO2", "CH4": "CH4", "CO": "CO", "NH3": "NH3"}
    UNITS = {p: "T (K)" if p == "T" else f"log X({n})" for p, n in NAMES.items()}


    def table(name):
        """One of the small tables written by docs/overview/extract_plots.py; adds readable parameter names."""
        df = pl.read_csv(DATA / f"{name}.csv")
        return df.with_columns(name=pl.col("parameter").replace_strict(NAMES)) if "parameter" in df.columns else df


    def colors(mapping, **legend):
        return alt.Scale(domain=list(mapping), range=list(mapping.values())), alt.Legend(**{"orient": "top", "title": None, **legend})


    def wavelength_axis(field="wavelength:Q", title="wavelength (µm)"):
        return alt.X(field, title=title, scale=alt.Scale(type="log", domain=[0.5, 7.8], nice=False),
                     axis=alt.Axis(values=[0.5, 1, 2, 3, 5, 7], format="~g"))


    def rule(value, channel="y", color=GREY):
        return alt.Chart(pl.DataFrame({"v": [float(value)]})).mark_rule(color=color, strokeDash=[4, 3]).encode(**{channel: "v:Q"})


    def styled(chart):
        return (
            chart.configure_axis(labelFontSize=12, titleFontSize=13, titleFontWeight="normal", gridColor="#ececec", labelColor=INK, titleColor=INK)
            .configure_legend(labelFontSize=13, symbolStrokeWidth=3, labelLimit=320)
            .configure_title(fontSize=14, anchor="start", color=INK)
            .configure_view(stroke=None)
        )

    return (
        BLUE,
        GREY,
        NAMES,
        ORANGE,
        PARAMS,
        UNITS,
        colors,
        rule,
        styled,
        table,
        wavelength_axis,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Part 2: what came out

    /// details | Words used below
    - **ensemble:** 5 or 10 networks from different random starts; prediction = their combination
    - **pull:** (predicted − true) / error bar; honest error bars → bell curve of width 1
    - **coverage:** share of true values inside the 1σ error bar; should be 68 %
    - **error $\bar R$:** mean error over the 6 parameters, relative to pure guessing: 1 = guessing, 0 = perfect
    - **repulsion:** extra training term that pushes the networks of an ensemble apart
    - **Ariel bins:** the 52 wavelength bins of our simulated data
    ///

    **Three kinds of simulated spectra**, never mixed in one plot:

    | | used in | |
    |:--|:--|:--|
    | our data | sections 1, 5, 6 | 105,887 spectra, Ariel bins, no noise |
    | toy | section 8 | 2 parameters, exact answer known |
    | our generator | sections 7, 9–12 | simplified physics, any binning, with noise |

    ## 1. The task: spectrum in, 6 numbers *with error bars* out
    """)


@app.cell
def _(BLUE, INK, PARAMS, UNITS, alt, pl, styled, table, wavelength_axis):
    task_line = alt.Chart(table("task_spectrum")).mark_line(color=INK, strokeWidth=1.5, point=alt.OverlayMarkDef(color=INK, size=18)).encode(
        x=wavelength_axis(), y=alt.Y("depth:Q", title="transit depth (%)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("wavelength:Q", format=".2f"), alt.Tooltip("depth:Q", format=".4f")],
    ).properties(width=330, height=215, title="in: one simulated spectrum")
    posterior = {r["parameter"]: r for r in table("task_posterior").iter_rows(named=True)}


    def task_panel(p):
        mean, sd, true = (posterior[p][k] for k in ("mean", "sd", "true"))
        grid = pl.DataFrame({"z": [i / 10 for i in range(-40, 41)]}).with_columns(x=mean + sd * pl.col("z"), density=(-0.5 * pl.col("z") ** 2).exp())
        scale = alt.Scale(domain=[mean - 4 * sd, mean + 4 * sd], nice=False)
        area = alt.Chart(grid).mark_area(color=BLUE, opacity=0.35, line={"color": BLUE}).encode(
            x=alt.X("x:Q", title=UNITS[p], scale=scale, axis=alt.Axis(tickCount=3, grid=False)), y=alt.Y("density:Q", axis=None))
        truth = alt.Chart(pl.DataFrame({"x": [true]})).mark_rule(color=INK, strokeDash=[4, 3], strokeWidth=2).encode(x="x:Q")
        return (area + truth).properties(width=125, height=75)


    task_rows = alt.vconcat(alt.hconcat(*[task_panel(p) for p in PARAMS[:3]]), alt.hconcat(*[task_panel(p) for p in PARAMS[3:]]))
    fig_task = styled(alt.hconcat(task_line, task_rows.properties(title="out: prediction with error bar (dashed: truth)"), spacing=30))
    fig_task


@app.cell
def _(mo):
    mo.md(r"""
    - Classical retrieval: hours per planet. Network: instantly, once trained
    - Only useful if the **error bars can be trusted** → sections 5 and 6
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. The simulators
    Parameters and priors (same for our data and our generator):

    | | range | prior |
    |:--|:--|:--|
    | $T$ | 100–5500 K | temperatures of the planets in our data |
    | $\log X$ of H₂O, CH₄ | −9 … −3 | uniform |
    | $\log X$ of CO₂, NH₃ | −9 … −4 | uniform |
    | $\log X$ of CO | −6 … −3 | uniform |

    $X$ = volume mixing ratio; the rest is H₂ and He. Not predicted, but varied: planet radius, mass, star radius.

    ### 2.1 Our data: full radiative transfer (TauREx 3)

    $$d(\lambda) = \frac{1}{R_\star^2}\Big[R_0^2 + 2\int_0^{\infty} (R_0+z)\,\big(1-e^{-\tau(\lambda, z)}\big)\,dz\Big], \qquad
    \tau(\lambda, z) = \sum_k \int n_k\,\sigma_k(\lambda)\,ds$$

    - $d$: share of the starlight blocked · $\tau$: optical depth along the line of sight at height $z$ · $n_k, \sigma_k$: density and cross section of molecule $k$
    - Public Ariel Big Challenge data (Changeat & Yip 2023), not simulated by us
    - 1 temperature per planet, 100 layers, real cross sections, no clouds
    - **Limit:** stored only on the 52 Ariel bins → no use for other binnings → own generator

    ### 2.2 Our generator: the same in one formula

    Isothermal atmosphere, constant cross section with height → the integral has a closed form (Heng & Kitzmann 2017):

    $$d(\lambda) = \Big(\frac{R(\lambda)}{R_\star}\Big)^2, \qquad
    R(\lambda) = R_0 + H\Big[\gamma + \ln\Big(\frac{P_0\,\kappa(\lambda)}{g}\sqrt{\frac{2\pi R_0}{H}}\Big)\Big], \qquad H = \frac{k_B T}{\mu\,m_u\,g}$$

    $$\kappa(\lambda) = \frac{1}{\mu\,m_u}\Big[\sum_k X_k\,\sigma_k(\lambda, T) + X_{\mathrm{H_2}}\,\sigma_\mathrm{Rayleigh}(\lambda) + X_{\mathrm{H_2}}^2\,n\,k_\mathrm{CIA}(\lambda)\Big]$$

    - $H$: scale height · $R_0$: radius at $P_0$ = 10 bar · $g$: gravity · $\mu$: mean molecular weight · $\gamma$ = 0.577 · CIA: absorption by colliding H₂
    - **Real:** band positions, Rayleigh scattering, planet sizes. **Made up:** band strengths and shapes (Gaussians, plus a fine ripple in place of the single lines), CIA
    - ≈ 2 ms for 512 spectra → **fresh spectra for every training step**
    """)


@app.cell
def _(BLUE, GREY, INK, NAMES, PARAMS, alt, pl, styled, table, wavelength_axis):
    level_colors = {"low": "#9cc3f3", "middle": BLUE, "high": "#0b3a75"}
    sim_effects = table("sim_effects")


    def effect_panel(p, first_column, bottom):
        d = sim_effects.filter(pl.col("parameter") == p)
        values = [d.filter(pl.col("level") == k)["value"][0] for k in level_colors]
        listed = ", ".join(f"{v:g}".replace("-", "−") for v in values)
        return alt.Chart(d).mark_line(strokeWidth=1.8).encode(
            x=wavelength_axis(title="wavelength (µm)" if bottom else None),
            y=alt.Y("depth:Q", title="depth (%)" if first_column else None, scale=alt.Scale(domain=[1.08, 1.24], nice=False), axis=alt.Axis(tickCount=4)),
            color=alt.Color("level:N", scale=alt.Scale(domain=list(level_colors), range=list(level_colors.values())), legend=alt.Legend(orient="top", title=None)),
            tooltip=["value", alt.Tooltip("wavelength:Q", format=".2f"), alt.Tooltip("depth:Q", format=".3f")],
        ).properties(width=245, height=130, title=f"{NAMES[p]}: {listed}" + (" K" if p == "T" else " (log X)"))


    fig_effects = styled(alt.vconcat(
        alt.hconcat(*[effect_panel(p, i == 0, False) for i, p in enumerate(PARAMS[:3])]),
        alt.hconcat(*[effect_panel(p, i == 0, True) for i, p in enumerate(PARAMS[3:])]),
    ).properties(title="What each parameter does to the spectrum (one planet, no noise, one parameter changed at a time)"))
    _ = GREY, INK
    fig_effects


@app.cell
def _(mo):
    mo.md(r"""
    - **Temperature** stretches the whole spectrum (feature size ∝ $H$ ∝ $T$), **molecules** raise their own bands
    - Depth grows only with $\ln X$: 10× more of a molecule lifts its band by $2.3\,H$
    - **Why retrieval is hard:** temperature and abundances trade off · bands overlap · weak molecules hide under strong ones
    """)


@app.cell
def _(
    BLUE,
    GREY,
    INK,
    NAMES,
    ORANGE,
    PARAMS,
    alt,
    colors,
    pl,
    styled,
    table,
    wavelength_axis,
):
    cross_sections = table("sim_sigma")
    cross_y = alt.Scale(type="log", domain=[1e-28, 1e-19], nice=False)


    def cross_panel(m, first_column):
        def line(curve, color, dash, width):
            return alt.Chart(cross_sections.filter(pl.col("curve") == curve)).mark_line(color=color, strokeDash=dash, strokeWidth=width, clip=True).encode(
                x=wavelength_axis(), y=alt.Y("sigma:Q", title="cm² per molecule" if first_column else None, scale=cross_y,
                                             axis=alt.Axis(values=[1e-28, 1e-25, 1e-22, 1e-19], format=".0e", labels=first_column)))
        return (line("H2 continuum", GREY, [4, 3], 1.5) + line(m, BLUE, [1, 0], 2)).properties(width=150, height=130, title=NAMES[m])


    fig_cross = styled(alt.hconcat(*[cross_panel(m, i == 0) for i, m in enumerate(PARAMS[1:])], spacing=12)
                       .properties(title="Cross sections in our generator at 1000 K (dashed: H2 background)"))

    ballpark_scale, ballpark_legend = colors({"our data (TauREx)": INK, "our generator": ORANGE}, symbolType="stroke", symbolOpacity=1)
    ballpark_base = alt.Chart(table("sim_ballpark")).encode(
        x=wavelength_axis(), color=alt.Color("source:N", scale=ballpark_scale, legend=ballpark_legend))
    fig_ballpark = styled((
        ballpark_base.mark_area(opacity=0.18).encode(y=alt.Y("q25:Q", title="shape (0 = lowest bin, 1 = highest)"), y2="q75:Q")
        + ballpark_base.mark_line(strokeWidth=2.5).encode(y="q50:Q")
    ).properties(width=560, height=220, title="Generator against our data: median shape and middle 50 % of the spectra"))
    fig_cross
    return (fig_ballpark,)


@app.cell
def _(fig_ballpark):
    fig_ballpark


@app.cell
def _(mo):
    mo.md(r"""
    - Same band positions and overall shape; ours has sharper bands and a lower red end
    - → good enough to develop the **method**, not for statements about real planets

    ### 2.3 Bins and noise

    $$y_i = \underbrace{\frac{1}{\Delta\lambda_i}\int_{\mathrm{bin}\ i} d(\lambda)\,d\lambda}_{\text{average over the bin}} + \;\sigma_i\,\varepsilon_i, \qquad
    \sigma_i = 0.25\;\delta_H\; m\; s(\lambda_i)\,\sqrt{\frac{0.1\ \text{µm}}{\Delta\lambda_i}}, \qquad \varepsilon_i \sim N(0,1)$$

    - $\delta_H = 2\,(R_0/R_\star)^2\,H/R_0$: depth of one scale height · $s(\lambda)$: fewer photons in the red (5500 K star) · $m$: exposure, 0.5–2, random per spectrum
    - Wide bins collect more light → smaller noise
    - **Weak point:** $\delta_H$ contains $T$ → the error bars give the planet away (section 11, slice 015)
    - **Every training spectrum gets a random binning:** resolution, range, gaps, merged and missing bins
    """)


@app.cell
def _(BLUE, alt, pl, styled, table, wavelength_axis):
    layouts = table("layouts").with_columns(label=pl.col("bins").cast(pl.String) + " bins", width=(pl.col("hi") / pl.col("lo")).log())
    layout_chart = alt.Chart(layouts).mark_bar(color=BLUE, stroke="white", strokeWidth=0.5, height=13).encode(
        x=wavelength_axis("lo:Q"), x2="hi:Q",
        y=alt.Y("layout:O", title=None, axis=None),
    ).properties(width=520, height=200, title="10 random binnings (each box = one bin)")
    layout_names = alt.Chart(layouts.group_by("layout", "label").agg(pl.len())).mark_text(align="right", dx=-8, fontSize=12).encode(
        x=alt.value(0), y="layout:O", text="label:N")
    bins_chart = alt.Chart(table("layout_bins").with_columns(zero=pl.lit(0.0))).mark_rect(color=BLUE, stroke="white").encode(
        x=alt.X("lo:Q", title="number of bins", scale=alt.Scale(type="log", domain=[1, 400], nice=False), axis=alt.Axis(values=[1, 3, 10, 30, 100, 300])),
        x2="hi:Q", y=alt.Y("share:Q", title="share of the binnings", axis=alt.Axis(format="%", tickCount=4)), y2="zero:Q",
    ).properties(width=260, height=200, title="Bins per spectrum (median 11)")
    fig_layouts = styled(alt.hconcat(layout_chart + layout_names, bins_chart, spacing=35))
    fig_layouts


@app.cell
def _(mo):
    mo.md(r"""
    ### 2.4 Toy: 2 parameters, exact answer known

    $$y_i = r + a\,\bar f_i + \sigma_i\,\varepsilon_i, \qquad \sigma_i = 0.075\,m\,\sqrt{0.3\ \text{µm}/\Delta\lambda_i}, \qquad r \sim N(1, 0.35^2),\; a \sim N(1, 0.45^2)$$

    - $r$: flat level · $a$: strength of a fixed pattern $f(\lambda)$ (two bands with fine lines), $\bar f_i$ = its average over bin $i$
    - Linear + Gaussian → the correct answer is a **formula**:

    $$\Sigma = \Big(S^{-1} + \sum_i \frac{h_i h_i^\top}{\sigma_i^2}\Big)^{-1}, \qquad \mu = \Sigma\,\Big(S^{-1} m_0 + \sum_i \frac{h_i\,y_i}{\sigma_i^2}\Big), \qquad h_i = \binom{1}{\bar f_i}$$

    - $m_0, S$: prior mean and covariance. It is a **sum over bins** → the idea behind Deep Sets (section 3)
    """)


@app.cell
def _(BLUE, GREY, INK, alt, pl, styled, table):
    toy_truth = table("toy_template").with_columns(depth=1 + pl.col("f"))
    toy_measured = table("toy_bins_example").with_columns(
        center=(pl.col("lo") * pl.col("hi")).sqrt(), low=pl.col("y") - pl.col("sigma"), high=pl.col("y") + pl.col("sigma"))
    toy_x = alt.X("wavelength:Q", title="wavelength (µm)", scale=alt.Scale(type="log", domain=[0.5, 9.5], nice=False), axis=alt.Axis(values=[0.5, 1, 2, 3, 5, 9], format="~g"))
    fig_toy_data = styled((
        alt.Chart(toy_truth).mark_line(color=GREY, strokeWidth=1).encode(x=toy_x, y=alt.Y("depth:Q", title="depth (arbitrary units)", scale=alt.Scale(zero=False)))
        + alt.Chart(toy_measured).mark_rule(color=INK, strokeWidth=1).encode(x="center:Q", y="low:Q", y2="high:Q")
        + alt.Chart(toy_measured).mark_rule(color=BLUE, strokeWidth=3).encode(x="lo:Q", x2="hi:Q", y="y:Q")
    ).properties(width=620, height=190, title="Toy spectrum with r = a = 1 (grey) and one measurement in 24 bins (blue)"))
    fig_toy_data


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. The networks

    ### 3.1 For fixed bins: CNN (sections 5 and 6)
    """)


@app.cell
def _(DATA, mo):
    mo.Html((DATA / "net_cnn.svg").read_text())


@app.cell
def _(mo):
    mo.md(r"""
    - Two branches, added: convolutions see **local shapes**, the dense branch sees **all bins at once**
    - Output per parameter: mean $\mu$ and variance $\sigma^2$ · ensemble of 10 · first version with 10 % dropout after every layer
    - Input must be exactly these 51 bins → no other telescope

    ### 3.2 For any binning: the general structure (sections 7 to 12)
    """)


@app.cell
def _(DATA, mo):
    mo.Html((DATA / "net_pipeline.svg").read_text())


@app.cell
def _(mo):
    mo.md(r"""
    - **Idea:** a spectrum is a *set* of bins. Each bin brings its own position, width and error bar
    - The versions differ mainly in the **encoder**; numbers in the figure: final model
    - The first model (011) had $c$ but not yet $s$

    /// details | The 26 numbers of a token
    With $u = \ln(\lambda/0.5) / \ln(7.8/0.5)$ running from 0 to 1 over the wavelength range:

    - position $2u-1$ · relative width $(\ln(\Delta\lambda/\lambda)+3)/2$ · depth $(y/c-1)/s$ · error bar $\ln(\sigma/(c\,s))$, shifted
    - fine position: $\sin, \cos(2\pi k u)$ for $k = 1, 2, 4, \dots, 512$ (20 numbers)
    - weight $w \propto (c\,s/\sigma)^2$, capped, and $w\,\times$ depth
    ///
    """)


@app.cell
def _(BLUE, INK, ORANGE, alt, colors, styled, table, wavelength_axis):
    planet_scale, planet_legend = colors({"small atmosphere": ORANGE, "medium": BLUE, "large atmosphere": INK}, symbolType="stroke")


    def normalization_panel(field, title, label):
        return alt.Chart(table("normalization")).mark_line(strokeWidth=2).encode(
            x=wavelength_axis(), y=alt.Y(f"{field}:Q", title=label, axis=alt.Axis(tickCount=5)),
            color=alt.Color("planet:N", scale=planet_scale, legend=planet_legend)).properties(width=360, height=170, title=title)


    fig_normalization = styled(alt.hconcat(
        normalization_panel("before", "Before: y/c − 1", "relative depth"),
        normalization_panel("after", "After: (y/c − 1) / s", "normalized depth"), spacing=35))
    fig_normalization


@app.cell
def _(mo):
    mo.md(r"""
    - Feature sizes differ ≈ 20× between planets; after the normalization all spectra look alike to the network

    ### 3.3 The encoders: from $n$ bins to one vector
    """)


@app.cell
def _(DATA, mo):
    mo.Html((DATA / "net_encoders.svg").read_text())


@app.cell
def _(mo):
    mo.md(r"""
    With $t_i$ = token of bin $i$, $h$ = the resulting vector:

    | | formula | |
    |:--|:--|:--|
    | **Deep Sets** | $h = \sum_i \phi(t_i)$ | like the exact toy answer: one term per bin, then a sum |
    | **GRU** | $h_i = \mathrm{GRU}(h_{i-1}, t_i)$ | a memory that walks along the wavelengths, in both directions |
    | **Set Transformer** | $x_i \leftarrow x_i + \sum_j a_{ij}\,V x_j$ | bin $i$ collects information from the bins $j$ that matter for it |

    $$a_{ij} = \frac{\exp\big(Q x_i \cdot K x_j/\sqrt{32}\big)}{\sum_{l} \exp\big(Q x_i \cdot K x_l/\sqrt{32}\big)} \qquad \text{(attention: weights that sum to 1; } Q, K, V \text{ learned)}$$

    - **Why attention helps:** a deep bin means "band" only in comparison with its neighbours; Deep Sets cannot compare bins before the sum
    - Pooling: the same formula, but 4 learned vectors ask instead of the bins
    - None of them depends on the order in which the bins are given
    """)


@app.cell
def _(mo, table):
    def size_row(r):
        return f"| {r['network']} | {r['encoder'] / 1000:,.0f} k | {r['head'] / 1000:,.0f} k | {r['total'] / 1000:,.0f} k | {r['members']} |"


    mo.md("**Sizes** (weights)\n\n| | encoder | output part | one network | networks per ensemble |\n|:--|--:|--:|--:|--:|\n"
          + "\n".join(size_row(r) for r in table("network_sizes").iter_rows(named=True)))


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Training

    **Loss:** negative log-likelihood of the true parameters $\theta$ (standardized). It punishes wrong means *and* wrong error bars:

    $$\text{CNN:}\quad \mathcal L = \sum_{j=1}^{6}\Big[\frac{(\theta_j-\mu_j)^2}{2\sigma_j^2} + \frac12\ln\sigma_j^2\Big] \qquad\qquad
    \text{any binning:}\quad \mathcal L = \tfrac12(\theta-\mu)^\top\Sigma^{-1}(\theta-\mu) + \tfrac12\ln\det\Sigma$$

    **Ensemble of $M$ networks:**

    $$\bar\mu = \frac1M\sum_m \mu_m, \qquad \Sigma_\text{total} = \underbrace{\frac1M\sum_m \Sigma_m}_{\text{noise, ambiguity}} + \underbrace{\frac1M\sum_m (\mu_m-\bar\mu)(\mu_m-\bar\mu)^\top}_{\text{disagreement of the networks}}$$

    | | CNN, fixed bins | any binning (final) |
    |:--|:--|:--|
    | spectra | 67,768, seen 123 times | ≈ 128 million, each seen once |
    | steps × batch | 260,000 × 32 | 250,000 × 512 |
    | optimizer | AdamW, rate up to 10⁻³, restarts | AdamW, rate up to 2·10⁻³, decay at the end |
    | time per ensemble | ≈ 30 min (10 networks) | ≈ 10 h (5 networks) |
    | kept | best validation loss per network | best validation loss of the ensemble |
    """)


@app.cell
def _(BLUE, INK, ORANGE, alt, colors, pl, styled, table):
    curve_scale, curve_legend = colors({"training": ORANGE, "validation": BLUE}, symbolType="stroke")


    def training_column(data, x_field, x_title, x_max, loss_range, title, x_format):
        x = lambda label: alt.X(f"{x_field}:Q", title=label, scale=alt.Scale(domain=[0, x_max], nice=False), axis=alt.Axis(format=x_format, tickCount=5))
        rate = alt.Chart(data).mark_line(color=INK, strokeWidth=1.5).encode(
            x=x(None), y=alt.Y("lr:Q", title="learning rate", axis=alt.Axis(format=".1e", tickCount=3))).properties(width=370, height=70, title=title)
        long = data.unpivot(on=["train", "validation"], index=x_field, variable_name="which", value_name="loss").with_columns(
            pl.col("which").replace({"train": "training"}))
        loss = alt.Chart(long).mark_line(strokeWidth=2, clip=True).encode(
            x=x(x_title), y=alt.Y("loss:Q", title="loss", scale=alt.Scale(domain=loss_range, nice=False)),
            color=alt.Color("which:N", scale=curve_scale, legend=curve_legend)).properties(width=370, height=170)
        return alt.vconcat(rate, loss, spacing=8)


    final_training = table("training_any").filter(pl.col("model") == "Set Transformer (final)")
    fig_training = styled(alt.hconcat(
        training_column(table("training_cnn"), "epoch", "passes through the training data", 123, [-29, -10], "CNN (mean of 10 networks)", "d"),
        training_column(final_training, "step", "steps", 250000, [-1.55, -0.7], "Set Transformer (mean of 5 networks)", "~s"), spacing=35))
    fig_training


@app.cell
def _(mo):
    mo.md(r"""
    - **CNN:** every restart of the learning rate makes the loss jump, the decay afterwards gains more than before
    - **Set Transformer:** fresh spectra all the time → no overfitting; the decay at the end gives the last gain
    - The two losses cannot be compared: other data, other binnings, noise only on the right
    - The saved step is chosen on validation spectra only. But: the model *variants* of section 9 were compared on the **test** spectra → a final number needs a fresh test set
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Honest error bars: drop the dropout
    """)


@app.cell
def _(BLUE, GREY, INK, NAMES, PARAMS, alt, colors, pl, rule, styled, table):
    dropout_scale, dropout_legend = colors({"with dropout": GREY, "without dropout": BLUE, "honest": INK}, symbolType="stroke")
    normal = pl.DataFrame({"pull": [i / 10 for i in range(-40, 41)]}).with_columns(
        density=(-0.5 * pl.col("pull") ** 2).exp() / 2.50663, model=pl.lit("honest"))
    pull_encoding = dict(x=alt.X("pull:Q", title="pull = (predicted − true) / error bar"), y=alt.Y("density:Q", title=None, axis=alt.Axis(labels=False, ticks=False)),
                         color=alt.Color("model:N", scale=dropout_scale, legend=dropout_legend))
    pull_chart = (
        alt.Chart(table("dropout_pulls")).mark_line(strokeWidth=2.5, interpolate="monotone").encode(**pull_encoding)
        + alt.Chart(normal).mark_line(strokeWidth=1.5, strokeDash=[4, 3]).encode(**pull_encoding)
    ).properties(width=360, height=240, title="Are the error bars the right size?")

    order_names = [NAMES[p] for p in PARAMS]
    rmse_mean = table("dropout_rmse").group_by("name").agg(pl.mean("change"))
    rmse_base = alt.Chart(rmse_mean).encode(y=alt.Y("name:N", sort=order_names, title=None), x=alt.X("change:Q", title=None, axis=None, scale=alt.Scale(domain=[-0.75, 0])))
    rmse_chart = (
        rmse_base.mark_bar(color=BLUE, height=18)
        + rmse_base.mark_text(align="right", dx=-5, fontSize=13, color=INK).encode(text=alt.Text("change:Q", format=".0%"))
        + rule(0, "x")
    ).properties(width=300, height=240, title="Error without dropout, relative to with")
    fig_dropout = styled(alt.hconcat(pull_chart, rmse_chart, spacing=40))
    fig_dropout
    return (order_names,)


@app.cell
def _(mo):
    mo.md(r"""
    - **With dropout:** 92–99 % of the truths inside 1σ (should be 68 %) → error bars 2–3× too wide
    - **Without:** 66–70 %, and 15–62 % smaller errors
    - The *combined* ensemble is still a bit too wide → one correction factor per parameter fixes it
    - Planned remedy, **repulsion**: no gain on spectra like the training spectra
    - Left: single networks, all 6 parameters; right: ensembles, mean of 3 repeats
    """)


@app.cell
def _(mo, pl, table):
    accuracy = table("accuracy")


    def accuracy_row(label):
        r = {x["parameter"]: x for x in accuracy.filter(pl.col("range") == label).iter_rows(named=True)}
        molecules = " | ".join(f"{r[m]['typical']:.3f}" for m in ("H2O", "CO2", "CH4", "CO", "NH3"))
        return f"| {label} | {r['T']['spectra']:,} | {r['T']['typical']:.0f} K | {r['T']['sigma']:.0f} K | {molecules} |"


    mo.md("**How accurate?** Typical error on the test spectra (no noise), without dropout\n\n"
          "| true temperature | spectra | T | T error bar | H₂O | CO₂ | CH₄ | CO | NH₃ |\n|:--|--:|--:|--:|--:|--:|--:|--:|--:|\n"
          + "\n".join(accuracy_row(x) for x in accuracy["range"].unique(maintain_order=True))
          + "\n\n- Molecules in log₁₀ units: 0.005 ≈ 1 %. So small only because these spectra have **no noise**"
          + "\n- *T* fails above 3000 K: few training spectra there (2 %); they alone make the overall RMSE ≈ 55 K"
          + "\n- Typical error = median, scaled so that it equals 1σ for a bell curve")


@app.cell
def _(BLUE, GREY, ORANGE, alt, colors, pl, rule, styled, table):
    train_size = table("train_size").group_by("name", "parameter", "spectra").agg(pl.mean("rmse"), pl.mean("pull")).sort("spectra")
    full_size = train_size.filter(pl.col("spectra") == 67745).select("parameter", full="rmse")
    train_size = train_size.join(full_size, on="parameter").with_columns(
        ratio=pl.col("rmse") / pl.col("full"),
        series=pl.when(pl.col("parameter") == "T").then(pl.lit("Temperature")).when(pl.col("parameter") == "CO").then(pl.lit("CO")).otherwise(pl.lit("other molecules")))
    size_scale, size_legend = colors({"Temperature": BLUE, "CO": ORANGE, "other molecules": GREY}, symbolType="stroke")


    def size_panel(field, title, scale, values):
        return alt.Chart(train_size).mark_line(strokeWidth=2.2, point=alt.OverlayMarkDef(size=45)).encode(
            x=alt.X("spectra:Q", title="training spectra", scale=alt.Scale(type="log", domain=[900, 75000], nice=False), axis=alt.Axis(values=[1000, 3000, 10000, 30000], format="~s")),
            y=alt.Y(f"{field}:Q", title=None, scale=scale, axis=alt.Axis(values=values, format="~g")),
            detail="name:N", color=alt.Color("series:N", scale=size_scale, legend=size_legend),
            tooltip=["name", "spectra", alt.Tooltip(f"{field}:Q", format=".2f")]).properties(width=360, height=200, title=title)


    fig_size = styled(alt.hconcat(
        size_panel("ratio", "Error, relative to all 67,745 spectra", alt.Scale(type="log", domain=[0.9, 16], nice=False), [1, 2, 4, 8, 16]),
        size_panel("pull", "Spread of the pulls, single networks (1 = honest)", alt.Scale(domain=[0.9, 1.6], nice=False), [1, 1.2, 1.4, 1.6]) + rule(1), spacing=35))
    fig_size


@app.cell
def _(mo):
    mo.md(r"""
    - **How many spectra are needed?** Molecules still improve at 68,000; *T* hardly (dominated by the few hottest planets)
    - **Below ≈ 10,000 spectra** single networks are too sure of themselves
    - Mean of 3 repeats, same training recipe at every size
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Away from the training data: error bars too small, repulsion helps
    Test: remove all planets in a temperature range from training, then predict exactly those.
    """)


@app.cell
def _(BLUE, GREY, INK, NAMES, alt, colors, pl, styled, table):
    hot_removed = table("hot_removed")
    hot_scale, hot_legend = colors({"typical error": INK, "typical error bar": BLUE}, symbolType="stroke")


    def hot_panel(p, low, high):
        d = hot_removed.filter(pl.col("parameter") == p).unpivot(on=["error", "sigma"], index="T", variable_name="which", value_name="size").with_columns(
            pl.col("which").replace({"error": "typical error", "sigma": "typical error bar"}))
        x_scale = alt.Scale(type="log", domain=[380, 4000], nice=False)
        region = alt.Chart(pl.DataFrame({"T": [2000], "b": [4000]})).mark_rect(color=GREY, opacity=0.2).encode(x=alt.X("T:Q", scale=x_scale), x2="b:Q")
        lines = alt.Chart(d).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=40)).encode(
            x=alt.X("T:Q", title="true temperature (K)", scale=x_scale, axis=alt.Axis(values=[500, 1000, 2000, 4000], format="d")),
            y=alt.Y("size:Q", title="K" if p == "T" else "log X", scale=alt.Scale(type="log", domain=[low, high], nice=False), axis=alt.Axis(tickCount=4, format="~g")),
            color=alt.Color("which:N", scale=hot_scale, legend=hot_legend), tooltip=["which", alt.Tooltip("T:Q", format=".0f"), alt.Tooltip("size:Q", format=".3g")])
        return (region + lines).properties(width=235, height=180, title=NAMES[p])


    fig_hot = styled(alt.hconcat(hot_panel("T", 0.5, 1500), hot_panel("CO2", 0.002, 0.8), hot_panel("CO", 0.002, 0.8), spacing=20)
                     .properties(title="Planets above 2000 K (shaded) removed from training"))
    fig_hot


@app.cell
def _(mo):
    mo.md(r"""
    - Inside the training range the error bars cover the errors; in the shaded range the **errors grow faster than the error bars**

    **The remedy, repulsion:** one more term in the loss. At spectra $x$ *from the removed range* (their parameters are not needed):

    $$\mathcal L_\text{rep} = \frac{\beta}{N}\sum_{m}\ln\sum_{m'}\exp\Big(-\frac{|\mu_m(x)-\mu_{m'}(x)|^2}{h}\Big)$$

    - Small when the networks differ → they are pushed apart exactly where they have no data
    - $\beta$: strength · $N$: number of training spectra · $h$: distance at which the push fades out · hot planets: one such term per parameter
    """)


@app.cell
def _(
    BLUE,
    GREY,
    INK,
    ORANGE,
    alt,
    colors,
    order_names,
    pl,
    rule,
    styled,
    table,
):
    gap_data = table("gap_spectra").with_columns(lo=pl.col("error") - pl.col("sigma"), hi=pl.col("error") + pl.col("sigma"))
    gap_x = alt.X("T:Q", title="true temperature (K)", scale=alt.Scale(domain=[700, 1500], nice=False))
    gap_y = alt.Y("error:Q", title="predicted − true T (K)", scale=alt.Scale(domain=[-10, 22]))
    gap_region = alt.Chart(pl.DataFrame({"T": [1000], "b": [1200]})).mark_rect(color=GREY, opacity=0.2).encode(x=gap_x, x2="b:Q")
    gap_label = alt.Chart(pl.DataFrame({"T": [1100], "error": [20.5]})).mark_text(fontSize=12, color=INK).encode(x="T:Q", y="error:Q", text=alt.value("not in training"))
    gap_chart = (
        gap_region
        + alt.Chart(gap_data).mark_rule(color=BLUE, opacity=0.35, clip=True).encode(x=gap_x, y=alt.Y("lo:Q", title="predicted − true T (K)"), y2="hi:Q")
        + alt.Chart(gap_data).mark_circle(color=INK, size=14, opacity=0.8, clip=True).encode(
            x=gap_x, y=gap_y, tooltip=[alt.Tooltip("T:Q", format=".0f"), alt.Tooltip("error:Q", format=".1f"), alt.Tooltip("sigma:Q", format=".1f")])
        + rule(0)
        + gap_label
    ).properties(width=390, height=250, title="Gap at 1000–1200 K: all networks wrong together")

    rep_scale, rep_legend = colors({"plain ensemble": GREY, "repulsion at the new spectra": ORANGE})


    def repulsion_panel(region, title, height):
        d = table("repulsion").filter(pl.col("region") == region)
        wide = d.pivot(on="model", index="name", values="w").rename({"plain ensemble": "before", "repulsion at the new spectra": "after"})
        y = alt.Y("name:N", sort=order_names, title=None)
        x_scale = alt.Scale(type="log", domain=[0.4, 4.5], nice=False)
        link = alt.Chart(wide).mark_rule(color=GREY, strokeWidth=2, opacity=0.6).encode(y=y, x=alt.X("before:Q", scale=x_scale), x2="after:Q")
        dots = alt.Chart(d).mark_circle(size=130, opacity=1).encode(
            y=y, x=alt.X("w:Q", scale=x_scale, title="error bar too small by a factor of … (1 = honest)" if region == "band" else None,
                         axis=alt.Axis(values=[0.5, 1, 2, 3, 4], format="~g")),
            color=alt.Color("model:N", scale=rep_scale, legend=rep_legend), tooltip=["name", "model", alt.Tooltip("w:Q", format=".2f")])
        return (rule(1, "x", INK) + link + dots).properties(width=290, height=height, title=title)


    fig_away = styled(alt.hconcat(
        gap_chart,
        alt.vconcat(repulsion_panel("hot", "Hot planets (> 2000 K) removed", 150), repulsion_panel("band", "Gap removed", 30), spacing=14),
        spacing=30,
    ))
    fig_away


@app.cell
def _(mo):
    mo.md(r"""
    - In the gap: *T* ≈ 10 K too high for **all** networks; they agree, so the error bar stays small. WASP-39b lies in this range
    - **Where** repulsion acts matters: on the training spectra no effect, **on the new spectra it helps**
    - Hot planets: close to honest, CO still 2× too small. Gap: overshoots, now 2× too wide
    - Caveat: strength tuned on the same removed planets; a third, untouched range is still to be tested

    ## 7. One network for any binning: it works
    Every telescope delivers other wavelength bins. Usual networks only accept the bins they were trained on.
    """)


@app.cell
def _(BLUE, GREY, INK, alt, pl, styled, table, wavelength_axis):
    planet_truth = table("binnings_truth")
    planet_bins = table("binnings").with_columns(
        center=(pl.col("lo") * pl.col("hi")).sqrt(), low=pl.col("depth") - pl.col("sigma"), high=pl.col("depth") + pl.col("sigma"))
    depth_axis = alt.Y("depth:Q", title="depth (%)", scale=alt.Scale(domain=[1.32, 1.76], nice=False))


    def binning_panel(name):
        d = planet_bins.filter(pl.col("binning") == name)
        line = alt.Chart(planet_truth).mark_line(color=GREY, strokeWidth=1).encode(x=wavelength_axis(), y=depth_axis)
        widths = alt.Chart(d).mark_rule(color=BLUE, strokeWidth=3).encode(x="lo:Q", x2="hi:Q", y="depth:Q")
        errors = alt.Chart(d).mark_rule(color=INK, strokeWidth=1).encode(x="center:Q", y="low:Q", y2="high:Q")
        return (line + errors + widths).properties(width=350, height=140, title=name)


    panel_names = planet_bins["binning"].unique(maintain_order=True).to_list()
    fig_binnings = styled(alt.vconcat(
        alt.hconcat(*[binning_panel(n) for n in panel_names[:2]]), alt.hconcat(*[binning_panel(n) for n in panel_names[2:]])
    ).properties(title="One simulated planet, four binnings (blue: bins, grey: truth without noise)"))
    fig_binnings
    return (panel_names,)


@app.cell
def _(BLUE, INK, NAMES, PARAMS, alt, panel_names, pl, styled, table):
    answers = table("binnings_answer").with_columns(low=pl.col("mean") - pl.col("sd"), high=pl.col("mean") + pl.col("sd"))
    answer_ranges = {"T": [500, 2600], "H2O": [-9, -3], "CO2": [-9, -4], "CH4": [-9, -3], "CO": [-6.5, -3], "NH3": [-9, -4]}


    def answer_panel(p, first_column):
        d = answers.filter(pl.col("parameter") == p)
        y = alt.Y("binning:N", sort=panel_names, title=None, axis=alt.Axis(labelLimit=160, ticks=False) if first_column else None)
        scale = alt.Scale(domain=answer_ranges[p], nice=False)
        truth = alt.Chart(d.head(1)).mark_rule(color=INK, strokeDash=[4, 3], strokeWidth=2).encode(x=alt.X("true:Q", scale=scale))
        bars = alt.Chart(d).mark_rule(color=BLUE, strokeWidth=2).encode(y=y, x=alt.X("low:Q", scale=scale, title=None, axis=alt.Axis(tickCount=4)), x2="high:Q")
        dots = alt.Chart(d).mark_circle(color=BLUE, size=80, opacity=1).encode(
            y=y, x=alt.X("mean:Q", scale=scale), tooltip=["binning", alt.Tooltip("mean:Q", format=".2f"), alt.Tooltip("sd:Q", format=".2f"), alt.Tooltip("true:Q", format=".2f")])
        return (truth + bars + dots).properties(width=235, height=85, title=NAMES[p] + (" (K)" if p == "T" else " (log X)"))


    fig_answers = styled(alt.vconcat(alt.hconcat(*[answer_panel(p, i == 0) for i, p in enumerate(PARAMS[:3])]), alt.hconcat(*[answer_panel(p, i == 0) for i, p in enumerate(PARAMS[3:])]))
                         .properties(title="The answers of the same network for these four measurements (dashed: truth)"))
    fig_answers


@app.cell
def _(mo):
    mo.md(r"""
    - Same planet, other bins, new noise → **answers agree within their error bars**
    - CO₂ and NH₃ have strong bands here: sharp answers. H₂O hides under them: wide error bar, 1.1–1.6σ too low in all four
    """)


@app.cell
def _(BLUE, GREY, INK, ORANGE, alt, colors, pl, rule, styled, table):
    rbar = table("rbar")
    model_colors = {"Ariel-only network": ORANGE, "Deep Sets (011)": GREY, "Set Transformer (final)": BLUE}
    model_scale, model_legend = colors(model_colors)
    test_sets = {"ariel": "Ariel bins", "merged": "Ariel, pairs merged", "F": "random bins", "C2": "much finer bins"}
    rbar_sets = rbar.filter(pl.col("set").is_in(list(test_sets))).with_columns(
        label=pl.col("set").replace_strict(test_sets), shown=pl.min_horizontal("error", pl.lit(1.15)))
    rbar_x = alt.X("label:N", sort=list(test_sets.values()), title=None, axis=alt.Axis(labelAngle=0, labelLimit=140))
    rbar_base = alt.Chart(rbar_sets).encode(x=rbar_x, xOffset=alt.XOffset("model:N", sort=list(model_colors)))
    rbar_bars = rbar_base.mark_bar(cornerRadiusEnd=3, width=20).encode(
        y=alt.Y("shown:Q", title="error (1 = guessing)", scale=alt.Scale(domain=[0, 1.25]), axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1], format="~g")),
        color=alt.Color("model:N", scale=model_scale, legend=model_legend), tooltip=["model", "label", alt.Tooltip("error:Q", format=".3f")])
    rbar_text = rbar_base.transform_filter("datum.error > 1.15").mark_text(dy=-8, fontSize=12, color=INK).encode(
        y="shown:Q", text=alt.Text("error:Q", format=",.0f"))
    sets_chart = (rbar_bars + rbar_text + rule(1)).properties(width=440, height=240, title="Error per kind of binning (cut-off bars: value on top)")

    scan = rbar.filter(pl.col("set").str.contains(r"^S\d") & (pl.col("model") != "Ariel-only network")).with_columns(bins=pl.col("set").str.slice(1).cast(pl.Int64))
    trained = alt.Chart(pl.DataFrame({"a": [1], "b": [280]})).mark_rect(color=GREY, opacity=0.15).encode(x="a:Q", x2="b:Q")
    scan_chart = (
        trained
        + alt.Chart(scan).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=35), clip=True).encode(
            x=alt.X("bins:Q", title="number of bins (shaded: seen in training)", scale=alt.Scale(type="log", domain=[1, 1300], nice=False), axis=alt.Axis(values=[1, 3, 10, 30, 100, 300, 1000], format="~g")),
            y=alt.Y("error:Q", title=None, scale=alt.Scale(domain=[0, 1.25]), axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1], format="~g")),
            color=alt.Color("model:N", scale=model_scale, legend=model_legend), tooltip=["model", "bins", alt.Tooltip("error:Q", format=".3f")])
        + rule(1)
    ).properties(width=290, height=240, title="Error vs number of bins")
    fig_rbar = styled(alt.hconcat(sets_chart, scan_chart, spacing=25))
    fig_rbar


@app.cell
def _(mo):
    mo.md(r"""
    - **Ariel bins:** as good as a network trained only for them (0.417 vs 0.415)
    - **Other bins:** the Ariel-only network is useless, ours just works
    - **Finer than ever seen:** the Set Transformer stays reasonable, the older Deep Sets model breaks

    **Does it notice unfamiliar binnings?** Measure = disagreement $D$ of the 5 networks, in units of their error bars:

    $$D^2 = \frac15\sum_m (\mu_m-\bar\mu)^\top\,\bar\Sigma^{-1}(\mu_m-\bar\mu), \qquad \bar\Sigma = \frac15\sum_m\Sigma_m$$
    """)


@app.cell
def _(BLUE, GREY, INK, alt, pl, rule, styled, table):
    warned = alt.Chart(pl.DataFrame({"a": [1], "b": [280]})).mark_rect(color=GREY, opacity=0.15).encode(x="a:Q", x2="b:Q")
    warning_line = alt.Chart(table("warning")).mark_line(color=BLUE, strokeWidth=2.5, point=alt.OverlayMarkDef(size=45, color=BLUE)).encode(
        x=alt.X("bins:Q", title="number of bins (shaded: seen in training)", scale=alt.Scale(type="log", domain=[1, 1300], nice=False), axis=alt.Axis(values=[1, 3, 10, 30, 100, 300, 1000], format="~g")),
        y=alt.Y("flagged:Q", title="spectra with a warning", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5)),
        tooltip=["bins", alt.Tooltip("flagged:Q", format=".0%")])
    warning_note = alt.Chart(pl.DataFrame({"bins": [1.15], "flagged": [0.17]})).mark_text(align="left", fontSize=12, color=INK).encode(
        x="bins:Q", y="flagged:Q", text=alt.value("dashed: 5 % false alarms, by construction"))
    fig_warning = styled((warned + warning_line + rule(0.05) + warning_note).properties(width=560, height=190, title="Warning = D above its 95 % level on normal random binnings"))
    fig_warning


@app.cell
def _(mo):
    mo.md(r"""
    - Quiet inside the training range, loud far outside (29 % at 800 bins, 83 % at 1200)
    - It means **"unfamiliar", not "wrong"**: the error at 1200 bins is still normal (plot above); Ariel bins: 17 % warnings, predictions fine
    - Needs no truth → usable on real spectra
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. Is the answer *correct*? Toy with a known exact answer
    """)


@app.cell
def _(BLUE, GREY, INK, alt, colors, pl, styled, table):
    toy_scale, toy_legend = colors({"network": BLUE, "exact answer": INK}, symbolType="stroke")
    ellipses = table("toy_ellipses")


    def toy_layers(data, encoding):
        """Network as a solid line, exact answer dashed on top."""
        return alt.layer(*[
            alt.Chart(data.filter(pl.col("who") == who)).mark_line(strokeWidth=width, strokeDash=dash, clip=True).encode(
                color=alt.Color("who:N", scale=toy_scale, legend=toy_legend), **encoding)
            for who, width, dash in (("network", 4, [1, 0]), ("exact answer", 1.8, [5, 4]))
        ])


    def ellipse_panel(name):
        return toy_layers(ellipses.filter(pl.col("panel") == name), dict(
            x=alt.X("r:Q", title="parameter 1", scale=alt.Scale(domain=[0.85, 1.3], nice=False), axis=alt.Axis(tickCount=4)),
            y=alt.Y("a:Q", title="parameter 2" if name.startswith("20") else None, scale=alt.Scale(domain=[0.3, 1.8], nice=False), axis=alt.Axis(tickCount=4)),
            order="k:Q")).properties(width=130, height=200, title=name)


    toy_trained = alt.Chart(pl.DataFrame({"a": [1], "b": [294]})).mark_rect(color=GREY, opacity=0.15).encode(x="a:Q", x2="b:Q")
    toy_scan = (toy_trained + toy_layers(table("toy_bins"), dict(
        x=alt.X("bins:Q", title="number of bins (shaded: seen in training)", scale=alt.Scale(type="log", domain=[1, 1300], nice=False), axis=alt.Axis(values=[1, 10, 100, 1000], format="~g")),
        y=alt.Y("error:Q", title="error (1 = guessing)", scale=alt.Scale(domain=[0, 1.1]))))).properties(width=270, height=200, title="Error vs number of bins")
    fig_toy = styled(alt.hconcat(*[ellipse_panel(n) for n in ("20 bins", "4 bins", "1 bin")], toy_scan, spacing=18)
                     .properties(title="Same spectrum in 20, 4 and 1 bins: 68 % region of the two parameters"))
    fig_toy


@app.cell
def _(mo):
    mo.md(r"""
    - Network = exact answer, incl. the tilt (correlation), although it never saw the exact answer
    - Inside the training range within ≈ 1 % of the best possible error
    - Far outside it breaks, **but we notice**: the 5 networks disagree (89 % of spectra flagged at 500 bins, ≈ 100 % from 800)
    - Price: ≈ 500 million simulated spectra → cheap spectra are essential

    ## 9. What made it better, and what did not
    """)


@app.cell
def _(BLUE, GREY, INK, alt, pl, rule, styled, table):
    variants = table("variants").group_by("variant", "set", maintain_order=True).agg(pl.mean("change"))
    variant_order = ["Set Transformer", "recurrent network (GRU)", "wider Deep Sets", "normalized input", "deeper Deep Sets"]


    def variant_panel(set_name, title, first):
        base = alt.Chart(variants.filter(pl.col("set") == set_name)).encode(
            y=alt.Y("variant:N", sort=variant_order, title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False) if first else None),
            x=alt.X("change:Q", axis=None, scale=alt.Scale(domain=[-0.062, 0])))
        bars = base.mark_bar(height=18).encode(
            color=alt.condition(alt.datum.variant == "Set Transformer", alt.value(BLUE), alt.value(GREY)),
            tooltip=["variant", alt.Tooltip("change:Q", format=".1%")])
        return (bars + base.mark_text(align="right", dx=-5, fontSize=13, color=INK).encode(text=alt.Text("change:Q", format=".1%")) + rule(0, "x")
                ).properties(width=260, height=160, title=title)


    fig_variants = styled(alt.hconcat(variant_panel("ariel", "Ariel bins", True), variant_panel("A", "random bins", False), spacing=30)
                          .properties(title="Change of the error against the first model (Deep Sets, 011)"))
    fig_variants


@app.cell
def _(mo):
    mo.md(r"""
    - **Helped:** scaling every spectrum to the same size (included in all five bars) · **attention** between the bins (Set Transformer)
    - **Did not help (≤ 1 %):** 2.5× more steps · 4.6× bigger model · restarts, other learning rates, smaller batches · more ensemble members
    - → probably close to what the spectra allow; not proven yet
    - From the error-bar work, also no gain: repulsion on the training spectra · random subsets of the data per network (bootstrap) · random priors · constant learning rate

    ## 10. How good is the final model?
    """)


@app.cell
def _(BLUE, GREY, INK, NAMES, PARAMS, alt, pl, styled, table):
    final_points, final_bands = table("final_points"), table("final_bands")
    ranges = {"T": [0, 4000], "H2O": [-9, -3], "CO2": [-9, -4], "CH4": [-9, -3], "CO": [-6, -3], "NH3": [-9, -4]}


    def final_panel(p):
        scale = alt.Scale(domain=ranges[p], nice=False)
        axis = alt.Axis(tickCount=4, format="~s" if p == "T" else "~g")
        here = pl.col("parameter") == p
        dots = alt.Chart(final_points.filter(here)).mark_circle(size=7, opacity=0.25, color=INK, clip=True).encode(
            x=alt.X("true:Q", scale=scale, axis=axis, title="true"), y=alt.Y("predicted:Q", scale=scale, axis=axis, title="predicted"))
        band = alt.Chart(final_bands.filter(here)).mark_area(color=BLUE, opacity=0.25, clip=True).encode(x="true:Q", y=alt.Y("q16:Q", scale=scale, title="predicted"), y2="q84:Q")
        line = alt.Chart(final_bands.filter(here)).mark_line(color=BLUE, strokeWidth=2.5, clip=True).encode(x="true:Q", y=alt.Y("q50:Q", scale=scale))
        perfect = alt.Chart(pl.DataFrame({"v": ranges[p]})).mark_line(color=GREY, strokeDash=[4, 3]).encode(x=alt.X("v:Q", scale=scale), y=alt.Y("v:Q", scale=scale))
        return (perfect + dots + band + line).properties(width=200, height=170, title=NAMES[p] + (" (K)" if p == "T" else " (log X)"))


    fig_final = styled(alt.vconcat(alt.hconcat(*[final_panel(p) for p in PARAMS[:3]]), alt.hconcat(*[final_panel(p) for p in PARAMS[3:]])))
    fig_final


@app.cell
def _(mo):
    mo.md(r"""
    - Dots: 1000 noisy test spectra, Ariel bins · blue: median and 68 % range · dashed: perfect
    - **Temperature** follows the truth; **molecules** are good when there is enough of them
    - **Flat at the low end = physics:** too little of a molecule leaves no trace → only an upper limit possible
    """)


@app.cell
def _(BLUE, INK, NAMES, ORANGE, PARAMS, alt, colors, pl, styled, table):
    final_pull_scale, final_pull_legend = colors({"Ariel bins": BLUE, "random bins": ORANGE, "honest": INK}, symbolType="stroke")
    final_pulls = table("final_pulls").with_columns(which=pl.col("set").replace_strict({"ariel": "Ariel bins", "A": "random bins"}))
    bell = pl.DataFrame({"pull": [i / 10 for i in range(-40, 41)]}).with_columns(density=(-0.5 * pl.col("pull") ** 2).exp() / 2.50663, which=pl.lit("honest"))


    def final_pull_panel(p, bottom):
        encoding = dict(x=alt.X("pull:Q", title="pull" if bottom else None, axis=alt.Axis(values=[-4, -2, 0, 2, 4])), y=alt.Y("density:Q", title=None, axis=None),
                        color=alt.Color("which:N", scale=final_pull_scale, legend=final_pull_legend))
        return (
            alt.Chart(final_pulls.filter(pl.col("parameter") == p)).mark_line(strokeWidth=2).encode(**encoding)
            + alt.Chart(bell).mark_line(strokeWidth=1.5, strokeDash=[4, 3]).encode(**encoding)
        ).properties(width=235, height=105, title=NAMES[p])


    fig_pulls = styled(alt.vconcat(alt.hconcat(*[final_pull_panel(p, False) for p in PARAMS[:3]]), alt.hconcat(*[final_pull_panel(p, True) for p in PARAMS[3:]]))
                       .properties(title="Are the final error bars honest? pull = (predicted − true) / error bar"))
    fig_pulls


@app.cell
def _(mo):
    mo.md(r"""
    - **Error bars roughly right:** 66–71 % inside 1σ on Ariel bins, 61–71 % on random bins (ideal 68 %)
    - Molecules: flatter top than the bell curve. The true answer is often "anything below this limit", our output is always a Gaussian

    ## 11. What does the network look at?
    """)


@app.cell
def _(BLUE, GREY, NAMES, PARAMS, alt, pl, styled, table, wavelength_axis):
    importance, molecule_bands = table("ig"), table("bands")


    def importance_panel(p, first_column):
        here = pl.col("parameter") == p
        bars = alt.Chart(importance.filter(here)).mark_rect(color=BLUE, opacity=0.75).encode(
            x=wavelength_axis("lo:Q"), x2="hi:Q", y=alt.Y("importance:Q", title="importance" if first_column else None, axis=alt.Axis(labels=False, ticks=False, grid=False)), y2=alt.datum(0))
        lines = alt.Chart(molecule_bands.filter(here & (pl.col("wavelength") < 7.8))).mark_rule(color="#555555", strokeDash=[3, 3]).encode(x="wavelength:Q")
        return (bars + lines if p != "T" else bars).properties(width=215, height=95, title=NAMES[p])


    fig_importance = styled(alt.vconcat(
        alt.hconcat(*[importance_panel(p, i == 0) for i, p in enumerate(PARAMS[:3])]), alt.hconcat(*[importance_panel(p, i == 0) for i, p in enumerate(PARAMS[3:])])
    ).properties(title="Which wavelengths drive each prediction (dashed: absorption bands of the molecule)"))
    _ = GREY
    fig_importance


@app.cell
def _(BLUE, GREY, INK, ORANGE, alt, pl, rule, styled, table):
    sigma_scan = table("sigma_scan").with_columns(
        series=pl.when(pl.col("parameter") == "T").then(pl.lit("Temperature")).when(pl.col("parameter") == "CO").then(pl.lit("CO")).otherwise(pl.lit("other molecules")))
    sigma_x = alt.X("k:Q", title="error bars given to the network × …", scale=alt.Scale(type="log", domain=[0.5, 2], nice=False), axis=alt.Axis(values=[0.5, 0.71, 1, 1.41, 2], format="~g"))
    sigma_scale = alt.Scale(domain=["Temperature", "CO", "other molecules"], range=[BLUE, ORANGE, GREY])
    sigma_lines = alt.Chart(sigma_scan).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=45)).encode(
        x=sigma_x, y=alt.Y("shift:Q", title="shift of the prediction (prior widths)"), detail="parameter:N",
        color=alt.Color("series:N", scale=sigma_scale, legend=alt.Legend(orient="top", title=None)),
        tooltip=["name", alt.Tooltip("k:Q", format=".2f"), alt.Tooltip("shift:Q", format="+.3f")])
    sigma_notes = alt.Chart(pl.DataFrame({"k": [0.5, 2.0], "shift": [-0.111, 0.144], "text": ["−74 K", "+96 K"], "side": ["l", "r"]}))
    sigma_text = (
        sigma_notes.transform_filter("datum.side == 'l'").mark_text(align="left", dx=10, dy=6, fontSize=13, color=INK).encode(x="k:Q", y="shift:Q", text="text:N")
        + sigma_notes.transform_filter("datum.side == 'r'").mark_text(align="right", dx=-12, dy=-4, fontSize=13, color=INK).encode(x="k:Q", y="shift:Q", text="text:N")
    )
    fig_sigma = styled((rule(0) + sigma_lines + sigma_text).properties(width=420, height=240, title="Same spectra, only the stated error bars changed"))
    fig_sigma


@app.cell
def _(mo):
    mo.md(r"""
    - **Importance** (top) = integrated gradients: how much of the prediction $f$ comes from bin $i$, on the way from a flat spectrum $b$ to the real one $y$:
      $\mathrm{IG}_i = (y_i-b)\int_0^1 \frac{\partial f}{\partial y_i}\big(b+\alpha(y-b)\big)\,d\alpha$, shown as mean absolute value per wavelength interval
    - **Good:** molecule predictions come mostly from that molecule's absorption bands (H2O: also from below 1 µm)
    - **Bad:** *T* and CO move when only the error bars change. They should not
    - (× 0.5 is outside the training range for most spectra; × 1.4 and × 2 are mostly inside)
    - Why: in our generator the noise grows with the size of the atmosphere → error bars give the planet away
    - Real error bars come from star and instrument → **must be fixed before WASP-39b** (slice 015)

    ## 12. WASP-39b: a first look, *not* a result
    """)


@app.cell
def _(BLUE, INK, NAMES, alt, pl, styled, table, wavelength_axis):
    wasp_line = alt.Chart(table("wasp_spectrum")).mark_line(color=INK, strokeWidth=1.2).encode(
        x=wavelength_axis(), y=alt.Y("depth:Q", title="transit depth (%)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("wavelength:Q", format=".2f"), alt.Tooltip("depth:Q", format=".3f")]).properties(width=330, height=250, title="Observed spectrum (JWST)")
    wasp = table("wasp_scan").with_columns(low=pl.col("mean") - pl.col("sd"), high=pl.col("mean") + pl.col("sd"))


    def wasp_panel(p, bottom):
        base = alt.Chart(wasp.filter(pl.col("parameter") == p)).encode(
            x=alt.X("k:Q", title="assumed error bars × …" if bottom else None, scale=alt.Scale(type="log", domain=[0.25, 4], nice=False), axis=alt.Axis(values=[0.25, 0.5, 1, 2, 4], format="~g")))
        band = base.mark_area(color=BLUE, opacity=0.2).encode(y=alt.Y("low:Q", title=None, scale=alt.Scale(domain=[500, 2600] if p == "T" else [-9, -4], nice=False), axis=alt.Axis(tickCount=4)), y2="high:Q")
        line = base.mark_line(color=BLUE, strokeWidth=2.5, point=alt.OverlayMarkDef(size=30, color=BLUE)).encode(
            y="mean:Q", tooltip=[alt.Tooltip("k:Q", format=".2f"), alt.Tooltip("mean:Q", format=".2f"), alt.Tooltip("sd:Q", format=".2f")])
        return (band + line).properties(width=175, height=95, title=NAMES[p] + (" (K)" if p == "T" else " (log X)"))


    fig_wasp = styled(alt.hconcat(wasp_line, alt.vconcat(
        alt.hconcat(wasp_panel("T", False), wasp_panel("H2O", False)), alt.hconcat(wasp_panel("CO2", True), wasp_panel("CO", True))), spacing=25))
    fig_wasp


@app.cell
def _(mo):
    mo.md(r"""
    - Our file has **no error bars** → assumed, then scaled by ¼ … 4
    - H₂O and CO₂ hardly move; **temperature: 1200–1800 K, depending on the assumption**
    - Simplified generator, guessed bin edges, mostly outside the training range → numbers not trustworthy yet

    ## 13. Noise independent of the planet (slice 015)
    *Running now; results come here.*

    ## 14. Where we stand

    **Works**

    - Calibrated, accurate networks on spectra like the training spectra
    - One network for any binning, on simulated spectra

    **Open**

    - Real noise (slice 015) → then WASP-39b again, with its real error bars
    - Error bars far from the training data: repulsion setting still to be confirmed on an untouched range
    - Are we at the limit of what the spectra allow? Needs a classical retrieval to compare with
    - **Next phase: the actual simulator** instead of our simplified generator

    ## 15. Questions one might ask

    /// details | Why simulated spectra and not real ones?
    For real planets the true parameters are unknown, and there are far too few spectra to train on.
    ///

    /// details | How do you know that the error bars are right?
    - On simulated spectra the truth is known: count how often it lies inside (sections 5, 10)
    - In the toy: direct comparison with the exact answer (section 8)
    - On real spectra: not checkable this way; only the warning $D$ (section 7)
    ///

    /// details | Do the error bars include errors of the simulator?
    **No.** If the simulator is wrong (clouds, cross sections, noise), the networks do not know it. One more reason to use the actual simulator next.
    ///

    /// details | Is it as good as a classical retrieval?
    Not compared yet. Only the toy has an exact reference. On the generator this needs a sampler (MCMC) on some test spectra: planned.
    ///

    /// details | Why a Gaussian as output?
    - Simple, stable, exact in the toy
    - Too simple for upper limits and for two possible solutions; a more flexible output (normalizing flow, mixture) is an open option
    ///

    /// details | Why not simulate the training spectra with TauREx from the start?
    The final model saw ≈ 128 million spectra. Our formula makes 512 in ≈ 2 ms; full radiative transfer is far slower. How many spectra are *really* needed decides how we use the actual simulator.
    ///

    /// details | What is missing physically?
    Clouds and hazes, temperature changing with height, abundances changing with height, other molecules (e.g. SO₂, seen on WASP-39b), correlated noise of the instrument.
    ///
    """)


if __name__ == "__main__":
    app.run()
