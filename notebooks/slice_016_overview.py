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
            ("015", "noise", "any binning", date(2026, 12, 15), date(2026, 12, 16),
             "Noise independent of the planet?", "**Yes**: retrained network is as accurate, and its error bars no longer give *T* away. WASP-39b still out of range: JWST noise looks different"),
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

    /// admonition | In short

    We train neural networks that take a planet's *spectrum* and *predict* its *temperature* and the abundances of *5 molecules*, each with an *uncertainty*.

    - **Uncertainties:** a network does not give one number per parameter but a *probability distribution* (Gaussian: best value + *error bar*). It learns the error bar
      from the simulated spectra, because the training punishes errors that are larger than claimed *and* error bars that are wider than needed.
      We train *several networks* (5 or 10) and combine them: where they *disagree*, the error bar grows
    - **Binning-independent:** every telescope and every data reduction cuts the spectrum into *different wavelength bins*. A usual network works only for the *one* binning it was
      trained on. Ours gets each bin with its *position, width, depth and noise*, and is trained on *1 million random binnings* → *one network* for many instruments, no retraining
    - **Not the real simulator yet:** the binning-independent networks learn from our own *simplified simulator*: one formula, one temperature per planet, *no clouds*. Fast enough
      for the > 100 million training spectra, good enough to develop the *method*, not for statements about real planets

    **Works, on simulated spectra:** the error bars are *right* for planets like those in the training data · on the Ariel bins, the one network is *as accurate* as networks
    trained only for Ariel · the *noise* in the training no longer gives the planet away

    **Not solved yet:** for planets *unlike the training data* the error bars can be *too small* · results on *real planets* cannot be trusted yet: the noise
    of *JWST* varies with wavelength in a way that our training does not contain

    **Next:** install the *real simulator*, then go back to the real planet *WASP-39b*
    ///

    **Binning-independent:** one network, any bins (real predictions for one simulated planet, more in section 8)
    """)


@app.cell
def _(DATA, mo):
    mo.Html((DATA / "net_summary_binning.svg").read_text())


@app.cell
def _(mo):
    mo.md(r"""
    **Uncertainties:** where the error bars come from
    """)


@app.cell
def _(DATA, mo):
    mo.Html((DATA / "net_summary_errorbars.svg").read_text())


@app.cell
def _(mo):
    mo.md(r"""
    # Part 1: what we did
    """)


@app.cell
def _(busy_hours, cost, mo, slices):
    mo.hstack(
        [
            mo.stat(str(slices.height), label="slices", caption="5 weeks, Nov 11 – Dec 16"),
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
        if c is None:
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

    **Noise** · 015

    - Our generator ties the noise to the planet, so the network reads *T* from the error bars → make the noise independent
    - Retrained: as accurate as before, on the old *and* the new noise. On the new noise, changing only the error bars no longer shifts *T* systematically
    - WASP-39b with its published error bars: the networks still warn, because JWST's noise has another shape than the training noise. Only H₂O is robust
    """)


@app.cell
def _(DATA, INK, alt, pl):
    # Part 2: one look for all charts
    BLUE, ORANGE, GREY, TEAL = "#257de0", "#f47230", "#9aa0a6", "#12806a"
    PARAMS = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]
    NAMES = {"T": "Temperature", "H2O": "H2O", "CO2": "CO2", "CH4": "CH4", "CO": "CO", "NH3": "NH3"}
    UNITS = {p: "T (K)" if p == "T" else f"log X({n})" for p, n in NAMES.items()}


    def table(name):
        """One of the small tables written by docs/overview/extract_plots.py; adds readable parameter names."""
        df = pl.read_csv(DATA / f"{name}.csv", infer_schema_length=None)
        return df.with_columns(name=pl.col("parameter").replace_strict(NAMES | {"all": "mean"})) if "parameter" in df.columns else df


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
        TEAL,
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

    ### Words used below

    Click to open.

    /// details | Planet and spectrum: transit depth, scale height, abundance, bin, retrieval
    - **Transit depth:** share of the starlight that the planet blocks, $d(\lambda) = \big(R_p(\lambda)/R_\star\big)^2$. At wavelengths where a gas absorbs, the planet looks larger
    - **Transmission spectrum:** $d$ as a function of the wavelength $\lambda$. This is the input of our networks
    - **Scale height:** height over which the pressure falls by a factor $e$:

    $$H = \frac{k_B T}{\mu\, m_u\, g}, \qquad \text{depth of one scale height:}\quad \delta_H \approx \frac{2 R_0 H}{R_\star^2}$$

      hot, light atmospheres and low gravity → large features. (Here $\mu$ = mean molecular weight; everywhere else $\mu$ = predicted mean. $g$: gravity, $R_0$: reference radius)
    - **Cross section** $\sigma_k(\lambda, T)$: how strongly one molecule of gas $k$ absorbs. **Band:** wavelength range where it is large
    - **Abundance** $X_k$: share of the molecules that are gas $k$ (volume mixing ratio). We predict $\log_{10} X_k$
    - **dex:** difference in $\log_{10}$. 1 dex = factor 10, 0.3 dex ≈ factor 2
    - **ppm:** $10^{-6}$ in transit depth. 100 ppm = 0.01 %
    - **Binning:** the list of wavelength intervals over which the telescope averages. **Resolution** $R = \lambda/\Delta\lambda$: large $R$ = narrow bins
    - **Ariel bins:** the 52 bins from 0.5 to 7.8 µm of our simulated data (the CNN first used 51 of them). Ariel = ESA space telescope, not launched yet
    - **Retrieval:** going back from the spectrum to the parameters. Classical: compute the posterior (next box) for each planet with a sampler, which simulates very many spectra for each planet
    ///

    /// details | Probability: prior, posterior, Gaussian output, NLL, KL divergence
    - **Parameters** $\theta = (T, \log X_\mathrm{H_2O}, \log X_\mathrm{CO_2}, \log X_\mathrm{CH_4}, \log X_\mathrm{CO}, \log X_\mathrm{NH_3})$, **spectrum** $y$
    - **Prior** $p(\theta)$: what we assume before seeing the spectrum, here the distribution used for the simulations
    - **Posterior** $p(\theta\mid y)$: what we know after seeing it (Bayes):

    $$p(\theta\mid y) = \frac{p(y\mid\theta)\,p(\theta)}{p(y)}, \qquad p(y\mid\theta)\ \text{for independent Gaussian noise:}\ \prod_i N\big(y_i;\, d_i(\theta),\, \sigma_i^2\big)$$

    - **Our output:** a Gaussian $q(\theta\mid y) = N(\mu, \Sigma)$ as approximation of the posterior. CNN: one $\sigma_j$ per parameter. Any binning: full covariance $\Sigma = LL^\top$, so also the **correlations** between the parameters
    - **NLL** (negative log-likelihood) $= -\ln q(\theta_\text{true}\mid y)$, our training loss. Can be negative, lower = better; constants are left out
    - **Why this loss gives error bars:** averaged over all simulations

    $$\mathbb E\big[-\ln q(\theta\mid y)\big] = \mathbb E_y\Big[\mathrm{KL}\big(p(\cdot\mid y)\,\|\,q(\cdot\mid y)\big)\Big] + \text{const}$$

      → smallest when $\mu$ and $\Sigma$ are the mean and the covariance of the true posterior
    - **KL divergence:** distance from one distribution to another, 0 = identical. For two Gaussians in $k$ dimensions:

    $$\mathrm{KL}(p\,\|\,q) = \tfrac12\Big[\mathrm{tr}(\Sigma_q^{-1}\Sigma_p) + (\mu_q-\mu_p)^\top\Sigma_q^{-1}(\mu_q-\mu_p) - k + \ln\frac{\det\Sigma_q}{\det\Sigma_p}\Big]$$

      "distance to the exact answer" for the toy: $p$ = exact posterior, $q$ = network, median over the test spectra
    - **Upper limit:** too little of a gas leaves no trace. The posterior is then flat below some abundance, which a Gaussian cannot show well
    ///

    /// details | Error bars: aleatoric, epistemic, pull, coverage, calibration
    - **Ensemble:** $M$ = 5 or 10 networks, same data, different random start. Combined like a mixture with equal weights:

    $$\mu_* = \frac1M\sum_m\mu_m, \qquad \sigma_*^2 = \underbrace{\frac1M\sum_m\sigma_m^2}_{\text{aleatoric}} + \underbrace{\frac1M\sum_m(\mu_m-\mu_*)^2}_{\text{epistemic}}$$

    - **Aleatoric:** uncertainty in the spectrum itself (noise, two gases with similar effect). More training does not help. In our code and notes: $\sigma_\text{syst}$
    - **Epistemic:** uncertainty of the network (too little training data in this region), seen as disagreement of the networks. In our code and notes: $\sigma_\text{stat}$
    - **Pull:** $z = (\mu_* - \theta_\text{true})/\sigma_*$. Honest error bars → mean 0, width 1. Width 2 = error bars 2× too small (**overconfident**), width 0.5 = 2× too large
    - **Width of the pulls,** not sensitive to outliers: $w = \mathrm{median}\,|z| \,/\, 0.6745$ (0.6745 = median of $|z|$ for a bell curve)
    - **Coverage:** share of the true values inside the error bar. Should be 68 % for $|z| \le 1$ and 95 % for $|z| \le 1.96$
    - **Calibrated = honest:** the coverage is right. Not the same as accurate: always answering "prior mean ± prior width" is also calibrated
    - **Correction factor** (only the CNN with combined networks, section 5): one number per parameter that rescales $\sigma_*$, fitted on validation spectra
    ///

    /// details | Measuring the error: R̄, RMSE, training, validation and test set
    - **RMSE** (root mean square error) for parameter $j$: $\ \mathrm{RMSE}_j = \sqrt{\tfrac1N\sum_n (\mu_{*,nj}-\theta_{nj})^2}$. One bad prediction counts a lot
    - **Error** $\bar R$: RMSE relative to pure guessing, mean over the 6 parameters:

    $$\bar R = \frac16\sum_{j=1}^6\frac{\mathrm{RMSE}_j}{\mathrm{sd}_j(\text{prior})}$$

      1 = always answering the prior mean, 0 = perfect. It cannot reach 0: noise and upper limits set a floor, which we do not know exactly
    - **Standardized:** $(\theta_j - \text{mean}_j)/\mathrm{sd}_j$, so that temperature (K) and abundances (dex) count the same in the loss
    - **Training set:** the network learns from it. **Validation set:** we choose the best step and settings with it. **Test set:** only for the final numbers
    - **Split by planet:** spectra of the same planet never appear in both training and test set, so that the test is fair. Used since slice 006; compared with a random split we saw no measurable difference
    - **Overfitting:** the training loss falls further, the validation loss does not. Not possible to the same degree with endless fresh spectra
    - **Away from the training data** (out of distribution, OOD): inputs unlike those in training, e.g. hotter planets, finer bins or other noise
    - **Seed:** start value of the random numbers. Same settings, other seed → shows how much is chance
    ///

    /// details | Networks: CNN, token, Deep Sets, GRU, attention, Set Transformer
    - **MLP:** plain network, layers $x \to g(Wx+b)$ with learned $W, b$ and a fixed curve $g$. Fixed number of inputs
    - **CNN:** slides small learned filters along the spectrum: the same pattern is recognized at every position. Needs the same bins every time
    - **Token:** one bin, written as a vector $t_i$ of 26 numbers (depth, position, width, noise, …). A spectrum = a **set** of $n$ tokens, $n$ is free
    - **Encoder:** turns the $n$ tokens into *one* vector $h$ of fixed length. **Pooling:** the step that merges $n$ vectors into one
    - **Deep Sets:** $h = \sum_i\phi(t_i)$, then the output $\rho(h)$, with two MLPs $\phi$ and $\rho$. The order of the bins does not matter
    - **GRU:** reads the bins one after the other and keeps a memory (recurrent network)
    - **Attention:** every bin $i$ asks all bins $j$ and takes a weighted mean of their contents:

    $$\mathrm{Att}(x)_i = \sum_j a_{ij}\,V x_j, \qquad a_{ij} = \mathrm{softmax}_j\Big(\frac{Qx_i\cdot Kx_j}{\sqrt{d}}\Big), \qquad \mathrm{softmax}_j(u) = \frac{e^{u_j}}{\sum_l e^{u_l}}$$

      $Q$ = what I look for, $K$ = what I offer, $V$ = what I pass on, all learned. **4 heads** = 4 of these side by side, $d = 32$ numbers each
    - **Set Transformer:** 2 layers of attention between the bins, then pooling by attention with 4 learned questions
    - **Position encoding:** the wavelength as $\sin$ and $\cos$ of several frequencies, so that the network can tell close bins apart
    - **Dropout:** during training, a random 10 % of the values inside the network are set to 0. Meant against overfitting; here it made the error bars too wide (section 5)
    ///

    /// details | Training: learning rate, batch, cosine, restarts, AdamW, averaged weights
    - **Batch:** number $B$ of spectra per step. **Step:** one update of the weights. **Epoch / pass:** every training spectrum seen once. Spectra seen = steps × $B$
    - **Learning rate** $\eta$: size of a step. Simplest form: $w \leftarrow w - \eta\,\nabla_w\mathcal L$
    - **AdamW:** the version we use. Each weight gets its own step size from running means of the gradient $g$ and of $g^2$; in addition the weights shrink a little every step (weight decay $\gamma$):

    $$w \leftarrow w - \eta\Big(\frac{\hat m}{\sqrt{\hat v}+\epsilon} + \gamma w\Big), \qquad m \leftarrow \beta_1 m + (1-\beta_1)\,g, \quad v \leftarrow \beta_2 v + (1-\beta_2)\,g^2$$

    - **Warmup:** the rate rises from 0 at the start. **Cosine:** then it falls smoothly over $S$ steps:

    $$\eta(s) = \eta_\text{end} + \tfrac12(\eta_\text{max}-\eta_\text{end})\Big(1+\cos\frac{\pi s}{S}\Big)$$

    - **Restarts:** the cosine starts again at a high rate. CNN: 4 cycles, each longer than the one before, highest rate × 0.6 each time
    - **Why the decay matters:** with rate $\eta$ the weights jitter around the minimum; a smaller $\eta$ → less jitter → lower loss
    - **Averaged weights (EMA):** running mean of the weights, $\bar w \leftarrow 0.9999\,\bar w + 0.0001\,w$. Smooths the jitter without a decay
    - **Gradient clipping:** if $|g| > 100$, $g$ is shortened to length 100. Protects against single extreme spectra
    ///

    /// details | Special methods: repulsion, warning D, importance, bootstrap, random priors
    - **Repulsion:** extra term in the loss that pushes the predictions of the networks apart, so that they disagree where the data do not decide:

    $$\mathcal L_\text{rep} = \frac{\beta}{N}\sum_m\ln\sum_{m'}\exp\Big(-\frac{|\mu_m-\mu_{m'}|^2}{h}\Big)$$

      $\beta$ = strength, $h$ = range of the push (squared distance), $N$ = number of training spectra. Networks much further apart than $\sqrt h$ no longer feel it
    - **Warning** $D$: disagreement of the networks in units of their own error bars,

    $$D^2 = \frac1M\sum_m(\mu_m-\mu_*)^\top\,\bar\Sigma^{-1}(\mu_m-\mu_*), \qquad \bar\Sigma = \frac1M\sum_m\Sigma_m$$

      warning if $D$ is above the 95 % level of normal spectra. Needs no true values
    - **Importance (integrated gradients):** shares out the difference between the prediction for the spectrum $y$ and for a flat spectrum $b$ among the bins:

    $$\mathrm{IG}_i = (y_i-b_i)\int_0^1\frac{\partial f}{\partial y_i}\big(b+\alpha(y-b)\big)\,d\alpha, \qquad \sum_i\mathrm{IG}_i = f(y)-f(b)$$

    - **Bootstrap:** every network weights the training spectra differently at random, so that the networks differ. No gain for us
    - **Random priors:** network output = trained network + $s$ × a fixed, untrained network. Should cause disagreement where there are no data; for us it widened the error bars everywhere
    ///

    /// details | Simulators: TauREx, Ariel Big Challenge, our generator, toy
    - **Simulator / forward model:** computes the spectrum $d(\lambda)$ from the parameters $\theta$. The network learns the way back
    - **TauREx 3:** public simulator for exoplanet atmospheres. Follows the starlight through 100 layers of the atmosphere with measured or computed cross sections
    - **Ariel Big Challenge:** public data set of TauREx spectra for realistic planets. "Our data" = 105,887 of these spectra
    - **Our generator:** one formula instead of layers (same temperature and mixture at every height), simplified bands. Much faster, any binning
    - **Toy:** 2 parameters, linear in $\theta$, Gaussian noise and prior → the exact posterior is a formula. The only place where we can check the network against the *right* answer
    - **Simulation-based inference:** the general name for what we do: learn $p(\theta\mid y)$ from simulated pairs $(\theta, y)$
    ///

    **Three kinds of simulated spectra**, never mixed in one plot:

    | | used in | |
    |:--|:--|:--|
    | toy | section 7 | 2 parameters, exact answer known |
    | our data | sections 1, 5, 6 | 105,887 spectra, Ariel bins, no noise |
    | our generator | sections 8–12 | simplified physics, any binning, with noise |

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
    - Classical retrieval: a new, slow search for every planet. Network: instantly, once trained (speed not compared by us)
    - Only useful if the **error bars can be trusted** → sections 5 and 6
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. The simulators

    ### 2.1 Toy: 2 parameters, exact answer known

    $$y_i = r + a\,\bar f_i + \sigma_i\,\varepsilon_i, \qquad \sigma_i = 0.075\,m\,\sqrt{0.3\ \text{µm}/\Delta\lambda_i}, \qquad r \sim N(1, 0.35^2),\; a \sim N(1, 0.45^2)$$

    - $r$: flat level · $a$: strength of a fixed pattern $f(\lambda)$ (two bands with fine lines), $\bar f_i$ = its average over bin $i$
    - Noise $\sigma_i$: wide bins collect more light → smaller; $m$: exposure, 0.5–2, random per spectrum · $\varepsilon_i \sim N(0,1)$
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
    ### 2.2 Our data: full radiative transfer (TauREx 3)
    6 parameters; priors (the same in our generator, 2.3):

    | | range | prior |
    |:--|:--|:--|
    | $T$ | 100–5500 K | temperatures of the planets in our data |
    | $\log X$ of H₂O, CH₄ | −9 … −3 | uniform |
    | $\log X$ of CO₂, NH₃ | −9 … −4 | uniform |
    | $\log X$ of CO | −6 … −3 | uniform |

    $X$ = volume mixing ratio; the rest is H₂ and He. Not predicted, but varied: planet radius, mass, star radius.

    $$d(\lambda) = \frac{1}{R_\star^2}\Big[R_0^2 + 2\int_0^{\infty} (R_0+z)\,\big(1-e^{-\tau(\lambda, z)}\big)\,dz\Big], \qquad
    \tau(\lambda, z) = \sum_k \int n_k\,\sigma_k(\lambda)\,ds$$

    - $d$: share of the starlight blocked · $\tau$: optical depth along the line of sight at height $z$ · $n_k, \sigma_k$: density and cross section of molecule $k$
    - Public Ariel Big Challenge data (Changeat & Yip 2023), not simulated by us
    - 1 temperature per planet, 100 layers, real cross sections, no clouds
    - **Limit:** stored only on the 52 Ariel bins → no use for other binnings → own generator

    ### 2.3 Our generator: the same in one formula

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

    ### 2.4 Bins and noise of our generator

    $$y_i = \underbrace{\frac{1}{\Delta\lambda_i}\int_{\mathrm{bin}\ i} d(\lambda)\,d\lambda}_{\text{average over the bin}} + \;\sigma_i\,\varepsilon_i, \qquad
    \sigma_i = 0.25\;\delta_H\; m\; s(\lambda_i)\,\sqrt{\frac{0.1\ \text{µm}}{\Delta\lambda_i}}, \qquad \varepsilon_i \sim N(0,1)$$

    - $\delta_H = 2\,(R_0/R_\star)^2\,H/R_0$: depth of one scale height · $s(\lambda)$: fewer photons in the red (5500 K star) · $m$: exposure, 0.5–2, random per spectrum
    - Wide bins collect more light → smaller noise
    - **Weak point:** $\delta_H$ contains $T$ → the error bars give the planet away (sections 11.4 and 13)
    - **Every training spectrum gets a random binning:** resolution, range, gaps, merged and missing bins
    - **1 million different binnings** in training, each used ≈ 130 times, every time with a new planet and new noise
    """)


@app.cell
def _(BLUE, INK, alt, pl, styled, table, wavelength_axis):
    layouts = table("layouts").with_columns(label=pl.col("bins").cast(pl.String) + " bins", width=(pl.col("hi") / pl.col("lo")).log())
    layout_chart = alt.Chart(layouts).mark_bar(color=BLUE, stroke="white", strokeWidth=0.5, height=13).encode(
        x=wavelength_axis("lo:Q"), x2="hi:Q",
        y=alt.Y("layout:O", title=None, axis=None),
    ).properties(width=520, height=200, title=alt.TitleParams("Only 10 examples: training uses 1,000,000 random binnings", subtitle="one row = one binning, one box = one bin"))
    layout_names = alt.Chart(layouts.group_by("layout", "label").agg(pl.len())).mark_text(align="right", dx=-8, fontSize=12).encode(
        x=alt.value(0), y="layout:O", text="label:N")
    bins_chart = alt.Chart(table("layout_bins").with_columns(zero=pl.lit(0.0))).mark_rect(color=BLUE, stroke="white").encode(
        x=alt.X("lo:Q", title="number of bins", scale=alt.Scale(type="log", domain=[1, 400], nice=False), axis=alt.Axis(values=[1, 3, 10, 30, 100, 300])),
        x2="hi:Q", y=alt.Y("share:Q", title="share of the binnings", axis=alt.Axis(format="%", tickCount=4)), y2="zero:Q",
    ).properties(width=260, height=200, title="Bins per spectrum, all binnings (median 11)")
    more_layouts = alt.Chart(pl.DataFrame({"text": ["... and 999,990 more"]})).mark_text(fontSize=14, fontWeight="bold", color=INK).encode(
        text="text:N").properties(width=520, height=22)
    fig_layouts = styled(alt.hconcat(alt.vconcat(layout_chart + layout_names, more_layouts, spacing=0), bins_chart, spacing=35))
    fig_layouts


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
def _(BLUE, alt, colors, pl, styled, table):
    GREEN = "#2a9d8f"
    RATES = ["#b9d4f7", "#7fb0f0", BLUE, "#1c5aa6", "#0b2f5c"]  # light = low learning rate, dark = high
    curve_data = table("curves")


    def curve_figure(figure, run_colors, panels, title, start=0, legend_title=None):
        """Panels side by side, one line per run. panels: (x field, x title, y field, panel title, options); options: log, domain, x_log, format, dash_train."""
        data = curve_data.filter((pl.col("figure") == figure) & pl.col("run").is_in(list(run_colors)))
        scale, legend = colors(run_colors, symbolType="stroke", title=legend_title)
        charts = []
        for x_field, x_title, y_field, panel_title, options in panels:
            shown = data if y_field == "lr" else data.filter(pl.col("step") >= start)
            x_scale = alt.Scale(type="log", nice=False) if options.get("x_log") else alt.Scale(nice=False)
            y_options = dict(type="log", nice=False) if options.get("log") else dict(zero=False)
            if "domain" in options:
                y_options["domain"] = options["domain"]
            encoding = dict(
                x=alt.X(f"{x_field}:Q", title=x_title, scale=x_scale, axis=alt.Axis(format="~s", tickCount=5)),
                color=alt.Color("run:N", scale=scale, legend=legend),
                tooltip=["run", "step", alt.Tooltip("lr:Q", format=".1e"), alt.Tooltip(f"{y_field}:Q", format=".4g")])
            y = alt.Y(f"{y_field}:Q", title=None, scale=alt.Scale(**y_options), axis=alt.Axis(format=options.get("format", "~g"), tickCount=5))
            chart = alt.Chart(shown).mark_line(strokeWidth=2, clip=True).encode(y=y, **encoding)
            if options.get("dash_train"):
                chart += alt.Chart(shown).mark_line(strokeWidth=1.3, strokeDash=[4, 3], clip=True).encode(y=alt.Y("train:Q"), **encoding)
            charts.append(chart.properties(width=options.get("width", 255), height=185, title=panel_title))
        return styled(alt.hconcat(*charts, spacing=22).properties(title=title))


    return GREEN, RATES, curve_figure


@app.cell
def _(mo):
    mo.md(r"""
    ### 4.1 Learning rate: CNN on our data

    How to read all plots below: one color = one training run, lower = better · loss and error on **validation** spectra
    """)


@app.cell
def _(BLUE, GREY, ORANGE, curve_figure):
    passes = "passes through the data"
    fig_cnn_schedule = curve_figure(
        "cnn_schedule", {"constant": GREY, "constant, then decay": ORANGE, "restarts": BLUE},
        [("step", passes, "lr", "learning rate", {"log": True, "domain": [1e-6, 1.2e-3], "format": ".0e"}),
         ("step", passes, "validation", "loss (mean of the networks)", {"domain": [-28.5, -10]}),
         ("step", passes, "error", "error of the ensemble", {"log": True, "domain": [0.05, 0.3]})],
        "Which schedule?", start=3)
    fig_cnn_schedule


@app.cell
def _(mo):
    mo.md(r"""
    - **Decay at the end is essential:** without it the loss stays at −21 instead of −27.5, and the error bars are too wide
    - **Restarts** reach the same loss as one decay, but a **15 % smaller error** → our choice for the CNN
    - Error = mean over the 6 parameters, in units of their spread
    """)


@app.cell
def _(RATES, curve_figure):
    def rate_figure(figure, title, rates):
        return curve_figure(
            figure, dict(zip(rates, RATES[-len(rates):])),
            [("step", "passes through the data", "validation", "loss (mean of the networks)", {"domain": [-28.5, -10], "width": 290}),
             ("step", "passes through the data", "error", "error of the ensemble", {"log": True, "domain": [0.05, 0.3], "width": 290})],
            title, start=3, legend_title="learning rate")


    fig_cnn_constant = rate_figure("cnn_constant", "Constant learning rate", ["3e-5", "1e-4", "3e-4", "1e-3"])
    fig_cnn_decay = rate_figure("cnn_decay", "Constant, then decay over the last quarter", ["1e-4", "3e-4", "6e-4", "1e-3"])
    fig_cnn_constant
    return (fig_cnn_decay,)


@app.cell
def _(fig_cnn_decay):
    fig_cnn_decay


@app.cell
def _(mo):
    mo.md(r"""
    - No constant value works: high = noisy, low = slow
    - With decay there is a **trade-off**: high rate → smaller error, low rate → better loss (better error bars). Restarts give both
    """)


@app.cell
def _(BLUE, GREY, ORANGE, curve_figure):
    fig_cnn_cycles = curve_figure(
        "cnn_cycles", {"4 cycles, 123 passes": BLUE, "5 cycles, 198 passes": ORANGE, "1 long cycle, 198 passes": GREY},
        [("step", "passes through the data", "lr", "learning rate", {"format": ".1e"}),
         ("step", "passes through the data", "validation", "loss (dashed: training spectra)", {"domain": [-29, -14], "dash_train": True}),
         ("step", "passes through the data", "error", "error of the ensemble", {"log": True, "domain": [0.05, 0.3]})],
        "Longer training?", start=3)
    fig_cnn_cycles


@app.cell
def _(mo):
    mo.md(r"""
    - 60 % longer: loss a little better, error the same; training and validation start to separate = **overfitting begins**
    - → stay with 4 cycles. (Other split and bins than in the plots above: compare only within a figure)

    ### 4.2 Learning rate and batch size: toy

    Here we can measure the **distance to the exact answer** (KL divergence, 0 = identical) instead of a loss.
    """)


@app.cell
def _(ORANGE, RATES, curve_figure):
    toy_rate_colors = dict(zip(["1e-4", "3e-4", "1e-3", "2e-3", "3e-3"], RATES)) | {"5e-3": ORANGE}
    kl_axis = {"log": True, "domain": [0.015, 5], "width": 290}
    fig_toy_rate = curve_figure(
        "toy_rate", toy_rate_colors,
        [("step", "steps", "lr", "learning rate", {"log": True, "format": ".0e", "width": 290}),
         ("step", "steps", "error", "distance to the exact answer", kl_axis)],
        "Which highest learning rate?", legend_title="highest rate")
    fig_toy_rate


@app.cell
def _(BLUE, GREY, ORANGE, curve_figure):
    fig_toy_restarts = curve_figure(
        "toy_restarts", {"one cosine": BLUE, "2 restarts": ORANGE, "4 restarts": GREY},
        [("step", "steps", "lr", "learning rate", {"format": ".1e", "width": 290}),
         ("step", "steps", "error", "distance to the exact answer", {"log": True, "domain": [0.015, 5], "width": 290})],
        "Restarts?")
    fig_toy_restarts


@app.cell
def _(mo):
    mo.md(r"""
    - **Highest rate:** 1e-3 to 3e-3 all the same, lower = too slow, 5e-3 diverges → 2e-3
    - **Restarts:** better in between, not at the end → one cosine is enough here (unlike for the CNN)
    """)


@app.cell
def _(BLUE, GREEN, GREY, ORANGE, curve_figure):
    fig_toy_batch = curve_figure(
        "toy_batch", {"batch 128, 90k steps": GREY, "batch 128, 270k steps": GREEN, "batch 512, 90k steps": ORANGE, "batch 512, 1M steps (final)": BLUE},
        [("step", "steps", "error", "against the steps", {"log": True, "x_log": True, "domain": [0.0025, 5], "width": 290}),
         ("spectra", "spectra seen (millions)", "error", "against the spectra seen", {"log": True, "x_log": True, "domain": [0.0025, 5], "width": 290})],
        "Batch size and length: distance to the exact answer")
    fig_toy_batch


@app.cell
def _(mo):
    mo.md(r"""
    - **What counts is the number of spectra seen**, not the number of steps: green (35 M) and orange (46 M) end close together
    - The final toy run saw 512 M spectra → 8× closer to the exact answer than the 90k-step run with batch 128
    - (Final run: also two extra input numbers per bin; green: highest rate 1e-3 instead of 2e-3)

    ### 4.3 Realistic spectra: length, batch size, encoder
    """)


@app.cell
def _(BLUE, GREEN, GREY, ORANGE, curve_figure):
    fig_real_length = curve_figure(
        "real_length", {"100k steps": GREY, "100k + 2 restarts": GREEN, "250k steps (final)": BLUE, "final + low constant rate": ORANGE},
        [("step", "steps", "lr", "learning rate", {"log": True, "format": ".0e"}),
         ("step", "steps", "validation", "loss of the ensemble", {"domain": [-1.56, -1.2]}),
         ("step", "steps", "error", "error (1 = guessing)", {"domain": [0.685, 0.705], "format": ".3f"})],
        "Set Transformer: longer, restarts, low constant rate", start=10000)
    fig_real_length


@app.cell
def _(mo):
    mo.md(r"""
    - 100k steps are nearly enough: everything after that improves the error by **less than 1 %**
    - Each restart first makes it worse, then ends at about the same point → **converged**
    - Validation = random binnings and noise, harder than real instruments (Ariel: error 0.42)
    """)


@app.cell
def _(BLUE, GREY, ORANGE, curve_figure):
    fig_real_batch = curve_figure(
        "real_batch", {"batch 512, 100k steps": GREY, "batch 128, 100k steps": ORANGE, "batch 512, 25k steps": BLUE},
        [("step", "steps", "validation", "loss against the steps", {"domain": [-1.55, -0.2], "width": 290}),
         ("spectra", "spectra seen (millions)", "validation", "loss against the spectra seen", {"domain": [-1.55, -0.2], "width": 290})],
        "Set Transformer: batch size")
    fig_real_batch


@app.cell
def _(mo):
    mo.md(r"""
    - Same number of spectra (12.8 M): **batch 128 and 512 end at the same point** (orange, blue) → as in the toy, only the spectra count
    - 4× more spectra (grey): loss better, error on the test sets only 0.5 % smaller
    """)


@app.cell
def _(BLUE, GREEN, GREY, INK, ORANGE, curve_figure):
    fig_real_encoder = curve_figure(
        "real_encoder", {"Deep Sets (011)": GREY, "+ normalized input": INK, "wider Deep Sets": GREEN, "GRU": ORANGE, "Set Transformer": BLUE},
        [("step", "steps", "validation", "loss of the ensemble", {"domain": [-1.55, -0.6], "width": 290}),
         ("step", "steps", "error", "error (1 = guessing)", {"domain": [0.685, 0.76], "format": ".2f", "width": 290})],
        "The encoders, same training (100k steps)", start=5000)
    fig_real_encoder


@app.cell
def _(mo):
    mo.md(r"""
    - The Set Transformer leads from early on; the ranking does not change at the end (final comparison on the test sets: section 9)

    **When training goes wrong:** the first long runs lost networks. One line = one of the 5 networks.
    """)


@app.cell
def _(BLUE, INK, alt, pl, rule, styled, table):
    diverged = table("curves_diverged").with_columns(shown=pl.min_horizontal("validation", pl.lit(6.0)))


    def diverged_panel(version, title, color):
        lines = alt.Chart(diverged.filter(pl.col("version") == version)).mark_line(strokeWidth=1.6, color=color).encode(
            x=alt.X("step:Q", title="steps", scale=alt.Scale(domain=[0, 500000], nice=False), axis=alt.Axis(format="~s", tickCount=5)),
            y=alt.Y("shown:Q", title="loss (cut at 6)", scale=alt.Scale(domain=[-1.5, 6.2], nice=False)), detail="network:N",
            tooltip=["network", "step", alt.Tooltip("validation:Q", format=".3g")])
        return (rule(3) + lines).properties(width=360, height=170, title=title)


    fig_diverged = styled(alt.hconcat(diverged_panel("first version", "First version (Deep Sets)", INK), diverged_panel("after the fix", "After the fix (stopped at 200k on purpose)", BLUE), spacing=30))
    fig_diverged


@app.cell
def _(mo):
    mo.md(r"""
    - Dashed line: loss of a network that only guesses. One network ended there, others jump up for a while
    - **Cause:** high learning rate for long → a network becomes far too sure on a rare spectrum → huge loss → weights thrown off
    - **Fix:** smallest allowed error bar 10× larger · very large losses count only logarithmically · a lost network restarts from its last good state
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
    - Hot planets: close to honest, CO still 2× too small. Gap: no longer too small, but now 2× too wide
    - Caveat: strength tuned on the same removed planets; a third, untouched range is still to be tested
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. One network for any binning, first on the toy: is the answer *correct*?
    Every telescope delivers other wavelength bins. Usual networks only accept the bins they were trained on.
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

    ## 8. One network for any binning, realistic spectra: it works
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
def _(mo):
    mo.md(r"""
    ### 8.1 Does the flexibility cost accuracy?

    | | input | trained on |
    |---|---|---|
    | **plain network** | the 52 depths as a fixed list, **no tokens**, knows no wavelengths | Ariel bins only |
    | **Set Transformer, Ariel only** | tokens (depth, position, width, noise per bin) | Ariel bins only |
    | **Set Transformer, final** | the same tokens | 1 million random binnings |
    """)


@app.cell
def _(BLUE, GREY, INK, ORANGE, alt, colors, pl, rule, styled, table):
    GREEN_PLAIN = "#2a9d8f"
    rbar = table("rbar")
    PLAIN, ARIEL_ONLY, OLD, FINAL = "plain network, Ariel only", "Set Transformer, Ariel only", "Deep Sets, any binning (011)", "Set Transformer, any binning (final)"
    model_colors = {PLAIN: GREEN_PLAIN, ARIEL_ONLY: ORANGE, OLD: GREY, FINAL: BLUE}
    model_scale, model_legend = colors(model_colors, columns=2, labelLimit=320)
    test_sets = {"ariel": "Ariel bins", "merged": "Ariel, pairs merged", "F": "random bins", "C2": "much finer bins"}
    ariel_only = table("ariel_only")
    rbar_sets = ariel_only.filter(pl.col("parameter") == "all").with_columns(
        label=pl.col("set").replace_strict(test_sets), shown=pl.min_horizontal("error", pl.lit(1.15)), text=pl.col("error").round(1).cast(pl.String))
    cannot_read = pl.DataFrame({"model": [PLAIN] * 3, "label": list(test_sets.values())[1:], "shown": [0.02] * 3})
    rbar_x = alt.X("label:N", sort=list(test_sets.values()), title=None, axis=alt.Axis(labelAngle=0, labelLimit=140))
    rbar_offset = alt.XOffset("model:N", sort=list(model_colors), scale=alt.Scale(domain=list(model_colors)))
    rbar_base = alt.Chart(rbar_sets).encode(x=rbar_x, xOffset=rbar_offset)
    rbar_bars = rbar_base.mark_bar(cornerRadiusEnd=3, width=19).encode(
        y=alt.Y("shown:Q", title="error (1 = guessing)", scale=alt.Scale(domain=[0, 1.25]), axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1], format="~g")),
        color=alt.Color("model:N", scale=model_scale, legend=model_legend), tooltip=["model", "label", alt.Tooltip("error:Q", format=".3f")])
    rbar_text = rbar_base.transform_filter("datum.error > 1.15").mark_text(dy=-8, fontSize=12, color=INK).encode(y="shown:Q", text="text:N")
    rbar_cannot = alt.Chart(cannot_read).mark_text(baseline="bottom", fontSize=15, fontWeight="bold", color=GREEN_PLAIN).encode(
        x=rbar_x, xOffset=rbar_offset, y="shown:Q", text=alt.value("×"))
    sets_chart = (rbar_bars + rbar_text + rbar_cannot + rule(1)).properties(width=480, height=240, title="Error per kind of binning (× = cannot read it)")

    scan = rbar.filter(pl.col("set").str.contains(r"^S\d") & (pl.col("model") != "Ariel-only network")).with_columns(
        bins=pl.col("set").str.slice(1).cast(pl.Int64), model=pl.col("model").replace({"Deep Sets (011)": OLD, "Set Transformer (final)": FINAL}))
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
    return ARIEL_ONLY, FINAL, PLAIN, ariel_only, model_colors


@app.cell
def _(mo):
    mo.md(r"""
    - **Ariel bins:** our network for any binning is as good as the networks trained only for Ariel
    - **Other bins:** the plain network cannot read them at all, the Ariel-only Set Transformer is much worse (0.77 to 3.5); ours just works
    - **Finer than ever seen:** the final model stays reasonable, the older Deep Sets model breaks
    """)


@app.cell
def _(
    ARIEL_ONLY,
    FINAL,
    NAMES,
    PARAMS,
    PLAIN,
    alt,
    ariel_only,
    colors,
    model_colors,
    pl,
    styled,
):
    three = {m: model_colors[m] for m in (PLAIN, ARIEL_ONLY, FINAL)}
    three_scale, three_legend = colors(three, labelLimit=320)
    quantities = {p: NAMES[p] for p in PARAMS} | {"all": "mean"}
    per_parameter = ariel_only.filter((pl.col("set") == "ariel") & pl.col("model").is_in(list(three))).with_columns(name=pl.col("parameter").replace_strict(quantities))
    fig_ariel_only = styled(alt.Chart(per_parameter).mark_bar(cornerRadiusEnd=3, width=20).encode(
        x=alt.X("name:N", sort=list(quantities.values()), title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("model:N", sort=list(three)),
        y=alt.Y("error:Q", title="error (1 = guessing)", axis=alt.Axis(tickCount=5), scale=alt.Scale(domain=[0, 0.6])),
        color=alt.Color("model:N", scale=three_scale, legend=three_legend), tooltip=["model", "name", alt.Tooltip("error:Q", format=".3f")],
    ).properties(width=640, height=190, title="On the Ariel bins, per parameter"))
    fig_ariel_only


@app.cell
def _(mo):
    mo.md(r"""
    - On the Ariel bins **all three are equally good**: 0.416 · 0.415 · 0.417 → one network for all binnings costs **less than 1 %**
    - Tokens and attention bring nothing on *one* fixed binning; they are the price for reading *any* binning
    - The plain network needs the same input scaling; with raw depths it is 3 % worse
    - Trained on Ariel bins only, the Set Transformer *can* read other bins, but badly → **the random binnings in training matter, not only the tokens**
    - (Plain network: 100k training steps, the others 250k; for the final model that makes 0.1 %)

    **Four Ariel spectra, the three networks** (random test spectra, not picked). Left: input, right: answers; black line = truth
    """)


@app.cell
def _(
    BLUE,
    GREY,
    INK,
    NAMES,
    PARAMS,
    alt,
    colors,
    pl,
    styled,
    table,
    wavelength_axis,
):
    example_tables = {k: table(f"examples_{k}") for k in ("bins", "truth", "answers")}
    full_range = {"T": [100, 5480], "H2O": [-9, -3], "CO2": [-9, -4], "CH4": [-9, -3], "CO": [-6, -3], "NH3": [-9, -4]}


    def example_row(set_name, example, run_colors, title):
        here = (pl.col("set") == set_name) & (pl.col("example") == example)
        bins, truth, answers = (example_tables[k].filter(here) for k in ("bins", "truth", "answers"))
        bins = bins.with_columns(center=(pl.col("lo") * pl.col("hi")).sqrt(), low=pl.col("depth") - pl.col("sigma"), high=pl.col("depth") + pl.col("sigma"))
        y = alt.Y("depth:Q", title="depth (%)", scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=4))
        spectrum = (
            alt.Chart(truth).mark_line(color=GREY, strokeWidth=1).encode(x=wavelength_axis(), y=y)
            + alt.Chart(bins).mark_rule(color=INK, strokeWidth=1).encode(x="center:Q", y="low:Q", y2="high:Q")
            + alt.Chart(bins).mark_rule(color=BLUE, strokeWidth=3).encode(x="lo:Q", x2="hi:Q", y="depth:Q")
        ).properties(width=330, height=170, title=f"{title}: {bins.height} bin{'s' if bins.height > 1 else ''}")
        scale, legend = colors(run_colors, symbolType="stroke", labelLimit=320)

        def answer(p):
            low, high = full_range[p]
            curves = []
            for r in answers.filter(pl.col("parameter") == p).iter_rows(named=True):
                grid = sorted([low + (high - low) * i / 80 for i in range(81)] + [r["mean"] + r["sd"] * i / 10 for i in range(-40, 41)])
                curves += [dict(x=v, density=2.718281828 ** (-0.5 * ((v - r["mean"]) / r["sd"]) ** 2) / r["sd"], model=r["model"]) for v in grid if low <= v <= high]
            x = alt.X("x:Q", title=NAMES[p], scale=alt.Scale(domain=[low, high], nice=False), axis=alt.Axis(tickCount=3, format="~s" if p == "T" else "~g"))
            true = answers.filter(pl.col("parameter") == p)["true"][0]
            return (alt.Chart(pl.DataFrame(curves)).mark_line(strokeWidth=2).encode(x=x, y=alt.Y("density:Q", axis=None), color=alt.Color("model:N", scale=scale, legend=legend))
                    + alt.Chart(pl.DataFrame({"x": [true]})).mark_rule(color=INK, strokeWidth=2).encode(x="x:Q")).properties(width=140, height=50)

        panels = [answer(p) for p in PARAMS]
        return alt.hconcat(spectrum, alt.vconcat(alt.hconcat(*panels[:3], spacing=8), alt.hconcat(*panels[3:], spacing=8), spacing=4), spacing=15)


    def example_figure(set_name, run_colors, title, examples=(1, 2, 3, 4)):
        return styled(alt.vconcat(*[example_row(set_name, e, run_colors, f"{title} {e}") for e in examples], spacing=12))

    return (example_figure,)


@app.cell
def _(ARIEL_ONLY, FINAL, PLAIN, example_figure, model_colors):
    fig_examples_ariel = example_figure("ariel", {m: model_colors[m] for m in (PLAIN, ARIEL_ONLY, FINAL)}, "Ariel")
    fig_examples_ariel


@app.cell
def _(mo):
    mo.md(r"""
    - The three answers lie almost on top of each other
    - Wide flat curve = the spectrum says little about this molecule

    ### 8.2 Does it notice unfamiliar binnings?
    """)


@app.cell
def _(mo):
    mo.md(r"""
    Measure = disagreement $D$ of the 5 networks, in units of their error bars:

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
    - Training curves of these tests: section 4
    - → probably close to what the spectra allow; not proven yet
    - From the error-bar work, also no gain: repulsion on the training spectra · random subsets of the data per network (bootstrap) · random priors · constant learning rate

    ## 10. How good is the final model?

    ### 10.1 Example spectra and answers

    Random test spectra, not picked · blue bars = bins (input), grey = spectrum without noise (not seen) · right: answers, black line = truth

    **Random binnings over the full range (at least 35 bins):**
    """)


@app.cell
def _(BLUE, FINAL, example_figure):
    fig_examples_full = example_figure("F", {FINAL: BLUE}, "Full range")
    fig_examples_full


@app.cell
def _(mo):
    mo.md(r"""
    **Any random binning, also few bins or only a part of the range:**
    """)


@app.cell
def _(BLUE, FINAL, example_figure):
    fig_examples_any = example_figure("A", {FINAL: BLUE}, "Random")
    fig_examples_any


@app.cell
def _(mo):
    mo.md(r"""
    - Many bins over the full range → sharp answers where a molecule has visible bands
    - Few bins or a short range → **wide answers instead of wrong ones**
    - Temperature looks known even from one bin: partly read from the **size of the error bars** → being fixed (sections 11.4 and 13)

    ### 10.2 All test spectra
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

    **Integrated gradients:** how much does bin $i$ move the prediction $f$, on the way from a flat spectrum $b$ to the real one $y$?

    $$\mathrm{IG}_i = (y_i-b)\int_0^1 \frac{\partial f}{\partial y_i}\big(b+\alpha(y-b)\big)\,d\alpha, \qquad \sum_i \mathrm{IG}_i = f(y)-f(b)$$

    ### 11.1 Mean over 1000 spectra, Ariel bins

    - Bars: mean $|\mathrm{IG}|$ per wavelength interval; blue / orange = the third of the spectra with the **most** / **least** of this parameter, brown = both
    - **Black line: the mean spectrum**, as the size of its features (mean $|y/c-1|/s$, what the network sees) · dashed: bands of the molecule
    """)


@app.cell
def _(
    BLUE,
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
    molecule_bands = table("bands").filter(pl.col("wavelength") < 7.8)
    MEAN_SPECTRUM = "mean spectrum (size of the features)"


    def band_lines(p):
        return alt.Chart(molecule_bands.filter(pl.col("parameter") == p)).mark_rule(color="#555555", strokeDash=[3, 3]).encode(x="wavelength:Q")


    def ariel_importance(p, output):
        scale, legend = colors({"highest third": BLUE, "lowest third": ORANGE, MEAN_SPECTRUM: INK}, labelLimit=320, symbolOpacity=1)
        data = table("ig_ariel").filter((pl.col("parameter") == p) & (pl.col("output") == output))
        bars = alt.Chart(data).mark_rect(opacity=0.55).encode(
            x=wavelength_axis("lo:Q"), x2="hi:Q", y=alt.Y("importance:Q", title="importance", axis=alt.Axis(labels=False, ticks=False, grid=False)), y2=alt.datum(0),
            color=alt.Color("group:N", scale=scale, legend=legend), tooltip=["group", alt.Tooltip("lo:Q", format=".2f"), alt.Tooltip("importance:Q", format=".3f")])
        line = alt.Chart(table("ig_spectrum").with_columns(group=pl.lit(MEAN_SPECTRUM))).mark_line(strokeWidth=1.3, point=alt.OverlayMarkDef(size=10, color=INK)).encode(
            x="wavelength:Q", y=alt.Y("size:Q", scale=alt.Scale(zero=False), axis=None), color=alt.Color("group:N", scale=scale, legend=legend))
        marks = bars if p == "T" else bars + band_lines(p)
        return alt.layer(marks, line).resolve_scale(y="independent").properties(width=410, height=105, title=f"{NAMES[p]}: {output}")


    fig_ig_ariel = styled(alt.vconcat(*[alt.hconcat(ariel_importance(p, "prediction"), ariel_importance(p, "error bar"), spacing=25) for p in PARAMS], spacing=8)
                          .properties(title="Which bins move the prediction (left) and its error bar (right)"))
    fig_ig_ariel
    return MEAN_SPECTRUM, band_lines


@app.cell
def _(mo):
    mo.md(r"""
    - **Good:** a molecule is read from **its own bands**; H2O also from below 1 µm
    - **Temperature** uses many bins: it stretches the whole spectrum
    - **Little of a molecule** (orange): the network still looks at its bands, to see that nothing is there
    - **Not just a copy of the spectrum:** bars and black line are only loosely related (table)
    - The bins that move the prediction also set its error bar
    """)


@app.cell
def _(NAMES, mo, table):
    mo.md("**Correlation over the 52 bins**\n\n| | " + " | ".join(NAMES[r["parameter"]] for r in table("ig_correlation").iter_rows(named=True)) + " |\n|:--|" + "--:|" * 6
          + "".join(f"\n| {label} | " + " | ".join(f"{r[c]:.2f}" for r in table("ig_correlation").iter_rows(named=True)) + " |"
                    for label, c in (("prediction vs its error bar", "prediction_errorbar"), ("prediction vs mean spectrum", "prediction_spectrum"))))


@app.cell
def _(mo):
    mo.md(r"""
    ### 11.2 Mean over 1000 spectra, random binnings

    The same question without the Ariel bins: the importance of every bin is spread over its width, then averaged.
    """)


@app.cell
def _(
    BLUE,
    INK,
    MEAN_SPECTRUM,
    NAMES,
    PARAMS,
    alt,
    band_lines,
    colors,
    pl,
    styled,
    table,
    wavelength_axis,
):
    def random_importance(p):
        scale, legend = colors({"prediction": BLUE, "error bar": "#2a9d8f", MEAN_SPECTRUM: INK}, labelLimit=320, symbolType="stroke", symbolOpacity=1)
        areas = alt.Chart(table("ig_random").filter(pl.col("parameter") == p)).mark_area(opacity=0.25, line={"strokeWidth": 2}).encode(
            x=wavelength_axis(), y=alt.Y("density:Q", title="importance", stack=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
            color=alt.Color("output:N", scale=scale, legend=legend))
        line = alt.Chart(table("ig_random_spectrum").with_columns(output=pl.lit(MEAN_SPECTRUM))).mark_line(strokeWidth=1.3, strokeDash=[5, 3]).encode(
            x="wavelength:Q", y=alt.Y("size:Q", scale=alt.Scale(zero=False), axis=None), color=alt.Color("output:N", scale=scale, legend=legend))
        marks = areas if p == "T" else areas + band_lines(p)
        return alt.layer(marks, line).resolve_scale(y="independent").properties(width=410, height=105, title=NAMES[p])


    fig_ig_random = styled(alt.vconcat(*[alt.hconcat(random_importance(a), random_importance(b), spacing=25) for a, b in zip(PARAMS[::2], PARAMS[1::2])], spacing=8))
    fig_ig_random


@app.cell
def _(mo):
    mo.md(r"""
    - **Same bands as with the Ariel bins** → the network learned the molecules, not positions in a list
    - NH3: the 1.5 µm band counts more than with the Ariel bins
    - Smoother, because many of the binnings have only a few wide bins

    ### 11.3 Single spectra

    The first three Ariel test spectra, not picked. **Blue pushes the prediction up, orange down**; title: flat spectrum → prediction (truth)
    """)


@app.cell
def _(
    BLUE,
    INK,
    NAMES,
    ORANGE,
    PARAMS,
    alt,
    band_lines,
    pl,
    styled,
    table,
    wavelength_axis,
):
    def single_map(name, show_bands=True):
        bins = table("ig_single_bins").filter(pl.col("spectrum") == name).with_columns(
            center=(pl.col("lo") * pl.col("hi")).sqrt(), low=pl.col("depth") - pl.col("sigma"), high=pl.col("depth") + pl.col("sigma"))
        y = alt.Y("depth:Q", title="depth (%)", scale=alt.Scale(zero=False))
        spectrum = (alt.Chart(bins).mark_rule(color=INK, opacity=0.35).encode(x=wavelength_axis("center:Q"), y=alt.Y("low:Q", title="depth (%)", scale=alt.Scale(zero=False)), y2="high:Q")
                    + alt.Chart(bins).mark_circle(color=INK, size=14, opacity=1).encode(x="center:Q", y=y)).properties(width=270, height=245, title=name)

        def panel(p):
            data = table("ig_single").filter((pl.col("spectrum") == name) & (pl.col("parameter") == p))
            first = data.row(0, named=True)
            number = lambda v: (f"{v:,.0f}" if p == "T" else f"{v:.1f}").replace("-", "−")
            title = f"{NAMES[p] if p != 'T' else 'T'}: {number(first['start'])} → {number(first['end'])}" + ("" if first["true"] is None else f" ({number(first['true'])})")
            bars = alt.Chart(data).mark_rect().encode(
                x=wavelength_axis("lo:Q"), x2="hi:Q", y=alt.Y("push:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)), y2=alt.datum(0),
                color=alt.condition("datum.push > 0", alt.value(BLUE), alt.value(ORANGE)), tooltip=[alt.Tooltip("lo:Q", format=".2f"), alt.Tooltip("push:Q", format=".3f")])
            return (bars if p == "T" else bars + band_lines(p)).properties(width=195, height=80, title=alt.TitleParams(title, fontSize=12))

        maps = [panel(p) for p in PARAMS]
        return alt.hconcat(spectrum, alt.vconcat(alt.hconcat(*maps[:3], spacing=10), alt.hconcat(*maps[3:], spacing=10), spacing=6), spacing=15)


    fig_ig_single = styled(alt.vconcat(*[single_map(f"Ariel {k}") for k in (1, 2, 3)], spacing=14))
    fig_ig_single
    return (single_map,)


@app.cell
def _(mo):
    mo.md(r"""
    - A strong band pushes its molecule **up**; a missing band pushes it **down**
    - **Caveat for all these maps:** the flat reference spectrum is itself unfamiliar to the network (warning $D$ on 100 % of the Ariel, 63 % of the random-binning spectra)

    ### 11.4 The error bars give the planet away
    """)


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
    - **Bad:** *T* and CO move when only the error bars change. They should not
    - (× 0.5 is outside the training range for most spectra; × 1.4 and × 2 are mostly inside)
    - Why: in our generator the noise grows with the size of the atmosphere → error bars give the planet away
    - Real error bars come from star and instrument → **must be fixed before WASP-39b** (section 13)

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
    - Our file has no error bars → **assumed** here, then scaled by ¼ … 4
    - **Found later (slice 015): the published error bars**, ≈ 0.27× the assumed ones, so near the left end (¼). There this network is far outside its training range
      → not a better answer; repeated with the new networks in section 13
    - H₂O and CO₂ hardly move; **temperature: 1200–1800 K, depending on the assumption**
    - Simplified generator, guessed bin edges, mostly outside the training range → numbers not trustworthy yet

    **Which wavelengths drive these predictions?** (assumed error bars × 1; blue pushes up, orange down; title: flat spectrum → prediction)
    """)


@app.cell
def _(single_map, styled):
    fig_ig_wasp = styled(single_map("WASP-39b"))
    fig_ig_wasp


@app.cell
def _(mo):
    mo.md(r"""
    - **CO2:** from the 4.3 µm feature, which is real CO2 absorption in WASP-39b · temperature: mostly around 4.3 µm and below 1 µm
    - CO: 4.5–4.8 µm · H2O: mostly below 1 µm and 1–2 µm
    - The maps hardly change with the assumed error bars (correlation ≥ 0.93 for × ½ and × 2)

    ## 13. Noise independent of the planet (slice 015)

    - **New noise for the training:** level drawn at random (0.3–300 ppm, at most 3 % of the depth), variation with wavelength taken from a random Ariel Big Challenge spectrum
    - **Broader noise:** the same, plus a random smooth tilt and more scatter from bin to bin → one more network
    - **The error bars no longer tell *T*:** share of the variation of *T* that they explain together with the mean depth: old noise 32 %, new noise 16 %, **mean depth alone 16 %**
      (Ariel bins; measured on the spectra, without our networks)
    """)


@app.cell
def _(
    BLUE,
    GREY,
    INK,
    ORANGE,
    alt,
    colors,
    pl,
    styled,
    table,
    wavelength_axis,
):
    noise_old, noise_new = "old training noise", "new training noise (median, 5–95 %)"
    noise_scale, noise_legend = colors({noise_old: BLUE, noise_new: ORANGE, "WASP-39b, NIRSpec PRISM": INK, "WASP-39b, MIRI": GREY}, columns=2, symbolOpacity=1)
    noise_color = alt.Color("series:N", scale=noise_scale, legend=noise_legend)
    noise_y = alt.Scale(type="log", domain=[0.2, 100], nice=False)
    noise_abc = alt.Chart(table("noise_shape_abc").with_columns(series=pl.lit(noise_new)))
    noise_real = table("noise_shape_wasp").with_columns(series="WASP-39b, " + pl.col("instrument"))
    fig_noise_shape = styled(
        (
            noise_abc.mark_area(opacity=0.2).encode(x=wavelength_axis(), y=alt.Y("low:Q", title="noise relative to 1.5 µm", scale=noise_y, axis=alt.Axis(values=[0.3, 1, 3, 10, 30, 100], format="~g")), y2="high:Q", color=noise_color)
            + noise_abc.mark_line(strokeWidth=2.5).encode(x=wavelength_axis(), y="mid:Q", color=noise_color)
            + alt.Chart(table("noise_shape_old").with_columns(series=pl.lit(noise_old))).mark_line(strokeWidth=2.5).encode(x=wavelength_axis(), y="size:Q", color=noise_color)
            + alt.Chart(noise_real).mark_circle(size=16, opacity=0.8).encode(
                x=wavelength_axis(), y="size:Q", color=noise_color, tooltip=["series", alt.Tooltip("wavelength:Q", format=".2f"), alt.Tooltip("size:Q", format=".2f")])
        ).properties(width=620, height=270, title="How the noise changes with wavelength (equally wide bins)")
    )
    fig_noise_shape


@app.cell
def _(mo):
    mo.md(r"""
    - **Real JWST noise looks different:** from 1.5 µm on the training noise rises, the PRISM noise first *falls* and then rises late (2–5 µm: 4–5× below the orange line). Only 6 % of its bins lie inside the orange band
    - The broader noise covers 76 % of the PRISM bins, but bin by bin: a curve that stays so low over the whole 2–5 µm is still rare

    **Old and new networks on old and new noise** (same planets and bins, only the noise differs)
    """)


@app.cell
def _(BLUE, INK, ORANGE, TEAL, alt, colors, pl, rule, styled, table):
    noise_models = (
        table("noise_models")
        .group_by("bins", "noise", "model", maintain_order=True)
        .agg(pl.col("error_T", "error_mean", "inside", "warned").mean())
        .filter(pl.col("noise") != "broad")
        .with_columns(network=pl.col("model").replace_strict({"old": "trained on old noise", "new": "trained on new noise", "broad": "trained on broader noise"}), noise=pl.col("noise") + " noise")
    )
    networks_scale, networks_legend = colors({"trained on old noise": BLUE, "trained on new noise": ORANGE, "trained on broader noise": TEAL})


    def noise_panel(bins, field, title, first):
        networks = ["trained on old noise", "trained on new noise", "trained on broader noise"]
        base = alt.Chart(noise_models.filter(pl.col("bins") == bins)).encode(
            x=alt.X("noise:N", sort=["old noise", "new noise"], title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("network:N", sort=networks),
            y=alt.Y(f"{field}:Q", title="error (1 = knows nothing)" if first else None, scale=alt.Scale(domain=[0, 1.55], nice=False)))
        bars = base.mark_bar().encode(
            color=alt.Color("network:N", scale=networks_scale, legend=networks_legend),
            tooltip=["bins", "noise", "network", alt.Tooltip(f"{field}:Q", format=".3f"), alt.Tooltip("inside:Q", title="inside 1σ", format=".0%"), alt.Tooltip("warned:Q", title="warnings", format=".0%")])
        numbers = base.mark_text(dy=-7, fontSize=11, color=INK).encode(text=alt.Text(f"{field}:Q", format=".2f"))
        return (rule(1) + bars + numbers).properties(width=190, height=210, title=title)


    fig_noise_models = styled(alt.hconcat(
        noise_panel("Ariel bins", "error_T", "Temperature, Ariel bins", True), noise_panel("Ariel bins", "error_mean", "All 6, Ariel bins", False),
        noise_panel("random binnings", "error_T", "Temperature, random", False), noise_panel("random binnings", "error_mean", "All 6, random", False), spacing=12))
    fig_noise_models


@app.cell
def _(mo):
    mo.md(r"""
    - **The new networks handle both**, and lose almost nothing on the old noise (mean error +1 to +2 %, *T* +4 to +5 %)
    - **The old network fails on the new noise:** worse than knowing nothing for *T*. Probably two reasons, not separated: the give-away of 11.4, and noise it has never seen (it warns on 79 % of the Ariel spectra itself)
    - Error bars of the new networks still about right: 65–70 % inside 1σ
    - **Training on broader noise costs nothing** here, and helps a little on broader noise (Ariel bins, mean error 0.43 instead of 0.44)
    - (Error in prior widths, mean of 2 ensembles of 5 each, Set Transformer trained for 100k steps. Old and new noise also differ in strength: compare the networks, not the noises)

    **The decisive test: change only the error bars, as in 11.4**
    """)


@app.cell
def _(BLUE, ORANGE, alt, pl, rule, styled, table):
    scan_names = {("old", "old"): "old network, old noise", ("new", "new"): "new network, new noise", ("new", "old"): "new network, old noise"}
    noise_scan = table("noise_scan").with_columns(
        series=pl.concat_str(pl.col("model") + " network, " + pl.col("noise") + " noise")).filter(pl.col("series").is_in(list(scan_names.values())))


    def scan_panel(parameter, bins, title, first):
        order = list(scan_names.values())
        lines = alt.Chart(noise_scan.filter((pl.col("parameter") == parameter) & (pl.col("bins") == bins))).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=40)).encode(
            x=alt.X("k:Q", title="error bars × …", scale=alt.Scale(type="log", domain=[0.5, 2], nice=False), axis=alt.Axis(values=[0.5, 1, 2], format="~g")),
            y=alt.Y("shift:Q", title="shift of the prediction (prior widths)" if first else None, scale=alt.Scale(domain=[-0.15, 0.2], nice=False)),
            color=alt.Color("series:N", sort=order, scale=alt.Scale(domain=order, range=[BLUE, ORANGE, ORANGE]), legend=alt.Legend(orient="top", title=None, symbolType="stroke", symbolSize=300)),
            strokeDash=alt.StrokeDash("series:N", sort=order, scale=alt.Scale(domain=order, range=[[1, 0], [1, 0], [5, 4]]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["series", alt.Tooltip("k:Q", format=".2f"), alt.Tooltip("shift:Q", format="+.3f"), alt.Tooltip("typical:Q", title="single spectrum, typical", format=".3f"), alt.Tooltip("warned:Q", title="warnings", format=".0%")])
        return (rule(0) + lines).properties(width=175, height=210, title=title)


    fig_noise_scan = styled(alt.hconcat(
        scan_panel("T", "Ariel bins", "Temperature, Ariel bins", True), scan_panel("CO", "Ariel bins", "CO, Ariel bins", False),
        scan_panel("T", "random binnings", "Temperature, random", False), scan_panel("CO", "random binnings", "CO, random", False), spacing=12))
    fig_noise_scan


@app.cell
def _(mo):
    mo.md(r"""
    - **Passed on the new noise:** no systematic shift any more, *T* at most 0.016 prior widths ≈ 10 K (old network: up to 0.17 ≈ 110 K). Limit fixed before the test: 0.03
    - **Single spectra** still move a little, up or down: typically 0.02–0.05 for *T* (old network: 0.13–0.21). Some of this is right: noisier bins should count less
    - **Not passed on the old noise with the Ariel bins** (dashed): *T* shifts almost as before, reason unknown. With random binnings it does not
    - The network trained on broader noise (not shown) behaves in the same way
    - (Median over 1000 spectra, 1 ensemble of 5 per network)

    **WASP-39b with its published error bars: another first look, *not* a result**
    """)


@app.cell
def _(BLUE, NAMES, ORANGE, TEAL, alt, colors, pl, styled, table):
    real_names = {"old": "old network", "new": "new network", "broad": "new network, broader noise"}
    real_scale, real_legend = colors({"old network": BLUE, "new network": ORANGE, "new network, broader noise": TEAL})
    real_scan = table("wasp_real_scan").with_columns(
        network=pl.col("model").replace_strict(real_names), low=pl.col("mean") - pl.col("sd"), high=pl.col("mean") + pl.col("sd"),
        state=pl.when(pl.col("warned")).then(pl.lit("warning")).otherwise(pl.lit("no warning")))
    state_fill = alt.condition("datum.warned", alt.value("white"), alt.Fill("network:N", scale=real_scale, legend=None))  # white = warning


    def real_panel(p):
        limits = [300, 2900] if p == "T" else {"H2O": [-6.5, -4], "CO2": [-8, -5.5], "CO": [-6.5, -3]}[p]
        x = alt.X("k:Q", title="published error bars × …", scale=alt.Scale(type="log", domain=[0.25, 4], nice=False), axis=alt.Axis(values=[0.25, 1, 4], format="~g"))
        y = alt.Y("mean:Q", title=None, scale=alt.Scale(domain=limits, nice=False), axis=alt.Axis(tickCount=5))
        data = real_scan.filter(pl.col("parameter") == p)
        band = alt.Chart(data.filter((pl.col("model") == "new") & (pl.col("seed") == 0))).mark_area(color=ORANGE, opacity=0.15, clip=True).encode(
            x=x, y=alt.Y("low:Q", title=None, scale=alt.Scale(domain=limits, nice=False)), y2="high:Q")
        base = alt.Chart(data).encode(x=x, y=y, color=alt.Color("network:N", scale=real_scale, legend=real_legend), detail="seed:N")
        dots = base.mark_point(size=45, opacity=1, clip=True).encode(
            fill=state_fill,
            tooltip=["network", "seed", "state", alt.Tooltip("k:Q", format=".2f"), alt.Tooltip("mean:Q", format=".2f"), alt.Tooltip("sd:Q", format=".2f")])
        return (band + base.mark_line(strokeWidth=1.8, clip=True) + dots).properties(width=180, height=190, title=NAMES[p] + (" (K)" if p == "T" else " (log X)"))


    fig_wasp_real = styled(alt.hconcat(*[real_panel(p) for p in ("T", "H2O", "CO2", "CO")], spacing=12))
    fig_wasp_real
    return real_legend, real_names, real_scale, state_fill


@app.cell
def _(mo):
    mo.md(r"""
    - Two lines per network = two separately trained ensembles · open circle = the network **warns** · band: 1σ of one new ensemble
    - **All networks warn at the published error bars (× 1)** → numbers not trustworthy. The broader noise did not change that
    - **Temperature** depends on the size of the error bars: 1440–1560 K (± 430–510 K) at × 1, but 1100 to 2300 K over the whole range
    - Abundances of the new networks hardly do. But their *shape* matters, see below

    **Why the warning? It comes from the *shape* of the noise** (same depths, same noise at 1.5 µm, only the change with wavelength replaced)
    """)


@app.cell
def _(alt, pl, real_legend, real_names, real_scale, state_fill, styled, table):
    shape_names = {"real": "published (JWST)", "ABC median shape": "like the new training noise", "flat shape": "same at all wavelengths"}
    shape_check = table("wasp_real_shape").with_columns(
        network=pl.col("model").replace_strict(real_names), noise=pl.col("shape").replace_strict(shape_names),
        state=pl.when(pl.col("warned")).then(pl.lit("warning")).otherwise(pl.lit("no warning")))
    fig_wasp_shape = styled(
        alt.Chart(shape_check).mark_point(size=130, opacity=1, strokeWidth=2).encode(
            x=alt.X("T:Q", title="predicted temperature of WASP-39b (K)", scale=alt.Scale(domain=[900, 2500], nice=False)),
            y=alt.Y("noise:N", sort=list(shape_names.values()), title=None, axis=alt.Axis(labelLimit=220, grid=True)),
            yOffset=alt.YOffset("network:N", sort=list(real_names.values())),
            color=alt.Color("network:N", scale=real_scale, legend=real_legend), fill=state_fill,
            tooltip=["network", "seed", "noise", "state", "T"],
        ).properties(width=480, height=150, title="Change of the noise with wavelength (open circle = warning)")
    )
    fig_wasp_shape


@app.cell
def _(mo):
    mo.md(r"""
    - With noise shaped like in the training the new networks **do not warn**: the problem is the noise, not the spectrum itself
    - **Cause: the low noise from 2 to 5.4 µm** as a whole. One window of it alone is mostly no problem; neither the jump to MIRI nor the scatter between bins explains the warning
    - The noise shape alone moves *T* by up to ≈ 1000 K
    - **No warning is no guarantee:** with equal noise at all wavelengths three of the four new ensembles do not warn, and predict 2030–2350 K

    **Which predictions survive another noise shape?** (same depths, 16 noise shapes: published, training-like, and mixtures of the two)
    """)


@app.cell
def _(INK, NAMES, alt, pl, real_names, real_scale, styled, table):
    swap = table("wasp_swap").filter(pl.col("model") != "old").with_columns(
        network=pl.col("model").replace_strict(real_names), row=pl.col("model").replace_strict({"new": "new", "broad": "broader"}) + pl.lit(", ") + (pl.col("seed") + 1).cast(pl.String))
    swap_published = (
        swap.filter(pl.col("shape") == "all real")
        .join(table("wasp_real_scan").filter(pl.col("k") == 1).select("model", "seed", "parameter", "sd"), on=["model", "seed", "parameter"])
        .with_columns(low=pl.col("mean") - pl.col("sd"), high=pl.col("mean") + pl.col("sd"))
    )


    def swap_panel(p, first):
        # the four abundances share one width in dex, so their spreads can be compared by eye
        limits = {"T": [900, 2100], "H2O": [-6.4, -4.2], "CO2": [-7.8, -5.6], "CH4": [-8.4, -6.2], "CO": [-6.5, -4.3]}[p]
        x = alt.X("mean:Q", title="K" if p == "T" else "log X", scale=alt.Scale(domain=limits, nice=False), axis=alt.Axis(tickCount=4))
        y = alt.Y("row:N", sort=["new, 1", "new, 2", "broader, 1", "broader, 2"], title=None, axis=alt.Axis(labels=first, ticks=False, grid=True))
        dots = alt.Chart(swap.filter((pl.col("parameter") == p) & (pl.col("shape") != "all real"))).mark_circle(size=55, opacity=0.5).encode(
            x=x, y=y, color=alt.Color("network:N", scale=real_scale, legend=None), tooltip=["row", "shape", alt.Tooltip("mean:Q", format=".2f"), "warned"])
        published = alt.Chart(swap_published.filter(pl.col("parameter") == p))
        bar = published.mark_rule(color=INK, strokeWidth=1.5, clip=True).encode(x=alt.X("low:Q", scale=alt.Scale(domain=limits, nice=False)), x2="high:Q", y=y)
        mark = published.mark_tick(color=INK, thickness=3, size=18).encode(x=x, y=y, tooltip=["row", alt.Tooltip("mean:Q", format=".2f"), alt.Tooltip("sd:Q", format=".2f")])
        return (dots + bar + mark).properties(width=145, height=130, title=NAMES[p])


    fig_wasp_swap = styled(alt.hconcat(*[swap_panel(p, p == "T") for p in ("T", "H2O", "CO2", "CH4", "CO")], spacing=12))
    fig_wasp_swap


@app.cell
def _(mo):
    mo.md(r"""
    - Black = published noise, with the predicted 1σ error bar · dots = the 15 other noise shapes · one row per ensemble (orange: new noise, green: broader noise)
    - **Only H₂O is robust:** log X between −5.15 and −5.45 for every shape. Robust does not mean right: the networks still warn at the published noise
    - **CH₄ is not:** −6.4 to −8.3, far more than its error bar. CO, CO₂ (0.7–0.8 dex) and *T* (1000–2000 K) depend on the shape, too
    - → **The training needs JWST-like noise** before *T*, CH₄, CO₂ and CO of WASP-39b mean anything

    **Still open**

    - The new networks warn on 21–24 % of normal Ariel spectra with the new noise, reason unknown → their warning $D$ is not reliable yet
    - The shift of *T* on the old noise with the Ariel bins

    ## 14. Where we stand

    **Works**

    - Calibrated, accurate networks on spectra like the training spectra
    - One network for any binning, on simulated spectra
    - Training noise that does not give the planet away

    **Open**

    - Noise shaped like JWST's is missing in the training → WASP-39b is out of range (section 13)
    - Error bars far from the training data: repulsion setting still to be confirmed on an untouched range
    - Are we at the limit of what the spectra allow? Needs a classical retrieval to compare with

    **Next, in this order**

    1. **The new, more realistic simulator** (PLATON) in place of our simplified generator: test, speed, first small data set (slice 017, started)
    2. JWST-like noise shapes in the training
    3. Then WASP-39b properly

    ## 15. Questions one might ask

    /// details | Why simulated spectra and not real ones?
    For real planets the true parameters are unknown, and there are far too few spectra to train on.
    ///

    /// details | How do you know that the error bars are right?
    - On simulated spectra the truth is known: count how often it lies inside (sections 5, 10)
    - In the toy: direct comparison with the exact answer (section 7)
    - On real spectra: not checkable this way; only the warning $D$ (section 8)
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
