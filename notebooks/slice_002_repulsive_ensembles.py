import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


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
    from scipy.stats import norm

    # run from the repo root regardless of where marimo was started
    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))

    from source_jax.eval.metrics import (
        LABEL_NAMES,
        calibration_curve,
        combine,
        pit,
        quantile_edges,
        reliability,
        sliced,
        summary,
    )
    from source_jax.eval.report import variant_kwargs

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
        pit,
        pl,
        quantile_edges,
        reliability,
        sliced,
        summary,
        variant_kwargs,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Slice 002: are our uncertainties right? Deep ensembles, repulsion, and calibration

    ## The task
    A neural network reads a transmission spectrum (51 wavelength bins) and predicts six atmospheric parameters:
    the planet temperature T and the log mixing ratios of H₂O, CO₂, CH₄, CO and NH₃. For every parameter
    it predicts a **mean $\mu$** and a **variance $\sigma^2$**, trained with the Gaussian negative log-likelihood (NLL).

    ## Two kinds of uncertainty
    We train a **deep ensemble**: M copies of the network (here M = 10–15) with different random
    initializations. Following Bahl et al. (2025, 2026) we call the two parts of the uncertainty:

    - **$\sigma_{\mathrm{syst}}$** ("systematic", aleatoric): what each network itself predicts as $\sigma^2$. It should describe how far the
      truth can be from the prediction for *this kind of spectrum*.
    - **$\sigma_{\mathrm{stat}}$** ("statistical", epistemic): how much the M networks disagree, i.e. the spread of their $\mu$.
      It should be large where the training data do not pin down the answer (sparse regions, unusual spectra).

    The ensemble prediction is the average $\overline{\mu} = M^{-1}\sum_i \mu_i$ with total variance
    $\sigma^2_{\mathrm{tot}} = \sigma^2_{\mathrm{syst}} + \sigma^2_{\mathrm{stat}}$.

    ## The problem
    Our existing ensembles are **too cautious**: about 93–100% of test points fall inside the ±1σ interval,
    where a correct ("calibrated") Gaussian uncertainty gives 68.3%. The uncertainty bars we would put on
    WASP-39b are therefore too wide, and the split into $\sigma_{\mathrm{syst}}$ and $\sigma_{\mathrm{stat}}$ is not trustworthy.

    ## What this slice does
    1. **Port the model to JAX** (Equinox) and check that it is exactly the same model as the PyTorch one. *(done)*
    2. **Diagnose** the old ensemble with *pulls* (defined below): which of the two parts is wrong? *(done)*
    3. **Repulsive ensembles:** train all M networks together and add a term that pushes their predictions apart
       (function-space repulsion, D'Angelo & Fortuin 2021; Bahl et al. 2025). With the right strength β this turns
       the ensemble into an approximate sample from the Bayesian posterior, so $\sigma_{\mathrm{stat}}$ becomes meaningful.
       β = 0 is an ordinary deep ensemble, trained jointly. *(running)*
    4. **Better ways to combine the members** (Bahl et al. 2026): when the training data are noise-free, as our
       simulations are, simply averaging the members' $\sigma^2$ over-estimates the error of the averaged $\mu$. *(partly done)*
    5. Scans over β, training-set size and added noise, then WASP-39b. *(planned)*
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## The data

    **Inputs.** Each example is a simulated transmission spectrum of an exoplanet atmosphere: the transit depth
    (the fraction of starlight blocked by planet plus atmosphere) in 51 wavelength bins from about 0.6 to 7 μm.
    Molecules absorb at characteristic wavelengths, so the bumps in the spectrum encode the composition, and the
    overall amplitude of the features depends on temperature (through the atmospheric scale height).
    The simulations are **noise-free**: the same parameters always give the same spectrum.

    Before the network sees a spectrum, it is normalized per spectrum (subtract its mean, divide by its standard
    deviation). The network therefore sees only the **shape** of the spectrum, not its absolute depth, which mostly
    reflects the planet and star sizes.

    **Targets.** Six numbers per spectrum: the planet temperature T [K] and the log₁₀ volume mixing ratios of
    H₂O, CO₂, CH₄, CO and NH₃. During training they are standardized (zero mean, unit variance); all numbers in this
    notebook are in original units.

    **Split.** 84,709 training spectra, split 80/20 into 67,768 for training and 16,941 for validation (model selection),
    plus 21,178 test spectra that are only used for the final evaluation. The split is identical in PyTorch and JAX.
    """)
    return


@app.cell
def _(LABEL_NAMES, np, pl):
    from source_jax.data import read_split

    # test set (original units); wavelengths.npy holds 52 values for 51 bins: we assume they are bin edges
    spectra_test, labels_test = read_split("test")
    _edges = np.load("data/cleaned_up_version/wavelengths.npy")
    wavelength_centres = 0.5 * (_edges[1:] + _edges[:-1])
    labels_test_df = pl.DataFrame(labels_test, schema=LABEL_NAMES)
    labels_test_df.describe()
    return labels_test, spectra_test, wavelength_centres


@app.cell
def _(mo):
    mo.md(r"""
    The table summarizes the test targets. The abundances were drawn independently and roughly uniformly in log space
    (H₂O and CH₄ from −9 to −3, CO₂ and NH₃ from −9 to −4, CO from −6 to −3; the pairwise correlations are below 0.01).
    The temperature distribution is skewed: most planets are below 2000 K, and only about 2% are hotter than 3000 K,
    so the model sees few hot examples. This is where we expect a larger $\sigma_{\mathrm{stat}}$.
    """)
    return


@app.cell
def _(LABEL_NAMES, alt, labels_test, np, pl):
    # pre-binned histograms (altair should not receive 127k raw rows)
    _rows = []
    for _j, _t in enumerate(LABEL_NAMES):
        _counts, _edges = np.histogram(labels_test[:, _j], bins=40)
        _rows += [
            {"target": _t, "lo": float(_a), "hi": float(_b), "spectra": int(_n)}
            for _a, _b, _n in zip(_edges[:-1], _edges[1:], _counts)
        ]
    alt.Chart(pl.DataFrame(_rows)).mark_bar().encode(
        x=alt.X("lo:Q", title=None),
        x2="hi:Q",
        y=alt.Y("spectra:Q", title="test spectra"),
        tooltip=["target", alt.Tooltip("lo:Q", format=".2f"), alt.Tooltip("hi:Q", format=".2f"), "spectra"],
    ).properties(width=200, height=130).facet(
        facet=alt.Facet(
            "target:N", sort=LABEL_NAMES, title="Distribution of the targets (test set; T in K, others log₁₀ mixing ratio)"
        ),
        columns=3,
    ).resolve_scale(x="independent")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Example spectra

    Pick a few test spectra. **Left:** the raw transit depth. **Right:** the same spectra after the per-spectrum
    normalization, i.e. what the network actually receives. The colour is the planet temperature. The table below
    gives the true parameters of each example next to the baseline ensemble's prediction $\overline{\mu}$ ± $\sigma_{\mathrm{tot}}$
    (PyTorch ensemble_2, members combined by averaging).
    """)
    return


@app.cell
def _(mo):
    example_seed = mo.ui.number(start=0, stop=10_000, value=0, step=1, label="Random seed for the examples")
    n_examples = mo.ui.slider(1, 8, value=5, label="Number of examples")
    mo.hstack([example_seed, n_examples], justify="start")
    return example_seed, n_examples


@app.cell
def _(example_seed, labels_test, n_examples, np):
    _rng = np.random.default_rng(example_seed.value)
    # stratify by temperature so that the examples cover cool and hot planets
    _order = np.argsort(labels_test[:, 0])
    _strata = np.array_split(_order, n_examples.value)
    example_idx = np.array([_rng.choice(_s) for _s in _strata])
    return (example_idx,)


@app.cell
def _(alt, example_idx, labels_test, pl, spectra_test, wavelength_centres):
    # plain field names: Vega-Lite reads "[...]" in a field name as nested access
    _rows = []
    for _i in example_idx:
        _x = spectra_test[_i]
        _xn = (_x - _x.mean()) / (_x.std(ddof=1) + 1e-8)
        for _w, _a, _b in zip(wavelength_centres, _x, _xn):
            _rows.append(
                {
                    "example": f"#{_i}",
                    "T_K": float(labels_test[_i, 0]),
                    "wavelength_um": float(_w),
                    "depth": float(_a),
                    "normalized": float(_b),
                }
            )
    _base = alt.Chart(pl.DataFrame(_rows)).encode(
        x=alt.X(
            "wavelength_um:Q",
            title="wavelength [μm]",
            scale=alt.Scale(type="log", domain=[0.5, 7.5], nice=False),
            axis=alt.Axis(values=[0.6, 1, 2, 3, 5, 7]),
        ),
        color=alt.Color("T_K:Q", scale=alt.Scale(scheme="plasma"), title="T [K]"),
        detail="example:N",
        tooltip=[
            "example",
            alt.Tooltip("T_K:Q", title="T [K]", format=".0f"),
            alt.Tooltip("wavelength_um:Q", title="wavelength [μm]", format=".2f"),
            alt.Tooltip("depth:Q", title="transit depth", format=".5f"),
            alt.Tooltip("normalized:Q", format=".2f"),
        ],
    )
    alt.hconcat(
        _base.mark_line(point=True)
        .encode(y=alt.Y("depth:Q", title="transit depth", scale=alt.Scale(type="log")))
        .properties(title="Raw spectra (transit depth, log scale)", width=330, height=260),
        _base.mark_line(point=True)
        .encode(y=alt.Y("normalized:Q", title="normalized depth"))
        .properties(title="Network input (per-spectrum normalized)", width=330, height=260),
    )
    return


@app.cell
def _(LABEL_NAMES, combine, example_idx, labels_test, np, pl, test_sets):
    _p, _y = test_sets["PyTorch ensemble_2 (M=15)"]
    assert np.allclose(_y, labels_test, rtol=1e-5, atol=1e-3)
    _c = combine(_p)
    _rows = []
    for _i in example_idx:
        _row = {"example": f"#{_i}"}
        for _j, _t in enumerate(LABEL_NAMES):
            _fmt = "{:.0f}" if _t == "T" else "{:.2f}"
            _row[f"{_t} true"] = _fmt.format(labels_test[_i, _j])
            _row[f"{_t} pred"] = (_fmt + " ± " + _fmt).format(_c["mu"][_i, _j], np.sqrt(_c["s2_tot"][_i, _j]))
        _rows.append(_row)
    pl.DataFrame(_rows)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Which predictions are compared

    Every result below is computed from saved test-set predictions (21,178 simulated spectra never used in training):

    - **PyTorch ensemble_2 (M=15)**: the best existing ensemble (`runs/2025_09_10`), the baseline. Its checkpoints were
      re-run through the JAX port, which reproduces PyTorch to 1e-9 in float64, with the correct label scaling.
    - **JAX single (seed 0)**: one network trained in JAX with the same recipe. It reaches the same quality as a
      single PyTorch member (validation NLL −17.78 vs −17.745 ± 0.014), which validates the port and the training loop.
    - **JAX ens …**: jointly trained JAX ensembles (M = 10). The name gives the variant: `beta0` = no repulsion,
      `beta1_mu` = repulsion strength β = 1 on the predicted means, `gsig` = with a global $\sigma_{\mathrm{syst}}$ head (section 4).
      New runs appear here automatically when they finish (re-run this cell).
    """)
    return


@app.cell
def _(Path):
    # all prediction sets on disk: name -> directory with predictions_{val,test}.npz
    prediction_dirs = {
        "PyTorch ensemble_2 (M=15)": Path(
            "runs/2025_09_10/out/ensemble/ensemble_2/test_predictions/jax_repredict"
        ),
        "JAX single (seed 0)": Path("runs/2026_11_11_jax_single/out/seed0"),
    }
    for _d in sorted(Path("runs/2026_11_11_jax_ensemble/out").glob("*/")):
        if (_d / "predictions_test.npz").exists():
            prediction_dirs[f"JAX ens {_d.name}"] = _d
    prediction_dirs = {k: v for k, v in prediction_dirs.items() if (v / "predictions_test.npz").exists()}
    list(prediction_dirs)
    return (prediction_dirs,)


@app.cell
def _(np, prediction_dirs):
    # test predictions [M, N, 6, (mu, sigma^2)] and labels [N, 6], original units
    test_sets = {}
    for _name, _d in prediction_dirs.items():
        _f = np.load(_d / "predictions_test.npz")
        test_sets[_name] = (_f["predictions"], _f["labels"])
    return (test_sets,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Overview: accuracy and calibration

    One row per prediction set and metric, one column per target (units: K for T, dex for the abundances).
    Members are combined by plain averaging, the method used so far (variant (a) in section 4).

    | metric | meaning | ideal |
    |---|---|---|
    | `rmse` | root-mean-square error of $\overline{\mu}$ | small |
    | `cov0.683` | fraction of test points with the truth inside $\overline{\mu}$ ± $\sigma_{\mathrm{tot}}$ | 0.683 |
    | `pull_tot_std` | width of the total pull distribution (section 2) | 1 |
    | `pull_syst_std` | width of the pull using only $\sigma_{\mathrm{syst}}$ | 1 if $\sigma_{\mathrm{syst}}$ alone explains the errors |
    | `pull_stat_std` | width of the pull using only $\sigma_{\mathrm{stat}}$, per member | 1 if the spread explains each member's error |
    | `sig_stat/sig_syst` | how large the ensemble spread is compared with the predicted $\sigma$ | – |
    | `nll` | Gaussian NLL of the truth under $\mathcal{N}(\overline{\mu}, \sigma^2_{\mathrm{tot}})$, per target | small |

    A pull width **below 1** means the uncertainty is **too large** (under-confident); **above 1** means too small.
    """)
    return


@app.cell
def _(pl, summary, test_sets):
    _metrics = [
        "rmse",
        "cov0.683",
        "pull_tot_std",
        "pull_syst_std",
        "pull_stat_std",
        "sig_stat/sig_syst",
        "nll",
    ]
    _rows = []
    for _name, (_p, _y) in test_sets.items():
        _s = summary(_p, _y)
        for _m in _metrics:
            if _m in _s:
                for _t, _v in _s[_m].items():
                    _rows.append({"set": _name, "M": _p.shape[0], "metric": _m, "target": _t, "value": _v})
    overview_long = pl.DataFrame(_rows)
    overview_wide = overview_long.pivot(on="target", index=["set", "M", "metric"], values="value").sort(
        ["metric", "set"]
    )
    overview_wide
    return (overview_long,)


@app.cell
def _(mo):
    mo.md(r"""
    The same numbers as bars, one panel per metric. The title gives the ideal value. For the PyTorch baseline,
    coverage is close to 1 and the total pull width is 0.3–0.5: the error bars are 2–3.5 times too wide.
    """)
    return


@app.cell
def _(alt, overview_long, pl):
    _ideal = pl.DataFrame(
        {"metric": ["cov0.683", "pull_tot_std", "pull_syst_std", "pull_stat_std"], "ideal": [0.683, 1.0, 1.0, 1.0]}
    )
    _data = overview_long.filter(pl.col("metric").is_in(_ideal["metric"].to_list()))
    _bars = (
        alt.Chart(_data)
        .mark_bar()
        .encode(
            x=alt.X("set:N", title=None, axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y("value:Q", title=None),
            color=alt.Color("set:N", title="prediction set"),
            column=alt.Column("target:N", title=None, sort=["T", "H2O", "CO2", "CH4", "CO", "NH3"]),
            tooltip=["set", "metric", "target", alt.Tooltip("value:Q", format=".3f")],
        )
        .properties(width=70, height=140)
    )
    _charts = []
    for _m in _ideal["metric"].to_list():
        _charts.append(
            _bars.transform_filter(alt.datum.metric == _m).properties(
                title=f"{_m} (ideal {_ideal.filter(pl.col('metric') == _m)['ideal'][0]})"
            )
        )
    alt.vconcat(*_charts)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Pulls: is the uncertainty the right size?

    A **pull** is the prediction error measured in units of the predicted uncertainty, e.g.
    $t = (\overline{\mu} - y)/\sigma$ with $y$ the true value. If $\sigma$ is correct, the pulls of all test spectra follow
    a standard normal distribution (grey dashed curve): width 1, and 68% of them within ±1.

    - A pull distribution that is **narrower** than the grey curve means $\sigma$ is **too large**.
    - A **wider** distribution means $\sigma$ is **too small**.
    - A **shifted** peak means a bias.

    Three pulls (Bahl et al. 2025, Eqs. 33 and 36) test the two parts of the uncertainty separately:

    - **total**: $(\overline{\mu} - y)/\sigma_{\mathrm{tot}}$, the uncertainty we would actually quote;
    - **syst**: $(\overline{\mu} - y)/\sigma_{\mathrm{syst}}$, does the networks' own $\sigma$ explain the error of the average?
    - **stat (per member)**: $(\mu_i - y)/\sigma_{\mathrm{stat}}$, is a single member's error consistent with the spread
      of the ensemble? This is the test of whether the members behave like samples from a posterior.

    For the baseline (T): the syst pull is far too narrow ($\sigma_{\mathrm{syst}}$ too large) and the stat pull far too wide
    (the members agree with each other much more than with the truth; $\sigma_{\mathrm{stat}}$ is too small).
    """)
    return


@app.cell
def _(LABEL_NAMES, mo, test_sets):
    pull_set = mo.ui.dropdown(options=list(test_sets), value=list(test_sets)[0], label="Prediction set")
    pull_target = mo.ui.dropdown(options=LABEL_NAMES, value="T", label="Target")
    mo.hstack([pull_set, pull_target], justify="start")
    return pull_set, pull_target


@app.cell
def _(
    LABEL_NAMES,
    alt,
    combine,
    norm,
    np,
    pl,
    pull_set,
    pull_target,
    test_sets,
):
    _p, _y = test_sets[pull_set.value]
    _t = LABEL_NAMES.index(pull_target.value)
    _c = combine(_p)
    _pulls = {
        "total": (_c["mu"][:, _t] - _y[:, _t]) / np.sqrt(_c["s2_tot"][:, _t]),
        "syst": (_c["mu"][:, _t] - _y[:, _t]) / np.sqrt(_c["s2_syst"][:, _t]),
    }
    if _p.shape[0] > 1:
        _sig_stat = np.sqrt(_p[:, :, _t, 0].astype(np.float64).var(0, ddof=1))
        _pulls["stat (per member)"] = ((_p[:, :, _t, 0] - _y[None, :, _t]) / _sig_stat[None]).ravel()
    _bins = np.linspace(-5, 5, 81)
    _centers = 0.5 * (_bins[1:] + _bins[:-1])
    _rows = []
    for _k, _v in _pulls.items():
        _h, _ = np.histogram(np.clip(_v, -4.99, 4.99), bins=_bins, density=True)
        _rows += [{"pull": _k, "x": float(_x), "density": float(_d)} for _x, _d in zip(_centers, _h)]
    _hist = (
        alt.Chart(pl.DataFrame(_rows))
        .mark_line(interpolate="step")
        .encode(
            x=alt.X("x:Q", title="pull (clipped to ±5)"),
            y=alt.Y("density:Q", title="density"),
            color=alt.Color("pull:N"),
            tooltip=["pull", alt.Tooltip("x:Q", format=".2f"), alt.Tooltip("density:Q", format=".3f")],
        )
    )
    _gauss = (
        alt.Chart(pl.DataFrame({"x": _centers, "density": norm.pdf(_centers)}))
        .mark_line(color="grey", strokeDash=[4, 3])
        .encode(x="x:Q", y="density:Q")
    )
    _stds = ", ".join(f"{_k}: std {np.std(_v):.2f}" for _k, _v in _pulls.items())
    (_hist + _gauss).properties(
        title=f"{pull_set.value}, {pull_target.value} ({_stds})", width=600, height=300
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Calibration curves

    For every confidence level γ (x-axis) we check which fraction of the test points (y-axis) have the truth inside
    the central γ interval of the predicted Gaussian $\mathcal{N}(\overline{\mu}, \sigma^2_{\mathrm{tot}})$. A calibrated model lies on the diagonal.
    A curve **above** the diagonal means the intervals contain the truth too often: the error bars are too wide.
    This is the same information as the pulls, for all interval sizes at once.
    """)
    return


@app.cell
def _(LABEL_NAMES, alt, calibration_curve, combine, pl, test_sets):
    _rows = []
    for _name, (_p, _y) in test_sets.items():
        _c = combine(_p)
        _gam, _emp = calibration_curve(_c["mu"], _c["s2_tot"], _y.astype(float))
        for _j, _t in enumerate(LABEL_NAMES):
            _rows += [
                {"set": _name, "target": _t, "expected": float(_g), "empirical": float(_e)}
                for _g, _e in zip(_gam, _emp[:, _j])
            ]
    _base = alt.Chart().encode(x=alt.X("expected:Q", title="expected coverage γ"))
    _curves = _base.mark_line().encode(
        y=alt.Y("empirical:Q", title="empirical coverage"),
        color=alt.Color("set:N"),
        tooltip=["set", "target", alt.Tooltip("expected:Q", format=".2f"), alt.Tooltip("empirical:Q", format=".3f")],
    )
    _diag = _base.mark_line(color="grey", strokeDash=[4, 3]).encode(y="expected:Q")
    alt.layer(_curves, _diag, data=pl.DataFrame(_rows)).properties(width=200, height=200).facet(
        facet=alt.Facet("target:N", sort=LABEL_NAMES), columns=3
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Why are the error bars too wide? Ways to combine the members

    Our training spectra are **simulated without noise**. Then the only source of error is the network itself
    (model error). Each member learns a $\sigma^2$ that matches *its own* typical error. But averaging M members
    cancels part of their errors: if the members' errors were independent, the error of $\overline{\mu}$ would be about
    $\sigma/\sqrt{M}$. Averaging the members' $\sigma^2$ ignores this and over-estimates the uncertainty of $\overline{\mu}$
    (Bahl et al. 2026, Sec. 3.3). We compare four ways to combine the members:

    - **(a) mean**: $\sigma^2_{\mathrm{syst}} = M^{-1}\sum_i\sigma_i^2$, the method used so far.
    - **(b) ivw**, inverse-variance weighting: $\sigma^2_{\mathrm{syst}} = 1/\sum_i\sigma_i^{-2}$ (≈ $\sigma^2/M$), and $\overline{\mu}$ weighted
      by $1/\sigma_i^2$. Correct if the members' errors are independent; too small if they are correlated.
    - **(a+d) scaled**: (a) with one factor per target that rescales $\sigma^2_{\mathrm{tot}}$, fitted on the **validation** set
      (never the test set). A simple, honest post-hoc fix of the overall width.
    - **(c) global head**: an extra network trained jointly with the ensemble to predict the error of $\overline{\mu}$ directly
      for each spectrum (Bahl et al. 2026, Eqs. 36–37). Only for runs with `gsig` in the name.

    The table shows test-set coverage (ideal 0.683 and 0.954), pull width (ideal 1) and the calibration error
    (mean distance of the calibration curve from the diagonal; ideal 0), and the ENCE (section 6; ideal 0).
    """)
    return


@app.cell
def _(combine, np, pl, prediction_dirs, summary, variant_kwargs):
    # every (prediction set, combination variant): combined test predictions and all summary metrics
    combined = {}
    _rows = []
    for _name, _d in prediction_dirs.items():
        _val = np.load(_d / "predictions_val.npz")
        _test = np.load(_d / "predictions_test.npz")
        for _variant, _kw in variant_kwargs(_val, _test):
            combined[(_name, _variant)] = combine(_test["predictions"], **_kw)
            for _m, _v in summary(_test["predictions"], _test["labels"], **_kw).items():
                _rows.append({"set": _name, "variant": _variant, "metric": _m, **_v})
    variant_long = pl.DataFrame(_rows)
    combination_table = variant_long.filter(
        pl.col("metric").is_in(["cov0.683", "cov0.954", "pull_tot_std", "cal_err", "ence"])
    ).sort(["metric", "set", "variant"])
    combination_table
    return combined, variant_long


@app.cell
def _(mo):
    mo.md(r"""
    **Reading for the PyTorch baseline:**

    - (b) ivw removes most of the over-coverage without fitting anything. For T it is almost exactly right, so the
      members' T errors are nearly independent. For the abundances it becomes slightly over-confident
      (pull width 1.2–1.8): there the members make partly the same errors.
    - (a+d): the fitted factor for $\sigma^2_{\mathrm{tot}}$ of T is 0.075 ≈ 1/M = 1/15, again pointing to the missing 1/M.
    - After rescaling the width is right (pull width ≈ 1, 95% coverage ≈ 0.95), but 68% coverage is 0.71–0.81:
      the errors have a narrow core and wide tails. No single factor can fix that shape; the uncertainty has to
      change from spectrum to spectrum, which is what the global head (c) is meant to learn.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Where in parameter space? Uncertainties vs temperature

    The global numbers can hide regions where the model is much worse, e.g. hot planets (T > 3000 K), where the
    training data are sparse. For the prediction set and target selected in section 2, this plot shows in bins of
    the true temperature:

    - `rmse`: the actual error of $\overline{\mu}$ in the bin;
    - `sig_tot`, `sig_syst`, `sig_stat`: the predicted uncertainties (root of the mean variance in the bin).

    If the uncertainty is calibrated, `sig_tot` follows `rmse`. A good $\sigma_{\mathrm{stat}}$ should **grow** where data are sparse.
    (Caveat: for the target T itself, binning on the true T biases the edge bins, because selecting by the true value
    also selects the errors. For the abundances the binning on T is unbiased.)
    """)
    return


@app.cell
def _(LABEL_NAMES, alt, np, pl, pull_set, pull_target, sliced, test_sets):
    _p, _y = test_sets[pull_set.value]
    _t = LABEL_NAMES.index(pull_target.value)
    _rows = sliced(_p, _y, target=_t, bins=np.arange(0, 5001, 250), slice_on=0)
    _df = pl.DataFrame(_rows).with_columns(((pl.col("lo") + pl.col("hi")) / 2).alias("T_true"))
    _long = _df.unpivot(index=["T_true", "n"], on=["rmse", "sig_tot", "sig_syst", "sig_stat"])
    alt.Chart(_long).mark_line(point=True).encode(
        x=alt.X("T_true:Q", title="true T [K] (bin centre)"),
        y=alt.Y("value:Q", title=f"{pull_target.value} [original units]", scale=alt.Scale(type="log")),
        color=alt.Color("variable:N", title=None),
        tooltip=["T_true", "n", "variable", alt.Tooltip("value:Q", format=".4g")],
    ).properties(title=f"{pull_set.value}: {pull_target.value} vs true T", width=600, height=300)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Is σ right for each spectrum? Reliability diagram

    The pulls and calibration curves above check whether $\sigma$ is right **on average**. They cannot tell whether the
    model knows **which** spectra are hard: a model that quotes the same average-sized $\sigma$ for every spectrum can
    pass them. The reliability diagram (Levi et al. 2019) tests this:

    1. sort the test spectra by their predicted $\sigma_{\mathrm{tot}}$ and split them into 15 bins of equal size;
    2. in each bin, compare the predicted uncertainty (x-axis: root of the mean predicted variance) with the actual
       error (y-axis: RMSE of $\overline{\mu}$).

    A calibrated model lies on the grey diagonal in **every** bin. Points **below** the diagonal: $\sigma$ too large;
    **above**: too small. A curve **flatter** than the diagonal means $\sigma$ varies more between spectra than the
    errors do: the model ranks the spectra poorly. A curve **steeper** than the diagonal means the ranking is right
    but not strong enough: easy spectra get too large a $\sigma$, hard ones too small. This is the per-spectrum view of
    the heavy tails in section 8. (PyTorch baseline, scaled (a+d), T: the easiest bin has predicted 2.4 K vs actual
    1.6 K, the hardest 91 K vs 266 K.) The legend gives the **ENCE** (expected normalized calibration error)
    = mean over bins of |predicted − actual| / predicted; 0 is perfect, 0.5 means typically off by a factor 2.
    (A perfectly constant $\sigma$ collapses into a single point, so this plot complements the global checks rather
    than replacing them.)

    All combination variants of section 4 are shown for the selected prediction set and target (selection also
    used in sections 7 and 8).
    """)
    return


@app.cell
def _(LABEL_NAMES, mo, test_sets):
    cal_set = mo.ui.dropdown(options=list(test_sets), value=list(test_sets)[0], label="Prediction set")
    cal_target = mo.ui.dropdown(options=LABEL_NAMES, value="T", label="Target")
    mo.hstack([cal_set, cal_target], justify="start")
    return cal_set, cal_target


@app.cell
def _(
    LABEL_NAMES,
    alt,
    cal_set,
    cal_target,
    combined,
    pl,
    reliability,
    test_sets,
):
    _y = test_sets[cal_set.value][1]
    _t = LABEL_NAMES.index(cal_target.value)
    _rows = []
    for (_name, _variant), _c in combined.items():
        if _name != cal_set.value:
            continue
        _r = reliability(_c["mu"][:, _t], _c["s2_tot"][:, _t], _y[:, _t], n_bins=15)
        _label = f"{_variant} (ENCE {_r['ence']:.2f})"
        _rows += [
            {"variant": _label, "predicted": float(_a), "actual": float(_b), "n": int(_k)}
            for _a, _b, _k in zip(_r["rmv"], _r["rmse"], _r["n"])
        ]
    _df = pl.DataFrame(_rows)
    _lo = min(_df["predicted"].min(), _df["actual"].min())
    _hi = max(_df["predicted"].max(), _df["actual"].max())
    _unit = "K" if cal_target.value == "T" else "dex"
    _log = alt.Scale(type="log")
    _curves = (
        alt.Chart(_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("predicted:Q", title=f"predicted σ_tot in bin [{_unit}]", scale=_log),
            y=alt.Y("actual:Q", title=f"actual RMSE in bin [{_unit}]", scale=_log),
            color=alt.Color("variant:N", title="combination"),
            tooltip=[
                "variant",
                "n",
                alt.Tooltip("predicted:Q", format=".4g"),
                alt.Tooltip("actual:Q", format=".4g"),
            ],
        )
    )
    _diag = (
        alt.Chart(pl.DataFrame({"x": [_lo, _hi]}))
        .mark_line(color="grey", strokeDash=[4, 3])
        .encode(x=alt.X("x:Q", scale=_log), y=alt.Y("x:Q", scale=_log))
    )
    (_curves + _diag).properties(
        title=f"{cal_set.value}, {cal_target.value}: actual vs predicted error", width=480, height=400
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. Bias and calibration across parameter space

    The test spectra are split into 20 equal-size bins of one variable (selector below). Three panels share the x-axis:

    1. **Errors.** Blue line: mean error (bias) of $\overline{\mu}$ in the bin. Blue band: the central 68% of the actual
       errors (16th to 84th percentile). Red dashed lines: ±$\sigma_{\mathrm{tot}}$, the predicted 68% interval (root mean predicted
       variance in the bin). If the model is calibrated, the band and the red lines coincide and the bias is 0.
    2. **Pulls.** Mean pull ± pull std in the bin (ideal: 0 ± 1, grey lines).
    3. **Coverage** of the 68% and 95% intervals in the bin (ideal: grey lines at 0.683 and 0.954).

    **Which variable to bin on.** The default is the *predicted* value of the target, because a calibrated
    uncertainty is a statement about a given spectrum: "for this spectrum, the truth lies within ±σ 68% of the time".
    Binning on the *true* value of the same target instead shows a bias near the edges of the parameter range even
    for a perfect model: near the edge the best estimate is pulled toward the middle (e.g. in the bin "true T = 4800 K"
    the predictions are systematically too low). Binning on the true value of a **different** target is fine and shows
    where in parameter space the model struggles, e.g. abundances in bins of the true temperature.
    """)
    return


@app.cell
def _(LABEL_NAMES, combined, mo):
    prof_variant = mo.ui.dropdown(
        options=sorted({_v for _, _v in combined}), value="a mean", label="Combination"
    )
    prof_bin_on = mo.ui.dropdown(
        options=["predicted value of the target"] + [f"true {_n}" for _n in LABEL_NAMES],
        value="predicted value of the target",
        label="Bin on",
    )
    mo.hstack([prof_variant, prof_bin_on], justify="start")
    return prof_bin_on, prof_variant


@app.cell
def _(
    LABEL_NAMES,
    alt,
    cal_set,
    cal_target,
    combined,
    mo,
    np,
    pl,
    prof_bin_on,
    prof_variant,
    quantile_edges,
    sliced,
    test_sets,
):
    _key = (cal_set.value, prof_variant.value)
    mo.stop(
        _key not in combined,
        mo.md(
            f"Combination **{prof_variant.value}** is not available for **{cal_set.value}** "
            "(the global head exists only for runs with `gsig` in the name)."
        ),
    )
    _p, _y = test_sets[cal_set.value]
    _t = LABEL_NAMES.index(cal_target.value)
    _c = combined[_key]
    if prof_bin_on.value.startswith("predicted"):
        _v = _c["mu"][:, _t]
        _xtitle = f"predicted {cal_target.value} (bin mean)"
    else:
        _v = _y[:, LABEL_NAMES.index(prof_bin_on.value.removeprefix("true "))].astype(np.float64)
        _xtitle = f"{prof_bin_on.value} (bin mean)"
    _df = pl.DataFrame(
        sliced(_p, _y, target=_t, bins=quantile_edges(_v, 20), values=_v, combined=_c)
    ).with_columns(
        (-pl.col("sig_tot")).alias("minus_sig_tot"),
        (pl.col("pull_mean") - pl.col("pull_std")).alias("pull_lo"),
        (pl.col("pull_mean") + pl.col("pull_std")).alias("pull_hi"),
    )
    _unit = "K" if cal_target.value == "T" else "dex"
    _tip = ["n"] + [
        alt.Tooltip(f"{_f}:Q", format=".4g")
        for _f in ("x_mean", "bias", "rmse", "sig_tot", "sig_syst", "sig_stat", "pull_mean", "pull_std", "cov68", "cov95")
    ]
    _base = alt.Chart(_df).encode(
        x=alt.X("x_mean:Q", title=_xtitle, scale=alt.Scale(zero=False)), tooltip=_tip
    )
    _w, _h = 600, 170

    def _hrules(values):
        return (
            alt.Chart(pl.DataFrame({"y": values}))
            .mark_rule(color="grey", strokeDash=[4, 3])
            .encode(y="y:Q")
        )

    _errors = alt.layer(
        _base.mark_area(opacity=0.25, color="#4c78a8").encode(
            y=alt.Y("err_q16:Q", title=f"error of {cal_target.value} [{_unit}]"), y2="err_q84:Q"
        ),
        _base.mark_line(point=True, color="#4c78a8").encode(y="bias:Q"),
        _base.mark_line(color="#e45756", strokeDash=[6, 3]).encode(y="sig_tot:Q"),
        _base.mark_line(color="#e45756", strokeDash=[6, 3]).encode(y="minus_sig_tot:Q"),
        _hrules([0.0]),
    ).properties(width=_w, height=_h, title="bias (line), central 68% of errors (band), ±σ_tot predicted (red)")
    _pulls = alt.layer(
        _hrules([-1.0, 0.0, 1.0]),
        _base.mark_rule(color="#54a24b").encode(y=alt.Y("pull_lo:Q", title="pull mean ± std"), y2="pull_hi:Q"),
        _base.mark_point(filled=True, color="#54a24b").encode(y="pull_mean:Q"),
    ).properties(width=_w, height=_h)
    _cov_long = _df.unpivot(index=["x_mean", "n"], on=["cov68", "cov95"], variable_name="level", value_name="coverage")
    _cov = alt.layer(
        _hrules([0.683, 0.954]),
        alt.Chart(_cov_long)
        .mark_line(point=True)
        .encode(
            x=alt.X("x_mean:Q", title=_xtitle, scale=alt.Scale(zero=False)),
            y=alt.Y("coverage:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("level:N", title=None),
            tooltip=["level", "n", alt.Tooltip("coverage:Q", format=".3f")],
        ),
    ).properties(width=_w, height=_h)
    alt.vconcat(_errors, _pulls, _cov).properties(
        title=f"{cal_set.value}, {cal_target.value}, combination {prof_variant.value}"
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. Shape of the error distribution: PIT histogram and Q-Q plot

    **PIT histogram** (left). For each test spectrum compute $u = \Phi\big((y - \overline{\mu})/\sigma_{\mathrm{tot}}\big)$, the
    fraction of the predicted Gaussian that lies below the truth. If the predictions are calibrated, $u$ is uniform:
    a flat histogram at density 1 (grey line). The shape tells what is wrong:

    - a **hump** in the middle: the truth is usually close to the centre, $\sigma$ is too **large**;
    - a **U shape** (peaks at 0 and 1): the truth often falls in the tails, $\sigma$ is too **small**;
    - a **slope**: a bias (more mass near 1: predictions too low; near 0: too high).

    **Q-Q plot** (right): quantiles of the pulls against those of a standard normal. A calibrated model follows the
    diagonal. A slope below 1 means $\sigma$ is too large overall. A curve that is flat in the middle but bends away at the
    ends means a narrow core with **heavy tails**: most errors are smaller than $\sigma$, but a few are much larger
    than a Gaussian would allow. No single scale factor (variant d) can fix that; only a $\sigma$ that changes from
    spectrum to spectrum can.
    """)
    return


@app.cell
def _(
    LABEL_NAMES,
    alt,
    cal_set,
    cal_target,
    combined,
    norm,
    np,
    pit,
    pl,
    test_sets,
):
    _y = test_sets[cal_set.value][1].astype(np.float64)
    _t = LABEL_NAMES.index(cal_target.value)
    _pit_bins = np.linspace(0, 1, 21)
    _z_theory = np.linspace(-3.5, 3.5, 57)
    _pit_rows, _qq_rows = [], []
    for (_name, _variant), _c in combined.items():
        if _name != cal_set.value:
            continue
        _mu, _s2 = _c["mu"][:, _t], _c["s2_tot"][:, _t]
        _h, _ = np.histogram(pit(_mu, _s2, _y[:, _t]), bins=_pit_bins, density=True)
        _pit_rows += [
            {"variant": _variant, "u": float(_u), "density": float(_d)}
            for _u, _d in zip(_pit_bins[:-1], _h)
        ]
        _q = np.quantile((_y[:, _t] - _mu) / np.sqrt(_s2), norm.cdf(_z_theory))
        _qq_rows += [
            {"variant": _variant, "normal": float(_a), "pull": float(_b)} for _a, _b in zip(_z_theory, _q)
        ]
    _color = alt.Color("variant:N", title="combination")
    _pit = alt.layer(
        alt.Chart(pl.DataFrame(_pit_rows))
        .mark_line(interpolate="step-after")
        .encode(
            x=alt.X("u:Q", title="PIT u", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("density:Q", title="density"),
            color=_color,
            tooltip=["variant", alt.Tooltip("u:Q", format=".2f"), alt.Tooltip("density:Q", format=".2f")],
        ),
        alt.Chart(pl.DataFrame({"y": [1.0]})).mark_rule(color="grey", strokeDash=[4, 3]).encode(y="y:Q"),
    ).properties(width=330, height=300, title="PIT histogram (flat = calibrated)")
    _qq = alt.layer(
        alt.Chart(pl.DataFrame(_qq_rows))
        .mark_line(point=alt.OverlayMarkDef(size=12))
        .encode(
            x=alt.X("normal:Q", title="standard normal quantile"),
            y=alt.Y("pull:Q", title="pull quantile"),
            color=_color,
            tooltip=["variant", alt.Tooltip("normal:Q", format=".2f"), alt.Tooltip("pull:Q", format=".2f")],
        ),
        alt.Chart(pl.DataFrame({"x": [-3.5, 3.5]}))
        .mark_line(color="grey", strokeDash=[4, 3])
        .encode(x="x:Q", y="x:Q"),
    ).properties(width=330, height=300, title="Q-Q plot of the pulls (diagonal = calibrated)")
    alt.hconcat(_pit, _qq).properties(title=f"{cal_set.value}, {cal_target.value}")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 9. Calibration vs sharpness: comparing all runs

    Calibration alone is not enough: a model that quotes huge error bars for every spectrum can be well calibrated
    and still useless. The second goal is **sharpness**, i.e. error bars that are as small as possible. Each point is one
    prediction set with one combination variant. x-axis: the median predicted $\sigma_{\mathrm{tot}}$ (smaller = sharper);
    y-axis: a calibration score (selector; smaller is better for all three). **The best points are at the bottom
    left.** This is the summary plot for the β scan: does repulsion improve calibration, and how much wider do the
    error bars get?

    - `ence`: per-spectrum calibration (section 6);
    - `cal_err`: average calibration, mean distance of the calibration curve from the diagonal (section 3);
    - `nll`: Gaussian negative log-likelihood, which rewards calibration and sharpness at once.
    """)
    return


@app.cell
def _(mo):
    tradeoff_metric = mo.ui.radio(
        options=["ence", "cal_err", "nll"], value="ence", label="y-axis", inline=True
    )
    tradeoff_metric
    return (tradeoff_metric,)


@app.cell
def _(LABEL_NAMES, alt, pl, tradeoff_metric, variant_long):
    _df = (
        variant_long.filter(pl.col("metric").is_in(["sig_tot_median", tradeoff_metric.value]))
        .unpivot(index=["set", "variant", "metric"], on=LABEL_NAMES, variable_name="target")
        .pivot(on="metric", index=["set", "variant", "target"], values="value")
    )
    alt.Chart(_df).mark_point(filled=True, size=70, opacity=0.85).encode(
        x=alt.X("sig_tot_median:Q", title="median predicted σ_tot (K for T, dex otherwise)", scale=alt.Scale(type="log")),
        y=alt.Y(f"{tradeoff_metric.value}:Q", title=tradeoff_metric.value, scale=alt.Scale(zero=False)),
        color=alt.Color("set:N", title="prediction set"),
        shape=alt.Shape("variant:N", title="combination"),
        tooltip=[
            "set",
            "variant",
            "target",
            alt.Tooltip("sig_tot_median:Q", format=".4g"),
            alt.Tooltip(f"{tradeoff_metric.value}:Q", format=".4g"),
        ],
    ).properties(width=220, height=200).facet(
        facet=alt.Facet("target:N", sort=LABEL_NAMES), columns=3
    ).resolve_scale(x="independent", y="independent")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 10. Training curves of the JAX runs

    Left: validation NLL per epoch (averaged over members; standardized units, lower is better).
    Right: the ensemble spread $\sigma_{\mathrm{stat}}$ on the validation set (standardized units, averaged over targets).

    The saw-tooth shape comes from the learning-rate schedule: cosine decay with restarts (cycles of 15, 22, 33 and 50
    epochs). The loss is best at the end of each cycle, when the learning rate is small, and the best epoch of each
    member is kept (chosen by the validation loss, never the test set).

    The spread $\sigma_{\mathrm{stat}}$ shrinks during training as the members converge to similar functions. Repulsion (β > 0)
    is designed to counteract exactly this, so in repulsive runs this curve should stay higher.
    """)
    return


@app.cell
def _(json, np, pl, prediction_dirs):
    _rows = []
    for _name, _d in prediction_dirs.items():
        _h = _d / "history.jsonl"
        if not _h.exists():
            continue
        for _line in _h.read_text().splitlines():
            _r = json.loads(_line)
            _rows.append(
                {
                    "run": _name,
                    "epoch": _r["epoch"],
                    "lr": _r["lr"],
                    "val_nll": float(np.mean(_r["val_nll"])),
                    "val_sigma_stat": _r["val_sigma_stat"],
                    "rep": _r["rep"],
                }
            )
    history = pl.DataFrame(_rows)
    return (history,)


@app.cell
def _(alt, history, pl):
    _base = alt.Chart(history.filter(pl.col("val_nll") < 0)).encode(
        x=alt.X("epoch:Q"), color=alt.Color("run:N"), tooltip=["run", "epoch", "val_nll", "val_sigma_stat", "lr"]
    )
    alt.hconcat(
        _base.mark_line().encode(y=alt.Y("val_nll:Q", title="val NLL", scale=alt.Scale(zero=False))).properties(
            width=320, height=240
        ),
        _base.mark_line().encode(y=alt.Y("val_sigma_stat:Q", title="val σ_stat")).properties(width=320, height=240),
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Findings so far (details and numbers: docs/RESULTS.md, 2026-11-11)

    1. **The JAX port is exact.** Float64 outputs agree with PyTorch to 1e-9; a JAX network trains to the same
       quality (validation NLL −17.78 vs −17.745 ± 0.014; test RMSE of T 69.0 vs 69.1 K).
    2. **Why the old error bars are too wide:** averaging the members' $\sigma^2$ gives a $\sigma_{\mathrm{syst}}$ that is 2–3.5 times too
       large for the error of the averaged prediction (syst pull width 0.28–0.51). This is what Bahl et al. 2026
       predict for noise-free training data, where model error dominates.
    3. **The ensemble spread is too small** to explain a single member's error (stat pull width 2.7–5.5). The members
       are more similar to each other than to the truth. This is what repulsion should improve.
    4. **Combining members differently fixes most of the width:** inverse-variance weighting needs no fit and is
       nearly calibrated for T; a validation-fitted scale fixes the width for all targets, but the error distribution
       stays heavy-tailed, so a per-spectrum uncertainty (global head) is needed.
    5. Side note: the earlier `ensemble_3` shares 5 of its 10 networks with `ensemble_2` (same random seeds), so it is
       not an independent second baseline.

    **Next:** compare the jointly trained JAX ensemble (β = 0) with the PyTorch baseline, then the repulsive runs
    (β = 1, 100, 1000) and the global head, with several seeds each.
    """)
    return


if __name__ == "__main__":
    app.run()
