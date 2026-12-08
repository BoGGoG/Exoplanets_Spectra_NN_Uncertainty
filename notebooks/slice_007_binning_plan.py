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

    # run from the repo root regardless of where marimo was started
    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))

    _ = alt.data_transformers.disable_max_rows()
    PLANS = Path("docs/plans")
    RUN_DIR = Path("runs/2026_12_03_stage0a")
    # attempts of Stage 0a (slice file, "Stage 0a protocol"): label -> output directory
    ATTEMPTS = {
        "attempt 1: 30k steps, R 1-100": RUN_DIR / "out",
        "attempt 2a: 90k steps, R 1-100": RUN_DIR / "out_90k",
        "attempt 2b: 90k steps, R 0.5-100": RUN_DIR / "out_90k_rmin05",
    }
    # colours: ink = exact answer, categorical slots 1-2 of the reference palette (as in the slice 006 notebook)
    INK, BLUE, ORANGE, GREY = "#1f2a44", "#257de0", "#f47230", "#9aa0a6"
    return ATTEMPTS, BLUE, GREY, INK, ORANGE, PLANS, alt, json, mo, np, pl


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
    # Slice 007: a plan for one network that reads any binning

    **The question.** Our networks read a spectrum on one fixed set of 52 bins. Published spectra come with their own bins: different edges, widths and
    error bars, sometimes merged or with gaps. Can one network read a spectrum *on the bins it was published with* and return the posterior a conventional
    retrieval would give for exactly those bins? And does the disagreement within an ensemble warn us when a binning is unfamiliar?

    This slice is the **planning** stage (`docs/plans/BinningIndependent.pdf`, short version `BinningIndependent_summary.pdf`), plus the first experiment
    of the plan, **Stage 0a**, which has an exact answer. This notebook shows:

    1. why it matters: the WASP-39b rebinning diagnostic;
    2. the plan in two figures;
    3. the literature check (3 Dec 2026);
    4. **Stage 0a**: does a set encoder learn the exact posterior on any binning of a linear toy? **Not passed** (7 Dec 2026): close on random
       layouts, but too wide on the two fixed layouts of Fig. 1.

    **Decisions by Marco (3 Dec 2026):** a paper of its own; noise is modelled per bin here (the noise slice is not a prerequisite); simulator not yet
    chosen (not needed for Stage 0).
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Why it matters: one spectrum, four rebinnings

    The 2025 WASP-39b predictions used the published JWST points rebinned onto our 52 bins. There are four sensible ways to do that: linear
    interpolation at the bin centres, Spectres (flux-conserving), and two TauREx binners (files `obs_wasp39b_rebinned_taurex_{simple,flux}.npy`, used
    here in their correct order, descending wavelength). The plot shows the four versions of the spectrum: they differ by tens of ppm, a fraction of
    the typical feature size (80 ppm).
    """)


@app.cell
def _(BLUE, INK, ORANGE, PLANS, alt, pl):
    _d = pl.read_csv(PLANS / "figures/binning_wasp39b_diagnostic_2026_12_02.csv")
    _long = _d.select(
        pl.col("centre_um").alias("wavelength (µm)"),
        (pl.col("linear_hist") * 1e2).alias("linear interpolation"),
        (pl.col("tophat") * 1e2).alias("top-hat bin average"),
        (pl.col("taurex_simple_reversed") * 1e2).alias("TauREx simple"),
        (pl.col("taurex_flux_reversed") * 1e2).alias("TauREx flux"),
    ).unpivot(index="wavelength (µm)", variable_name="rebinning", value_name="transit depth (%)")
    _dom = ["linear interpolation", "top-hat bin average", "TauREx simple", "TauREx flux"]
    alt.Chart(_long).mark_line(point=alt.OverlayMarkDef(size=30), strokeWidth=1.5).encode(
        x=alt.X("wavelength (µm):Q", scale=alt.Scale(type="log", domain=[0.5, 12]), axis=alt.Axis(values=[0.5, 1, 2, 3, 5, 8, 11])),
        y=alt.Y("transit depth (%):Q", scale=alt.Scale(zero=False)),
        color=alt.Color("rebinning:N", scale=alt.Scale(domain=_dom, range=[ORANGE, INK, BLUE, "#00b894"]), legend=alt.Legend(orient="top")),
        tooltip=["rebinning", alt.Tooltip("wavelength (µm):Q", format=".3f"), alt.Tooltip("transit depth (%):Q", format=".4f")],
    ).properties(width=820, height=300, title="WASP-39b on our 52 bins, four rebinnings (top-hat = Spectres to 0.6 ppm median)")


@app.cell
def _(PLANS, json, mo, pl, show_table):
    _p = json.loads((PLANS / "figures/wasp39b_predictions_2026_12_02.json").read_text())
    _names = ["T (K)", "log X H2O", "log X CO2", "log X CH4", "log X CO", "log X NH3"]
    _rows = []
    for _ens, _v in _p["ensembles"].items():
        for _reb, _vals in _v["predictions"].items():
            _rows.append({"ensemble (2025)": _ens, "rebinning": _reb, **{n: round(x, 2) for n, x in zip(_names, _vals)}})
    wasp_table = pl.DataFrame(_rows)
    mo.vstack([
        mo.md(r"""
        **Predictions of the two 2025 ensembles for the four rebinnings** (`docs/plans/figures/wasp39b_predictions_2026_12_02.json`).
        Rebinnings that differ by tens of ppm move CO by up to **3.9 dex** (noise-free ensemble, linear vs bin averages) and 1.7–1.8 dex for
        the ensemble trained with input noise. A network trained on one fixed grid has no way to say which rebinning is right, or how much it
        should trust any of them; that is the motivation of the plan. (Old dropout-era ensembles: this shows sensitivity, not current results.)
        """),
        show_table(wasp_table),
    ])


@app.cell
def _(PLANS, mo):
    mo.vstack([
        mo.md(r"""
        ## 2. The plan in two figures

        **Fig. 1 of the plan.** One atmosphere (a) binned two ways (b: 20 narrow bins, c: 4 wide bins). One trained network should read
        both and return the posterior that is correct for each binning (d): wider and strongly correlated for the coarse one.
        """),
        mo.image(src=str(PLANS / "figures/binning_concept.png"), width=1000),
        mo.md(r"""
        **Fig. 5 of the plan: how the network reads a spectrum with any number of bins.** Each bin becomes a token of four numbers
        (position log λ, relative width, depth, error bar). An encoder turns any number of tokens into a fixed-size summary h, and the output turns
        h into a posterior. We start with Deep Sets (c1: the same small network φ on each token, the codes summed); a Transformer (c2) is the
        comparison.
        """),
        mo.image(src=str(PLANS / "figures/binning_network.png"), width=1000),
    ])


@app.cell
def _(mo, pl, show_table):
    _rows = [
        ("Davey 2024 (MNRAS)", "binning studies", "confirmed; sharper: marginal widths settle above R ≈ 100, correlations only above R ≈ 500"),
        ("Schmidt 2025 (AJ)", "binning studies", "confirmed: DMS hint only at R ≈ 100–200 and with one pipeline; 60 data treatments"),
        ("Fernández-Rodríguez 2026 (A&A)", "binning studies", "authors added; abstract only (A&A blocks downloads): 12 spectra, binning one of 5 choices"),
        ("PLATON (code)", "conventional retrieval", "confirmed in the source: stellar-flux-weighted average over user bins"),
        ("Ardévol Martínez 2022 (A&A)", "fixed-grid neural retrieval", "**corrected**: the too-narrow model was an MC-dropout CNN trained with MSE; main CNN = full-covariance Gaussian + NLL (our head)"),
        ("Exoformer, Pagliaro 2026 (A&A)", "fixed-grid neural retrieval", "**new**: Transformer on a fixed 515-point grid, observations interpolated onto it"),
        ("NEXONN, Khan 2026 (arXiv)", "closest exoplanet precedent", "**new**: tokens (λ, depth, σ) per point, Transformer + flow, WASP-39b; one model per data set, no width, no held-out layouts"),
        ("Dingo-T1, Kofler 2025 (PRL 2026)", "same idea, GW physics", "**new**: one model for many detector / frequency settings by token dropping; realistic masks beat uniform ones; resolution changes = future work"),
        ("Asensio Ramos 2021 (A&A)", "variable-length NPE", "**new**: Transformer encoders over arbitrary wavelength samples (Doppler imaging)"),
        ("OmniSpectra, Islam 2026", "coordinate encoders", "confirmed: continuous log λ with rotary encoding, 8 surveys, no posterior"),
        ("Wagstaff 2019; Set Transformer; BERT; ViT; Perceiver", "set / attention encoders", "confirmed (bibliography completed)"),
        ("Barstow 2020, 2022; Niraula 2022", "simulator transfer (appendix)", "confirmed; details added (MNRAS 493, Exp. Astron. 53, Nat. Astron. 6)"),
        ("RoPE, Senouf, SPIN, Chakravertty 2026", "misspecification (appendix)", "confirmed; Chakravertty supports R_p as an output"),
    ]
    lit = pl.DataFrame(_rows, schema=["paper", "role in the plan", "outcome of the check"], orient="row")
    mo.vstack([
        mo.md(r"""
        ## 3. Literature check (3 Dec 2026)

        All references the plan had marked "not checked" were downloaded (where possible), read for the claims the plan makes, and summarized in
        `references/summaries/`. A search for set or Transformer encoders on variable-length spectra found two papers that matter:
        **NEXONN**, whose tokens are almost ours but which trains one network per data set, and **Dingo-T1**, which does "one network, many
        observation layouts" for gravitational waves, but only for subsets of one fixed grid. The plan's question (any bins with their widths,
        tested on unseen layouts against a reference) is still open as far as we found; NEXONN and Dingo-T1 are now cited, and a citation search
        around them is the remaining step before claiming priority.
        """),
        show_table(lit),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Stage 0a: the exact linear toy

    **Setup** (fixed before the run; `docs/slices/007-binning-independent-plan.md`). The toy of Fig. 1: depth d(λ) = r + a f(λ), with a known band
    template f (two bands with unresolved lines). Parameters θ = (r, a) with a Gaussian prior. A binned spectrum is y_i = r + a f̄_i + noise, f̄_i the
    exact average of f over bin i. The noise is per bin, σ_i ∝ 1/√(bin width) (photon noise) times an exposure factor drawn per spectrum. Then the
    posterior is Gaussian and **known exactly** for every binning, so we can compare the network with the right answer spectrum by spectrum.

    **Training.** Every example gets a fresh θ, a fresh noise draw and a **fresh random layout**: full range or a sub-range, resolving power
    R from 1 to 100, jittered edges, random merges, dropped bins, gaps. So no layout is seen twice. Network: Deep Sets (φ per bin, sum, ρ) with a
    Gaussian output with full covariance, Gaussian NLL loss, an ensemble of 5 members, batches of 128 spectra: 30,000 steps (attempt 1, CPU, ~1 h)
    or 90,000 (attempt 2a: CPU, 2.8 h; attempt 2b: GPU, 21 min, after its first CPU start died in a PC hang).

    **Pass rule** (continue to Stage 0b), on test sets A (2000 fresh random layouts) and B (the two layouts of Fig. 1, 1000 spectra each):
    C1 median KL(exact ‖ network) ≤ 0.05; C2 median |σ_net/σ_exact − 1| ≤ 5 % for r and a; C3 median |ρ_net − ρ_exact| ≤ 0.05;
    C4 (A) joint coverage of the 68 % and 95 % regions within 2 binomial standard errors. Reported only: C finer bins than in training
    (R 150–300), D one bin over everything, E merging bins of the same noisy spectrum must not make the posterior narrower.
    """)


@app.cell
def _(ATTEMPTS, json, mo, pl, show_table):
    done = {k: v for k, v in ATTEMPTS.items() if (v / "eval/summary.json").exists()}
    mo.stop(not done, mo.md("**No evaluated Stage 0a run found** (`runs/2026_12_03_stage0a/out*/eval/summary.json`): run training and `eval0a` first."))
    _rows = []
    for _lab, _d in done.items():
        _s = json.loads((_d / "eval/summary.json").read_text())
        for _set in ("A", "B_fine", "B_coarse"):
            _c = _s[_set]["criteria"]
            _rows.append({"attempt": _lab, "test set": _set, "median KL": round(_s[_set]["kl_median"], 4),
                          "|σ_r/σ − 1|": round(_s[_set]["sd_ratio_absdev_median"][0], 4), "|σ_a/σ − 1|": round(_s[_set]["sd_ratio_absdev_median"][1], 4),
                          "|Δρ|": round(_s[_set]["rho_err_absmedian"], 4), "cov 68 %": round(_s[_set]["coverage"]["68.3"]["frac"], 3),
                          "failed": ", ".join(k for k, v in _c.items() if not v) or "–"})
        _rows.append({"attempt": _lab, "test set": "decision", "median KL": None, "|σ_r/σ − 1|": None, "|σ_a/σ − 1|": None, "|Δρ|": None,
                      "cov 68 %": None, "failed": "PASSED" if _s["decision"]["passed"] else "NOT PASSED"})
    run_choice = mo.ui.dropdown(options=list(done), value=list(done)[-1], label="attempt shown in detail below")
    mo.vstack([
        mo.md(r"""
        ### 4a. All attempts against the pass rule

        Attempt 1 failed; its errors sat on very wide bins (median R < 2), which the training layouts rarely contained, and its learning
        curve was still falling. Attempt 2 (fixed before running, same criteria and test sets) separates the two causes: 2a trains 3× longer,
        2b trains 3× longer *and* draws bins down to R = 0.5. Thresholds: KL ≤ 0.05, |σ ratio − 1| ≤ 0.05, |Δρ| ≤ 0.05, coverage within
        2 standard errors (A only).

        **Verdict: Stage 0a is not passed.** 2a and 2b fail on the same criteria (σ_r on the fine layout; KL and σ on the coarse one), so by the
        rule fixed before attempt 2, 2b decides. Longer training fixed set A; wider bins in training halved the error on the coarse layout but did
        not remove it, and did nothing for the fine one (section 4g).
        """),
        show_table(pl.DataFrame(_rows)),
        run_choice,
    ])
    return done, run_choice


@app.cell
def _(done, json, run_choice):
    RUN = done[run_choice.value]
    hist = [json.loads(l) for l in (RUN / "history.jsonl").read_text().splitlines()]
    summ = json.loads((RUN / "eval/summary.json").read_text())
    meta = json.loads((RUN / "meta.json").read_text())
    return RUN, hist, meta, summ


@app.cell
def _(BLUE, GREY, alt, hist, meta, mo, pl):
    _rows = []
    for _r in hist:
        _rows.append({"step": _r["step"], "quantity": "median KL, ensemble", "value": _r["kl_median_ensemble"]})
        for _k, _v in enumerate(_r["kl_median_members"]):
            _rows.append({"step": _r["step"], "quantity": f"median KL, member {_k}", "value": _v})
    _df = pl.DataFrame(_rows)
    _base = alt.Chart(_df).encode(x=alt.X("step:Q", title="training step"),
                                  y=alt.Y("value:Q", scale=alt.Scale(type="log"), title="median KL(exact ‖ network) on 512 validation spectra"),
                                  tooltip=["step", "quantity", alt.Tooltip("value:Q", format=".4f")])
    _members = _base.transform_filter(alt.datum.quantity != "median KL, ensemble").mark_line(color=GREY, strokeWidth=1, opacity=0.7).encode(detail="quantity:N")
    _ens = _base.transform_filter(alt.datum.quantity == "median KL, ensemble").mark_line(color=BLUE, strokeWidth=2.5, point=True)
    _rule = alt.Chart(pl.DataFrame({"y": [0.05]})).mark_rule(strokeDash=[4, 3], color="#555").encode(y="y:Q")
    mo.vstack([
        mo.md(f"""
        ### 4b. Training of the selected attempt

        Validation on 512 fresh spectra with random layouts. Blue: the ensemble (moment-matched mixture of the 5 members);
        grey: the single members; dashed: the pass threshold of C1. Training took {meta['train_time_s'] / 60:.0f} min on the {meta.get('backend', 'cpu').upper()}.
        """),
        (_members + _ens + _rule).properties(width=700, height=280),
    ])


@app.cell
def _(mo, pl, show_table, summ):
    _sets = {"A": "A: random layouts (training distribution)", "B_fine": "B: Fig. 1 fine (20 bins)", "B_coarse": "B: Fig. 1 coarse (4 bins)",
             "C_finer": "C: finer than training (R 150–300)", "D_one_bin": "D: one bin over the full range"}
    _rows = []
    for _k, _lab in _sets.items():
        _s = summ[_k]
        _crit = _s.get("criteria")
        _rows.append({
            "test set": _lab,
            "median KL": round(_s["kl_median"], 4),
            "median |σ_r ratio − 1|": round(_s["sd_ratio_absdev_median"][0], 4),
            "median |σ_a ratio − 1|": round(_s["sd_ratio_absdev_median"][1], 4),
            "median |Δρ|": round(_s["rho_err_absmedian"], 4),
            "coverage 68.3 %": round(_s["coverage"]["68.3"]["frac"], 3),
            "coverage 95.4 %": round(_s["coverage"]["95.4"]["frac"], 3),
            "criteria": "report only" if _crit is None else ("pass" if all(_crit.values()) else "FAIL: " + ", ".join(k for k, v in _crit.items() if not v)),
        })
    results_table = pl.DataFrame(_rows)
    _dec = summ["decision"]["passed"]
    mo.vstack([
        mo.md(f"""
        ### 4c. The selected attempt, all test sets

        **Decision: {"PASSED: the machinery works; continue with Stage 0b." if _dec else "NOT PASSED (see the failing criteria)."}**
        Network = ensemble mixture; criteria fixed before the run (thresholds 0.05 / 5 % / 0.05 / 2 standard errors; coverage standard
        error ±1.0 % at 68 % and ±0.5 % at 95 % for n = 2000).
        """),
        show_table(results_table),
    ])


@app.cell
def _(RUN, np):
    arr = dict(np.load(RUN / "eval/arrays.npz"))
    return (arr,)


@app.cell
def _(BLUE, alt, arr, mo, np, pl):
    _df = pl.DataFrame({
        "bins": arr["A__n_bins"].astype(int),
        "median resolving power of the layout": arr["A__R_median"],
        "KL(exact ‖ network)": np.maximum(arr["A__kl"], 1e-5),
        "σ_r ratio": arr["A__sd_ratio"][:, 0],
        "σ_a ratio": arr["A__sd_ratio"][:, 1],
        "exact correlation ρ": arr["A__rho_exact"],
    })
    _kl = alt.Chart(_df).mark_circle(size=14, opacity=0.45, color=BLUE).encode(
        x=alt.X("median resolving power of the layout:Q", scale=alt.Scale(type="log")),
        y=alt.Y("KL(exact ‖ network):Q", scale=alt.Scale(type="log")),
        tooltip=["bins", alt.Tooltip("median resolving power of the layout:Q", format=".1f"), alt.Tooltip("KL(exact ‖ network):Q", format=".4f")],
    ).properties(width=420, height=300, title="per spectrum (set A): distance to the exact posterior")
    _sd = alt.Chart(_df.unpivot(index=["bins", "median resolving power of the layout"], on=["σ_r ratio", "σ_a ratio"],
                                variable_name="parameter", value_name="network σ / exact σ")).mark_circle(size=12, opacity=0.35).encode(
        x=alt.X("median resolving power of the layout:Q", scale=alt.Scale(type="log")),
        y=alt.Y("network σ / exact σ:Q", scale=alt.Scale(type="log")),
        color=alt.Color("parameter:N", scale=alt.Scale(range=["#257de0", "#f47230"]), legend=alt.Legend(orient="top")),
        tooltip=["parameter", "bins", alt.Tooltip("network σ / exact σ:Q", format=".3f")],
    ).properties(width=420, height=300, title="per spectrum (set A): width of the network posterior")
    mo.vstack([
        mo.md(r"""
        ### 4d. Where the network is good and where not

        Each point is one test spectrum of set A with its own random layout. Left: KL divergence between the exact posterior and the network's
        (0 = identical; 0.05 nats is roughly a mean shifted by 0.3 standard deviations in one parameter). Right: ratio of the network's error bar to
        the exact one (1 = right width; above 1 = too wide).
        """),
        mo.hstack([_kl, _sd], justify="start"),
    ])


@app.cell
def _(BLUE, GREY, INK, ORANGE, alt, arr, mo, np, pl):
    def _ellipse(mean, cov, nsig=1.0, n=80):
        _t = np.linspace(0, 2 * np.pi, n)
        _vals, _vecs = np.linalg.eigh(cov)
        _pts = (_vecs @ (np.sqrt(np.maximum(_vals, 0))[:, None] * np.vstack([np.cos(_t), np.sin(_t)]))) * nsig
        return mean[0] + _pts[0], mean[1] + _pts[1], np.arange(n)

    _rows = []
    for _set, _lab in [("B_fine", "fine (20 bins)"), ("B_coarse", "coarse (4 bins)")]:
        for _i in range(3):
            _panel = f"{_lab}, spectrum {_i + 1}"
            for _who, _m, _c in [("exact", arr[f"ex_{_set}__exact_mean"][_i], arr[f"ex_{_set}__exact_cov"][_i]),
                                 ("network (ensemble)", arr[f"ex_{_set}__mix_mean"][_i], arr[f"ex_{_set}__mix_cov"][_i])]:
                for _ns in (1, 2):
                    _x, _y, _o = _ellipse(_m, _c, _ns)
                    _rows += [{"panel": _panel, "who": _who, "curve": f"{_who} {_ns}σ", "r": a, "a": b, "o": int(o)} for a, b, o in zip(_x, _y, _o)]
            for _k in range(arr[f"ex_{_set}__means"].shape[0]):
                _x, _y, _o = _ellipse(arr[f"ex_{_set}__means"][_k, _i], arr[f"ex_{_set}__covs"][_k, _i], 1)
                _rows += [{"panel": _panel, "who": "member", "curve": f"member {_k}", "r": a, "a": b, "o": int(o)} for a, b, o in zip(_x, _y, _o)]
    _df = pl.DataFrame(_rows)
    _truth = pl.DataFrame([{"panel": f"{lab}, spectrum {i + 1}", "r": arr[f"ex_{s}__theta"][i, 0], "a": arr[f"ex_{s}__theta"][i, 1]}
                           for s, lab in [("B_fine", "fine (20 bins)"), ("B_coarse", "coarse (4 bins)")] for i in range(3)])
    _dom = ["exact", "network (ensemble)", "member"]
    _lines = alt.Chart().mark_line(strokeWidth=1.8).encode(
        x=alt.X("r:Q", title="continuum level r", scale=alt.Scale(zero=False)),
        y=alt.Y("a:Q", title="band strength a", scale=alt.Scale(zero=False)),
        order="o:Q", detail="curve:N",
        color=alt.Color("who:N", scale=alt.Scale(domain=_dom, range=[INK, BLUE, GREY]), legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("who:N", scale=alt.Scale(domain=_dom, range=[[1, 0], [6, 3], [2, 2]]), legend=None),
        tooltip=["who", "curve"],
    )
    _star = alt.Chart().mark_point(shape="cross", size=120, color=ORANGE, strokeWidth=2.5).encode(x="r:Q", y="a:Q")
    _chart = alt.layer(_lines, data=_df).properties(width=260, height=230).facet(facet=alt.Facet("panel:N", title=None), columns=3).resolve_scale(x="independent", y="independent")
    mo.vstack([
        mo.md(r"""
        ### 4e. Posteriors of single spectra on the two layouts of Fig. 1

        Ink: the exact 1σ and 2σ ellipses; blue dashed: the network (ensemble); grey dotted: the 1σ ellipses of the five members. Top row: the fine
        binning (20 bins); bottom: the coarse one (4 bins), where the posterior is wide and r and a are strongly anti-correlated. Neither layout
        was seen in training (every training example had its own random layout).
        """),
        _chart,
        mo.md("The true θ of each spectrum is listed in the arrays (`ex_B_*__theta`); it lies inside the exact 2σ ellipse in most panels, as it should 95 % of the time."),
    ])


@app.cell
def _(mo, summ):
    _e = summ["E_merge"]
    _c, _d = summ["C_finer"], summ["D_one_bin"]
    mo.md(f"""
    ### 4f. Off the training layouts, and the merge check

    - **C, finer bins than in training** (R = 150–300, up to ~900 bins; training had R ≤ 100): median KL {_c['kl_median']:.3f}, median σ ratio
      {_c['sd_ratio_median'][0]:.3f} (r) / {_c['sd_ratio_median'][1]:.3f} (a), coverage {_c['coverage']['68.3']['frac']:.3f} / {_c['coverage']['95.4']['frac']:.3f}
      (nominal 0.683 / 0.954).
    - **D, one bin over the full range** (the data constrain only r + a f̄, the prior does the rest): median KL {_d['kl_median']:.3f},
      median |Δρ| {_d['rho_err_absmedian']:.3f}.
    - **E, merging neighbouring bins of the same noisy spectrum** (y' = By, σ' propagated; {_e['n']} spectra of set A). Merging can only lose information,
      so the exact posterior never gets narrower (mean change of log det Σ: {_e['dlogdet_exact_mean']:+.3f}; narrower in {_e['frac_exact_narrower']:.1%} of spectra).
      Network: mean change {_e['dlogdet_net_mean']:+.3f} ± {_e['dlogdet_net_se']:.3f}; narrower in {_e['frac_net_narrower']:.1%} of spectra,
      by more than 5 % in area in {_e['frac_net_narrower_by_more_than_5pct_area']:.1%}.

    Member spread on set A, in units of the exact posterior width: median {summ['A']['member_spread_over_exact_sd_median'][0]:.3f} (r),
    {summ['A']['member_spread_over_exact_sd_median'][1]:.3f} (a); on the finer bins of C: {summ['C_finer']['member_spread_over_exact_sd_median'][0]:.3f} /
    {summ['C_finer']['member_spread_over_exact_sd_median'][1]:.3f}. (Q2 of the plan, whether this spread flags the network's errors, is for Stage 0b and 2.)
    """)


@app.cell
def _(BLUE, GREY, INK, ORANGE, alt, arr, mo, np, pl):
    # empirical CDF of the width ratio per spectrum: set A (one random layout per spectrum) vs the two fixed layouts of Fig. 1
    _curves = [("A", 0, "A, random layouts: σ_r"), ("A", 1, "A, random layouts: σ_a"),
               ("B_fine", 0, "B fine (one layout): σ_r"), ("B_coarse", 0, "B coarse (one layout): σ_r")]
    _rows = []
    for _set, _j, _lab in _curves:
        _v = np.sort(arr[f"{_set}__sd_ratio"][:, _j])
        _rows += [{"curve": _lab, "network σ / exact σ": float(x), "fraction of spectra": (i + 1) / len(_v)} for i, x in enumerate(_v)]
    _df = pl.DataFrame(_rows)
    _dom = [c[2] for c in _curves]
    _band = alt.Chart(pl.DataFrame({"lo": [0.95], "hi": [1.05]})).mark_rect(color="#000", opacity=0.07).encode(x="lo:Q", x2="hi:Q")
    _lines = alt.Chart(_df).mark_line(strokeWidth=2).encode(
        x=alt.X("network σ / exact σ:Q", scale=alt.Scale(type="log", domain=[0.8, 2.0], clamp=True)),
        y=alt.Y("fraction of spectra:Q", title="fraction of spectra with a smaller ratio"),
        color=alt.Color("curve:N", scale=alt.Scale(domain=_dom, range=[BLUE, GREY, ORANGE, INK]), legend=alt.Legend(orient="right", title=None)),
        tooltip=["curve", alt.Tooltip("network σ / exact σ:Q", format=".3f"), alt.Tooltip("fraction of spectra:Q", format=".2f")],
    )
    _far = {lab: float(np.mean(np.abs(arr[f"{s}__sd_ratio"][:, j] - 1) > 0.1)) for s, j, lab in _curves}
    mo.vstack([
        mo.md(f"""
        ### 4g. One layout vs many: why set A passes and the fine layout fails

        The pass rule takes the **median over spectra**. On set A every spectrum has its own random layout, so the median describes the typical
        layout; on B all 1000 spectra share one layout, so the median describes *that* layout. Curves: the cumulative distribution of the width
        ratio per spectrum (grey band: within 5 %). On A the network is a little too wide in the middle (median ratio ≈ 1.03) and off by more
        than 10 % for {_far['A, random layouts: σ_r']:.0%} (σ_r) / {_far['A, random layouts: σ_a']:.0%} (σ_a) of the spectra. The fine layout of Fig. 1
        sits in that tail: σ_r is too wide in nearly all of its spectra ({_far['B fine (one layout): σ_r']:.0%} off by more than 10 %), a systematic
        error of this layout, not noise. A median over random layouts is a weaker test than a fixed layout.
        """),
        (_band + _lines).properties(width=620, height=300),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. What this means, and what comes next

    Stage 0a is a test of the *machinery* (binning operator, noise per bin, tokens, set encoder, full-covariance output, training on random
    layouts). The plan calls it "necessary, not sufficient": the exact answer depends on the data only through five sums over bins, which is
    exactly what a summed encoder computes. **It did not pass.** The pieces work together (set A passes, correlations are right everywhere, one bin
    over the full range is nearly exact once training contains wide bins), but the posteriors are a little too wide on almost every layout, by
    10–15 % on the two fixed layouts of Fig. 1 and by 60–75 % on bins finer than in training, and merging bins makes the network's posterior
    narrower in a third of the spectra, which the exact one never does. The summed encoder, at this size and training length, does not add up
    the information of the bins accurately enough for one given layout.

    The plan says: if the encoder fails on our own spectra, fix it first (Sec. 6). **Stage 0b waits.** A revised Stage 0a needs a new protocol,
    fixed before its run; candidates: longer training or a larger encoder, realistic fixed layouts mixed into the random ones (as Dingo-T1
    found for masks), a criterion per fixed layout instead of a median over random ones, and the Transformer encoder. Marco decides.

    Still open for the slice: the plan review by Marco; the WASP-39b source data products (bin widths, uncertainties); a citation search around
    NEXONN and Dingo-T1; the sensitivity control for the 3.9-dex CO shift.
    """)


if __name__ == "__main__":
    app.run()
