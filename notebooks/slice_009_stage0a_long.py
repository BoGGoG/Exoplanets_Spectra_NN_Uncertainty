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
    import marimo as mo
    import numpy as np
    import polars as pl

    # run from the repo root regardless of where marimo was started
    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))

    from source_jax.binning import layouts as LY
    from source_jax.binning import toy as TOY
    from source_jax.binning.gauss import kl_gauss, mixture_moments
    from source_jax.binning.train0a import load, predict

    _ = alt.data_transformers.disable_max_rows()
    # the three ensembles compared here: label -> output directory (S009_NEW_OUT overrides the new run, for development)
    NEW_OUT = Path(os.environ.get("S009_NEW_OUT", "runs/2026_12_08_stage0a_long/out"))
    RUNS = {
        "2b: 90k steps, R ≤ 100": Path("runs/2026_12_03_stage0a/out_90k_rmin05"),
        "D1: 270k steps, R ≤ 100": Path("runs/2026_12_03_stage0a/out_diag_270k"),
        "new: 1M steps, R ≤ 300": NEW_OUT,
    }
    R2B, RD1, RNEW = list(RUNS)
    # reference palette (validated categorical slots); ink = the exact answer, grey = context
    INK, GREY, LIGHT = "#1f2a44", "#9aa0a6", "#e6e6e6"
    BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
    RUN_COLORS = {R2B: BLUE, RD1: AQUA, RNEW: ORANGE}
    toy = TOY.Toy.make()
    return (
        BLUE,
        GREY,
        INK,
        LIGHT,
        LY,
        MAGENTA,
        ORANGE,
        R2B,
        RD1,
        RNEW,
        RUNS,
        RUN_COLORS,
        TOY,
        alt,
        json,
        kl_gauss,
        load,
        lru_cache,
        mixture_moments,
        mo,
        np,
        pl,
        predict,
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
    # Slice 009, step 0: the Stage 0a model, trained longer and on finer bins

    Stage 0a (slice 007) asks one network to return the **exact posterior** of a linear toy spectrum for **any binning**. The toy, the
    network and the test sets are explained step by step in `notebooks/slice_007_stage0a_explained.py`; this notebook only shows what changed
    and how the new model does. Everything is computed from `source_jax/binning/` and the runs in `runs/2026_12_03_stage0a/` (2b, D1) and
    `runs/2026_12_08_stage0a_long/` (new).

    **The question:** with the same model, how good does it get if it is trained much longer, on bins up to R = 300? And how does its error
    depend on the number of bins (section 4)?
    """)


@app.cell
def _(LY, RUNS, TOY, load, lru_cache, mixture_moments, np, predict, toy):
    def ellipse(mean, cov, region=1, n=90):
        """Boundary of the central 68.3 % (region=1) or 95.4 % (region=2) region of a 2-d Gaussian (radius sqrt(-2 ln(1-p)) in sd units)."""
        nsig = np.sqrt(-2.0 * np.log(1.0 - (0.683, 0.954)[region - 1]))
        t = np.linspace(0, 2 * np.pi, n)
        vals, vecs = np.linalg.eigh(cov)
        pts = vecs @ (np.sqrt(np.maximum(vals, 0))[:, None] * np.vstack([np.cos(t), np.sin(t)])) * nsig
        return mean[0] + pts[0], mean[1] + pts[1]

    @lru_cache(maxsize=None)
    def load_run(name):
        """(stacked ensemble, model config, train config) of one run."""
        return load(RUNS[name])

    def network_posterior(name, spec):
        """Posterior of one spectrum from a run: mixture mean [2] and cov [2, 2] (theta units)."""
        models = load_run(name)[0]
        LO, HI, M = LY.pad([(spec["lo"], spec["hi"])])
        n = spec["lo"].size
        Y, S = np.zeros_like(LO), np.ones_like(LO)
        Y[0, :n], S[0, :n] = spec["y"], spec["sigma"]
        means, covs = predict(models, LO, HI, Y, S, M)
        mm, mc = mixture_moments(means, covs)
        return mm[0], mc[0]

    def curve_df(theta, step=24):
        """Noise-free spectrum d(lambda) = r + a f(lambda) on (every step-th point of) the fine grid."""
        return {"λ": toy.grid[::step], "depth": theta[0] + theta[1] * toy.f[::step]}

    def bins_df(spec, label):
        """One row per bin: edges, centre, measured depth and its error bar."""
        return {"binning": [label] * spec["lo"].size, "lo": spec["lo"], "hi": spec["hi"], "centre": 0.5 * (spec["lo"] + spec["hi"]),
                "y": spec["y"], "y_lo": spec["y"] - spec["sigma"], "y_hi": spec["y"] + spec["sigma"], "σ": spec["sigma"]}

    @lru_cache(maxsize=None)
    def _test_set(name):
        """Test sets A, B fine, B coarse, C, C2, regenerated exactly as in eval0a (same seeds, same order of random draws)."""
        if name == "A":
            rng = np.random.default_rng(101)
            lays = [LY.random_layout(rng, r_range=(1.0, 100.0)) for _ in range(2000)]
        elif name in ("B_fine", "B_coarse"):
            rng = np.random.default_rng(102)
            if name == "B_coarse":  # B coarse continues the generator after the 1000 fine spectra
                LO, HI, M = LY.pad([LY.from_edges(LY.FIG1_FINE)] * 1000)
                TOY.simulate_np(toy, LO, HI, M, rng)
            lays = [LY.from_edges(LY.FIG1_FINE if name == "B_fine" else LY.FIG1_COARSE)] * 1000
        elif name == "C":
            rng = np.random.default_rng(103)
            lays = [LY.random_layout(rng, r_range=(150.0, 300.0)) for _ in range(1000)]
        else:  # C2
            rng = np.random.default_rng(105)
            lays = [LY.random_layout(rng, r_range=(300.0, 1000.0)) for _ in range(1000)]
        LO, HI, M = LY.pad(lays)
        sim = TOY.simulate_np(toy, LO, HI, M, rng)
        em, ec = TOY.exact_posterior(sim["fbar"], sim["y"], sim["sigma"], M)
        return LO, HI, M, sim, em, ec

    def test_spectra(name, idx):
        """Spectra number idx of a test set, as dicts."""
        LO, HI, M, sim, em, ec = _test_set(name)
        out = []
        for b in idx:
            n = int(M[b].sum())
            out.append(dict(lo=LO[b, :n], hi=HI[b, :n], y=sim["y"][b, :n], sigma=sim["sigma"][b, :n], theta=sim["theta"][b],
                            exposure=float(sim["exposure"][b]), exact_mean=em[b], exact_cov=ec[b], index=int(b)))
        return out

    return bins_df, curve_df, ellipse, network_posterior, test_spectra


@app.cell
def _(GREY, INK, MAGENTA, alt, pl):
    def spectrum_chart(curve, bins, title, width=330, height=170):
        """Noise-free spectrum (grey line) + measured bins (horizontal bar = bin, vertical bar = ±1 sigma)."""
        cdf, bdf = pl.DataFrame(curve), pl.DataFrame(bins)
        col = alt.Color("binning:N", scale=alt.Scale(domain=["measured bins"], range=[INK]), legend=alt.Legend(orient="top", title=None))
        line = alt.Chart(cdf).mark_line(color=GREY, strokeWidth=1).encode(
            x=alt.X("λ:Q", title="wavelength λ (µm)", scale=alt.Scale(domain=[0.5, 9.5])), y=alt.Y("depth:Q", title="depth", scale=alt.Scale(zero=False)))
        hbar = alt.Chart(bdf).mark_rule(strokeWidth=2).encode(x="lo:Q", x2="hi:Q", y="y:Q", color=col)
        vbar = alt.Chart(bdf).mark_rule(strokeWidth=1).encode(x="centre:Q", y="y_lo:Q", y2="y_hi:Q", color=col)
        return (line + hbar + vbar).properties(width=width, height=height, title=title)

    def ellipse_chart(rows, domain, colors, dashes, title, width=240, height=170, truth=None):
        """Contours (inner = 68 %, outer = 95 % region), a dot at each posterior mean, and the true theta as a cross."""
        df = pl.DataFrame(rows)
        centres = (df.filter(pl.col("o") < pl.col("o").max().over("curve")).group_by("curve", maintain_order=True)
                   .agg(pl.col("who").first(), pl.col("r").mean(), pl.col("a").mean()).unique("who", maintain_order=True))
        cscale = alt.Scale(domain=domain, range=colors)
        dots = alt.Chart(centres).mark_circle(size=50, opacity=1).encode(x="r:Q", y="a:Q", color=alt.Color("who:N", scale=cscale, legend=None))
        sub = "inner / outer: 68 % / 95 % region · dot: posterior mean · ✚ true θ"
        ch = alt.Chart(df).mark_line(strokeWidth=2).encode(
            x=alt.X("r:Q", title="r (continuum level)", scale=alt.Scale(zero=False)),
            y=alt.Y("a:Q", title="a (band strength)", scale=alt.Scale(zero=False)),
            order="o:Q", detail="curve:N", color=alt.Color("who:N", scale=cscale, legend=alt.Legend(orient="top", title=None)),
            strokeDash=alt.StrokeDash("who:N", scale=alt.Scale(domain=domain, range=dashes), legend=None)) + dots
        if truth is not None:
            tdf = pl.DataFrame({"r": [truth[0]], "a": [truth[1]], "what": ["true θ"]})
            ch = ch + alt.Chart(tdf).mark_point(size=160, strokeWidth=2.5, filled=False).encode(
                x="r:Q", y="a:Q", color=alt.value(MAGENTA),
                shape=alt.Shape("what:N", scale=alt.Scale(domain=["true θ"], range=["cross"]), legend=alt.Legend(orient="top", title=None, labelLimit=0)))
        return ch.properties(width=width, height=height, title=alt.TitleParams(title, subtitle=sub, subtitleFontSize=10, subtitleColor="#555555"))

    return ellipse_chart, spectrum_chart


@app.cell
def _(RUNS, json, mo, pl, show_table):
    _what = {0: "attempt 2b of slice 007 (the official attempt)", 1: "diagnostic D1 of slice 007: 2b, 3× longer", 2: "this slice: longer, finer bins, small training changes"}
    _rows = []
    for _i, (_name, _d) in enumerate(RUNS.items()):
        _meta = json.loads((_d / "meta.json").read_text())
        _t = _meta["train_config"]
        _sel = _meta.get("selected", {"variant": "last"})
        _rows.append({
            "run": _name, "what": _what[_i], "steps": f"{_t['steps'] // 1000}k", "spectra seen": f"{_t['steps'] * _t['batch_size'] / 1e6:.0f} M",
            "R range (max bins)": f"{_t['r_min']:g}–{_t['r_max']:g} ({'884' if _t['r_max'] >= 300 else '294'})",
            "clipping / EMA": f"{_t.get('grad_clip', 0) or '–'} / {_t.get('ema_decay', 0) or '–'}",
            "weights used": ("last step" if _sel["variant"] == "last" else f"{_sel['variant']} weights of step {_sel['step'] // 1000}k (lowest validation KL)"),
            "time": f"{_meta['train_time_s'] / 60:.0f} min ({_meta['backend'].upper()})"})
    mo.vstack([
        mo.md(r"""
        ## 1. What changed

        **The same:** the toy and its noise, the network (Deep Sets: 24 fixed features per bin → φ 128-128-128 → 64, summed and log-compressed,
        → ρ 256 × 3 → mean and full 2 × 2 covariance), 5 members, the loss (Gaussian NLL of the true θ), AdamW, batch 128, learning rate
        1e-3 with cosine decay to 1e-5, seed 0, the test sets of slice 007.

        **New:** bins as fine as R = 300 in training (up to 884 bins over the full range; before 294), 1 million steps, and four small changes to
        training that leave the model as it was: gradient clipping per member at norm 100, an exponential moving average (EMA) of the
        weights next to the raw weights, a validation every 10k steps on 2048 spectra from the training range with the best weights kept
        (raw or EMA, whichever has the lower validation KL), and checkpoints to resume after a crash.
        """),
        show_table(pl.DataFrame(_rows)),
    ])


@app.cell
def _(GREY, RNEW, RUNS, RUN_COLORS, alt, json, mo, np, pl):
    _rows, _grad = [], []
    for _name, _d in RUNS.items():
        for _l in (_d / "history.jsonl").read_text().splitlines():
            _r = json.loads(_l)
            _m = np.asarray(_r["train_nll_members"])
            _base = {"step": _r["step"], "spectra seen (millions)": _r["step"] * 128 / 1e6}
            # training loss: median over the members of their mean over the 10k-step window (one batch with a huge loss in one
            # member would dominate the mean); "spiking members" = members whose window mean is above 0 (typical values: -3)
            _rows.append({"run": _name, "weights": "raw", **_base, "KL": _r["kl_median_ensemble"],
                          "train NLL": float(np.median(_m)), "largest member NLL": float(_m.max()), "spiking members": int((_m > 0).sum()),
                          "lr": _r["lr"]})
            if "ema" in _r:
                _rows.append({"run": _name, "weights": "EMA", **_base, "KL": _r["ema"]["kl_median_ensemble"], "train NLL": None,
                              "largest member NLL": None, "spiking members": None, "lr": _r["lr"]})
            if "grad_norm_median" in _r:
                _grad.append({**_base, "median norm": sum(_r["grad_norm_median"]) / len(_r["grad_norm_median"]),
                              "largest norm": max(_r["grad_norm_max"]), "clipped (%)": 100 * _r["frac_clipped"]})
    _df = pl.DataFrame(_rows)
    _df = _df.with_columns((pl.col("run") + pl.when(pl.col("weights") == "EMA").then(pl.lit(" (EMA)")).otherwise(pl.lit(""))).alias("curve"))
    _raw = _df.filter(pl.col("weights") == "raw")
    _dom = [*RUNS, f"{RNEW} (EMA)"]
    _col = alt.Color("curve:N", scale=alt.Scale(domain=_dom, range=[*RUN_COLORS.values(), RUN_COLORS[RNEW]]), legend=alt.Legend(orient="top", title=None))
    _dash = alt.StrokeDash("curve:N", scale=alt.Scale(domain=_dom, range=[[1, 0], [1, 0], [1, 0], [4, 3]]), legend=None)
    _xs = alt.X("spectra seen (millions):Q", scale=alt.Scale(type="log"))
    _rule = alt.Chart(pl.DataFrame({"y": [0.05]})).mark_rule(color=GREY, strokeDash=[4, 3]).encode(y="y:Q")
    _kl = (alt.Chart(_df).mark_line(strokeWidth=2, clip=True).encode(
        x=_xs, y=alt.Y("KL:Q", title="validation: median KL to the exact posterior", scale=alt.Scale(type="log")),
        color=_col, strokeDash=_dash, tooltip=["curve", "step", alt.Tooltip("KL:Q", format=".4f"), alt.Tooltip("lr:Q", format=".1e")])
        + _rule).properties(width=470, height=280, title="validation KL (log–log)")
    _nll = alt.Chart(_raw).mark_line(strokeWidth=2, clip=True).encode(
        x=_xs, y=alt.Y("train NLL:Q", title="training loss (NLL, median over members)", scale=alt.Scale(domain=[-3.5, -1.0])),
        color=_col, tooltip=["curve", "step", alt.Tooltip("train NLL:Q", format=".3f"), alt.Tooltip("largest member NLL:Q", format=".3g"),
                             "spiking members"]).properties(width=420, height=280, title="training loss")
    _lr = alt.Chart(_raw).mark_line(strokeWidth=2).encode(
        x=_xs, y=alt.Y("lr:Q", title="learning rate", scale=alt.Scale(type="log", domain=[1e-5, 2e-3])),
        color=alt.Color("run:N", scale=alt.Scale(domain=list(RUNS), range=list(RUN_COLORS.values())), legend=alt.Legend(orient="top", title=None)),
        tooltip=["curve", "step", alt.Tooltip("lr:Q", format=".2e")]).properties(width=470, height=220, title="learning rate (log–log)")
    _charts = [alt.hconcat(_kl, _nll)]
    if _grad:
        _g = pl.DataFrame(_grad).unpivot(index=["step", "spectra seen (millions)", "clipped (%)"], on=["median norm", "largest norm"], variable_name="which", value_name="norm")
        _gn = alt.Chart(_g).mark_line(strokeWidth=2, color=RUN_COLORS[RNEW]).encode(
            x=_xs, y=alt.Y("norm:Q", title="gradient norm per member (per 10k steps)", scale=alt.Scale(type="log")),
            strokeDash=alt.StrokeDash("which:N", scale=alt.Scale(domain=["median norm", "largest norm"], range=[[1, 0], [4, 3]]), legend=None),
            tooltip=["step", "which", alt.Tooltip("norm:Q", format=".3g"), alt.Tooltip("clipped (%):Q", format=".2f")])
        _clip = alt.Chart(pl.DataFrame({"y": [100.0]})).mark_rule(color=GREY, strokeDash=[4, 3]).encode(y="y:Q")
        _sp = _raw.filter(pl.col("run") == RNEW)
        _spikes = alt.Chart(_sp).mark_bar(color=RUN_COLORS[RNEW], opacity=0.7, width=3).encode(
            x=_xs, y=alt.Y("spiking members:Q", title="members with a loss spike", scale=alt.Scale(domain=[0, 5]), axis=alt.Axis(tickMinStep=1)),
            tooltip=["step", "spiking members", alt.Tooltip("largest member NLL:Q", format=".3g")]).properties(
            width=420, height=220, title="new run: members whose mean loss over the 10k steps is above 0")
        _charts.append(alt.hconcat(_lr, (_gn + _clip).properties(
            width=420, height=220, title="new run: gradient norm per member, solid = median, dashed = largest (grey: clipping at 100)")))
        _charts.append(_spikes)
    else:
        _charts.append(_lr)
    mo.vstack([
        mo.md(r"""
        ## 2. Training

        Against the number of training spectra (log scale; 2b and D1 stop at 11.5 M and 35 M). Dashed line in the KL panel: the 0a bar 0.05.
        The validation spectra follow each run's own recipe (R up to 100 for 2b and D1, up to 300 for the new run), so the curves are not on
        the same set; section 3 compares all runs on the same test sets. The learning rate follows the same schedule in every run (500 warm-up
        steps, then a cosine from 1e-3 to 1e-5 over the run), so the longer run stays longer at a high learning rate.

        **Loss spikes.** Now and then one member gets a batch with an enormous loss (a spectrum whose true θ lies far outside a very narrow
        predicted ellipse); its gradient norm then reaches 1e6–1e18. The clipping at norm 100 limits the step it causes, and the other
        members are unaffected. The training-loss panel therefore shows the median over the five members (cut at −1: when three or more
        members spiked in the same window, the line leaves the panel at the top; the last panel counts the spiking members per window): the
        mean over the members of the 10k-step window means, which `train.log` prints, is dominated by such a batch.
        """),
        *_charts,
    ])


@app.cell
def _(RUNS, json, np):
    # evaluation outputs of every run (source_jax.binning.eval0a): A-E in eval/arrays.npz + summary.json, C2 and S in eval/new_sets.*
    EVAL = {_n: dict(np.load(_d / "eval/arrays.npz")) | dict(np.load(_d / "eval/new_sets.npz")) for _n, _d in RUNS.items()}
    SUMM = {_n: json.loads((_d / "eval/summary.json").read_text()) | json.loads((_d / "eval/new_sets.json").read_text()) for _n, _d in RUNS.items()}
    SET_LABELS = {"A": "A: random", "B_fine": "B fine", "B_coarse": "B coarse", "C_finer": "C: R 150–300", "C2_beyond": "C2: R 300–1000",
                  "D_one_bin": "D: one bin"}
    return EVAL, SET_LABELS, SUMM


@app.cell
def _(R2B, RD1, RNEW, SUMM, mo):
    def _wid(k, run):
        return " / ".join(f"{(v - 1) * 100:+.0f} %" for v in SUMM[run][k]["sd_ratio_median"])

    def _kl(k, run):
        return f"{SUMM[run][k]['kl_median']:.3f}"

    def _row(label, k):
        return f"| {label} | " + " | ".join(f"{_kl(k, r)} · {_wid(k, r)}" for r in (R2B, RD1, RNEW)) + " |"

    def _pass(run):
        return "passed" if SUMM[run]["decision"]["passed"] else "not passed"

    _e = {r: f"{SUMM[r]['E_merge']['frac_net_narrower']:.0%}" for r in (R2B, RD1, RNEW)}
    _c = {r: f"{SUMM[r]['A']['coverage']['68.3']['frac']:.1%} / {SUMM[r]['A']['coverage']['95.4']['frac']:.1%}" for r in (R2B, RD1, RNEW)}
    mo.md(f"""
    ## 3. Results: the short answer

    Each cell: median KL to the exact posterior · median width error of r / a (network error bar / exact − 1; 0 = perfect, + = too cautious).
    The bars of slice 007: KL ≤ 0.05 and widths within ±5 %.

    | test set | 2b (90k, R ≤ 100) | D1 (270k, R ≤ 100) | **new (1M, R ≤ 300)** |
    |---|---|---|---|
    {_row("**A**: random layouts, R 1–100", "A")}
    {_row("**B fine** (Fig. 1, 20 bins)", "B_fine")}
    {_row("**B coarse** (Fig. 1, 4 bins)", "B_coarse")}
    {_row("**C**: R 150–300 (inside the new training range)", "C_finer")}
    {_row("**C2**: R 300–1000 (beyond every training range)", "C2_beyond")}
    {_row("**D**: one bin over everything", "D_one_bin")}
    | A: true θ inside the 68 % / 95 % region (nominal 68.3 / 95.4 %) | {_c[R2B]} | {_c[RD1]} | {_c[RNEW]} |
    | **E**: merging two bins makes the network *narrower* in (exact: 0 %) | {_e[R2B]} | {_e[RD1]} | {_e[RNEW]} |
    | 0a pass rule (C1–C4 on A, B fine, B coarse) | {_pass(R2B)} | {_pass(RD1)} | {_pass(RNEW)} |
    """)


@app.cell
def _(mo):
    mo.md(r"""
    **Reading.** Same model, trained 11× longer than 2b (3.7× D1) and on bins up to R = 300: every number improves.

    - **Inside the training range it is close to exact.** Set A: KL 0.009 (D1 0.014, 2b 0.027), error bars 1–2 % too wide, coverage
      exactly nominal (68.3 % / 96.0 %). Set C (R 150–300), which 2b and D1 never saw, is now inside the range: KL 0.021 (D1 0.61), widths
      +4 % / +5 % instead of +41 % / +46 %. One bin over everything (D) is practically exact (KL 0.001).
    - **The 0a pass rule is formally not passed, by one criterion:** on B fine the error bar of r is 6.1 % too wide (bar 5 %; D1 7.1 %,
      2b 11.6 %); a on B fine (+1 %) and all of A and B coarse pass. All five members are 5.5–6.4 % too wide, so this is not noise between
      members. Since slice 009 B is a diagnostic set, not a pass test (it was looked at by 2b, D1 and D2), so this does not decide anything by
      itself. Section 7: on B fine the error of r is mostly a constant offset of that layout (+8 % at the lowest noise, +5 % at the highest),
      as it was in D1 (+10 % / +6 %); the strong excess at low noise on B coarse (D1 +14 % at m < 0.6) has shrunk to +7 %.
    - **Beyond the training range (C2, R 300–1000) it degrades gracefully:** KL 0.18, widths +20 % / +22 %, while 2b and D1 there are
      20–100× too wide.
    - **Merging bins (E):** the network's ellipse still gets slightly smaller in 20 % of the merges (D1 27 %, 2b 32 %), but only 0.7 %
      by more than 5 % in area (D1 5 %, 2b 11 %).
    - **The loss spikes of training (section 2) leave no trace here:** the largest KL in set A is 0.67 (D1 on the same spectrum: 1.31); 0.75 %
      of set A has KL > 0.2 (D1 1.5 %). The worst spectra are the same kind as for D1: a few wide bins or low noise (a narrow exact posterior), and a mean that is off
      by a fraction of the exact sd, not a collapsed ellipse.
    """)


@app.cell
def _(EVAL, GREY, INK, RUNS, RUN_COLORS, alt, mo, np, pl):
    _n = EVAL[list(RUNS)[0]]["S__n_bins"]
    _rows = []
    for _run in RUNS:
        _z = EVAL[_run]
        _d = _z["S__nll_net"] - _z["S__nll_exact"]
        for _i, _nb in enumerate(_n):
            _rows.append({"curve": _run, "bins": int(_nb), "NLL": float(_z["S__nll_net"][_i].mean()),
                          "excess": float(_d[_i].mean()), "KL mean": float(_z["S__kl"][_i].mean()),
                          "KL_lo": float(_z["S__kl"][_i].mean() - _z["S__kl"][_i].std() / np.sqrt(_d.shape[1])),
                          "KL_hi": float(_z["S__kl"][_i].mean() + _z["S__kl"][_i].std() / np.sqrt(_d.shape[1])),
                          "KL median": float(np.median(_z["S__kl"][_i])),
                          "width r": float(np.median(_z["S__sd_ratio"][_i, :, 0])), "width a": float(np.median(_z["S__sd_ratio"][_i, :, 1])),
                          "in 68 %": float(_z["S__in68_net"][_i].mean())})
    _z0 = EVAL[list(RUNS)[0]]
    for _i, _nb in enumerate(_n):
        _rows.append({"curve": "exact posterior", "bins": int(_nb), "NLL": float(_z0["S__nll_exact"][_i].mean()), "in 68 %": float(_z0["S__in68_exact"][_i].mean())})
    _df = pl.DataFrame(_rows)
    _dom = ["exact posterior", *RUNS]
    _col = alt.Color("curve:N", scale=alt.Scale(domain=_dom, range=[INK, *RUN_COLORS.values()]), legend=alt.Legend(orient="top", title=None, labelLimit=0))
    _x = alt.X("bins:Q", title="number of bins (regular layout over the full range)", scale=alt.Scale(type="log", domain=[1, 3000], nice=False))
    _lim = pl.DataFrame({"bins": [294, 884], "t": ["2b, D1: most bins in training", "new: most bins in training"], "y": [0, 0]})
    _rules = alt.Chart(_lim).mark_rule(color=GREY, strokeDash=[5, 3]).encode(x="bins:Q", tooltip=["t"])

    def _labels(y, scale):
        return alt.Chart(_lim.with_columns(pl.lit(y).alias("y"))).mark_text(angle=270, align="right", dx=4, dy=-6, fontSize=10, color="#555555").encode(
            x="bins:Q", y=alt.Y("y:Q", scale=scale), text="t:N")

    _tt = ["curve", "bins", alt.Tooltip("NLL:Q", format=".3f"), alt.Tooltip("excess:Q", title="NLL net − exact", format=".4f"),
           alt.Tooltip("KL mean:Q", format=".4f"), alt.Tooltip("KL median:Q", format=".4f")]
    _ys = alt.Scale(zero=False)
    _loss = alt.layer(_rules, alt.Chart(_df).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=25)).encode(
        x=_x, y=alt.Y("NLL:Q", title="loss: mean NLL of the true θ", scale=_ys), color=_col, tooltip=_tt)).properties(
        width=430, height=290, title="the loss against the number of bins")
    _ex = _df.filter(pl.col("curve") != "exact posterior")
    _yl = alt.Scale(type="log", domain=[0.002, 30])
    _excess = alt.layer(
        _rules, _labels(25, _yl),
        alt.Chart(pl.DataFrame({"y": [0.05]})).mark_rule(color=GREY).encode(y=alt.Y("y:Q", scale=_yl)),
        alt.Chart(_ex).mark_area(opacity=0.2, clip=True).encode(x=_x, y=alt.Y("KL_lo:Q", scale=_yl), y2="KL_hi:Q", color=_col),
        alt.Chart(_ex).mark_line(strokeWidth=2, clip=True, point=alt.OverlayMarkDef(size=25)).encode(
            x=_x, y=alt.Y("KL mean:Q", title="excess loss = mean KL(exact ‖ network)", scale=_yl), color=_col, tooltip=_tt),
    ).properties(width=430, height=290, title="… minus the best possible loss")
    _w = _ex.unpivot(index=["curve", "bins"], on=["width r", "width a"], variable_name="parameter", value_name="width")
    _yw = alt.Scale(type="log", domain=[0.95, 2])
    _width = alt.layer(
        alt.Chart(pl.DataFrame({"y": [0.95], "y2": [1.05]})).mark_rect(color=GREY, opacity=0.15).encode(y=alt.Y("y:Q", scale=_yw), y2="y2:Q"),
        _rules,
        alt.Chart(_w).mark_line(strokeWidth=2, clip=True, point=alt.OverlayMarkDef(size=20)).encode(
            x=_x, y=alt.Y("width:Q", title="median width: network / exact", scale=_yw), color=_col,
            strokeDash=alt.StrokeDash("parameter:N", scale=alt.Scale(domain=["width r", "width a"], range=[[1, 0], [4, 3]]),
                                      legend=None),
            tooltip=["curve", "parameter", "bins", alt.Tooltip("width:Q", format=".3f")]),
    ).properties(width=430, height=290, title="error-bar width: solid = r, dashed = a (grey band: ±5 %)")
    S_TABLE = _df
    mo.vstack([
        mo.md(r"""
        ## 4. The loss against the number of bins

        Test set **S**: regular layouts over the full range (log-spaced edges, no jitter, merges or gaps) with 1, 2, 3, 5, … 3000 bins.
        The same 400 spectra (θ and exposure) at every number of bins, only the noise is new, so the curves compare like with like.
        **Loss** = the training loss: the negative log-likelihood (NLL) of the true θ under the predicted Gaussian, averaged over the 400 spectra
        (in θ units, including the constant). The exact posterior gives the lowest loss any method can reach. Right: the
        excess loss, network − best, measured as the mean KL divergence from the exact posterior to the network's (on average over the noise this is
        exactly the NLL difference; the KL has no noise of its own, so it is the sharper estimate; band: ±1 standard error over the 400 spectra;
        grey line: the 0a bar 0.05). Dashed vertical lines: the most bins any training
        spectrum had (294 for 2b and D1, 884 for the new run).
        """),
        alt.hconcat(_loss, _excess).resolve_scale(color="shared"),
        _width,
    ])


@app.cell
def _(mo):
    mo.md(r"""
    **Reading.** Up to 300 bins the new run's excess loss is 0.003–0.017 nats per spectrum, below D1 at every number of bins (1.1–4.4× lower, most at the fine end: 4× at 200–300 bins), with
    error bars within 1.5 % of exact. Beyond the most bins it saw in training (884) it does not fail at once, unlike 2b and D1 beyond their
    294 (KL 0.27–0.41 at 500 bins): 0.017 at 500 bins, 0.026 at 800, 0.067 at 1200 (widths +4 %, +9 %), then 0.62 at 2000 (+42 %) and 5.1 at
    3000 (7.5× too wide). So the network extends somewhat past its training range and then breaks down; it does not generalize in the number of
    bins. With the summed (then log-compressed) code this is expected: more bins give a code it never saw. To apply it at R ≈ 1000
    (≈ 3000 bins), the training range has to cover it (slice plan, step 4). All three runs have a small bump at 2 bins (the split then lies
    at 2.2 µm, on the flank of the strong band).
    """)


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
        text = base.mark_text(fontSize=12).encode(text=alt.Text(f"{col}:Q", format=fmt), color=alt.condition(dark, alt.value("white"), alt.value(INK)))
        return (rect + text).resolve_scale(color="independent").properties(width=560, height=130, title=title)

    _div = alt.Scale(domain=[0.7, 1.0, 1.3], range=[BLUE, LIGHT, ORANGE], clamp=True)
    _kl = _heat("KL", alt.Scale(domain=[0, 0.3], range=[LIGHT, BLUE], clamp=True), ".3f", "median KL (bar ≤ 0.05)", alt.datum.KL > 0.2)
    _wr = _heat("width_r", _div, ".2f", "median width of r (bar 0.95–1.05)", (alt.datum.width_r > 1.25) | (alt.datum.width_r < 0.75))
    _wa = _heat("width_a", _div, ".2f", "median width of a (bar 0.95–1.05)", (alt.datum.width_a > 1.25) | (alt.datum.width_a < 0.75))
    _tab = []
    for _run in RUNS:
        _s = SUMM[_run]
        _tab.append({"run": _run, **{SET_LABELS[k]: "✓" if all(_s[k]["criteria"].values()) else
                                     "✗ " + ", ".join(c.split("_")[0] for c, ok in _s[k]["criteria"].items() if not ok)
                                     for k in ("A", "B_fine", "B_coarse")},
                     "pass rule": "passed" if _s["decision"]["passed"] else "not passed"})
    mo.vstack([
        mo.md(r"""
        ## 5. All test sets at a glance

        Medians over the spectra of each set. Orange = too wide (cautious), blue = too narrow (overconfident). Set B has been looked at by
        2b, D1 and D2 in slice 007, so it is a diagnostic now, not a pass test; the pass rule is shown for comparison only.
        """),
        alt.vconcat(_kl, _wr, _wa).resolve_scale(color="independent"),
        mo.md("**0a pass rule per set** (✓ = C1–C3 met, plus C4 on A; ✗ lists the failed criteria):"),
        show_table(pl.DataFrame(_tab)),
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
    _col = alt.Color("run:N", scale=alt.Scale(domain=list(RUNS), range=list(RUN_COLORS.values())), legend=alt.Legend(orient="top", title=None))

    def _panel(metric, log, ref):
        d = _df.filter(pl.col("metric") == metric)
        ys = alt.Scale(type="log", domain=list(log))
        enc = dict(x=alt.X("set:N", sort=list(SET_LABELS.values()), title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("run:N", sort=list(RUNS)), color=_col)
        whisk = alt.Chart(d).mark_rule(strokeWidth=1.2, clip=True).encode(y=alt.Y("q10:Q", title=metric, scale=ys), y2="q90:Q", **enc)
        box = alt.Chart(d).mark_bar(width=8, opacity=0.55, clip=True).encode(y=alt.Y("q25:Q", scale=ys), y2="q75:Q", **enc)
        med = alt.Chart(d).mark_tick(thickness=2.5, size=12, color="#1f2a44", clip=True).encode(
            y=alt.Y("median:Q", scale=ys), x=enc["x"], xOffset=enc["xOffset"],
            tooltip=["run", "set", alt.Tooltip("q10:Q", format=".3f"), alt.Tooltip("median:Q", format=".3f"), alt.Tooltip("q90:Q", format=".3f")])
        layers = [whisk, box, med]
        if ref is not None:
            layers.insert(0, alt.Chart(pl.DataFrame({"y": ref})).mark_rule(color="#9aa0a6", strokeDash=[4, 3]).encode(y=alt.Y("y:Q", scale=ys)))
        return alt.layer(*layers).properties(width=560, height=230, title=metric)

    mo.vstack([
        mo.md(r"""
        ## 6. Per spectrum, not only the median

        Line: 10–90 % of the spectra of a set; bar: 25–75 %; dark tick: median. Dashed: the bars of the pass rule.
        On C2 (R 300–1000), 2b and D1 lie far above the top of the axes (median widths ×20 to ×100, section 5); only their whiskers show.
        """),
        alt.vconcat(alt.hconcat(_panel("width of r", (0.8, 5.0), [0.95, 1.05]), _panel("width of a", (0.8, 5.0), [0.95, 1.05])),
                    alt.hconcat(_panel("KL", (0.0005, 5.0), [0.05]), _panel("|mean error| of r (in exact sd)", (0.003, 5.0), None))),
    ])


@app.cell
def _(EVAL, GREY, RUNS, RUN_COLORS, alt, mo, np, pl):
    _rows = []
    _edges = np.exp(np.linspace(np.log(0.5), np.log(1000), 19))
    for _run in RUNS:
        _z = EVAL[_run]
        _lam_w = []
        _R = np.concatenate([_z["A__R_median"], _z["C_finer__R_median"]])
        _w = np.concatenate([_z["A__sd_ratio"][:, 0], _z["C_finer__sd_ratio"][:, 0]])
        # C2 is not binned by R (no R_median array for it): one point for the whole set, plotted at the geometric middle of R 300-1000
        for _a, _b in zip(_edges[:-1], _edges[1:]):
            _k = (_R >= _a) & (_R < _b)
            if _k.sum() >= 20:
                _q = np.quantile(_w[_k], [0.25, 0.5, 0.75])
                _rows.append({"run": _run, "R": float(np.sqrt(_a * _b)), "q25": _q[0], "median": _q[1], "q75": _q[2], "n": int(_k.sum())})
        _q = np.quantile(_z["C2_beyond__sd_ratio"][:, 0], [0.25, 0.5, 0.75])
        _rows.append({"run": _run, "R": float(np.sqrt(300 * 1000)), "q25": _q[0], "median": _q[1], "q75": _q[2], "n": int(_z["C2_beyond__sd_ratio"].shape[0])})
    _df = pl.DataFrame(_rows)
    _col = alt.Color("run:N", scale=alt.Scale(domain=list(RUNS), range=list(RUN_COLORS.values())), legend=alt.Legend(orient="top", title=None))
    _x = alt.X("R:Q", title="resolving power of the layout (median λ/Δλ of its bins)", scale=alt.Scale(type="log", domain=[0.5, 1000]))
    _ys = alt.Scale(type="log", domain=[0.9, 3.5])
    _band = alt.Chart(_df).mark_area(opacity=0.18, clip=True).encode(x=_x, y=alt.Y("q25:Q", title="width of r: network / exact", scale=_ys), y2="q75:Q", color=_col)
    _line = alt.Chart(_df).mark_line(strokeWidth=2, clip=True, point=alt.OverlayMarkDef(size=30)).encode(
        x=_x, y=alt.Y("median:Q", scale=_ys), color=_col, tooltip=["run", alt.Tooltip("R:Q", format=".1f"), alt.Tooltip("median:Q", format=".3f"), "n"])
    _train = alt.Chart(pl.DataFrame({"R": [100.0, 300.0], "t": ["end of training range of 2b, D1", "end of training range of the new run"]})).mark_rule(
        color=GREY, strokeDash=[5, 3]).encode(x="R:Q", tooltip=["t"])
    _ok = alt.Chart(pl.DataFrame({"y": [0.95], "y2": [1.05]})).mark_rect(color=GREY, opacity=0.15).encode(y=alt.Y("y:Q", scale=_ys), y2="y2:Q")
    _left = alt.layer(_ok, _band, _line, _train).properties(width=470, height=260, title="sets A, C (binned by R) and C2 (last point): error against bin size")

    _rows = []
    _medges = np.exp(np.linspace(np.log(0.5), np.log(2.0), 9))
    for _run in RUNS:
        for _k, _lab in [("B_fine", "B fine"), ("B_coarse", "B coarse")]:
            _m, _w = EVAL[_run][f"{_k}__exposure"], EVAL[_run][f"{_k}__sd_ratio"][:, 0]
            for _a, _b in zip(_medges[:-1], _medges[1:]):
                _sel = (_m >= _a) & (_m < _b)
                _rows.append({"run": _run, "layout": _lab, "m": float(np.sqrt(_a * _b)), "median": float(np.median(_w[_sel]))})
    _bdf = pl.DataFrame(_rows)
    _right = alt.layer(
        alt.Chart(pl.DataFrame({"y": [0.95], "y2": [1.05]})).mark_rect(color=GREY, opacity=0.15).encode(y="y:Q", y2="y2:Q"),
        alt.Chart(_bdf).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30)).encode(
            x=alt.X("m:Q", title="exposure factor m (σ ∝ m: right = noisier)", scale=alt.Scale(type="log", domain=[0.5, 2])),
            y=alt.Y("median:Q", title="width of r: network / exact", scale=alt.Scale(zero=False)), color=_col,
            strokeDash=alt.StrokeDash("layout:N", scale=alt.Scale(domain=["B fine", "B coarse"], range=[[1, 0], [5, 3]]), legend=None),
            tooltip=["run", "layout", alt.Tooltip("m:Q", format=".2f"), alt.Tooltip("median:Q", format=".3f")]),
    ).properties(width=400, height=260, title="set B: error against the noise level (solid = B fine, dashed = B coarse)")
    mo.vstack([
        mo.md(r"""
        ## 7. Where the error comes from

        Median (line) and middle half (band, left) of the width ratio of r, in bins of the x variable. Grey band: within ±5 %.
        Dashed: the end of the training ranges (R = 100 for 2b and D1, R = 300 for the new run).
        """),
        alt.hconcat(_left, _right).resolve_scale(color="shared"),
    ])


@app.cell
def _(R2B, RD1, RNEW, SET_LABELS, SUMM, mo, pl, show_table):
    _rows = []
    for _k, _lab in SET_LABELS.items():
        for _lev in ("68.3", "95.4"):
            _e = SUMM[R2B][_k]["exact_coverage"][_lev]
            _rows.append({"set": _lab, "region": f"{_lev} %", "exact posterior": f"{_e['frac']:.1%}",
                          **{_r.split(":")[0]: f"{SUMM[_r][_k]['coverage'][_lev]['frac']:.1%}" for _r in (R2B, RD1, RNEW)},
                          "± 1 standard error": f"{_e['se']:.1%}"})
    mo.vstack([
        mo.md(r"""
        ## 8. Calibration: how often is the true θ inside the region?

        Fraction of the test spectra whose true θ lies inside the central 68.3 % / 95.4 % region (joint 2-d region). The exact posterior is
        the reference: it differs from nominal only by chance.
        """),
        show_table(pl.DataFrame(_rows)),
    ])


@app.cell
def _(EVAL, R2B, RD1, RNEW, RUN_COLORS, SUMM, alt, mo, np, pl):
    _runs = [R2B, RD1, RNEW]
    _df = pl.concat([pl.DataFrame({"run": _r, "exact": EVAL[_r]["E__dlogdet_exact"] / 2, "network": EVAL[_r]["E__dlogdet_net"] / 2}) for _r in _runs])
    _lim = float(np.quantile(np.abs(_df["network"].to_numpy()), 0.995))
    _pts = alt.Chart(_df).mark_circle(size=10, opacity=0.4, clip=True).encode(
        x=alt.X("exact:Q", title="exact: change of ln(area of the ellipse)", scale=alt.Scale(domain=[-0.2, _lim])),
        y=alt.Y("network:Q", title="network: change of ln(area)", scale=alt.Scale(domain=[-_lim * 0.6, _lim])),
        color=alt.Color("run:N", scale=alt.Scale(domain=_runs, range=[RUN_COLORS[r] for r in _runs]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["run", alt.Tooltip("exact:Q", format=".3f"), alt.Tooltip("network:Q", format=".3f")])
    _diag = alt.Chart(pl.DataFrame({"x": [0.0, _lim], "y": [0.0, _lim]})).mark_line(color="#1f2a44", strokeDash=[4, 3], clip=True).encode(x="x:Q", y="y:Q")
    _zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="#9aa0a6").encode(y="y:Q")
    _txt = "; ".join(f"{_r.split(':')[0]}: {SUMM[_r]['E_merge']['frac_net_narrower']:.0%} narrower "
                     f"({SUMM[_r]['E_merge']['frac_net_narrower_by_more_than_5pct_area']:.0%} by more than 5 % in area)" for _r in _runs)
    _md = {_r: float(np.median(np.abs(EVAL[_r]["E__dlogdet_net"] - EVAL[_r]["E__dlogdet_exact"]) / 2)) for _r in _runs}
    mo.vstack([
        mo.md(rf"""
        ## 9. Consistency check: merging bins must never help

        Each spectrum of set A with neighbouring pairs of bins merged (width-weighted average, errors propagated). Merging throws information
        away, so the ellipse must get larger: the exact one always does. Points below the grey line: the network's ellipse got smaller.
        {_txt}. Median |network − exact| change of ln(area): {", ".join(f"{_r.split(':')[0]} {_md[_r]:.3f}" for _r in _runs)}.
        """),
        alt.layer(_zero, _diag, _pts).properties(width=440, height=300),
    ])


@app.cell
def _(
    INK,
    RD1,
    RNEW,
    RUN_COLORS,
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
    EX_RUNS = [RD1, RNEW]

    def example_panel(spec, label):
        """Spectrum (left) and posteriors (right): exact, D1, new (68 % and 95 % regions, means, true theta)."""
        rows, kls = [], []
        for who, m, c in [("exact", spec["exact_mean"], spec["exact_cov"])] + [(run, *network_posterior(run, spec)) for run in EX_RUNS]:
            if who != "exact":
                kls.append(f"{who.split(':')[0]} {float(kl_gauss(spec['exact_mean'][None], spec['exact_cov'][None], m[None], c[None])[0]):.3f}")
            for ns in (1, 2):
                x, y = ellipse(m, c, ns)
                rows += [{"who": who, "curve": f"{who} {(68, 95)[ns - 1]} %", "r": u, "a": v, "o": i} for i, (u, v) in enumerate(zip(x, y))]
        n = spec["lo"].size
        R = float(np.median(0.5 * (spec["lo"] + spec["hi"]) / (spec["hi"] - spec["lo"])))
        sp = spectrum_chart(curve_df(spec["theta"]), bins_df(spec, "measured bins"), f"{label}: {n} bins, R ≈ {R:.0f}, m = {spec['exposure']:.2f}")
        el = ellipse_chart(rows, ["exact", *EX_RUNS], [INK, *(RUN_COLORS[r] for r in EX_RUNS)], [[1, 0], [6, 3], [6, 3]], "KL: " + ", ".join(kls),
                           truth=spec["theta"])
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
        ## 10. Examples from the test sets

        Left: what the network sees (bins with ±1σ; grey: the true spectrum, which it does not see). Right: 68 % and 95 % regions and means
        (dots) of the exact posterior (dark), of D1 (aqua, dashed) and of the new run (orange, dashed); ✚ = true θ; KL of each in the title.

        **Typical: the first four spectra of set A** (random layouts, not picked):
        """),
        example_grid(_typ, [f"A #{s['index']}" for s in _typ]),
    ])


@app.cell
def _(example_grid, mo, test_spectra):
    _B = test_spectra("B_fine", [0, 1]) + test_spectra("B_coarse", [0, 1])
    mo.vstack([
        mo.md("**The two fixed layouts of Fig. 1 (set B), first two spectra each:**"),
        example_grid(_B, ["B fine #0", "B fine #1", "B coarse #0", "B coarse #1"]),
    ])


@app.cell
def _(EVAL, RNEW, example_grid, mo, np, test_spectra):
    _worst = [int(i) for i in np.argsort(EVAL[RNEW]["A__kl"])[::-1][:4]]
    _bad = test_spectra("A", _worst)
    mo.vstack([
        mo.md("**The four worst spectra of set A for the new run** (largest KL out of 2000):"),
        example_grid(_bad, [f"A #{s['index']} (worst)" for s in _bad]),
    ])


@app.cell
def _(example_grid, mo, test_spectra):
    _C = test_spectra("C", [0, 1]) + test_spectra("C2", [0, 1])
    mo.vstack([
        mo.md("**Finer bins: set C (R 150–300, inside the new training range) and set C2 (R 300–1000, beyond it), first two spectra each:**"),
        example_grid(_C, ["C #0", "C #1", "C2 #0", "C2 #1"]),
    ])


@app.cell
def _(BLUE, GREY, INK, MAGENTA, ORANGE, alt, json, mo, np, pl, show_table):
    import jax.numpy as _jnp
    from source_jax.binning.train0a import TrainConfig as _TrainConfig
    from source_jax.binning.train0a import make_schedule as _make_schedule

    # restart test (runs/2026_12_08_stage0a_restarts) against the plain cosine at the same settings (runs/2026_12_08_stage0a_lr, 2e-3 + clip)
    _sched_runs = {
        "cosine, seed 0": "runs/2026_12_08_stage0a_lr/out_lr2e-3_clip",
        "cosine, seed 1": "runs/2026_12_08_stage0a_lr/out_lr2e-3_clip_seed1",
        "2 restarts, peaks × 0.5": "runs/2026_12_08_stage0a_restarts/out_r2_g0.5",
        "4 restarts, peaks × 0.5": "runs/2026_12_08_stage0a_restarts/out_r4_g0.5",
        "4 restarts, peaks × 0.7": "runs/2026_12_08_stage0a_restarts/out_r4_g0.7",
    }
    _sched_colors = [INK, INK, BLUE, ORANGE, MAGENTA]
    _hist, _lr, _ends, _final = [], [], [], []
    for _name, _p in _sched_runs.items():
        _cfg = _TrainConfig(**json.loads(open(f"{_p}/meta.json").read())["train_config"])
        # cycle boundaries as in make_schedule (the cosine has a single cycle)
        _n = _cfg.restarts + 1
        _cycle_ends = {round(_k * _cfg.steps / _n) for _k in range(1, _n + 1)}
        _run_hist = [json.loads(_l) for _l in open(f"{_p}/history.jsonl").read().splitlines()]
        for _r in _run_hist:
            _row = {"run": _name, "step": _r["step"], "val KL": _r["kl_median_ensemble"]}
            _hist.append(_row)
            if _cfg.restarts and _r["step"] in _cycle_ends:
                _ends.append(_row)
        _steps = np.arange(0, _cfg.steps + 1, 250)
        _vals = np.asarray(_make_schedule(_cfg)(_jnp.asarray(_steps)))
        _lr += [{"run": _name, "step": int(_s), "lr": float(_v)} for _s, _v in zip(_steps, _vals)]
        _s = json.loads(open(f"{_p}/eval/summary.json").read())
        _final.append({"run": _name, "A: median KL": round(_s["A"]["kl_median"], 4),
                       "validation KL at 90k": round(_run_hist[-1]["kl_median_ensemble"], 4),
                       "B coarse": round(_s["B_coarse"]["kl_median"], 3), "C: R 150–300": round(_s["C_finer"]["kl_median"], 2),
                       "D: one bin": round(_s["D_one_bin"]["kl_median"], 4)})
    _col = alt.Color("run:N", scale=alt.Scale(domain=list(_sched_runs), range=_sched_colors), legend=alt.Legend(orient="top", title=None, columns=5))
    _dash = alt.StrokeDash("run:N", scale=alt.Scale(domain=list(_sched_runs), range=[[1, 0], [4, 3], [1, 0], [1, 0], [1, 0]]), legend=None)
    _x = alt.X("step:Q", title="training step", scale=alt.Scale(domain=[0, 90000]), axis=alt.Axis(format="~s"))
    _yscale = alt.Scale(type="log", domain=[0.015, 2])  # the same explicit scale in every layer, else the domain is ignored
    _band = alt.Chart(pl.DataFrame({"y": [0.023], "y2": [0.028]})).mark_rect(color=GREY, opacity=0.18).encode(
        y=alt.Y("y:Q", scale=_yscale), y2="y2:Q")
    _kl_lines = alt.Chart(pl.DataFrame(_hist)).mark_line(strokeWidth=2, clip=True).encode(
        x=_x, y=alt.Y("val KL:Q", title="validation: median KL to the exact posterior", scale=_yscale),
        color=_col, strokeDash=_dash, tooltip=["run", "step", alt.Tooltip("val KL:Q", format=".4f")])
    _kl_pts = alt.Chart(pl.DataFrame(_ends)).mark_point(filled=True, size=55, clip=True).encode(
        x=_x, y=alt.Y("val KL:Q", scale=_yscale), color=_col, tooltip=["run", "step", alt.Tooltip("val KL:Q", format=".4f")])
    _kl_chart = (_band + _kl_lines + _kl_pts).properties(
        width=760, height=320, title="validation KL (log scale); dots = end of a cycle; grey band = the 'no gain' zone of the reading rule (rule on A)")
    _lr_chart = alt.Chart(pl.DataFrame(_lr)).mark_line(strokeWidth=2).encode(
        x=_x, y=alt.Y("lr:Q", title="learning rate", scale=alt.Scale(type="log", domain=[1e-5, 3e-3])), color=_col, strokeDash=_dash,
        tooltip=["run", "step", alt.Tooltip("lr:Q", format=".2e")]).properties(width=760, height=160, title="learning-rate schedule (log scale)")
    mo.vstack([
        mo.md(r"""
        ## 11. Learning-rate schedule: does a cosine with warm restarts help?

        Two follow-up tests at the 2b settings (R ≤ 100, 90k steps, batch 128). **The peak learning rate is not why 0a learns slowly:** peaks
        of 1e-3, 2e-3 and 3e-3 end equal on A (median KL 0.025–0.027), lower peaks are worse, 5e-3 diverges; 2e-3 with gradient clipping
        at 100 halves the error on the coarse fixed layout and is the base of steps 1–2.

        **Restarts** (Marco's request): the 90k steps are split into equal cycles, each a cosine from its peak down to 1e-5, the peaks
        decaying by a factor g per restart (2e-3 first). The rule, fixed before the run, on test set A at 90k: below 0.023 the restarts help,
        0.023–0.028 no gain, above 0.028 worse.

        **Result: worse at the end, better at every point before.** At the end of each cycle the model is 2–6× closer to the exact posterior
        than the cosine at the same step (which is still at a high learning rate there), so a restart schedule gives a usable model at any
        time. At 90k all three are above 0.028 on A (two restarts only just), and worse on B coarse, C and D too: the total time at a low
        learning rate matters more than the number of low-learning-rate phases. One seed each. **Marco's decision: plain cosine for steps 1–2.**
        """),
        _kl_chart,
        _lr_chart,
        mo.md("**At 90k steps** (median KL to the exact posterior per test set; validation = the same 512 spectra in every run):"),
        show_table(pl.DataFrame(_final)),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ## 12. Summary and next steps

    **Result.** The Stage 0a model trained for 1M steps (128 M spectra, 3.8 h on the GPU) on bins up to R = 300 returns the exact posterior
    to within 1–2 % in width and a median KL ≤ 0.02 on every test set inside its training range, and degrades gracefully up to about
    1.4× its largest training spectrum (1200 bins). By the 0a rule it formally does not pass, by one criterion on the now diagnostic-only
    set B fine (width of r +6.1 %, bar 5 %).

    **What this says about the slice question (why 0a learns slowly).** Longer training does work, but slowly: median KL on A 0.027 →
    0.014 → 0.009 for 90k → 270k → 1M steps (the last also had to cover R up to 300). The remaining B fine error of r has the same
    shape as in D1, only smaller: an offset of +5–8 % at every noise level, in all five members, while a on the same layout is right.
    A bias tied to one layout is the kind of thing a better token (step 1, the oracle bin average) could remove, or not.

    **Open: the loss spikes.** From step 130k to the end, in 47 of 100 windows of 10k steps, one or more members met a batch with an
    enormous loss (gradient norms up to 1e18), less often towards the end. Clipping kept training stable and the test sets show no trace of
    it, but before larger or longer runs we should find out which spectra cause them (a near-singular predicted covariance is the likely
    cause).

    **Learning rate (section 11).** Neither the peak learning rate nor a schedule with warm restarts makes 0a learn faster at a fixed
    budget; steps 1–2 use a plain cosine from 2e-3 with gradient clipping at 100.

    **Next (with Marco's OK):** steps 1–2 of the slice (oracle bin average, batch 512), with their reading rules fixed first. Decide whether
    they run at R ≤ 100 (as planned, comparable with 2b) or at R ≤ 300 (comparable with this run; batch 512 needs memory work there), and
    which R range the network should finally cover (step 4).
    """)


if __name__ == "__main__":
    app.run()
