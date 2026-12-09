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
    # steps 1-2 of slice 009 against their baseline: label -> (arm, seed, output directory)
    S12 = Path("runs/2026_12_08_stage0a_steps12")
    LR = Path("runs/2026_12_08_stage0a_lr")
    RUNS = {
        "base, seed 0": ("base", 0, LR / "out_lr2e-3_clip"),
        "base, seed 1": ("base", 1, LR / "out_lr2e-3_clip_seed1"),
        "O1 oracle, seed 0": ("O1 oracle bin average", 0, S12 / "out_o1_s0"),
        "O1 oracle, seed 1": ("O1 oracle bin average", 1, S12 / "out_o1_s1"),
        "O2 batch 512, seed 0": ("O2 batch 512", 0, S12 / "out_o2_s0"),
        "O2 batch 512, seed 1": ("O2 batch 512", 1, S12 / "out_o2_s1"),
    }
    D1 = Path("runs/2026_12_03_stage0a/out_diag_270k")
    # step 3' phase 1 (2026-12-09): layout pool (P) and pool + precision features (F), O2 settings; O2 (fresh layouts) for reference
    POOL = Path("runs/2026_12_09_stage0a_pool")
    RUNS3 = {
        "O2 fresh layouts, seed 0": ("O2: fresh layouts (host)", 0, S12 / "out_o2_s0"),
        "O2 fresh layouts, seed 1": ("O2: fresh layouts (host)", 1, S12 / "out_o2_s1"),
        "P pool, seed 0": ("P: layout pool (device)", 0, POOL / "out_p_s0"),
        "P pool, seed 1": ("P: layout pool (device)", 1, POOL / "out_p_s1"),
        "F pool + precision, seed 0": ("F: pool + precision features", 0, POOL / "out_f_s0"),
        "F pool + precision, seed 1": ("F: pool + precision features", 1, POOL / "out_f_s1"),
    }
    # reference palette (validated categorical slots); grey = context
    INK, GREY = "#1f2a44", "#9aa0a6"
    BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
    MAGENTA_L = "#c2185b"  # the long runs: a darker shade of the F colour
    ARM_COLORS = {"base": INK, "O1 oracle bin average": BLUE, "O2 batch 512": ORANGE, "D1: base for 270k steps (1e-3)": AQUA}
    ARM3_COLORS = {"base (batch 128, fresh layouts)": INK, "O2: fresh layouts (host)": ORANGE, "P: layout pool (device)": YELLOW,
                   "F: pool + precision features": MAGENTA}
    # reading rule (docs/slices/009-stage0a-followup.md, fixed before the runs): median KL on A at 90k, both seeds
    MAIN, NOT = 0.014, 0.022
    # step 3' rules (fixed before the runs): P vs O2 (pool equivalent if both <= 0.0135), F / mean(P) (<= 0.8, 0.9, 1.1 bands)
    POOL_OK, POOL_BAD = 0.0135, 0.0150
    return (
        ARM3_COLORS,
        ARM_COLORS,
        D1,
        GREY,
        MAGENTA_L,
        MAIN,
        NOT,
        POOL_BAD,
        POOL_OK,
        RUNS,
        RUNS3,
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
    # Slice 009, steps 1–2 and 3': why does Stage 0a learn slowly, and what helps?

    The Stage 0a model (Deep Sets on bins of a toy spectrum with an exact Gaussian posterior) reaches a median KL of 0.025 to the exact
    posterior after 90k steps, 0.014 after 270k and 0.009 after 1M. The peak learning rate is not the brake, and warm restarts do not help
    (notebook `slice_009_stage0a_long.py`, section 11). Two diagnostics, each with two seeds, at the settings of that baseline
    (R ≤ 100, 90k steps, plain cosine from 2e-3, gradient clipping at 100):

    - **O1, oracle bin average.** Each bin's token also gets the exact average of the toy template over the bin, f̄ᵢ, as a 25th feature.
      With it the posterior is a simple function of per-bin sums (Σ wᵢ, Σ wᵢ f̄ᵢ, Σ wᵢ f̄ᵢ², Σ wᵢ yᵢ, Σ wᵢ f̄ᵢ yᵢ with wᵢ = 1/σᵢ²), so if
      learning f̄ from the bin position and width is the slow part, O1 learns much faster.
    - **O2, batch 512.** Four times the spectra per step (4 micro-batches of 128, gradients averaged: the same update as one batch of 512),
      same steps and learning rate. If the gradient noise, i.e. the number of spectra seen, is the slow part, O2 learns faster.

    **Reading rule** (fixed before the runs), on the median KL on test set A at 90k, both seeds: ≤ 0.014 (as good as D1 with a third of
    the steps) → that factor is the main brake; 0.014–0.022 → part of it; ≥ 0.022 → not the brake (the baseline and its spread:
    0.0245–0.0270); seeds on both sides of a threshold → unclear. Secondary for O1: the width of r on the fine fixed layout B, which is
    +10.5 to +11 % too wide in every baseline run; ≤ 5 % → that bias comes from the bin physics.

    Sections 1–4: steps 1–2 (2026-12-08). Sections 5–6: step 3' (2026-12-09), cheaper spectra and precision features, then a long run
    with both: **Stage 0a at R ≤ 100 passes** (section 6).
    """)


@app.cell
def _(D1, RUNS, json, np):
    def load_run(d):
        hist = [json.loads(l) for l in (d / "history.jsonl").read_text().splitlines()]
        summ = json.loads((d / "eval/summary.json").read_text())
        arr = dict(np.load(d / "eval/arrays.npz"))
        meta = json.loads((d / "meta.json").read_text())
        return dict(hist=hist, summ=summ, arr=arr, meta=meta)

    DATA = {name: load_run(d) for name, (_, _, d) in RUNS.items()}
    D1_DATA = load_run(D1)
    return D1_DATA, DATA, load_run


@app.cell
def _(ARM_COLORS, D1_DATA, DATA, GREY, MAIN, NOT, RUNS, alt, mo, pl):
    _rows = []
    for _name, (_arm, _seed, _) in RUNS.items():
        _batch = DATA[_name]["meta"]["train_config"]["batch_size"] * DATA[_name]["meta"]["train_config"].get("grad_accum", 1)
        for _r in DATA[_name]["hist"]:
            _rows.append({"run": _name, "arm": _arm, "seed": str(_seed), "step": _r["step"], "spectra seen (millions)": _r["step"] * _batch / 1e6,
                          "validation KL": _r["kl_median_ensemble"]})
    for _r in D1_DATA["hist"]:
        _rows.append({"run": "D1, seed 0", "arm": "D1: base for 270k steps (1e-3)", "seed": "0", "step": _r["step"],
                      "spectra seen (millions)": _r["step"] * 128 / 1e6, "validation KL": _r["kl_median_ensemble"]})
    _df = pl.DataFrame(_rows)
    _col = alt.Color("arm:N", scale=alt.Scale(domain=list(ARM_COLORS), range=list(ARM_COLORS.values())), legend=alt.Legend(orient="top", title=None))
    _dash = alt.StrokeDash("seed:N", scale=alt.Scale(domain=["0", "1"], range=[[1, 0], [4, 3]]), legend=None)
    _y = alt.Y("validation KL:Q", title="validation: median KL to the exact posterior", scale=alt.Scale(type="log", domain=[0.005, 3]))
    _tt = ["run", "step", alt.Tooltip("spectra seen (millions):Q", format=".1f"), alt.Tooltip("validation KL:Q", format=".4f")]
    _band = alt.Chart(pl.DataFrame({"lo": [MAIN], "hi": [NOT]})).mark_rect(color=GREY, opacity=0.15).encode(
        y=alt.Y("lo:Q", scale=alt.Scale(type="log", domain=[0.005, 3])), y2="hi:Q")
    _by_step = (_band + alt.Chart(_df).mark_line(strokeWidth=2, clip=True).encode(
        x=alt.X("step:Q", title="training step", scale=alt.Scale(domain=[0, 270000]), axis=alt.Axis(format="~s")),
        y=_y, color=_col, strokeDash=_dash, detail="run:N", tooltip=_tt)).properties(
        width=470, height=300, title="against the training step (solid = seed 0, dashed = seed 1)")
    _by_spectra = (_band + alt.Chart(_df).mark_line(strokeWidth=2, clip=True).encode(
        x=alt.X("spectra seen (millions):Q", scale=alt.Scale(type="log")), y=_y, color=_col, strokeDash=_dash, detail="run:N", tooltip=_tt)).properties(
        width=470, height=300, title="against the number of training spectra (log)")
    mo.vstack([
        mo.md(r"""
        ## 1. Training curves

        Validation KL (median over 512 validation spectra; the same set in every run of a seed, another one for seed 1) during training. D1 (the base model at peak 1e-3 for
        270k steps, one seed) for scale. Grey band: the "part of the brake" zone of the rule (0.014–0.022; the rule is applied on test set A,
        not on these curves). O2 sees 4 × 128 spectra per step, so in the right panel its curves are shifted to the right.
        """),
        alt.hconcat(_by_step, _by_spectra),
    ])


@app.cell
def _(DATA, MAIN, NOT, RUNS, mo, np, pl, show_table):
    def rule_metrics(d):
        a, s = d["arr"], d["summ"]
        sf = np.median(a["B_fine__sd_ratio"], 0) - 1
        sc = np.median(a["B_coarse__sd_ratio"], 0) - 1
        share = (np.abs(a["A__sd_ratio"] - 1) > 0.1).mean(0)
        return {"A: median KL": s["A"]["kl_median"], "validation KL": d["hist"][-1]["kl_median_ensemble"],
                "B fine: σ_r error (%)": 100 * sf[0], "B coarse: σ_r error (%)": 100 * sc[0],
                "A: share with σ_r off > 10 % (%)": 100 * share[0], "B fine KL": s["B_fine"]["kl_median"], "B coarse KL": s["B_coarse"]["kl_median"],
                "C: R 150–300 KL": s["C_finer"]["kl_median"], "D: one bin KL": s["D_one_bin"]["kl_median"],
                "coverage 68 / 95 % on A": f"{s['A']['coverage']['68.3']['frac']:.3f} / {s['A']['coverage']['95.4']['frac']:.3f}",
                "time (min)": d["meta"]["train_time_s"] / 60}

    METRICS = {name: rule_metrics(DATA[name]) for name in RUNS}

    def zone(v):
        return "main" if v <= MAIN else ("not" if v >= NOT else "part")

    VERDICT = {}
    for _arm in ("O1 oracle bin average", "O2 batch 512"):
        _vals = [METRICS[n]["A: median KL"] for n, (a, _, _) in RUNS.items() if a == _arm]
        _z = {zone(v) for v in _vals}
        VERDICT[_arm] = ({"main": "the main brake", "part": "part of the brake", "not": "not the brake"}[_z.pop()]
                         if len(_z) == 1 else "unclear (seeds on both sides of a threshold)")
    # KL values with 4 decimals, percentages and minutes with 1
    _rows = [{"run": n, **{k: (round(v, 1) if ("%" in k or "min" in k) else round(v, 4)) if isinstance(v, float) else v
                           for k, v in m.items()}} for n, m in METRICS.items()]
    mo.vstack([
        mo.md(rf"""
        ## 2. Results against the rule

        **O1 (bin physics): {VERDICT["O1 oracle bin average"]}. O2 (number of spectra): {VERDICT["O2 batch 512"]}.**
        (Median KL on test set A at 90k, both seeds: ≤ {MAIN} main brake, {MAIN}–{NOT} part, ≥ {NOT} not the brake.)

        σ_r error = median over the 1000 spectra of the fixed layout of (network sd of r / exact sd of r) − 1. Coverage: the share of
        spectra whose true θ lies inside the network's 68 % / 95 % region (2000 spectra; standard error ≈ 0.010 / 0.005).
        Time: training on the shared GPU, four runs in parallel.
        """),
        show_table(pl.DataFrame(_rows)),
    ])
    return (rule_metrics,)


@app.cell
def _(ARM_COLORS, DATA, GREY, MAIN, NOT, RUNS, alt, mo, np, pl):
    _rows = []
    for _name, (_arm, _seed, _) in RUNS.items():
        _kl = np.sort(DATA[_name]["arr"]["A__kl"])
        _q = np.linspace(0, 1, _kl.size, endpoint=False) + 0.5 / _kl.size
        _idx = np.unique(np.round(np.geomspace(1, _kl.size, 300)).astype(int) - 1)
        _rows += [{"run": _name, "arm": _arm, "seed": str(_seed), "KL": float(_kl[i]), "share of spectra": float(_q[i])} for i in _idx]
    _df = pl.DataFrame(_rows)
    _dom = [a for a in ARM_COLORS if a in set(_df["arm"])]
    _col = alt.Color("arm:N", scale=alt.Scale(domain=_dom, range=[ARM_COLORS[a] for a in _dom]), legend=alt.Legend(orient="top", title=None))
    _dash = alt.StrokeDash("seed:N", scale=alt.Scale(domain=["0", "1"], range=[[1, 0], [4, 3]]), legend=None)
    _rules = alt.Chart(pl.DataFrame({"x": [MAIN, NOT]})).mark_rule(color=GREY, strokeDash=[4, 3]).encode(x=alt.X("x:Q", scale=alt.Scale(type="log", domain=[1e-4, 3])))
    _ecdf = (_rules + alt.Chart(_df).mark_line(strokeWidth=2, clip=True).encode(
        x=alt.X("KL:Q", title="KL(exact ‖ network) per spectrum", scale=alt.Scale(type="log", domain=[1e-4, 3])),
        y=alt.Y("share of spectra:Q", title="share of the 2000 spectra of A with a smaller KL"), color=_col, strokeDash=_dash, detail="run:N",
        tooltip=["run", alt.Tooltip("KL:Q", format=".4f"), alt.Tooltip("share of spectra:Q", format=".2f")])).properties(
        width=520, height=300, title="test set A: KL per spectrum (solid = seed 0, dashed = seed 1; grey: 0.014 and 0.022)")
    _srows = []
    for _name, (_arm, _seed, _) in RUNS.items():
        for _set, _lab in (("B_fine", "B fine"), ("B_coarse", "B coarse")):
            _sr = DATA[_name]["arr"][f"{_set}__sd_ratio"][:, 0]
            _srows.append({"run": _name, "arm": _arm, "layout": _lab, "median": float(np.median(_sr)),
                           "q25": float(np.quantile(_sr, 0.25)), "q75": float(np.quantile(_sr, 0.75))})
    _sd = pl.DataFrame(_srows)
    _xs = alt.Scale(domain=[0.9, 1.25])

    def _panel(layout):
        _d = _sd.filter(pl.col("layout") == layout)
        _ref = alt.Chart(pl.DataFrame({"x": [1.0, 1.05]})).mark_rule(color=GREY, strokeDash=[4, 3]).encode(x=alt.X("x:Q", scale=_xs))
        _bars = alt.Chart(_d).mark_rule(strokeWidth=2).encode(x=alt.X("q25:Q", scale=_xs), x2="q75:Q",
                                                              y=alt.Y("run:N", title=None, sort=list(RUNS)), color=_col)
        _pts = alt.Chart(_d).mark_point(filled=True, size=60).encode(
            x=alt.X("median:Q", title="network sd of r / exact sd of r (median, bar = 25–75 %)", scale=_xs),
            y=alt.Y("run:N", sort=list(RUNS)), color=_col, tooltip=["run", "layout", alt.Tooltip("median:Q", format=".3f")])
        return (_ref + _bars + _pts).properties(width=320, height=170, title=f"{layout} layout")

    _width = alt.hconcat(_panel("B fine"), _panel("B coarse"))
    mo.vstack([
        mo.md(r"""
        ## 3. Per spectrum, and the width bias on the fixed layouts

        Left: the whole distribution of the KL on test set A, not only its median (a curve further left is better). Right: how much too wide
        the network's posterior of r is on the two fixed layouts of plan Fig. 1 (grey: exact, and the 5 % bar of the 0a rule).
        """),
        _ecdf,
        _width,
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Summary

    **O2: the number of spectra is the main brake.** With 4 × 128 spectra per step, both seeds reach a median KL of 0.0118 on A at 90k
    steps (base 0.025), slightly better than D1, which ran 3× the steps (0.0137 at 270k). What counts is how many spectra the model has seen,
    not how many steps it took: O2 saw 46 M spectra in 90k steps, D1 35 M in 270k, and the two end close together. The calibration on A
    stays right (coverage 0.69 / 0.96), and the share of spectra whose width of r is off by more than 10 % falls from 14–16 % to 3–4 %.

    **But a larger batch is not cheaper.** Each spectrum costs the same on the host (drawing the layout, 3.5 ms per batch of 128, and
    simulating it, 0.9 ms) and on the GPU (2.7 ms per micro-batch; a real batch of 512 did not fit next to another job). O2 took 70 min,
    D1 62 min, the base 17 min: O2 and D1 took about the same time and end about equal, so far accuracy costs time in proportion to
    the spectra seen (D1 ran on another day, under another load).

    **O1: the bin physics is part of the brake.** With the exact bin average as an input, both seeds reach 0.015 on A (base 0.025), and
    the coarse fixed layout is almost exact (width of r +1 to +2.5 %, base +7 to +8 %). The width bias on the fine layout shrinks from
    +11 % to +7 %, between the 5 % and 8 % marks of the rule, so it does not say where that bias comes from. O1 also generalizes better to
    bins finer than in training (set C, R 150–300: 0.21 against 0.5–0.56) and costs 20 % more time (the bin average is computed in the
    model). For real spectra there is no exact bin average, but it shows that features closer to the bin physics speed up learning.

    **Next (Marco to decide; step 3 of the plan assumed a pooling or optimization brake, which these results do not point to):**
    make each spectrum cheaper (prepare the next batch on the host while the GPU trains, reuse a pool of layouts with fresh θ and noise,
    a real batch of 512 when the GPU is free) and then train on many more spectra; and/or test physics-like token features that a real
    spectrum has. One seed of D1, two of each arm; D1 had peak 1e-3, the others 2e-3.
    """)


@app.cell
def _(
    DATA,
    POOL_BAD,
    POOL_OK,
    RUNS3,
    load_run,
    mo,
    np,
    pl,
    rule_metrics,
    show_table,
):
    DATA3 = {name: load_run(d) for name, (_, _, d) in RUNS3.items()}
    METRICS3 = {name: rule_metrics(DATA3[name]) for name in RUNS3}
    _a = {name: METRICS3[name]["A: median KL"] for name in RUNS3}
    _p = [v for n, v in _a.items() if n.startswith("P ")]
    _f = [v for n, v in _a.items() if n.startswith("F ")]
    _pbar = float(np.mean(_p))

    def _pool_zone(v):
        return "ok" if v <= POOL_OK else ("bad" if v >= POOL_BAD else "between")

    _pz = {_pool_zone(v) for v in _p}
    P_VERDICT = ({"ok": "equivalent to fresh layouts", "bad": "reusing layouts costs accuracy", "between": "unclear"}[_pz.pop()]
                 if len(_pz) == 1 else "unclear (seeds on both sides of a threshold)")

    def _feat_zone(r):
        return "help clearly" if r <= 0.8 else ("small gain" if r <= 0.9 else ("no effect" if r < 1.1 else "they hurt"))

    _fz = {_feat_zone(v / _pbar) for v in _f}
    F_VERDICT = _fz.pop() if len(_fz) == 1 else "unclear (seeds in different bands)"
    _ratios = " / ".join(f"{v / _pbar:.2f}" for v in _f)
    # the base of steps 1-2 for scale (batch 128, fresh layouts, 90k steps)
    _base = {f"base (batch 128), seed {k}": rule_metrics(DATA[f"base, seed {k}"]) for k in (0, 1)}
    _rows = [{"run": n, **{k: (round(v, 1) if ("%" in k or "min" in k) else round(v, 4)) if isinstance(v, float) else v
                           for k, v in m.items()}} for n, m in (_base | METRICS3).items()]
    mo.vstack([
        mo.md(rf"""
        ## 5. Step 3', phase 1: cheaper spectra and precision features

        Steps 1–2 showed that the number of spectra seen is what counts, but each spectrum cost 4.4 ms of host time per 128 (drawing the
        layout and simulating it), more than the training step on the GPU. Marco asked for both remedies:

        - **(a) a layout pool on the GPU.** One million layouts are drawn once from the same random-layout distribution and kept on the GPU
          with their exact bin averages. Each batch takes random layouts from the pool and draws **fresh** θ, exposure and noise on the GPU,
          so only the layouts repeat (each about 46 times in 90k steps). One run alone: about 7.5 ms per step of 512 spectra, against
          11 ms per step of 128 with fresh layouts, i.e. about 5.5 times the spectra per second (less with several runs on the GPU, below).
        - **(b) precision features.** Two more inputs per bin that every real spectrum has: the inverse-variance weight w = (σ_ref / σ)² and
          w · (y − 1.5) / 0.5. The exact posterior is built from sums of w, w f̄, w f̄², w y, w f̄ y over the bins, so with w and w·y given,
          the network no longer has to learn exp(−2 log σ) and its products.

        All at the O2 settings (90k steps of 512 spectra), two seeds. Validation and test spectra still use fresh layouts, so overfitting
        to the pool would show. **Rules** (fixed before the runs): P against O2 (0.0118): both ≤ {POOL_OK} → the pool is equivalent;
        F against the mean of P: ≤ 0.8 → the features help clearly, 0.8–0.9 → small gain, 0.9–1.1 → no effect.

        **P (pool): {P_VERDICT}** (A {" / ".join(f"{v:.4f}" for v in _p)}). **F (precision features): {F_VERDICT}**
        (A {" / ".join(f"{v:.4f}" for v in _f)}, i.e. {_ratios} of the P mean {_pbar:.4f}).
        Time: four runs in parallel on the shared GPU (O2 shared the GPU with the two O1 runs).

        Against the old pass rule of Stage 0a (slice 007: KL, widths within 5 % and correlation on A and both fixed layouts, coverage
        on A), F seed 0 is the first run that meets every criterion; F seed 1 misses only the fine layout (5.1 % against 5 %).
        Every earlier run fails on the fine layout, the 1M-step run included (6.1 %). Passing: {", ".join(n for n in RUNS3 if DATA3[n]["summ"]["decision"]["passed"]) or "none"}.
        """),
        show_table(pl.DataFrame(_rows)),
    ])
    return (DATA3,)


@app.cell
def _(ARM3_COLORS, DATA, DATA3, RUNS3, alt, mo, pl):
    _rows = []
    _sets = [(f"base (batch 128), seed {k}", "base (batch 128, fresh layouts)", str(k), DATA[f"base, seed {k}"]) for k in (0, 1)]
    _sets += [(n, arm, str(seed), DATA3[n]) for n, (arm, seed, _) in RUNS3.items()]
    for _name, _arm, _seed, _d in _sets:
        _tc = _d["meta"]["train_config"]
        _batch = _tc["batch_size"] * _tc.get("grad_accum", 1)
        _scale = _d["meta"]["train_time_s"] / _d["hist"][-1]["time_s"]  # history time without the final save; close to 1
        for _r in _d["hist"]:
            _rows.append({"run": _name, "arm": _arm, "seed": _seed, "spectra seen (millions)": _r["step"] * _batch / 1e6,
                          "minutes": _r["time_s"] * _scale / 60, "validation KL": _r["kl_median_ensemble"]})
    _df = pl.DataFrame(_rows)
    _col = alt.Color("arm:N", scale=alt.Scale(domain=list(ARM3_COLORS), range=list(ARM3_COLORS.values())),
                     legend=alt.Legend(orient="top", title=None, columns=2))
    _dash = alt.StrokeDash("seed:N", scale=alt.Scale(domain=["0", "1"], range=[[1, 0], [4, 3]]), legend=None)
    _y = alt.Y("validation KL:Q", title="validation: median KL to the exact posterior", scale=alt.Scale(type="log", domain=[0.007, 3]))
    _tt = ["run", alt.Tooltip("spectra seen (millions):Q", format=".1f"), alt.Tooltip("minutes:Q", format=".0f"),
           alt.Tooltip("validation KL:Q", format=".4f")]
    _a = alt.Chart(_df).mark_line(strokeWidth=2, clip=True).encode(
        x=alt.X("spectra seen (millions):Q", scale=alt.Scale(type="log", domain=[0.5, 50])), y=_y, color=_col, strokeDash=_dash,
        detail="run:N", tooltip=_tt).properties(width=430, height=300, title="against the spectra seen")
    _b = alt.Chart(_df).mark_line(strokeWidth=2, clip=True).encode(
        x=alt.X("minutes:Q", title="training time (minutes, four runs in parallel on the shared GPU)", scale=alt.Scale(domain=[0, 75])),
        y=_y, color=_col, strokeDash=_dash, detail="run:N", tooltip=_tt).properties(width=430, height=300, title="against the training time")
    mo.vstack([
        mo.md(r"""
        ### Training curves

        Left: at equal spectra the pool (yellow) follows the fresh layouts (orange) closely; the precision features (pink) overlap with
        both during the run and end a bit lower. The base (batch 128) drops earlier only because its cosine ends at 11.5 M spectra, so
        compare the end points. Right: the same curves against the wall time. Each group ran as four runs in parallel on the shared GPU.
        Under that load the pool cut the time for 46 M spectra from 70 to 50 min, much less than the 5.5× of one run alone: with four
        runs at once the GPU, not the host, is the limit.
        """),
        alt.hconcat(_a, _b),
    ])


@app.cell
def _(
    D1_DATA,
    DATA,
    DATA3,
    GREY,
    MAGENTA_L,
    alt,
    load_run,
    mo,
    pl,
    rule_metrics,
    show_table,
):
    from pathlib import Path as _Path

    _pool = _Path("runs/2026_12_09_stage0a_pool")
    LONG = {f"L pool + precision, 1M steps, seed {k}": load_run(_pool / f"out_l_s{k}") for k in (0, 1)}
    _long1m = load_run(_Path("runs/2026_12_08_stage0a_long/out"))
    _ref = {"F (phase 1, 90k steps), seed 0": DATA3["F pool + precision, seed 0"], "F (phase 1, 90k steps), seed 1": DATA3["F pool + precision, seed 1"],
            "O2 (fresh layouts, 90k), seed 0": DATA["O2 batch 512, seed 0"], "O2 (fresh layouts, 90k), seed 1": DATA["O2 batch 512, seed 1"],
            "1M-step run (R ≤ 300, batch 128), seed 0": _long1m}

    def _crit(d):
        _s = d["summ"]
        _fails = [f"{k.replace('_', ' ')} {c.split('_')[1]}" for k in ("A", "B_fine", "B_coarse") for c, v in _s[k]["criteria"].items() if not v]
        return "passed" if _s["decision"]["passed"] else "fails: " + ", ".join(_fails)

    def _level(d):
        """Relative drop of the raw validation KL over the last 20 % of the steps (< 5 % = levelled off)."""
        _h = d["hist"]
        _last = _h[-1]["step"]
        _at = min(_h, key=lambda r: abs(r["step"] - 0.8 * _last))
        return 100 * (1 - _h[-1]["kl_median_ensemble"] / _at["kl_median_ensemble"])

    _rows = []
    for _n, _d in (LONG | _ref).items():
        _m = rule_metrics(_d)
        _tc = _d["meta"]["train_config"]
        _rows.append({"run": _n, "A: median KL": round(_m["A: median KL"], 4), "B fine: σ_r error (%)": round(_m["B fine: σ_r error (%)"], 1),
                      "B coarse: σ_r error (%)": round(_m["B coarse: σ_r error (%)"], 1), "B fine KL": round(_m["B fine KL"], 4),
                      "C: R 150–300 KL": round(_m["C: R 150–300 KL"], 3), "coverage 68 / 95 % on A": _m["coverage 68 / 95 % on A"],
                      "spectra (M)": round(_tc["steps"] * _tc["batch_size"] * _tc.get("grad_accum", 1) / 1e6),
                      "time (h)": round(_d["meta"]["train_time_s"] / 3600, 2), "007 rule": _crit(_d),
                      "val KL drop, last 20 % (%)": round(_level(_d), 1),
                      "weights": f'{_d["meta"].get("selected", {}).get("variant", "last")} @ {_d["meta"].get("selected", {}).get("step", _tc["steps"])}'})
    # validation curves against the spectra seen (the 1M run is left out: its validation set has R <= 300)
    _crows = []
    _curves = [(n, "L: pool + precision, 1M steps", str(k), d) for k, (n, d) in enumerate(LONG.items())]
    _curves += [(f"F seed {k}", "F: pool + precision, 90k steps", str(k), DATA3[f"F pool + precision, seed {k}"]) for k in (0, 1)]
    _curves += [(f"O2 seed {k}", "O2: fresh layouts, 90k steps", str(k), DATA[f"O2 batch 512, seed {k}"]) for k in (0, 1)]
    _curves += [("D1", "D1: batch 128, 270k steps", "0", D1_DATA)]
    for _n, _arm, _seed, _d in _curves:
        _tc = _d["meta"]["train_config"]
        _b = _tc["batch_size"] * _tc.get("grad_accum", 1)
        for _r in _d["hist"]:
            _crows.append({"run": _n, "arm": _arm, "seed": _seed, "spectra seen (millions)": _r["step"] * _b / 1e6,
                           "validation KL": _r["kl_median_ensemble"], "kind": "raw"})
            if "ema" in _r:
                _crows.append({"run": _n + " EMA", "arm": _arm + " (EMA)", "seed": _seed, "spectra seen (millions)": _r["step"] * _b / 1e6,
                               "validation KL": _r["ema"]["kl_median_ensemble"], "kind": "EMA"})
    _df = pl.DataFrame(_crows).filter(pl.col("validation KL") < 3)
    _dom = ["L: pool + precision, 1M steps", "L: pool + precision, 1M steps (EMA)", "F: pool + precision, 90k steps", "O2: fresh layouts, 90k steps",
            "D1: batch 128, 270k steps"]
    _col = alt.Color("arm:N", scale=alt.Scale(domain=_dom, range=[MAGENTA_L, "#7a1f4a", "#ee7fac", "#f47230", "#00b894"]),
                     legend=alt.Legend(orient="top", title=None, columns=3))
    _dash = alt.StrokeDash("seed:N", scale=alt.Scale(domain=["0", "1"], range=[[1, 0], [4, 3]]), legend=None)
    _ys = alt.Scale(type="log", domain=[0.003, 3])
    _band = alt.Chart(pl.DataFrame({"y": [0.0094]})).mark_rule(color=GREY, strokeDash=[4, 3]).encode(y=alt.Y("y:Q", scale=_ys))
    _chart = (_band + alt.Chart(_df).mark_line(strokeWidth=2, clip=True).encode(
        x=alt.X("spectra seen (millions):Q", scale=alt.Scale(type="log", domain=[1, 600])),
        y=alt.Y("validation KL:Q", title="validation: median KL to the exact posterior", scale=_ys), color=_col, strokeDash=_dash,
        detail="run:N", tooltip=["run", alt.Tooltip("spectra seen (millions):Q", format=".0f"), alt.Tooltip("validation KL:Q", format=".4f")])).properties(
        width=760, height=340, title="validation KL against the spectra seen (solid = seed 0, dashed = seed 1; grey: test set A of the 1M-step run, 0.0094)")
    _n_pass = sum(d["summ"]["decision"]["passed"] for d in LONG.values())
    _bf = [rule_metrics(d)["B fine: σ_r error (%)"] for d in LONG.values()]
    if _n_pass == 2:
        _verdict = "Both seeds meet every criterion of the 007 rule: Stage 0a at R ≤ 100 passes with the cheap pipeline. Next: step 4 (R range)."
    elif all(v > 5 for v in _bf):
        _verdict = "The width bias on the fine layout stays above 5 % in both seeds: it is not a matter of data; the architecture (pooling / head) comes next."
    else:
        _verdict = f"{_n_pass} of 2 seeds meet every criterion; B fine σ_r error {' / '.join(f'{v:+.1f}' for v in _bf)} %: no clean reading under the rule."
    mo.vstack([
        mo.md(rf"""
        ## 6. Step 3', phase 2: many more spectra

        With the pool and the precision features both kept (phase 1), two seeds trained for 1M steps of 512 spectra (512 M spectra each,
        11× O2), pool of 4M layouts (each reused about 128 times), plain cosine from 2e-3, EMA of the weights; the weights with the lowest
        validation KL (raw or EMA) are kept. Two runs in parallel on the shared GPU.

        **Reading (rules fixed before the run):** {_verdict}
        """),
        _chart,
        show_table(pl.DataFrame(_rows)),
        mo.md(r"""
        "007 rule": KL ≤ 0.05, median |σ ratio − 1| ≤ 5 % and |ρ error| ≤ 0.05 on A and both fixed layouts, coverage on A within 2 standard
        errors. "val KL drop": relative drop of the raw validation KL from 80 % to 100 % of the steps (below 5 % = levelled off; the cosine
        still lowers the learning rate there). The 1M-step run trained on R ≤ 300 with batch 128 and is shown for scale on the same test sets.
        """),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ### What the long runs show, and summary of step 3'

    - **Stage 0a at R ≤ 100 passes,** in both seeds, for the first time: median KL on test set A 0.0031 / 0.0032 (the 1M-step run of step 0:
      0.0094), width of r on the fine fixed layout +2.0 / +2.1 % (every earlier run +4.8 to +11 %), calibration on A unchanged (0.69 / 0.96).
      Training took 4.5 h per run with two runs in parallel.
    - **Not levelled off.** The validation KL still falls by 60–74 % over the last 20 % of the steps. Most of the gain comes late, as the
      cosine lowers the learning rate: at 46 M spectra the long runs are far above F, which had already annealed by then. The EMA of the
      weights is much lower than the raw weights for most of the run (dark curves).
    - **Loss spikes.** In the long runs, rare batches have an enormous loss (the mean training NLL of a member over 10k steps reaches 1e9;
      gradient norms up to overflow), in about half of the 10k-step windows of each member, against none in the 90k-step runs and 65 of
      500 windows in the 1M-step run. Clipping at 100 contains them (0.04 % of steps clipped) and the final weights are clean, but the
      cause is not examined (very sharp posteriors meeting rare spectra is the likely suspect).
    - **Range.** Inside the training range the model is close to exact at every bin number up to 300 (bin-number scan: KL ≤ 0.006);
      beyond it fails as before (500 bins 0.03, 800 bins 0.4; R 300–1000: KL 3–7). Finer bins than in training (R 150–300): 0.12 / 0.13.
    - **Pipeline.** The layout pool is equivalent to fresh layouts and about 5.5× faster for one run alone; the precision features give a
      small gain at 90k steps (A 0.011 vs 0.013) and better generalization to finer bins.

    **Next (Marco to decide):** step 4, the R range the network should cover, now with the cheap pipeline; and the revised Stage 0a protocol
    (step 5). Open: the loss spikes, and a schedule that spends more of the budget at low learning rate.
    """)


if __name__ == "__main__":
    app.run()
