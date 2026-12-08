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
    # reference palette (validated categorical slots); grey = context
    INK, GREY = "#1f2a44", "#9aa0a6"
    BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
    ARM_COLORS = {"base": INK, "O1 oracle bin average": BLUE, "O2 batch 512": ORANGE, "D1: base for 270k steps (1e-3)": AQUA}
    # reading rule (docs/slices/009-stage0a-followup.md, fixed before the runs): median KL on A at 90k, both seeds
    MAIN, NOT = 0.014, 0.022
    return ARM_COLORS, D1, GREY, MAIN, NOT, RUNS, alt, json, mo, np, pl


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
    # Slice 009, steps 1–2: why does Stage 0a learn slowly?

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
    return D1_DATA, DATA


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

        Validation KL (median over the same 512 validation spectra in every run) during training. D1 (the base model at peak 1e-3 for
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


if __name__ == "__main__":
    app.run()
