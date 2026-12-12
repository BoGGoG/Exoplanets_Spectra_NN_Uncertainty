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
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    import equinox as eqx
    import jax

    from source_jax.atmo import generator as G
    from source_jax.atmo.train import atmo_set_config
    from source_jax.binning.model import DeepSetsGaussian, SetConfig

    _ = alt.data_transformers.disable_max_rows()

    INK, GREY = "#1f2a44", "#9aa0a6"
    RUN = REPO / "runs" / "2026_12_12_model_improvements"
    PARAMS = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]
    # variant -> (label, colour); runs are out_<variant>_s<seed>
    VARIANTS = {
        "base": ("baseline (011 model)", GREY),
        "norm": ("1: new input normalization", "#257de0"),
        "ds2ab": ("2ab: residual Deep Sets + multi pooling", "#00b894"),
        "st": ("2c: Set Transformer", "#c2185b"),
        "gru": ("3: bidirectional GRU", "#f47230"),
        "ds2d": ("2d: wide Deep Sets (capacity control)", "#7c4dff"),
        "lstm": ("3: bidirectional LSTM", "#f2a600"),
    }
    return (
        DeepSetsGaussian,
        INK,
        PARAMS,
        RUN,
        SetConfig,
        VARIANTS,
        alt,
        atmo_set_config,
        eqx,
        jax,
        json,
        mo,
        np,
        pl,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Slice 012: better predictions from the binning-independent model

    - **Goal:** lower errors of the slice 011 model (same generator, test sets, loss and Gaussian head); calibration later
    - **Levers:** input normalization (step 1), better Deep Sets and a Set Transformer (step 2), a bidirectional GRU (step 3)
    - **Ranking:** 100k steps, 2 seeds each, against a fresh 100k baseline
    - **Metric:** $\bar R$ = mean over the 6 parameters of RMSE(ensemble mean) / prior sd, on the **Ariel 52 bins** and on **set A**
      (random layouts as in training)
    - **"Helps":** on both seeds $\bar R$ ≥ 2 % better on ariel *and* A, no parameter worse by > 2 %

    ## Summary (2026-12-12)
    - **Set Transformer best:** $\bar R$ ariel −5.2 / −5.1 %, A −1.4 %, merged −5.5 %; every parameter better (T on ariel −13 %); NLL ariel −5.29 vs −4.61
    - GRU second (ariel −4.4 %, A −0.8 %); LSTM not run
    - Input normalization alone: ariel −2.5 %, A −0.2 %; residual Deep Sets + multi pooling: nothing extra
    - Same-size wide Deep Sets (control): ariel −3.0 % → the gain is **attention, not parameters**
    - Outside the training range (S1200, C2) attention / GRU stay sane, Deep Sets do not
    - **No variant passes the A bar** (2 %); A looks close to an information floor (seed noise 0.01 %)
    """)


@app.cell
def _(
    DeepSetsGaussian,
    RUN,
    SetConfig,
    VARIANTS,
    atmo_set_config,
    eqx,
    jax,
    json,
    np,
):
    def _n_params(set_config):
        m = DeepSetsGaussian(atmo_set_config(SetConfig(**set_config)), key=jax.random.PRNGKey(0))
        return int(sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(m, eqx.is_array))))

    def _ms_per_step(hist):
        # from the evaluations after the first one (the first includes compilation and the pool build)
        if len(hist) < 3:
            return float("nan")
        a, b = hist[1], hist[-1]
        return 1000 * (b["time_s"] - a["time_s"]) / (b["step"] - a["step"])

    runs = {}
    for _v in VARIANTS:
        for _seed in (0, 1):
            _out = RUN / f"out_{_v}_s{_seed}"
            if not (_out / "eval" / "summary.json").exists():
                continue
            _meta = json.loads((_out / "meta.json").read_text())
            _hist = [json.loads(l) for l in (_out / "history.jsonl").read_text().splitlines() if l.strip()]
            runs[(_v, _seed)] = dict(
                out=_out,
                summary=json.loads((_out / "eval" / "summary.json").read_text()),
                meta=_meta,
                hist=_hist,
                ms=_ms_per_step(_hist),
                n_params=_n_params(_meta["set_config"]),
                m0=np.array(_meta["prior_mean"]),
                s0=np.array(_meta["prior_sd"]),
            )
    return (runs,)


@app.cell
def _(PARAMS, VARIANTS, np, pl, runs):
    def rbar(r, s):
        return float(np.mean(r["summary"]["sets"][s]["rmse_rel_prior"]))

    _base = [r for (v, _), r in runs.items() if v == "base"]
    base_rbar = {s: float(np.mean([rbar(r, s) for r in _base])) for s in ("ariel", "A", "merged")} if _base else {}
    base_rmse = {s: np.mean([r["summary"]["sets"][s]["rmse_rel_prior"] for r in _base], 0) for s in ("ariel", "A", "merged")} if _base else {}

    _rows = []
    for (_v, _seed), _r in runs.items():
        _row = dict(variant=VARIANTS[_v][0], key=_v, seed=_seed, params_k=round(_r["n_params"] / 1e3, 1), ms_per_step=round(_r["ms"], 1))
        for _s in ("ariel", "A", "merged"):
            _row[f"R̄ {_s}"] = round(rbar(_r, _s), 4)
            if base_rbar:
                _row[f"Δ {_s} %"] = round(100 * (rbar(_r, _s) / base_rbar[_s] - 1), 2)
        _row["NLL ariel"] = round(_r["summary"]["sets"]["ariel"]["nll"], 3)
        if base_rmse:
            _worst = max(100 * (np.array(_r["summary"]["sets"][s]["rmse_rel_prior"]) / base_rmse[s] - 1).max() for s in ("ariel", "A"))
            _row["worst param %"] = round(float(_worst), 2)
        _rows.append(_row)
    table = pl.DataFrame(_rows).sort(["key", "seed"]) if _rows else pl.DataFrame()
    _ = PARAMS
    return base_rbar, base_rmse, rbar, table


@app.cell
def _(mo, table):
    mo.vstack([
        mo.md("""
        ## Runs (100k steps; Δ = change of $\\bar R$ against the mean of the two baseline seeds, negative = better)
        - ms/step with three runs sharing the GPU (GRU and Set Transformer: micro-batches 128 × 4, same effective batch)
        - "worst param %": the largest per-parameter RMSE increase on ariel or A (rule: ≤ 2 %)
        """),
        table,
    ])


@app.cell
def _(VARIANTS, alt, base_rbar, mo, pl, rbar, runs):
    _rows = [dict(variant=VARIANTS[v][0], key=v, seed=str(sd), set=s, delta=100 * (rbar(r, s) / base_rbar[s] - 1))
             for (v, sd), r in runs.items() for s in ("ariel", "A", "merged")] if base_rbar else []
    _df = pl.DataFrame(_rows) if _rows else pl.DataFrame({"variant": [], "key": [], "seed": [], "set": [], "delta": []})
    _order = [VARIANTS[k][0] for k in VARIANTS]
    _col = alt.Color("variant:N", scale=alt.Scale(domain=_order, range=[VARIANTS[k][1] for k in VARIANTS]), legend=None)
    def _panel(set_name):
        _d = _df.filter(pl.col("set") == set_name)
        _pts = alt.Chart(_d).mark_point(size=90, filled=True).encode(
            y=alt.Y("variant:N", sort=_order, title=None),
            x=alt.X("delta:Q", title=f"Δ R̄ vs baseline (%), {set_name}"),
            color=_col,
            shape=alt.Shape("seed:N", title="seed"),
            tooltip=["variant", "seed", "set", alt.Tooltip("delta:Q", format="+.2f")],
        )
        _rules = alt.Chart(pl.DataFrame({"x": [0.0, -2.0]})).mark_rule(strokeDash=[4, 3], color="#d62728").encode(x="x:Q")
        return alt.layer(_rules, _pts).properties(width=300, height=210)

    _chart = alt.hconcat(*[_panel(s) for s in ("ariel", "A", "merged")])
    mo.vstack([mo.md("## $\\bar R$ against the baseline, per test set (dashed red: 0 and the 2 % bar)"), _chart])


@app.cell
def _(PARAMS, VARIANTS, alt, base_rmse, mo, np, pl, runs):
    _rows = []
    if base_rmse:
        for (_v, _sd), _r in runs.items():
            for _s in ("ariel", "A"):
                _d = 100 * (np.array(_r["summary"]["sets"][_s]["rmse_rel_prior"]) / base_rmse[_s] - 1)
                _rows += [dict(variant=VARIANTS[_v][0], key=_v, seed=str(_sd), set=_s, param=p, delta=float(x)) for p, x in zip(PARAMS, _d)]
    _df = pl.DataFrame(_rows) if _rows else pl.DataFrame({"variant": [], "key": [], "seed": [], "set": [], "param": [], "delta": []})
    _order = [VARIANTS[k][0] for k in VARIANTS]
    _chart = alt.Chart(_df).mark_point(size=60, filled=True).encode(
        x=alt.X("param:N", sort=PARAMS, title=None),
        y=alt.Y("delta:Q", title="Δ RMSE vs baseline (%)"),
        color=alt.Color("variant:N", scale=alt.Scale(domain=_order, range=[VARIANTS[k][1] for k in VARIANTS]), title=None),
        shape=alt.Shape("seed:N", title="seed"),
        xOffset="variant:N",
        tooltip=["variant", "seed", "param", alt.Tooltip("delta:Q", format="+.2f")],
    ).properties(width=520, height=260).facet(column=alt.Column("set:N", sort=["ariel", "A"], title=None))
    mo.vstack([mo.md("## RMSE per parameter against the baseline"), _chart])


@app.cell
def _(VARIANTS, alt, mo, np, pl, runs):
    _rows = []
    for (_v, _sd), _r in runs.items():
        for _k, _s in _r["summary"]["sets"].items():
            if _k.startswith("S"):
                _rows.append(dict(variant=VARIANTS[_v][0], seed=str(_sd), n_bins=int(_k[1:]), rbar=float(np.mean(_s["rmse_rel_prior"]))))
    _df = pl.DataFrame(_rows) if _rows else pl.DataFrame({"variant": [], "seed": [], "n_bins": [], "rbar": []})
    _order = [VARIANTS[k][0] for k in VARIANTS]
    _chart = alt.Chart(_df).mark_line(point=alt.OverlayMarkDef(size=25, filled=False), strokeWidth=1.6).encode(
        x=alt.X("n_bins:Q", scale=alt.Scale(type="log"), title="number of bins (regular full-range layouts)"),
        y=alt.Y("rbar:Q", title="R̄ (RMSE / prior sd, mean of 6)"),
        color=alt.Color("variant:N", scale=alt.Scale(domain=_order, range=[VARIANTS[k][1] for k in VARIANTS]), title=None),
        strokeDash=alt.StrokeDash("seed:N", title="seed"),
        tooltip=["variant", "seed", "n_bins", alt.Tooltip("rbar:Q", format=".4f")],
    ).properties(width=620, height=300)
    mo.vstack([mo.md("""
    ## Error vs number of bins
    - same 500 spectra (θ, nuisance) at every bin number; training saw up to ≈ 280 bins (R ≤ 100)
    """), _chart])


@app.cell
def _(PARAMS, VARIANTS, mo, runs):
    run_pick = mo.ui.dropdown({f"{VARIANTS[v][0]}, seed {s}": (v, s) for (v, s) in runs}, value=next(iter(
        [f"{VARIANTS[v][0]}, seed {s}" for (v, s) in runs]), None), label="run")
    param_pick = mo.ui.dropdown(PARAMS, value="T", label="parameter")
    set_pick = mo.ui.dropdown(["ariel", "A", "merged"], value="ariel", label="test set")
    mo.hstack([run_pick, param_pick, set_pick], justify="start")
    return param_pick, run_pick, set_pick


@app.cell
def _(INK, PARAMS, alt, mo, np, param_pick, pl, run_pick, runs, set_pick):
    mo.stop(run_pick.value is None, mo.md("no finished runs yet"))
    _r = runs[run_pick.value]
    _arr = np.load(_r["out"] / "eval" / "arrays.npz")
    _j = PARAMS.index(param_pick.value)
    _s = set_pick.value
    _mu = _arr[f"{_s}__mu"].mean(0)[:, _j] * _r["s0"][_j] + _r["m0"][_j]
    _th = _arr[f"{_s}__theta"][:, _j]
    _df = pl.DataFrame({"true": _th, "predicted": _mu})
    _lo, _hi = float(min(_th.min(), _mu.min())), float(max(_th.max(), _mu.max()))
    _pts = alt.Chart(_df).mark_circle(size=6, opacity=0.25, color=INK).encode(
        x=alt.X("true:Q", scale=alt.Scale(domain=[_lo, _hi]), title=f"true {param_pick.value}"),
        y=alt.Y("predicted:Q", scale=alt.Scale(domain=[_lo, _hi]), title=f"predicted {param_pick.value} (ensemble mean)"))
    _diag = alt.Chart(pl.DataFrame({"x": [_lo, _hi], "y": [_lo, _hi]})).mark_line(color="#d62728", strokeDash=[4, 3]).encode(x="x:Q", y="y:Q")
    mo.vstack([mo.md("## Predicted vs true"), alt.layer(_pts, _diag).properties(width=380, height=380)])


@app.cell
def _(VARIANTS, alt, mo, np, pl, runs):
    _rows = []
    for (_v, _sd), _r in runs.items():
        for _h in _r["hist"]:
            _rows.append(dict(variant=VARIANTS[_v][0], seed=str(_sd), step=_h["step"], val_nll=_h["nll_ensemble"],
                              val_rbar=float(np.mean(_h["rmse_rel_prior"]))))
    _df = pl.DataFrame(_rows) if _rows else pl.DataFrame({"variant": [], "seed": [], "step": [], "val_nll": [], "val_rbar": []})
    _order = [VARIANTS[k][0] for k in VARIANTS]
    _base = alt.Chart(_df).encode(
        x=alt.X("step:Q", title="step"),
        color=alt.Color("variant:N", scale=alt.Scale(domain=_order, range=[VARIANTS[k][1] for k in VARIANTS]), title=None),
        strokeDash=alt.StrokeDash("seed:N", title="seed"),
    )
    _c1 = _base.mark_line(strokeWidth=1.4).encode(y=alt.Y("val_rbar:Q", title="val R̄ (raw weights)", scale=alt.Scale(zero=False))).properties(width=420, height=260)
    _c2 = _base.mark_line(strokeWidth=1.4).encode(y=alt.Y("val_nll:Q", title="val NLL (ensemble, raw weights)", scale=alt.Scale(domain=[-2.5, 1]))).properties(width=420, height=260)
    mo.vstack([mo.md("## Training curves (validation: 2048 spectra on random layouts)"), mo.hstack([_c1, _c2])])


@app.cell
def _(PARAMS, VARIANTS, mo, np, pl, runs):
    _rows = []
    for (_v, _sd), _r in runs.items():
        for _s in ("ariel", "A"):
            _x = _r["summary"]["sets"][_s]
            _rows.append(dict(variant=VARIANTS[_v][0], seed=_sd, set=_s, nll=round(_x["nll"], 3),
                              **{f"cov68 {p}": round(c, 3) for p, c in zip(PARAMS, _x["cov68"])}))
    _df = pl.DataFrame(_rows).sort(["set", "variant", "seed"]) if _rows else pl.DataFrame()
    _ = np
    mo.vstack([mo.md("""
    ## Side info: NLL and 68 % coverage (not used to decide; nominal 0.683)
    """), _df])


if __name__ == "__main__":
    app.run()
