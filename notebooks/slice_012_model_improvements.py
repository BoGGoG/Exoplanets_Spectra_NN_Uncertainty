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
        REPO,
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
      (random layouts as in training); **set F** (added later): layouts like A that cover the whole range, ≥ 35 bins (information only)
    - **"Helps":** on both seeds $\bar R$ ≥ 2 % better on ariel *and* A, no parameter worse by > 2 %
    - **$R$ (no bar) = spectral resolution** of a binning: $R = \lambda / \Delta\lambda$ (bin centre / bin width), higher = narrower bins
      - per spectrum (example titles "R ≈ 45"): median over its bins
      - training layouts: one $R$ per layout, log-uniform in 0.5–100 (bin edges jittered; 0.5 = a few very broad bins)
      - Ariel bins: $R$ ≈ 10 / 50 / 15 in its three spectrometer channels, plus 3 broad photometer bins below 1.1 µm
      - set C2: $R$ 300–1000 (beyond training); grey reference curves in the examples: $R = 300$
      - unrelated to $\bar R$ (the error metric above)

    ## Outcome (slice closed 2026-12-14)
    - **Final model: Set Transformer, 200k + 50k decay** (section "Step 4"): vs 011's runs of record $\bar R$ ariel −4.4 %, A −1.3 %, F −1.1 %,
      merged −5.1 %; every parameter better (T on ariel −12 %); within 0.6 % of the Ariel-only specialist on the Ariel bins
    - **A bar lowered, model accepted** (Marco, 2026-12-14): no variant reached the planned 2 % on A (best −1.4 %); A looks close to a floor
    - **Near a floor:** 250k ≈ 100k (−0.1 to −0.2 %), 1 → 20 ensemble members ≤ 0.4 %, **4.6× bigger Set Transformer ≤ 0.5 %**
      (section "Bigger Set Transformer") → whether it is the information floor: slice 013 (MCMC)
    - **Attention, not parameters:** same-size wide Deep Sets −3.0 % vs Set Transformer −5.2 % (ariel, 100k)
    - **Bin values only (step 5b):** a plain MLP on the 52 Ariel bins is as good as the Set Transformer **if the inputs are normalized the same
      way** (0.416 vs 0.415); on raw bin values 0.427 (+3 %) → on a fixed binning the gain is the **normalization**, the embedding neither costs nor gains
    - **Does σ carry information?** open: on the raw-depth MLP it made things worse (badly conditioned base) → test moved to slice 013
    - Calibration (side info, pull plots): cov68 0.66–0.71; σ of the molecules ≈ 5–10 % too small at the median

    100k ranking (2 seeds, vs a fresh 100k baseline):

    - **Set Transformer best:** $\bar R$ ariel −5.2 / −5.1 %, A −1.4 %, merged −5.5 %; every parameter better (T on ariel −13 %); NLL ariel −5.29 vs −4.61
    - GRU second (ariel −4.4 %, A −0.8 %); LSTM not run
    - Input normalization alone: ariel −2.5 %, A −0.2 %; residual Deep Sets + multi pooling: nothing extra
    - Same-size wide Deep Sets (control): ariel −3.0 % → the gain is **attention, not parameters**
    - Outside the training range (S1200, C2) attention / GRU stay sane, Deep Sets do not
    - **No variant passes the A bar** (2 %); A looks close to an information floor (seed noise 0.01 %)
    - **Set F** (whole range, ≥ 35 bins): all models close together, R̄ 0.408–0.415; Set Transformer and GRU −1.1 %, the others within ±0.6 %
      → on informative full-range layouts the 011 model was already near the floor; the Set Transformer's −5 % on ariel is specific to the
      Ariel binning (the baseline is weaker there: R̄ 0.440 vs 0.413 on F)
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
    base_rbar = {s: float(np.mean([rbar(r, s) for r in _base])) for s in ("ariel", "A", "F", "merged")} if _base else {}
    base_rmse = {s: np.mean([r["summary"]["sets"][s]["rmse_rel_prior"] for r in _base], 0) for s in ("ariel", "A", "F", "merged")} if _base else {}

    _rows = []
    for (_v, _seed), _r in runs.items():
        _row = dict(variant=VARIANTS[_v][0], key=_v, seed=_seed, params_k=round(_r["n_params"] / 1e3, 1), ms_per_step=round(_r["ms"], 1))
        for _s in ("ariel", "A", "F", "merged"):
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
             for (v, sd), r in runs.items() for s in ("ariel", "A", "F", "merged")] if base_rbar else []
    _df = pl.DataFrame(_rows) if _rows else pl.DataFrame({"variant": [], "key": [], "seed": [], "set": [], "delta": []})
    _order = [VARIANTS[k][0] for k in VARIANTS if any(v == k for v, _ in runs)]
    _col = alt.Color("variant:N", scale=alt.Scale(domain=_order, range=[VARIANTS[k][1] for k in VARIANTS if any(v == k for v, _ in runs)]), legend=None)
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

    _chart = alt.hconcat(*[_panel(s) for s in ("ariel", "A", "F", "merged")])
    mo.vstack([mo.md("## $\\bar R$ against the baseline, per test set (dashed red: 0 and the 2 % bar)"), _chart])


@app.cell
def _(PARAMS, VARIANTS, alt, base_rmse, mo, np, pl, runs):
    _rows = []
    if base_rmse:
        for (_v, _sd), _r in runs.items():
            for _s in ("ariel", "A", "F"):
                _d = 100 * (np.array(_r["summary"]["sets"][_s]["rmse_rel_prior"]) / base_rmse[_s] - 1)
                _rows += [dict(variant=VARIANTS[_v][0], key=_v, seed=str(_sd), set=_s, param=p, delta=float(x)) for p, x in zip(PARAMS, _d)]
    _df = pl.DataFrame(_rows) if _rows else pl.DataFrame({"variant": [], "key": [], "seed": [], "set": [], "param": [], "delta": []})
    _order = [VARIANTS[k][0] for k in VARIANTS if any(v == k for v, _ in runs)]
    _chart = alt.Chart(_df).mark_point(size=60, filled=True).encode(
        x=alt.X("param:N", sort=PARAMS, title=None),
        y=alt.Y("delta:Q", title="Δ RMSE vs baseline (%)"),
        color=alt.Color("variant:N", scale=alt.Scale(domain=_order, range=[VARIANTS[k][1] for k in VARIANTS if any(v == k for v, _ in runs)]), title=None),
        shape=alt.Shape("seed:N", title="seed"),
        xOffset="variant:N",
        tooltip=["variant", "seed", "param", alt.Tooltip("delta:Q", format="+.2f")],
    ).properties(width=380, height=260).facet(column=alt.Column("set:N", sort=["ariel", "A", "F"], title=None))
    mo.vstack([mo.md("## RMSE per parameter against the baseline"), _chart])


@app.cell
def _(VARIANTS, alt, mo, np, pl, runs):
    _rows = []
    for (_v, _sd), _r in runs.items():
        for _k, _s in _r["summary"]["sets"].items():
            if _k.startswith("S"):
                _rows.append(dict(variant=VARIANTS[_v][0], seed=str(_sd), n_bins=int(_k[1:]), rbar=float(np.mean(_s["rmse_rel_prior"]))))
    _df = pl.DataFrame(_rows) if _rows else pl.DataFrame({"variant": [], "seed": [], "n_bins": [], "rbar": []})
    _order = [VARIANTS[k][0] for k in VARIANTS if any(v == k for v, _ in runs)]
    _chart = alt.Chart(_df).mark_line(point=alt.OverlayMarkDef(size=25, filled=False), strokeWidth=1.6).encode(
        x=alt.X("n_bins:Q", scale=alt.Scale(type="log"), title="number of bins (regular full-range layouts)"),
        y=alt.Y("rbar:Q", title="R̄ (RMSE / prior sd, mean of 6)"),
        color=alt.Color("variant:N", scale=alt.Scale(domain=_order, range=[VARIANTS[k][1] for k in VARIANTS if any(v == k for v, _ in runs)]), title=None),
        strokeDash=alt.StrokeDash("seed:N", title="seed"),
        tooltip=["variant", "seed", "n_bins", alt.Tooltip("rbar:Q", format=".4f")],
    ).properties(width=620, height=300)
    mo.vstack([mo.md("""
    ## Error vs number of bins
    - same 500 spectra (θ, nuisance) at every bin number; training saw up to ≈ 280 bins (R ≤ 100)
    """), _chart])


@app.cell
def _(REPO, json, np):
    from source_jax.atmo import generator as G

    UNITS = ["T (K)", "log X H₂O", "log X CO₂", "log X CH₄", "log X CO", "log X NH₃"]
    # the Ariel-only specialist SP of slice 011 (old inputs, Deep Sets, 100k steps, trained on the 52 Ariel bins only): same test sets
    _cands = [REPO / "runs/2026_12_09_atmo_deepsets/out_first_sp_s0", REPO.parent / "Exoplanets_Marco/runs/2026_12_09_atmo_deepsets/out_first_sp_s0"]
    SP_DIR = next((d for d in _cands if (d / "eval" / "arrays.npz").exists()), None)
    SP_SUMMARY = json.loads((SP_DIR / "eval" / "summary.json").read_text()) if SP_DIR else None
    _ = np
    return G, SP_DIR, SP_SUMMARY, UNITS


@app.cell
def _(PARAMS, SP_SUMMARY, UNITS, VARIANTS, mo, np, pl, runs):
    _s0 = next(iter(runs.values()))["s0"] if runs else np.ones(6)
    _show = [v for v in ("base", "norm", "gru", "st") if (v, 0) in runs]

    def _abs_table(set_name):
        cols = {"parameter": UNITS + ["R̄ (mean of RMSE / prior sd)"], "prior sd (no information)": list(np.round(_s0, 3)) + [1.0]}
        for v in _show:
            rel = np.mean([runs[(v, sd)]["summary"]["sets"][set_name]["rmse_rel_prior"] for sd in (0, 1) if (v, sd) in runs], 0)
            cols[VARIANTS[v][0]] = list(np.round(rel * _s0, 3)) + [round(float(rel.mean()), 4)]
        if SP_SUMMARY and set_name == "ariel":
            rel = np.array(SP_SUMMARY["sets"]["ariel"]["rmse_rel_prior"])
            cols["SP: Ariel-only specialist (011, 100k)"] = list(np.round(rel * _s0, 3)) + [round(float(rel.mean()), 4)]
        if "st" in _show:
            sd_med = np.mean([runs[("st", sd)]["summary"]["sets"][set_name]["sd_rel_prior_median"] for sd in (0, 1) if ("st", sd) in runs], 0)
            cols["Set Transformer: median predicted σ"] = list(np.round(sd_med * _s0, 3)) + [round(float(np.mean(sd_med)), 4)]
        return pl.DataFrame(cols)

    _ = PARAMS
    mo.vstack([
        mo.md(r"""
        ## Absolute errors: how good are the predictions?
        - RMSE of the ensemble mean in θ units (T in K, log X in dex), seed mean; **prior sd = error of always guessing the prior mean**
        - RMSE / prior sd = 0.4 → 84 % of the prior variance explained; 0.7 → 51 %
        - **SP** = slice 011's model trained on the 52 Ariel bins only (single-binning reference; old inputs, Deep Sets, same 100k steps)
        """),
        mo.md("**Ariel 52 bins** (5000 spectra)"), _abs_table("ariel"),
        mo.md("**Set A** (5000 random layouts as in training, R 0.5–100; median 11 bins: many spectra carry little information)"), _abs_table("A"),
        mo.md("**Set F** (5000 layouts of set A's kind that cover the whole 0.5–7.8 µm range without holes and have ≥ 35 bins; median 92)"),
        _abs_table("F"),
    ])


@app.cell
def _(G, PARAMS, RUN, SP_DIR, jax, np, runs):
    from functools import lru_cache as _lru_cache

    import jax.numpy as _jnp

    from source_jax.atmo.evaluate import SEEDS as _SEEDS
    from source_jax.atmo.train import mixture_z as _mixture_z
    from source_jax.atmo.train import nll_z as _nll_z
    from source_jax.binning.layouts import full_layout as _full_layout
    from source_jax.binning.layouts import log_edges as _log_edges
    from source_jax.binning.layouts import merge_pairs as _merge_pairs
    from source_jax.binning.layouts import pad as _pad
    from source_jax.binning.layouts import random_layout as _random_layout

    GEN = G.make()
    _CHUNK = 256  # chunk of simulate_layouts in evaluate.build_sets: a spectrum's key is fold_in(set key, start of its chunk)
    # runs shown in the examples (seed 0); SP only on the Ariel sets
    EX_RUNS = {"baseline": runs[("base", 0)]["out"] if ("base", 0) in runs else None,
               "Set Transformer": runs[("st", 0)]["out"] if ("st", 0) in runs else None, "SP (Ariel only)": SP_DIR}
    # step 4 (200k + 50k decay, seed 0): 011's run of record and the Set Transformer, once evaluated
    EX_RUNS["011 Deep Sets, 200k + 50k"] = SP_DIR.parent / "out_dec200_g_s0" if SP_DIR is not None else None
    EX_RUNS["Set Transformer, 200k + 50k"] = RUN / "out_dec200_st_s0"
    EX_RUNS = {k: d for k, d in EX_RUNS.items() if d is not None and (d / "eval" / "arrays.npz").exists()}
    EX_COLORS = {"baseline": "#9aa0a6", "Set Transformer": "#c2185b", "SP (Ariel only)": "#257de0",
                 "011 Deep Sets, 200k + 50k": "#5f6368", "Set Transformer, 200k + 50k": "#6a1b9a"}
    _m0, _s0 = next(iter(runs.values()))["m0"], next(iter(runs.values()))["s0"]

    def _post(a, name):
        """Ensemble Gaussian (moment-matched member mixture) per spectrum: mean, sd (θ units), NLL (standardized units)."""
        mm, mc = _mixture_z(a[f"{name}__mu"].astype(np.float64), a[f"{name}__L"].astype(np.float64))
        z = (a[f"{name}__theta"] - _m0) / _s0
        return dict(mean=_m0 + _s0 * mm, sd=_s0 * np.sqrt(np.einsum("bii->bi", mc)), nll=_nll_z(z, mm, mc), theta=a[f"{name}__theta"],
                    n_bins=a[f"{name}__n_bins"])

    POST = {}
    for _k, _d in EX_RUNS.items():
        _a = np.load(_d / "eval" / "arrays.npz")
        POST[_k] = {_s: _post(_a, _s) for _s in (("ariel", "merged") if _k.startswith("SP") else ("A", "ariel", "merged", "C2", "F"))
                    if f"{_s}__mu" in _a.files}
    # the test sets are regenerated with the same seeds in every run: check that the true θ agree
    for _k in POST:
        for _s in POST[_k]:
            assert np.allclose(POST[_k][_s]["theta"], POST["Set Transformer"][_s]["theta"]), (_k, _s)

    @_lru_cache(maxsize=None)
    def _padded_set(name):
        """Padded layouts LO, HI, M of a test set, drawn exactly as in evaluate.build_sets."""
        if name == "ariel":
            return _pad([G.ariel_layout()] * 5000)
        rng = np.random.default_rng(_SEEDS[name])
        if name == "F":
            return _pad([_full_layout(rng, r_range=(0.5, 100.0), lam_range=(G.LAM_MIN, G.LAM_MAX)) for _ in range(5000)])
        rr, n = {"A": ((0.5, 100.0), 5000), "C2": ((300.0, 1000.0), 2000)}[name]
        return _pad([_random_layout(rng, r_range=rr, lam_range=(G.LAM_MIN, G.LAM_MAX)) for _ in range(n)])

    @_lru_cache(maxsize=None)
    def _chunk_sim(src, c):
        LO, HI, M = _padded_set(src)
        sl = slice(c, c + _CHUNK)
        return G.simulate(jax.random.fold_in(jax.random.PRNGKey(_SEEDS[src]), c), GEN, _jnp.asarray(LO[sl], _jnp.float32),
                          _jnp.asarray(HI[sl], _jnp.float32), _jnp.asarray(M[sl]))

    def test_spectra(name, idx):
        """Spectra idx of a test set (A, ariel, merged, C2), regenerated as in evaluate.build_sets (same θ, planet, noise)."""
        src = "ariel" if name == "merged" else name
        LO, HI, M = _padded_set(src)
        out = []
        for b in idx:
            c = (b // _CHUNK) * _CHUNK
            sim = _chunk_sim(src, c)
            j, n = b - c, int(M[b].sum())
            lo, hi = LO[b, :n].astype(np.float64), HI[b, :n].astype(np.float64)
            y, sg = np.asarray(sim["y"][j, :n], np.float64), np.asarray(sim["sigma"][j, :n], np.float64)
            if name == "merged":  # neighbouring Ariel bins merged in pairs, noise propagated (evaluate.merge_set)
                lo, hi, B = _merge_pairs(*G.ariel_layout())
                y, sg = B @ y, np.sqrt((B**2) @ sg**2)
            th = np.asarray(sim["theta"][j], np.float64)
            assert np.allclose(th, POST["Set Transformer"][name]["theta"][b], rtol=1e-4, atol=1e-3), (name, b)
            out.append(dict(set=name, index=int(b), lo=lo, hi=hi, y=y, sigma=sg, theta=th,
                            nuis={k: sim[k][j:j + 1] for k in ("r0", "g", "rstar", "exposure")}))
        return out

    _E300 = _log_edges(0.5, 7.8, 300)

    def true_curve(spec):
        """Noise-free spectrum of a test spectrum in R = 300 bins (ppm)."""
        d = G.binned_depth(GEN, _jnp.asarray(spec["theta"][None], _jnp.float32), spec["nuis"],
                           _jnp.asarray(_E300[None, :-1], _jnp.float32), _jnp.asarray(_E300[None, 1:], _jnp.float32))
        return {"λ": np.round(np.sqrt(_E300[1:] * _E300[:-1]), 4), "ppm": np.round(1e6 * np.asarray(d, np.float64)[0], 2)}

    _ = PARAMS
    return EX_COLORS, POST, test_spectra, true_curve


@app.cell
def _(EX_COLORS, G, INK, POST, UNITS, alt, np, pl, true_curve):
    _T_Q = np.load("source_jax/atmo/t_quantiles.npy")
    _PRIOR_RANGE = [(float(_T_Q[0]), float(_T_Q[-1]))] + [(float(_a), float(_b)) for _a, _b in G.LOGX_RANGES]
    _LAM_TICKS = [0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7]

    def _run_col(runs):
        # "true value" (black line in the marginals) is part of the colour scale, so it gets a legend entry
        return alt.Color("run:N", scale=alt.Scale(domain=list(runs) + ["true value"], range=[EX_COLORS[k] for k in runs] + [INK]),
                         legend=alt.Legend(orient="top", title=None))

    def _spectrum_chart(spec, title):
        # values rounded: the chart data are embedded in the output (marimo limits the output size per cell)
        bins = pl.DataFrame({"lo": spec["lo"], "hi": spec["hi"], "c": np.sqrt(spec["lo"] * spec["hi"]), "y": 1e6 * spec["y"],
                             "y_lo": 1e6 * (spec["y"] - spec["sigma"]), "y_hi": 1e6 * (spec["y"] + spec["sigma"])}).with_columns(
            pl.col("lo", "hi", "c").round(4), pl.col("y", "y_lo", "y_hi").round(2))
        x = alt.X("λ:Q", title="wavelength λ (µm)", scale=alt.Scale(type="log", domain=[0.5, 7.8], nice=False),
                  axis=alt.Axis(values=_LAM_TICKS, format="~g"))
        line = alt.Chart(pl.DataFrame(true_curve(spec))).mark_line(color="#9aa0a6", strokeWidth=1).encode(
            x=x, y=alt.Y("ppm:Q", title="depth (ppm)", scale=alt.Scale(zero=False)))
        hbar = alt.Chart(bins).mark_rule(color=INK, strokeWidth=2).encode(x="lo:Q", x2="hi:Q", y="y:Q")
        vbar = alt.Chart(bins).mark_rule(color=INK, strokeWidth=1).encode(x="c:Q", y="y_lo:Q", y2="y_hi:Q")
        return (line + hbar + vbar).properties(width=340, height=190, title=title)

    def _marginal_chart(spec, runs, j):
        lo, hi = _PRIOR_RANGE[j]
        rows = []
        for k in runs:
            m, s = POST[k][spec["set"]]["mean"][spec["index"], j], POST[k][spec["set"]]["sd"][spec["index"], j]
            x = np.concatenate([np.linspace(lo, hi, 100), m + s * np.linspace(-4, 4, 41)])
            x = np.sort(x[(x >= lo) & (x <= hi)])
            rows.append(pl.DataFrame({"x": x, "density": np.exp(-0.5 * ((x - m) / s) ** 2) / s, "run": k}))
        df = pl.concat(rows).with_columns((pl.col("density") / pl.col("density").max()).round(4), pl.col("x").round(2 if j == 0 else 4))
        dens = alt.Chart(df).mark_line(strokeWidth=1.8).encode(
            x=alt.X("x:Q", title=UNITS[j], scale=alt.Scale(domain=[lo, hi], nice=False),
                    axis=alt.Axis(values=[1000, 3000, 5000], format="~s") if j == 0 else alt.Axis(tickCount=4, format="~g")),
            y=alt.Y("density:Q", axis=None), color=_run_col(runs), detail="run:N")
        means = pl.DataFrame({"x": [float(POST[k][spec["set"]]["mean"][spec["index"], j]) for k in runs], "run": list(runs)})
        pred = alt.Chart(means).mark_rule(strokeWidth=1.3, strokeDash=[4, 2]).encode(x="x:Q", color=_run_col(runs))
        truth = alt.Chart(pl.DataFrame({"x": [float(spec["theta"][j])], "run": ["true value"]})).mark_rule(strokeWidth=1.8).encode(
            x="x:Q", color=_run_col(runs))
        return (dens + pred + truth).properties(width=125, height=62)

    def _example_row(spec, label, runs):
        runs = [k for k in runs if k in POST and spec["set"] in POST[k]]
        n = spec["lo"].size
        R = float(np.median(np.sqrt(spec["lo"] * spec["hi"]) / (spec["hi"] - spec["lo"])))
        nll = " · ".join(f"{k} {POST[k][spec['set']]['nll'][spec['index']]:+.1f}" for k in runs)
        panels = [_marginal_chart(spec, runs, j) for j in range(6)]
        grid = alt.vconcat(alt.hconcat(*panels[:3], spacing=4), alt.hconcat(*panels[3:], spacing=4), spacing=2).properties(
            title=alt.TitleParams(f"NLL of the true θ: {nll}", fontSize=11, fontWeight="normal"))
        return alt.hconcat(_spectrum_chart(spec, f"{label}: {n} bin{'s' if n > 1 else ''}, R ≈ {R:.0f}"), grid)

    def example_block(specs, labels, runs):
        return alt.vconcat(*[_example_row(s, l, runs) for s, l in zip(specs, labels)]).resolve_scale(color="shared")

    return (example_block,)


@app.cell
def _(POST, np):
    # random examples (fixed seed, not picked): 15 spectra of set A, 10 of set F
    _rng = np.random.default_rng(12)
    RANDOM_IDX = [int(i) for i in _rng.choice(POST["Set Transformer"]["A"]["n_bins"].size, 15, replace=False)]
    RICH_IDX = [int(i) for i in _rng.choice(POST["Set Transformer"]["F"]["n_bins"].size, 10, replace=False)]
    # and 10 of set A with ≥ 35 bins (own seed: the draws above stay as they were)
    _nb = POST["Set Transformer"]["A"]["n_bins"]
    A35_IDX = [int(i) for i in np.random.default_rng(35).choice(np.flatnonzero(_nb >= 35), 10, replace=False)]
    return A35_IDX, RANDOM_IDX, RICH_IDX


@app.cell
def _(RANDOM_IDX, example_block, mo, test_spectra):
    _sp = test_spectra("A", RANDOM_IDX[0:5])
    mo.vstack([
        mo.md(r"""
        ## Examples from the test sets (baseline vs Set Transformer, seed 0)
        - **left:** what the network sees: bins (horizontal bar) with ±1σ; grey = noise-free spectrum ($R = 300$), not seen by the network
        - **right:** predicted marginal per parameter (ensemble Gaussian) over the **full prior range**;
          coloured dashed = predicted mean of each model; **black solid = true value**; NLL of the true θ in the title (lower = better)

        **Set A, 15 random spectra** (fixed seed, not picked; half of set A has ≤ 11 bins):
        """),
        example_block(_sp, [f"A #{s['index']}" for s in _sp], ["baseline", "Set Transformer"]),
    ])


@app.cell
def _(RANDOM_IDX, example_block, test_spectra):
    _sp2 = test_spectra("A", RANDOM_IDX[5:10])
    example_block(_sp2, [f"A #{s['index']}" for s in _sp2], ["baseline", "Set Transformer"])


@app.cell
def _(RANDOM_IDX, example_block, test_spectra):
    _sp3 = test_spectra("A", RANDOM_IDX[10:15])
    example_block(_sp3, [f"A #{s['index']}" for s in _sp3], ["baseline", "Set Transformer"])


@app.cell
def _(A35_IDX, example_block, mo, test_spectra):
    _spa = test_spectra("A", A35_IDX[0:5])
    mo.vstack([
        mo.md("**Set A, 10 random spectra with ≥ 35 bins** (28 % of set A; may cover only part of the range):"),
        example_block(_spa, [f"A #{s['index']}" for s in _spa], ["baseline", "Set Transformer"]),
    ])


@app.cell
def _(A35_IDX, example_block, test_spectra):
    _spa2 = test_spectra("A", A35_IDX[5:10])
    example_block(_spa2, [f"A #{s['index']}" for s in _spa2], ["baseline", "Set Transformer"])


@app.cell
def _(RICH_IDX, example_block, mo, test_spectra):
    _sp4 = test_spectra("F", RICH_IDX[0:5])
    mo.vstack([
        mo.md("**Set F, 10 random spectra** (whole range covered, ≥ 35 bins):"),
        example_block(_sp4, [f"F #{s['index']}" for s in _sp4], ["baseline", "Set Transformer"]),
    ])


@app.cell
def _(RICH_IDX, example_block, test_spectra):
    _sp5 = test_spectra("F", RICH_IDX[5:10])
    example_block(_sp5, [f"F #{s['index']}" for s in _sp5], ["baseline", "Set Transformer"])


@app.cell
def _(example_block, mo, test_spectra):
    _ar = test_spectra("ariel", [0, 1, 2]) + test_spectra("merged", [0])
    mo.vstack([
        mo.md("**Ariel 52 bins, with the Ariel-only specialist SP: three spectra; then the first with neighbouring bins merged in pairs** "
              "(a binning SP never saw):"),
        example_block(_ar, ["Ariel #0", "Ariel #1", "Ariel #2", "Ariel #0, pairs merged"], ["baseline", "Set Transformer", "SP (Ariel only)"]),
    ])


@app.cell
def _(POST, example_block, mo, np, test_spectra):
    _worst = [int(i) for i in np.argsort(POST["Set Transformer"]["A"]["nll"])[::-1][:3]]
    _bad = test_spectra("A", _worst)
    _c2 = test_spectra("C2", [0])
    mo.vstack([
        mo.md("**The three worst spectra of set A for the Set Transformer** (largest NLL of 5000), **then set C2 #0** (R 300–1000, beyond training):"),
        example_block(_bad + _c2, [f"A #{s['index']} (worst)" for s in _bad] + ["C2 #0"], ["baseline", "Set Transformer"]),
    ])


@app.cell
def _(VARIANTS, mo, runs):
    run_pick = mo.ui.dropdown({f"{VARIANTS[v][0]}, seed {s}": (v, s) for (v, s) in runs}, value=next(iter(
        [f"{VARIANTS[v][0]}, seed {s}" for (v, s) in runs if v == "st"] + [f"{VARIANTS[v][0]}, seed {s}" for (v, s) in runs]), None),
        label="run")
    set_pick = mo.ui.dropdown(["ariel", "A", "F", "merged"], value="ariel", label="test set")
    mo.vstack([
        mo.md("""
        ## Predicted vs true (all 6 parameters)
        - dots: 1500 random spectra of the set (ensemble mean); red dashed: perfect; grey dotted: the prior mean (= no information)
        - line and band: median and 16–84 % of the prediction per bin of the true value
        """),
        mo.hstack([run_pick, set_pick], justify="start"),
    ])
    return run_pick, set_pick


@app.cell
def _(G, INK, PARAMS, UNITS, alt, mo, np, pl, run_pick, runs, set_pick):
    mo.stop(run_pick.value is None, mo.md("no finished runs yet"))
    _r = runs[run_pick.value]
    _arr = np.load(_r["out"] / "eval" / "arrays.npz")
    _s = set_pick.value
    _mu_all = _arr[f"{_s}__mu"].mean(0) * _r["s0"] + _r["m0"]
    _th_all = _arr[f"{_s}__theta"]
    _sel = np.random.default_rng(0).choice(_th_all.shape[0], 1500, replace=False)
    _t_q = np.load("source_jax/atmo/t_quantiles.npy")
    _ranges = [(float(_t_q[0]), float(_t_q[-1]))] + [(float(a), float(b)) for a, b in G.LOGX_RANGES]

    def _panel(j):
        lo, hi = _ranges[j]
        th, mu = _th_all[:, j], _mu_all[:, j]
        edges = np.quantile(th, np.linspace(0, 1, 21))
        k = np.clip(np.digitize(th, edges[1:-1]), 0, 19)
        band = pl.DataFrame({"x": [float(np.median(th[k == b])) for b in range(20)],
                             "q16": [float(np.quantile(mu[k == b], 0.16)) for b in range(20)],
                             "q50": [float(np.median(mu[k == b])) for b in range(20)],
                             "q84": [float(np.quantile(mu[k == b], 0.84)) for b in range(20)]})
        sc = alt.Scale(domain=[lo, hi], nice=False)
        pts = alt.Chart(pl.DataFrame({"true": th[_sel], "pred": mu[_sel]}).with_columns(pl.all().round(3))).mark_circle(
            size=5, opacity=0.25, color=INK).encode(x=alt.X("true:Q", scale=sc, title=f"true {UNITS[j]}"),
                                                     y=alt.Y("pred:Q", scale=sc, title=f"predicted {UNITS[j]}"))
        area = alt.Chart(band).mark_area(opacity=0.25, color="#c2185b").encode(x="x:Q", y="q16:Q", y2="q84:Q")
        med = alt.Chart(band).mark_line(color="#c2185b", strokeWidth=2).encode(x="x:Q", y="q50:Q")
        diag = alt.Chart(pl.DataFrame({"x": [lo, hi]})).mark_line(color="#d62728", strokeDash=[4, 3]).encode(x="x:Q", y="x:Q")
        prior = alt.Chart(pl.DataFrame({"y": [float(_r["m0"][j])]})).mark_rule(color="#9aa0a6", strokeDash=[2, 2]).encode(y="y:Q")
        return alt.layer(pts, area, med, diag, prior).properties(width=230, height=230, title=PARAMS[j])

    alt.vconcat(alt.hconcat(*[_panel(j) for j in range(3)]), alt.hconcat(*[_panel(j) for j in range(3, 6)]))


@app.cell
def _(mo):
    mo.md(r"""
    Readings (Set Transformer, Ariel bins):

    - **T** follows the diagonal over the whole range (RMSE 262 K; prior sd 666 K); the band widens above ≈ 2000 K (few hot planets)
    - **Molecules: accurate above ≈ −6 dex, flat below** (H₂O, CH₄, NH₃ below ≈ −7, CO₂ below ≈ −8): there the abundance leaves no trace
      in the spectrum, the model predicts the mean of the undetectable range with a wide σ (an upper limit). This is physics, not a model failure
    - RMSE of the upper half of each prior range (log X > −5.5; CO₂ > −6.5, CO > −4.5): H₂O 0.48, CO₂ 0.35, CH₄ 0.31, CO 0.43,
      NH₃ 0.69 dex (whole range: 0.71, 0.45, 0.56, 0.45, 0.80); the flat part adds most for H₂O and CH₄
    - On set A (median 11 bins) the flat parts are longer and the bands wider: many layouts carry little information
    """)


@app.cell
def _(RUN, SP_DIR, VARIANTS, mo, runs):
    # runs selectable in the error and pull sections: label -> (output dir, colour, seed, Ariel-only?)
    PICK = {f"{VARIANTS[v][0]}, s{sd}": (r["out"], VARIANTS[v][1], sd, False) for (v, sd), r in runs.items()}
    _ref = SP_DIR.parent if SP_DIR is not None else None
    for _lab, _d, _c, _sd, _sp in [
        ("011 Deep Sets 200k+50k, s0", _ref / "out_dec200_g_s0" if _ref else None, "#5f6368", 0, False),
        ("011 Deep Sets 200k+50k, s1", _ref / "out_dec200_g_s1" if _ref else None, "#5f6368", 1, False),
        ("011 SP (Ariel only) 200k+50k, s0", _ref / "out_dec200_sp_s0" if _ref else None, "#257de0", 0, True),
        ("Set Transformer 200k+50k, s0", RUN / "out_dec200_st_s0", "#6a1b9a", 0, False),
        ("Set Transformer 200k+50k, s1", RUN / "out_dec200_st_s1", "#6a1b9a", 1, False),
        ("Set Transformer SP (Ariel only) 200k+50k, s0", RUN / "out_dec200_stsp_s0", "#00a3a3", 0, True),
    ]:
        if _d is not None and (_d / "eval" / "arrays.npz").exists():
            PICK[_lab] = (_d, _c, _sd, _sp)
    _default = [k for k in ("baseline (011 model), s0", "Set Transformer 200k+50k, s0") if k in PICK]
    err_runs_pick = mo.ui.multiselect(list(PICK), value=_default, label="runs")
    err_set_pick = mo.ui.dropdown(["ariel", "A", "F", "merged"], value="ariel", label="test set")
    mo.vstack([
        mo.md("""
        ## Error histograms (all 6 parameters)
        - error = predicted (ensemble mean) − true, all 5000 spectra of the set; normalized histograms (area 1)
        - x range: 0.5–99.5 % of the errors of the selected runs (outliers outside not shown); RMSE and bias in the table below
        - the runs and set picked here are also used by the pull plots below; SP runs (Ariel only) are shown on ariel / merged only
        """),
        mo.hstack([err_runs_pick, err_set_pick], justify="start"),
    ])
    return PICK, err_runs_pick, err_set_pick


@app.cell
def _(PICK, err_runs_pick, err_set_pick, mo, np, runs):
    # predictions of the picked runs on the picked set: ensemble mean and moment-matched covariance (standardized units), truth
    from source_jax.atmo import train as _atmo_train

    mo.stop(not err_runs_pick.value, mo.md("select at least one run"))
    PICK_SET = err_set_pick.value
    _m0, _s0 = next(iter(runs.values()))["m0"], next(iter(runs.values()))["s0"]
    PICKED = {}
    for _lab in err_runs_pick.value:
        _d, _c, _sd, _sp = PICK[_lab]
        if _sp and PICK_SET not in ("ariel", "merged"):
            continue
        _a = np.load(_d / "eval" / "arrays.npz")
        _mm, _mc = _atmo_train.mixture_z(_a[f"{PICK_SET}__mu"].astype(np.float64), _a[f"{PICK_SET}__L"].astype(np.float64))
        _th = _a[f"{PICK_SET}__theta"]
        PICKED[_lab] = dict(color=_c, seed=str(_sd), err=_mm * _s0 + _m0 - _th,
                            pull=(_mm - (_th - _m0) / _s0) / np.sqrt(np.einsum("bii->bi", _mc)))
    return PICKED, PICK_SET


@app.cell
def _(INK, PARAMS, PICKED, UNITS, alt, mo, np, pl):
    mo.stop(not PICKED, mo.md("no picked run has predictions on this set"))
    _color = alt.Color("run:N", scale=alt.Scale(domain=list(PICKED), range=[v["color"] for v in PICKED.values()]),
                       legend=alt.Legend(orient="top", title=None))
    # two seeds of one model share its colour: tell them apart by the dash
    _dash = alt.StrokeDash("seed:N", scale=alt.Scale(domain=["0", "1"], range=[[1, 0], [5, 3]]), legend=None)

    def _panel(j):
        _all = np.concatenate([v["err"][:, j] for v in PICKED.values()])
        _edges = np.linspace(*np.quantile(_all, [0.005, 0.995]), 41)
        _rows = []
        for _name, _v in PICKED.items():
            _h, _ = np.histogram(_v["err"][:, j], bins=_edges, density=True)
            _rows.append(pl.DataFrame({"x": np.repeat(_edges, 2)[1:-1], "density": np.repeat(_h, 2), "run": _name, "seed": _v["seed"]}))
        _df = pl.concat(_rows).with_columns(pl.col("x").round(4), pl.col("density").round(5))
        _hist = alt.Chart(_df).mark_line(strokeWidth=1.6).encode(
            x=alt.X("x:Q", title=f"error {UNITS[j]}", scale=alt.Scale(domain=[float(_edges[0]), float(_edges[-1])], nice=False)),
            y=alt.Y("density:Q", title=None, axis=alt.Axis(labels=False, ticks=False)), color=_color, strokeDash=_dash, detail="run:N")
        _zero = alt.Chart(pl.DataFrame({"x": [0.0]})).mark_rule(color=INK, strokeDash=[2, 2]).encode(x="x:Q")
        return (_hist + _zero).properties(width=230, height=150, title=PARAMS[j])

    _stats = pl.DataFrame([
        {"run": _name, **{f"RMSE {UNITS[j]}": round(float(np.sqrt(np.mean(_v["err"][:, j] ** 2))), 3 if j else 1) for j in range(6)},
         **{f"bias {UNITS[j]}": round(float(np.mean(_v["err"][:, j])), 3 if j else 1) for j in range(6)}}
        for _name, _v in PICKED.items()])
    mo.vstack([
        alt.vconcat(alt.hconcat(*[_panel(j) for j in range(3)]), alt.hconcat(*[_panel(j) for j in range(3, 6)])),
        _stats,
    ])


@app.cell
def _(INK, PARAMS, PICKED, PICK_SET, alt, mo, np, pl):
    mo.stop(not PICKED, mo.md(""))
    _color = alt.Color("run:N", scale=alt.Scale(domain=list(PICKED), range=[v["color"] for v in PICKED.values()]),
                       legend=alt.Legend(orient="top", title=None))
    _dash = alt.StrokeDash("seed:N", scale=alt.Scale(domain=["0", "1"], range=[[1, 0], [5, 3]]), legend=None)
    _edges = np.linspace(-5, 5, 51)
    _xg = np.linspace(-5, 5, 201)
    _normal = pl.DataFrame({"x": _xg.round(3), "density": (np.exp(-0.5 * _xg**2) / np.sqrt(2 * np.pi)).round(5)})

    def _panel(j):
        _rows = []
        for _name, _v in PICKED.items():
            _h, _ = np.histogram(np.clip(_v["pull"][:, j], -4.999, 4.999), bins=_edges, density=True)
            _rows.append(pl.DataFrame({"x": np.repeat(_edges, 2)[1:-1], "density": np.repeat(_h, 2).round(5), "run": _name, "seed": _v["seed"]}))
        _hist = alt.Chart(pl.concat(_rows)).mark_line(strokeWidth=1.6).encode(
            x=alt.X("x:Q", title=f"pull {PARAMS[j]}", scale=alt.Scale(domain=[-5, 5], nice=False)),
            y=alt.Y("density:Q", title=None, axis=alt.Axis(labels=False, ticks=False)), color=_color, strokeDash=_dash, detail="run:N")
        _ref = alt.Chart(_normal).mark_line(color=INK, strokeDash=[3, 2], strokeWidth=1.2).encode(x="x:Q", y="density:Q")
        return (_ref + _hist).properties(width=230, height=150, title=PARAMS[j])

    _rows = []
    for _name, _v in PICKED.items():
        _p = _v["pull"]
        _rows.append({"run": _name,
                      **{f"w {p}": round(float(np.median(np.abs(_p[:, j])) / 0.6745), 3) for j, p in enumerate(PARAMS)},
                      **{f"mean {p}": round(float(np.mean(_p[:, j])), 3) for j, p in enumerate(PARAMS)},
                      **{f"|pull|>3 {p} %": round(100 * float(np.mean(np.abs(_p[:, j]) > 3)), 2) for j, p in enumerate(PARAMS)}})
    mo.vstack([
        mo.md(f"""
        ## Pull plots (set **{PICK_SET}**; runs as picked above)
        - pull = (predicted mean − true) / predicted σ, per parameter (ensemble Gaussian: moment-matched mixture of the 5 members)
        - well calibrated → standard normal (black dashed); **narrower = σ too large** (under-confident), **wider = σ too small** (over-confident)
        - table: **w** = median |pull| / 0.6745 (1 = calibrated; robust to outliers), mean pull (bias in units of σ), share of |pull| > 3
          (normal: 0.27 %); pulls beyond ±5 are piled into the outer bins
        """),
        alt.vconcat(alt.hconcat(*[_panel(j) for j in range(3)]), alt.hconcat(*[_panel(j) for j in range(3, 6)])),
        pl.DataFrame(_rows),
    ])


@app.cell
def _(VARIANTS, alt, mo, np, pl, runs):
    from source_jax.atmo.train import AtmoTrainConfig as _TC
    from source_jax.binning.train0a import make_schedule as _make_schedule

    _rows = []
    for (_v, _sd), _r in runs.items():
        for _h in _r["hist"]:
            _rows.append(dict(variant=VARIANTS[_v][0], seed=str(_sd), step=_h["step"], val_nll=_h["nll_ensemble"],
                              val_rbar=float(np.mean(_h["rmse_rel_prior"]))))
    _df = pl.DataFrame(_rows) if _rows else pl.DataFrame({"variant": [], "seed": [], "step": [], "val_nll": [], "val_rbar": []})
    # learning rate: one curve per distinct schedule (all runs of this slice share one)
    _scheds = {}
    for (_v, _sd), _r in runs.items():
        _tc = _r["meta"]["train_config"]
        _k = tuple(_tc[x] for x in ("lr", "lr_final", "warmup", "steps", "restarts", "restart_decay"))
        _scheds.setdefault(_k, (_tc, []))[1].append(f"{_v} s{_sd}")
    _lr_rows = []
    for _k, (_tc, _names) in _scheds.items():
        _f = _make_schedule(_TC(**_tc))
        _steps = np.arange(0, _tc["steps"] + 1, 250)
        _label = "all runs" if len(_scheds) == 1 else ", ".join(_names)
        _lr_rows += [dict(step=int(x), lr=float(_f(int(x))), schedule=_label) for x in _steps]
    _lr = pl.DataFrame(_lr_rows)
    _order = [VARIANTS[k][0] for k in VARIANTS if any(v == k for v, _ in runs)]
    _base = alt.Chart(_df).encode(
        x=alt.X("step:Q", title="step"),
        color=alt.Color("variant:N", scale=alt.Scale(domain=_order, range=[VARIANTS[k][1] for k in VARIANTS if any(v == k for v, _ in runs)]), title=None),
        strokeDash=alt.StrokeDash("seed:N", title="seed"),
    )
    _c1 = _base.mark_line(strokeWidth=1.4).encode(y=alt.Y("val_rbar:Q", title="val R̄ (raw weights)", scale=alt.Scale(zero=False))).properties(width=380, height=240)
    _c2 = _base.mark_line(strokeWidth=1.4).encode(y=alt.Y("val_nll:Q", title="val NLL (ensemble, raw weights)", scale=alt.Scale(domain=[-2.5, 1]))).properties(width=380, height=240)
    _c3 = alt.Chart(_lr).mark_line(color="#1f2a44", strokeWidth=1.6).encode(
        x=alt.X("step:Q", title="step"), y=alt.Y("lr:Q", title="learning rate", axis=alt.Axis(format=".1e")),
        detail="schedule:N", tooltip=["schedule", "step", alt.Tooltip("lr:Q", format=".2e")]).properties(width=300, height=240)
    mo.vstack([
        mo.md("""
        ## Training curves (validation: 2048 spectra on random layouts)
        - learning rate: warmup 500 steps to 2e-3, cosine to 1e-5 at 100k (the same for all runs); one step = one effective batch of 512 spectra,
          drawn fresh from the generator (no epochs: 100k steps ≈ 51M spectra on a pool of 1M layouts)
        """),
        alt.hconcat(_c1, _c2, _c3).resolve_scale(color="independent", strokeDash="independent"),
    ])


@app.cell
def _(REPO, RUN, json, np, runs):
    # step 4: the Set Transformer at 200k (cosine over 1M, stopped) + 50k linear decay, against 011's runs of record (same recipe)
    _ref = next((d for d in [REPO / "runs/2026_12_09_atmo_deepsets", REPO.parent / "Exoplanets_Marco/runs/2026_12_09_atmo_deepsets"]
                 if (d / "out_dec200_g_s0").exists()), None)

    def _read_hist(d):
        f = d / "history.jsonl"
        return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []

    def _entry(label, kind, seed, parent, branch, end):
        summ = branch / "eval" / "summary.json" if branch is not None else None
        hist = (_read_hist(parent) if parent is not None else []) + (_read_hist(branch) if branch is not None else [])
        return dict(label=label, kind=kind, seed=seed, hist=hist, end=end,
                    summary=json.loads(summ.read_text()) if summ is not None and summ.exists() else None)

    STEP4 = []
    if _ref is not None:
        for _s in (0, 1):
            STEP4.append(_entry("011 Deep Sets, 200k + 50k", "G", _s, _ref / f"out_g_s{_s}", _ref / f"out_dec200_g_s{_s}", 250000))
        STEP4.append(_entry("011 Deep Sets, 200k + 50k", "SP", 0, _ref / "out_sp_s0", _ref / "out_dec200_sp_s0", 250000))
    for _s in (0, 1):
        if ("st", _s) in runs:
            _e = _entry("Set Transformer, 100k", "G", _s, None, None, 100000)
            _e.update(hist=runs[("st", _s)]["hist"], summary=runs[("st", _s)]["summary"])
            STEP4.append(_e)
    for _s in (0, 1):
        STEP4.append(_entry("Set Transformer, 200k + 50k", "G", _s, RUN / f"out_long_st_s{_s}", RUN / f"out_dec200_st_s{_s}", 250000))
    STEP4.append(_entry("Set Transformer, 200k + 50k", "SP", 0, RUN / "out_long_stsp_s0", RUN / "out_dec200_stsp_s0", 250000))
    _ = np
    return (STEP4,)


@app.cell
def _(PARAMS, STEP4, mo, np, pl):
    _sets = ("ariel", "A", "F", "merged")

    def _rb(e, s):
        x = e["summary"]["sets"].get(s) if e["summary"] else None
        return float(np.mean(x["rmse_rel_prior"])) if x else None

    _ref = {s: np.mean([_rb(e, s) for e in STEP4 if e["label"].startswith("011") and e["kind"] == "G" and _rb(e, s) is not None] or [np.nan])
            for s in _sets}
    _rows = []
    for _e in STEP4:
        _last = _e["hist"][-1]["step"] if _e["hist"] else 0
        _row = dict(model=_e["label"], kind=_e["kind"], seed=_e["seed"],
                    status="evaluated" if _e["summary"] else (f"training: {_last // 1000}k of {_e['end'] // 1000}k" if _last else "not started"))
        for _s in _sets:
            _v = _rb(_e, _s)
            _row[f"R̄ {_s}"] = round(_v, 4) if _v is not None else None
            _row[f"Δ {_s} %"] = round(100 * (_v / _ref[_s] - 1), 2) if _v is not None and _e["kind"] == "G" and np.isfinite(_ref[_s]) else None
        _x = _e["summary"]["sets"]["ariel"] if _e["summary"] else None
        _row["NLL ariel"] = round(_x["nll"], 3) if _x else None
        for _j, _p in enumerate(PARAMS):
            _row[f"ariel {_p}"] = round(_x["rmse_rel_prior"][_j], 3) if _x else None
        _rows.append(_row)
    mo.vstack([
        mo.md("""
        ## Step 4: final model, Set Transformer at 200k + 50k decay
        - recipe of 011's results of record: cosine over 1M stopped at 200k, then 50k linear decay to 1e-5; **G** = random layouts, **SP** = Ariel bins only
        - R̄ = mean RMSE / prior sd over the 6 parameters (lower = better); Δ = vs the mean of 011's two G runs (G rows only)
        - SP is meant for the Ariel bins only: its A / F / merged values are off its binning; per-parameter columns: RMSE / prior sd on ariel
        - rows fill in when a run is evaluated (automatically at the end of each run)
        """),
        pl.DataFrame(_rows),
    ])


@app.cell
def _(STEP4, alt, np, pl):
    _rows = []
    for _e in STEP4:
        for _h in _e["hist"]:
            _rows.append(dict(model=_e["label"], kind=_e["kind"], seed=str(_e["seed"]), step=_h["step"], val_nll=round(_h["nll_ensemble"], 4),
                              val_rbar=round(float(np.mean(_h["rmse_rel_prior"])), 4)))
    _df = pl.DataFrame(_rows)
    _models = ["011 Deep Sets, 200k + 50k", "Set Transformer, 100k", "Set Transformer, 200k + 50k"]
    _color = alt.Color("model:N", scale=alt.Scale(domain=_models, range=["#9aa0a6", "#f2a6c4", "#c2185b"]), legend=alt.Legend(orient="top", title=None))
    _dash = alt.StrokeDash("seed:N", scale=alt.Scale(domain=["0", "1"], range=[[1, 0], [5, 3]]), legend=alt.Legend(orient="top", title="seed"))

    def _panel(kind, y, title, fmt):
        _d = _df.filter(pl.col("kind") == kind)
        _lo, _hi = np.quantile(_d[y].to_numpy(), [0.0, 0.9])
        return alt.Chart(_d).mark_line(strokeWidth=1.5).encode(
            x=alt.X("step:Q", title="step", axis=alt.Axis(format="~s")),
            y=alt.Y(f"{y}:Q", title=title, scale=alt.Scale(domain=[float(_lo - 0.04 * (_hi - _lo)), float(_hi)], clamp=True)),
            color=_color, strokeDash=_dash, detail="seed:N",
            tooltip=["model", "seed", "step", alt.Tooltip(f"{y}:Q", format=fmt)]).properties(width=380, height=220)

    alt.vconcat(
        alt.hconcat(_panel("G", "val_rbar", "G: val R̄ (random layouts)", ".4f"), _panel("G", "val_nll", "G: val NLL", ".3f")),
        alt.hconcat(_panel("SP", "val_rbar", "SP: val R̄ (Ariel bins)", ".4f"), _panel("SP", "val_nll", "SP: val NLL", ".3f")),
    ).properties(title=alt.TitleParams("Training curves; the decay starts at 200k (y axes clipped at the 90 % quantile: the first evaluations are off scale)",
                                       fontSize=12, fontWeight="normal"))


@app.cell
def _(POST, RICH_IDX, example_block, mo, test_spectra):
    _step4_runs = [k for k in ("011 Deep Sets, 200k + 50k", "Set Transformer", "Set Transformer, 200k + 50k") if k in POST]
    _sp6 = test_spectra("F", RICH_IDX[0:5])
    mo.vstack([
        mo.md("""
        **Step 4 on set F: the same 10 spectra as in the set F examples above** (seed 0; "Set Transformer" = 100k)
        """ + ("" if "Set Transformer, 200k + 50k" in POST else
               "\n- *Set Transformer 200k + 50k not evaluated yet: it appears here after its run (rerun this cell)*")),
        example_block(_sp6, [f"F #{s['index']}" for s in _sp6], _step4_runs),
    ])


@app.cell
def _(POST, RICH_IDX, example_block, test_spectra):
    _sp7 = test_spectra("F", RICH_IDX[5:10])
    example_block(_sp7, [f"F #{s['index']}" for s in _sp7],
                  [k for k in ("011 Deep Sets, 200k + 50k", "Set Transformer", "Set Transformer, 200k + 50k") if k in POST])


@app.cell
def _(PARAMS, RUN, STEP4, json, mo, np, pl):
    # step 5b: Ariel-only MLP on the bin values only (encoder "flat"), 100k; against the step 4 references on the Ariel bins
    FLAT = {"flat_s0": ("bin values only", 0), "flat_s1": ("bin values only", 1), "flatsig_s0": ("bin values + σ (scaling bug)", 0),
            "flatsig2_s0": ("bin values + σ (fixed)", 0), "flatsig2_s1": ("bin values + σ (fixed)", 1),
            "flatnorm_s0": ("bin values, ST normalization", 0), "flatnorm_s1": ("bin values, ST normalization", 1)}
    FLAT_HIST = {}
    _rows = []
    for _k, (_label, _seed) in FLAT.items():
        _out = RUN / f"out_{_k}"
        if (_out / "history.jsonl").exists():
            FLAT_HIST[_k] = [json.loads(l) for l in (_out / "history.jsonl").read_text().splitlines() if l.strip()]
        if not (_out / "eval" / "summary.json").exists():
            continue
        _x = json.loads((_out / "eval" / "summary.json").read_text())["sets"]["ariel"]
        _mem = [float(np.mean(m)) for m in _x["rmse_rel_prior_members"]]
        _live = [m for m in _mem if m < 0.9]  # dead members predict the prior (R̄ ≈ 1)
        _rows.append({"model": _label, "steps": "100k", "seed": _seed, "R̄ ariel": round(float(np.mean(_x["rmse_rel_prior"])), 4),
                      "NLL ariel": round(_x["nll"], 3), "members alive": f"{len(_live)} / {len(_mem)}",
                      "R̄ live members": f"{min(_live):.4f}–{max(_live):.4f}",
                      **{f"ariel {p}": round(v, 3) for p, v in zip(PARAMS, _x["rmse_rel_prior"])}})
    for _e in STEP4:
        if _e["summary"] and (_e["kind"] == "SP" or (_e["label"] == "Set Transformer, 200k + 50k" and _e["seed"] == 0)):
            _x = _e["summary"]["sets"]["ariel"]
            _mem = [float(np.mean(m)) for m in _x["rmse_rel_prior_members"]]
            _rows.append({"model": f"{_e['label']} ({_e['kind']})", "steps": "250k", "seed": _e["seed"],
                          "R̄ ariel": round(float(np.mean(_x["rmse_rel_prior"])), 4), "NLL ariel": round(_x["nll"], 3),
                          "members alive": f"{len(_mem)} / {len(_mem)}", "R̄ live members": f"{min(_mem):.4f}–{max(_mem):.4f}",
                          **{f"ariel {p}": round(v, 3) for p, v in zip(PARAMS, _x["rmse_rel_prior"])}})
    mo.vstack([
        mo.md(r"""
        ## Step 5b: Ariel-only model on the bin values only
        - Input: the 52 depths as $(\ln y + 6.0)/1.35$ (fixed constants, architecture below), no wavelengths / widths / embedding; plain MLP (350k), same head; 100k, 5 members
        - **Bin values only: R̄ 0.427 / 0.426**, ≈ 3 % worse than the Set Transformer SP (0.415; 250k, but 250k ≈ 100k); clips the gradient on ≈ 90 % of the late steps
        - **Same MLP on the Set Transformer's normalization** ($(y/c - 1)/s$ plus $\ln c$, $\ln s$): **R̄ 0.416 / 0.416**, +0.3 % vs ST SP, never clips
          → the 3 % gap was the **normalization, not the embedding**; on a fixed binning embedding vs plain MLP makes no difference
        - **Bin values + σ, fixed scaling** ($(\ln\sigma + 10.4)/1.5$): R̄ 0.439 / 0.437, *worse* than without σ; still clips ≈ 90 % → says
          more about the badly conditioned raw-depth inputs than about σ (σ carries **one number per spectrum**, its level)
        - Bin values + σ, first run: scaling bug (σ with the depth constants) → 2 of 5 members dead; not interpretable
        """),
        pl.DataFrame(_rows),
    ])
    return (FLAT_HIST,)


@app.cell
def _(DeepSetsGaussian, RUN, SetConfig, eqx, jax, json, mo, np, pl):
    # architecture of the bin-values-only model, rebuilt from the run's own config (layer sizes and parameter counts are read off the model)
    _meta = json.loads((RUN / "out_flat_s0" / "meta.json").read_text())
    _cfg = SetConfig(**_meta["set_config"])
    _net = DeepSetsGaussian(_cfg, key=jax.random.PRNGKey(0))
    _tc = _meta["train_config"]

    def _n(_m):
        return sum(int(np.prod(_a.shape)) for _a in jax.tree_util.tree_leaves(eqx.filter(_m, eqx.is_array)))

    _rows = []
    for _part, _mlp in (("encoder MLP", _net.enc), ("ρ MLP", _net.rho)):
        for _i, _lin in enumerate(_mlp.layers):
            _last = _i == len(_mlp.layers) - 1
            _rows.append({"block": _part, "layer": f"Linear {_lin.in_features} → {_lin.out_features}",
                          "activation": "none" if _last else "GELU", "parameters": _n(_lin)})
    _rows.append({"block": "total", "layer": "", "activation": "", "parameters": _n(_net)})
    _d = _cfg.d_out
    mo.vstack([
        mo.md(rf"""
        ### Architecture of the bin-values-only model (`encoder = "flat"`, run `out_flat_s0`)
        - **Input**: the {_cfg.n_flat} binned depths $y_i$ of the fixed Ariel binning, λ-sorted, nothing else (no σ, λ, widths)
        - **Normalization**: one fixed elementwise map, the same for every spectrum:
          $x_i = (\ln y_i - \mu_c)\,/\,s_c$ with $\mu_c = -6.0$, $s_c = 1.35$ (mean and sd of $\ln c$, $c$ = mean depth, over 4000 generator
          spectra; constants `LOGC_CENTRE`, `LOGC_SCALE`)
          - *no* per-spectrum normalization (no division by $c$, no amplitude $s$, unlike the Set Transformer inputs)
          - so $x$ is dominated by the common level: sd of the level over spectra ≈ 0.95, spread of the shape within a spectrum ≈ 0.04
        - **Network**: MLP {_cfg.n_flat} → {_cfg.rho_width} ×{_cfg.phi_depth} → {_cfg.d_model} (GELU), then ρ: MLP {_cfg.d_model} →
          {_cfg.rho_width} ×{_cfg.rho_depth} → {_d + _cfg.n_tril} (GELU); no LayerNorm, no residuals
        - **Head** (same as all models, "bounded"): outputs = mean $\mu$ ({_d}) + {_cfg.n_tril} entries of $L = D\,U$;
          $D = \mathrm{{softplus}}(\cdot) + {_cfg.min_diag}$, $U$ unit lower-triangular with off-diagonals ${_cfg.offdiag_max:g}\tanh(\cdot/{_cfg.offdiag_max:g})$;
          covariance $L L^\top$
        - **Targets**: prior-standardized, $z = (\theta - m_0)/s_0$ (prior mean / sd per parameter); metrics in original units
        - **Loss**: Gaussian NLL $\tfrac12 q + \sum \ln D_{{jj}}$, $q = |L^{{-1}}(z-\mu)|^2$, logarithmic above $q = {_tc['nll_q_cap']:g}$
        - **Training**: {_tc['n_members']} members (ensemble = moment-matched mixture), {_tc['steps'] // 1000}k steps, batch
          {_tc['batch_size']} × {_tc['grad_accum']}, AdamW lr {_tc['lr']:g} (warmup {_tc['warmup']}, cosine to {_tc['lr_final']:g}),
          weight decay {_tc['weight_decay']:g}, gradient clip {_tc['grad_clip']:g}, fresh generator spectra (pool {_tc['pool_size'] // 10**6}M)
        - Variant `flat_norm` (`out_flatnorm_s*`): the Set Transformer's normalization instead, $(y_i/c - 1)/s$ with $c$, $s$ = mean and sd of
          the depths weighted by bin width in $\ln\lambda$, plus $(\ln c + 6.0)/1.35$ and $(\ln s + 4.0)/1.33$ (input 54); rest identical
        - Variant `flat_sigma`: also the 52 $\ln\sigma_i$ as a second block (input 104); fixed runs `out_flatsig2_s*`:
          $(\ln\sigma_i + 10.4)/1.5$; first run `out_flatsig_s0`: the depth constants (bug)
        """),
        pl.DataFrame(_rows),
    ])


@app.cell
def _(RUN, json, mo, np, pl):
    # bigger Set Transformer (night 2026-12-13/14): final weights, ensemble of the 4 live members (member 4 died before 5k)
    _live = json.loads((RUN / "out_stbig_s0" / "eval" / "ensemble_last_live4.json").read_text())
    _rows = []
    for _s in ("ariel", "A", "F", "merged"):
        _ref = [json.loads((RUN / f"out_st_s{_sd}" / "eval" / "summary.json").read_text())["sets"][_s] for _sd in (0, 1)]
        _st = float(np.mean([np.mean(_r["rmse_rel_prior"]) for _r in _ref]))
        _rows.append({"set": _s, "R̄ big ST (4 live members)": round(_live[_s]["R"], 4), "R̄ ST 100k (2 seeds)": round(_st, 4),
                      "Δ %": round(100 * (_live[_s]["R"] / _st - 1), 2), "NLL big ST": round(_live[_s]["nll"], 2)})
    mo.vstack([
        mo.md(r"""
        ## Bigger Set Transformer (d 256, 4 layers, 8 heads; 2.78M vs 604k parameters), 100k, seed 0
        - **No real gain: ariel −0.4 %, A −0.2 %, F 0.0 %, merged −0.5 %** vs the 604k Set Transformer at 100k → more evidence for a floor
        - 1 of 5 members died before step 5k (predicts the prior); the table uses the **final weights of the 4 live members**
          (the run's own selection by ensemble NLL picked step 25k because of the dead member)
        - Cost: ≈ 0.2 s/step alone (micro-batches 64 × 8; 128 runs out of GPU memory), 6.7 h incl. 1 h sharing the GPU
        """),
        pl.DataFrame(_rows),
    ])


@app.cell
def _(FLAT_HIST, alt, np, pl):
    _rows = []
    for _k, _hist in FLAT_HIST.items():
        for _h in _hist:
            _rows.append(dict(run=_k, step=_h["step"], val_rbar=round(float(np.mean(_h["rmse_rel_prior"])), 4),
                              clipped=round(100 * _h["frac_clipped"], 1)))
    _df = pl.DataFrame(_rows)
    _color = alt.Color("run:N", scale=alt.Scale(domain=["flat_s0", "flat_s1", "flatsig_s0", "flatsig2_s0", "flatsig2_s1", "flatnorm_s0", "flatnorm_s1"],
                                                 range=["#1f77b4", "#6baed6", "#d62728", "#e6550d", "#fdae6b", "#31a354", "#a1d99b"]),
                       legend=alt.Legend(orient="top", title=None))

    def _panel(y, title, fmt):
        return alt.Chart(_df).mark_line(point=True, strokeWidth=1.5).encode(
            x=alt.X("step:Q", title="step", axis=alt.Axis(format="~s")), y=alt.Y(f"{y}:Q", title=title), color=_color,
            tooltip=["run", "step", alt.Tooltip(f"{y}:Q", format=fmt)]).properties(width=380, height=220)

    alt.hconcat(_panel("val_rbar", "val R̄ (ensemble, Ariel bins)", ".4f"), _panel("clipped", "clipped steps (%)", ".1f")).properties(
        title=alt.TitleParams("Step 5b training curves (flatsig: two dead members pull the ensemble up)", fontSize=12, fontWeight="normal"))


@app.cell
def _(PARAMS, VARIANTS, mo, np, pl, runs):
    _rows = []
    for (_v, _sd), _r in runs.items():
        for _s in ("ariel", "A", "F"):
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
