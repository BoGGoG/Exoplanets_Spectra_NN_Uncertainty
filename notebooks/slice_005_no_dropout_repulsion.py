import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    import sys
    from itertools import combinations
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl
    from scipy.stats import rankdata

    # run from the repo root regardless of where marimo was started
    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))

    from source_jax.eval.metrics import calibration_curve, combine, fit_variance_scale, reliability, summary

    _ = alt.data_transformers.disable_max_rows()
    return (
        Path,
        alt,
        calibration_curve,
        combinations,
        combine,
        fit_variance_scale,
        json,
        mo,
        np,
        pl,
        rankdata,
        reliability,
        summary,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Slice 005: ensembles and repulsion without dropout

    Two checks on the trained slice 002 networks showed that dropout (p = 0.1) makes every network's $\sigma_i$ too wide, and that the
    repulsion kernel mostly acted on dropout noise. This notebook shows the checks, the ensembles trained **without** dropout
    (M = 10 networks, 67,768 noise-free training spectra, 123 epochs, otherwise as in slice 002) and the repulsion scan.

    Runs are discovered in `runs/2026_11_24_nodropout/out/` when the notebook runs: re-run it to include new results.
    Section 9 reads the learning rate schedule tests from `runs/2026_11_25_lr_schedule/out/`; sections 10 and 11 the grouped split and the N_train scan
    (`runs/2026_11_25_grouped_split`, `runs/2026_11_26_ntrain_scan`; their `checks/evaluate.py` write the json files read here).
    Reference with dropout: `runs/2026_11_11_jax_ensemble/out/beta0_seed0`. Test set: 21,178 spectra; original units unless noted.
    **Pull** = (prediction − truth) / σ; width 1 and 68% coverage of 0.683 mean calibrated. (a) = standard combination,
    (a+d) = one variance factor per target fitted on the validation set.
    """)


@app.cell
def _(Path, json):
    # discover runs: finished = predictions and meta exist
    REF = "runs/2026_11_11_jax_ensemble/out/beta0_seed0"
    TARGETS = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]

    def describe(d):
        _cfg = json.loads((d / "config_resolved.json").read_text())
        _t, _drop = _cfg["train"], _cfg["model"]["dropout"]
        _beta = float(_t["beta"])
        _space = _t["repulsion_space"] if _beta > 0 else "none"
        _name = f"β=0, dropout {_drop:g}" if _drop > 0 else ("β=0" if _beta == 0 else f"β={_beta:g} {_space}")
        _name += " +head" if _t.get("global_sigma", False) else ""
        _hist = (d / "history.jsonl").read_text().splitlines() if (d / "history.jsonl").exists() else []
        return dict(
            run=f"{_name} (s{_t['seed']})", path=str(d), dropout=_drop, beta=_beta, space=_space, head=bool(_t.get("global_sigma", False)), seed=_t["seed"],
            epochs_done=len(_hist), epochs=_t["epochs"], finished=(d / "predictions_test.npz").exists() and (d / "meta.json").exists(),
        )

    found = [describe(Path(REF))] + sorted(
        (describe(_d) for _d in Path("runs/2026_11_24_nodropout/out").glob("*/") if (_d / "config_resolved.json").exists()),
        key=lambda r: (r["beta"], r["head"], r["seed"]),
    )
    runs = [r for r in found if r["finished"]]
    return TARGETS, found, runs


@app.cell
def _(found, mo, pl):
    _rows = [dict(run=r["run"], epochs=f"{r['epochs_done']}/{r['epochs']}", status="finished" if r["finished"] else "running / not finished") for r in found]
    mo.vstack([mo.md("## Runs"), mo.ui.table(pl.DataFrame(_rows), selection=None)])


@app.cell
def _(
    Path,
    TARGETS,
    combinations,
    combine,
    fit_variance_scale,
    json,
    np,
    rankdata,
    runs,
    summary,
):
    # all metrics per run; _load keeps the arrays needed for the curves below
    def _spearman_members(e):
        _rk = np.stack([[rankdata(e[a, :, j]) for a in range(len(e))] for j in range(6)])
        return np.array([np.mean([np.corrcoef(_rk[j, a], _rk[j, b])[0, 1] for a, b in combinations(range(len(e)), 2)]) for j in range(6)])

    results, preds = {}, {}
    for _r in runs:
        _d = Path(_r["path"])
        _meta = json.loads((_d / "meta.json").read_text())
        _hist = [json.loads(line) for line in (_d / "history.jsonl").read_text().splitlines()]
        _v, _t = np.load(_d / "predictions_val.npz"), np.load(_d / "predictions_test.npz")
        _pv, _yv = _v["predictions"].astype(float), _v["labels"].astype(float)
        _p, _y = _t["predictions"].astype(float), _t["labels"].astype(float)
        _m = _p.shape[0]
        _e = _p[..., 0] - _y
        _pull = _e / np.sqrt(_p[..., 1])
        _ev = _pv[..., 0] - _yv
        _k = fit_variance_scale(_pv, _yv)
        _sa, _sd = summary(_p, _y), summary(_p, _y, var_scale=_k)
        _get = lambda s, key: np.array([s[key][t] for t in TARGETS])  # noqa: E731
        _c = combine(_p)
        results[_r["run"]] = dict(
            meta=_r, member_nll=np.array(_meta["best_val_nll"][:_m]), best_epoch=_meta["best_epoch"][:_m],
            train_nll=[np.mean(h["train_nll"][:_m]) for h in _hist], val_nll=[np.mean(h["val_nll"][:_m]) for h in _hist],
            member_pull=_pull.std((0, 1)), member_cov=(np.abs(_pull) <= 1).mean((0, 1)), member_pull_val=(_ev / np.sqrt(_pv[..., 1])).std((0, 1)),
            ens_pull=_get(_sa, "pull_tot_std"), cov_a=_get(_sa, "cov0.683"), cov_ad=_get(_sd, "cov0.683"), pull_ad=_get(_sd, "pull_tot_std"),
            ence_a=_get(_sa, "ence"), ence_ad=_get(_sd, "ence"), nll_ad=_get(_sd, "nll"), rmse=_get(_sa, "rmse"), mae=_get(_sa, "mae"),
            ratio=_get(_sa, "sig_stat/sig_syst"), stat_pull=_get(_sa, "pull_stat_std"), corr=_spearman_members(_e),
            member_rmse=np.sqrt((_e**2).mean(1)),
            rmse_gain=np.sqrt(((_c["mu"] - _y) ** 2).mean(0)) / np.sqrt((_e**2).mean(1)).mean(0),
        )
        preds[_r["run"]] = dict(p=_p, y=_y, k=_k, sigma2_global=_t["sigma2_global"] if "sigma2_global" in _t.files else None,
                                sigma2_global_val=_v["sigma2_global"] if "sigma2_global" in _v.files else None, pv=_pv, yv=_yv)
    nodrop0 = [k for k, v in results.items() if v["meta"]["dropout"] == 0 and v["meta"]["beta"] == 0 and not v["meta"]["head"]]
    ref_run = next(k for k, v in results.items() if v["meta"]["dropout"] > 0)
    SPACES = ["mu", "mu_logs2", "loglik"]
    return SPACES, nodrop0, preds, ref_run, results


@app.cell
def _(Path, TARGETS, alt, json, mo, pl):
    # check 1: pulls of the trained dropout networks with dropout on / off
    _d = [m for m in json.loads(Path("runs/2026_11_24_nodropout/out/checks/dropout_modes.json").read_text()) if m["split"] == "val"]
    _rows = [dict(mode=m["mode"], target=t, pull=v) for m in _d for t, v in zip(TARGETS, m["pull_std"])]
    _order = [m["mode"] for m in _d]
    check_dropout = alt.layer(
        alt.Chart(pl.DataFrame({"y": [1.0]})).mark_rule(strokeDash=[5, 4]).encode(y="y:Q"),
        alt.Chart(pl.DataFrame(_rows)).mark_point(filled=True, size=90).encode(
            x=alt.X("target:N", sort=TARGETS, title=None), xOffset=alt.XOffset("mode:N", sort=_order),
            y=alt.Y("pull:Q", title="member pull width (validation)", scale=alt.Scale(domain=[0, 1.15])),
            color=alt.Color("mode:N", sort=_order, title=None, scale=alt.Scale(domain=_order, range=["#2a6fb0", "#7a7a7a", "#d9780f", "#6f42a8"])),
            shape=alt.Shape("mode:N", sort=_order, title=None, scale=alt.Scale(domain=_order)), tooltip=["mode", "target", alt.Tooltip("pull:Q", format=".3f")],
        ),
    ).properties(width=520, height=300, title="Trained with dropout: pull width depends on whether dropout is on")
    mo.vstack([
        mo.md(r"""
        ## 1. Why the error bars were too wide: dropout

        The same trained networks (dropout 0.1, β = 0), no training. With dropout **on**, as in training, the pulls have width 1: σ is calibrated
        for dropout-noisy predictions. At evaluation the noise is gone but σ is not, so the pull width is only 0.3–0.5. BatchNorm is not the cause.
        """),
        check_dropout,
    ])


@app.cell
def _(Path, TARGETS, alt, json, mo, pl):
    # check 2: what the repulsion kernel sees
    _k = json.loads(Path("runs/2026_11_24_nodropout/out/checks/kernel_spread.json").read_text())
    _rows = [dict(case=f"{x['run']}, {x['mode']}", target=t, spread=v) for x in _k for t, v in zip(TARGETS, x["median_std"])]
    _order = [f"{x['run']}, {x['mode']}" for x in _k]
    spread_chart = alt.Chart(pl.DataFrame(_rows)).mark_point(filled=True, size=90).encode(
        x=alt.X("target:N", sort=TARGETS, title=None), xOffset=alt.XOffset("case:N", sort=_order),
        y=alt.Y("spread:Q", scale=alt.Scale(type="log"), title="median spread of member μ (standardized)"),
        color=alt.Color("case:N", sort=_order, title=None, scale=alt.Scale(domain=_order, range=["#7a7a7a", "#d9780f", "#2a6fb0", "#6f42a8"])),
        shape=alt.Shape("case:N", sort=_order, title=None, scale=alt.Scale(domain=_order)), tooltip=["case", "target", alt.Tooltip("spread:Q", format=".4f")],
    ).properties(width=520, height=300, title="Spread between members, in training mode and at evaluation")
    _h = pl.DataFrame([dict(run=x["run"], mode=x["mode"], h_mu=x["h"]["mu"], h_loglik=x["h"]["loglik"]) for x in _k])
    mo.vstack([
        mo.md(r"""
        ## 2. The repulsion kernel saw dropout noise

        With dropout the spread in training mode is 7–9 times the real one (at evaluation), and the kernel bandwidth h is 40–160 times larger.
        So the slice 002 scan tested repulsion between noise samples. Without dropout, training mode and evaluation differ only by about 1.2×.
        """),
        spread_chart,
        mo.ui.table(_h, selection=None),
    ])


@app.cell
def _(alt, mo, nodrop0, pl, ref_run, results):
    # training curves
    _rows = []
    for _run in [ref_run, *nodrop0]:
        _r = results[_run]
        for _kind in ("train_nll", "val_nll"):
            _rows += [dict(run=_run, kind="training" if _kind == "train_nll" else "validation", epoch=i, nll=float(x)) for i, x in enumerate(_r[_kind])]
    nll_chart = alt.Chart(pl.DataFrame(_rows)).mark_line(clip=True).encode(
        x=alt.X("epoch:Q"), y=alt.Y("nll:Q", title="NLL, mean of members (standardized)", scale=alt.Scale(domain=[-28, -8])),
        color=alt.Color("run:N", title=None, sort=[ref_run, *nodrop0], scale=alt.Scale(domain=[ref_run, *nodrop0], range=["#7a7a7a", "#2a6fb0", "#12876f", "#c2185b"])),
        strokeDash=alt.StrokeDash("kind:N", title=None), tooltip=["run", "kind", "epoch", alt.Tooltip("nll:Q", format=".2f")],
    ).properties(width=620, height=320)
    _n = [results[r]["member_nll"].mean() for r in nodrop0]
    mo.vstack([
        mo.md(f"""
        ## 3. Without dropout the networks fit much better

        Member validation NLL (best epoch): **{results[ref_run]['member_nll'].mean():.2f}** with dropout, **{min(_n):.2f} to {max(_n):.2f}** without (seeds 0–2).
        The last epoch differs by only {min(results[r]['val_nll'][-1] - results[r]['train_nll'][-1] for r in nodrop0):.2f} to {max(results[r]['val_nll'][-1] - results[r]['train_nll'][-1] for r in nodrop0):.2f} between training and validation NLL: little overfitting. Best epochs:
        {', '.join(str(sorted(set(results[r]['best_epoch']))) for r in nodrop0)}.
        """),
        nll_chart,
    ])


@app.cell
def _(TARGETS, alt, mo, nodrop0, pl, ref_run, results):
    # pull widths of members and ensemble, RMSE
    _order = [ref_run, *nodrop0]
    _rows = []
    for _run in _order:
        for _kind, _key in (("single members", "member_pull"), ("ensemble (a)", "ens_pull"), ("ensemble (a+d)", "pull_ad")):
            _rows += [dict(run=_run, kind=_kind, target=t, pull=float(v)) for t, v in zip(TARGETS, results[_run][_key])]
    _pal = alt.Scale(domain=_order, range=["#7a7a7a", "#2a6fb0", "#12876f", "#c2185b"])
    pull_chart = alt.layer(
        alt.Chart().mark_rule(strokeDash=[5, 4]).encode(y=alt.datum(1)),
        alt.Chart().mark_point(filled=True, size=70).encode(
            x=alt.X("target:N", sort=TARGETS, title=None), xOffset=alt.XOffset("run:N", sort=_order),
            y=alt.Y("pull:Q", title="pull width (test)"), color=alt.Color("run:N", sort=_order, title=None, scale=_pal), shape=alt.Shape("run:N", sort=_order, title=None, scale=alt.Scale(domain=_order)),
            tooltip=["run", "kind", "target", alt.Tooltip("pull:Q", format=".3f")],
        ),
        data=pl.DataFrame(_rows),
    ).properties(width=260, height=260).facet(column=alt.Column("kind:N", sort=["single members", "ensemble (a)", "ensemble (a+d)"], title=None))
    _rmse = [dict(run=_run, target=t, ratio=float(v / w)) for _run in nodrop0 for t, v, w in zip(TARGETS, results[_run]["rmse"], results[ref_run]["rmse"])]
    rmse_chart = alt.layer(
        alt.Chart().mark_rule(strokeDash=[5, 4]).encode(y=alt.datum(1)),
        alt.Chart().mark_point(filled=True, size=80).encode(
            x=alt.X("target:N", sort=TARGETS, title=None), xOffset=alt.XOffset("run:N", sort=nodrop0),
            y=alt.Y("ratio:Q", title="RMSE without / with dropout (test)", scale=alt.Scale(domain=[0, 1.1])),
            color=alt.Color("run:N", sort=_order, title=None, scale=_pal), shape=alt.Shape("run:N", sort=_order, title=None, scale=alt.Scale(domain=_order)),
            tooltip=["run", "target", alt.Tooltip("ratio:Q", format=".3f")],
        ),
        data=pl.DataFrame(_rmse),
    ).properties(width=400, height=260, title="Accuracy of the ensemble mean")
    mo.vstack([
        mo.md(r"""
        ## 4. Calibration and accuracy

        Single members are calibrated without dropout (pull width ≈ 1). The **ensemble** with the standard combination (a) is still too wide, but for a
        new reason: the members' errors are only partly correlated, so the mean beats a single member, while averaging the $\sigma_i^2$ keeps the
        single-member width (the effect of Bahl et al. 2026). One factor per target (a+d) corrects the average width.
        """),
        pull_chart,
        rmse_chart,
    ])


@app.cell
def _(alt, calibration_curve, combine, mo, nodrop0, np, pl, preds, ref_run):
    # coverage curves (mean over the targets and, for the runs without dropout, over seeds)
    _rows = []
    for _label, _group, _scaled in (("with dropout (a)", [ref_run], False), ("no dropout (a)", nodrop0, False), ("no dropout (a+d)", nodrop0, True)):
        _curves = []
        for _run in _group:
            _q = preds[_run]
            _c = combine(_q["p"], var_scale=_q["k"] if _scaled else None)
            _g, _emp = calibration_curve(_c["mu"], _c["s2_tot"], _q["y"])
            _curves.append(_emp)
        _e = np.mean(_curves, axis=0)
        _rows += [dict(variant=_label, nominal=float(a), observed=float(b.mean()), lo=float(b.min()), hi=float(b.max())) for a, b in zip(_g, _e)]
    _order = ["with dropout (a)", "no dropout (a)", "no dropout (a+d)"]
    _cov = pl.DataFrame(_rows)
    _base = alt.Chart(_cov).encode(x=alt.X("nominal:Q", title="nominal coverage", scale=alt.Scale(domain=[0, 1])))
    _col = alt.Scale(domain=_order, range=["#7a7a7a", "#2a6fb0", "#d9780f"])
    coverage_chart = alt.layer(
        alt.Chart(pl.DataFrame({"x": [0.0, 1.0]})).mark_line(color="black", strokeDash=[5, 4], strokeWidth=1).encode(x="x:Q", y=alt.Y("x:Q")),
        _base.mark_area(opacity=0.18).encode(y="lo:Q", y2="hi:Q", fill=alt.Fill("variant:N", scale=_col, legend=None)),
        _base.mark_line().encode(y=alt.Y("observed:Q", title="observed coverage"), color=alt.Color("variant:N", sort=_order, scale=_col, title=None),
                                 tooltip=["variant", alt.Tooltip("nominal:Q", format=".2f"), alt.Tooltip("observed:Q", format=".3f")]),
    ).properties(width=360, height=340, title="Coverage (line: mean of 6 targets, band: range)")
    mo.vstack([
        mo.md(r"""
        ## 5. Coverage

        Coverage: how often the truth falls inside the error bar. For each nominal probability (x axis; e.g. 0.683 for ±1σ) the interval that should contain the
        truth that often is drawn around each prediction; the y axis is the fraction of test spectra where it actually does. On the diagonal = calibrated,
        above = error bars too wide, below = too narrow.
        """),
        coverage_chart,
    ])


@app.cell
def _(TARGETS, alt, mo, nodrop0, pl, ref_run, results):
    # ENCE and diversity
    _order = [ref_run, *nodrop0]
    _col = alt.Scale(domain=_order, range=["#7a7a7a", "#2a6fb0", "#12876f", "#c2185b"])

    def panel(key, title, rule=None):
        _df = pl.DataFrame([dict(run=r, target=t, value=float(v)) for r in _order for t, v in zip(TARGETS, results[r][key])])
        _pts = alt.Chart(_df).mark_point(filled=True, size=70).encode(
            x=alt.X("target:N", sort=TARGETS, title=None), xOffset=alt.XOffset("run:N", sort=_order), y=alt.Y("value:Q", title=title),
            color=alt.Color("run:N", sort=_order, title=None, scale=_col), shape=alt.Shape("run:N", sort=_order, title=None, scale=alt.Scale(domain=_order)),
            tooltip=["run", "target", alt.Tooltip("value:Q", format=".3f")],
        )
        _out = _pts if rule is None else alt.layer(alt.Chart(pl.DataFrame({"y": [rule]})).mark_rule(strokeDash=[5, 4]).encode(y="y:Q"), _pts)
        return _out.properties(width=300, height=250)

    diversity_chart = alt.hconcat(panel("ence_ad", "ENCE, (a+d)"), panel("ratio", "σ_stat / σ_syst"), panel("stat_pull", "stat. pull width", 1.0), panel("corr", "member error correlation (Spearman)"))
    mo.vstack([
        mo.md(r"""
        ## 6. Spread and per-spectrum calibration

        **ENCE** (expected normalized calibration error) asks whether σ is right for easy *and* hard spectra, not only on average: sort the spectra by their σ
        into 15 equal groups, compare the claimed σ (root mean σ²) with the actual RMSE in each group, and average |claimed − actual| / claimed.
        0 = right in every group; 0.1 = off by 10 % on average. Look for low values; the pull width can be 1 while ENCE is high (too wide for easy, too narrow for hard spectra).

        ENCE drops strongly with the single factor per target. The members disagree more than with dropout (σ_stat/σ_syst
        larger, errors less correlated), but σ_stat is still too small for the member error (stat. pull width 1.5–2.6, ideal 1).
        """),
        diversity_chart,
    ])


@app.cell
def _(SPACES, TARGETS, alt, mo, nodrop0, np, pl, results):
    # beta scan without dropout: against the spread of the beta = 0 seeds
    _base = np.array([results[r]["member_nll"].mean() for r in nodrop0])
    _ref = float(_base.mean())
    _by_seed = {results[r]["meta"]["seed"]: results[r]["member_nll"].mean() for r in nodrop0}
    _scan_runs = [k for k, v in results.items() if v["meta"]["dropout"] == 0 and v["meta"]["beta"] > 0 and not v["meta"]["head"]]
    _scan = [
        dict(run=k, beta=results[k]["meta"]["beta"], space=results[k]["meta"]["space"], d_nll=float(results[k]["member_nll"].mean() - _ref),
             d_same_seed=float(results[k]["member_nll"].mean() - _by_seed[results[k]["meta"]["seed"]]), seed=results[k]["meta"]["seed"])
        for k in _scan_runs
    ]
    _band = pl.DataFrame({"lo": [float(_base.min() - _ref)], "hi": [float(_base.max() - _ref)]})
    if _scan:
        _dom = alt.Scale(domain=SPACES, range=["#2a6fb0", "#12876f", "#c2185b"])
        # symlog: linear near 0, so that the small differences stay visible next to the broken beta = 1e5
        scan_chart = alt.layer(
            alt.Chart(_band).mark_rect(opacity=0.25, color="#7a7a7a").encode(
                y=alt.Y("lo:Q", title="Δ member val NLL (vs mean of β = 0)", scale=alt.Scale(type="symlog", constant=0.05)), y2="hi:Q"
            ),
            alt.Chart(pl.DataFrame(_scan)).mark_point(filled=True, size=110).encode(
                x=alt.X("beta:Q", scale=alt.Scale(type="log", domain=[60, 2e5]), title="β"), y="d_nll:Q", color=alt.Color("space:N", scale=_dom),
                tooltip=["run", alt.Tooltip("d_nll:Q", format=".3f"), alt.Tooltip("d_same_seed:Q", format=".3f")],
            ),
        ).properties(width=420, height=300, title="Validation NLL, lower is better (symlog axis)")
        _ratio = pl.DataFrame([dict(run=k, target=t, ratio=float(v)) for k in [*nodrop0, *_scan_runs] for t, v in zip(TARGETS, results[k]["ratio"])])
        ratio_chart = alt.Chart(_ratio).mark_point(filled=True, size=70).encode(
            x=alt.X("target:N", sort=TARGETS, title=None), xOffset=alt.XOffset("run:N", sort=[*nodrop0, *_scan_runs]),
            y=alt.Y("ratio:Q", title="σ_stat / σ_syst (test)", scale=alt.Scale(type="log")),
            color=alt.Color("run:N", title=None, sort=[*nodrop0, *_scan_runs], scale=alt.Scale(scheme="viridis")),
            tooltip=["run", "target", alt.Tooltip("ratio:Q", format=".3f")],
        ).properties(width=420, height=300, title="Ensemble spread (log axis)")
        _fmt = lambda a: f"{a.min():.2f}–{a.max():.2f}"  # noqa: E731
        scan_table = pl.DataFrame([
            {"run": k, "member val NLL": round(float(results[k]["member_nll"].mean()), 3),
             "Δ to β=0, same seed": round(float(results[k]["member_nll"].mean() - _by_seed[results[k]["meta"]["seed"]]), 3),
             "member pull": _fmt(results[k]["member_pull"]), "σ_stat/σ_syst": _fmt(results[k]["ratio"]), "error corr.": _fmt(results[k]["corr"]),
             "worst member RMSE CO2": round(float(results[k]["member_rmse"][:, 2].max()), 3), "worst member RMSE NH3": round(float(results[k]["member_rmse"][:, 5].max()), 3)}
            for k in [*nodrop0, *_scan_runs]
        ])
        _out = mo.vstack([mo.hstack([scan_chart, ratio_chart], justify="start"), mo.ui.table(scan_table, selection=None)])
    else:
        _out = mo.md("*No finished β > 0 run found.*")
    mo.vstack([
        mo.md(f"""
        ## 7. Repulsion without dropout

        Grey band: range of the three β = 0 seeds ({_base.min():.2f} to {_base.max():.2f}); a β counts as helping only if its gain exceeds this spread,
        in 3 seeds (criterion fixed before the results). One seed per β: **no β is better by more than the spread** at seed 0. A second rule, also fixed beforehand (slice 005),
        asks for a stat. pull width clearly below β = 0 with an NLL within 0.04 of it: no run passes it either (loglik 3e4 misses on the NLL, μ 1e3 on the spread).
        At β = 1e5 (loglik) and 1e4 (μ) single members break. Repulsion at full N_train is closed (2026-11-25).
        """),
        _out,
    ])


@app.cell
def _(
    TARGETS,
    combine,
    fit_variance_scale,
    np,
    pl,
    preds,
    reliability,
    results,
):
    # global head: (c), (c+d) against (a), (a+d) of the SAME run (same members); factors fitted on validation
    _rows = []
    for _run, _q in preds.items():
        if _q["sigma2_global"] is None:
            continue
        _k_head = fit_variance_scale(_q["pv"], _q["yv"], s2_syst_global=_q["sigma2_global_val"])
        for _name, _test_kw, _val_kw in (
            ("a", {}, {}),
            ("a+d", dict(var_scale=_q["k"]), dict(var_scale=_q["k"])),
            ("c", dict(s2_syst_global=_q["sigma2_global"]), dict(s2_syst_global=_q["sigma2_global_val"])),
            ("c+d", dict(s2_syst_global=_q["sigma2_global"], var_scale=_k_head), dict(s2_syst_global=_q["sigma2_global_val"], var_scale=_k_head)),
        ):
            for _split, _pred, _true, _kw in (("val", _q["pv"], _q["yv"], _val_kw), ("test", _q["p"], _q["y"], _test_kw)):
                _c = combine(_pred, **_kw)
                _z = (_c["mu"] - _true) / np.sqrt(_c["s2_tot"])
                for _j, _t in enumerate(TARGETS):
                    _rows.append(dict(
                        run=_run, seed=results[_run]["meta"]["seed"], split=_split, variant=_name, target=_t, pull=float(_z[:, _j].std()),
                        cov68=float((np.abs(_z[:, _j]) <= 1).mean()), ence=float(reliability(_c["mu"][:, _j], _c["s2_tot"][:, _j], _true[:, _j])["ence"]),
                        nll=float((0.5 * np.log(2 * np.pi * _c["s2_tot"][:, _j]) + 0.5 * _z[:, _j] ** 2).mean()),
                    ))
        _hp = ((combine(_q["p"])["mu"] - _q["y"]) / np.sqrt(_q["sigma2_global"])).std(0)
        _rows += [dict(run=_run, seed=results[_run]["meta"]["seed"], split="test", variant="head only", target=_t, pull=float(_v), cov68=None, ence=None, nll=None) for _t, _v in zip(TARGETS, _hp)]
    head_df = pl.DataFrame(_rows) if _rows else None
    return (head_df,)


@app.cell
def _(TARGETS, alt, head_df, mo, pl):
    if head_df is None:
        head_paired, _out, _txt = None, mo.md("*No run with the global head finished yet.*"), ""
    else:
        # paired: same members, same split; difference (c+d) - (a+d)
        _w = head_df.filter(pl.col("variant").is_in(["a+d", "c+d"])).pivot(on="variant", index=["seed", "split", "target"], values=["ence", "nll"])
        head_paired = _w.with_columns((pl.col("ence_c+d") - pl.col("ence_a+d")).alias("d_ence"), (pl.col("nll_c+d") - pl.col("nll_a+d")).alias("d_nll"))
        _n = {sp: head_paired.filter(pl.col("split") == sp) for sp in ("val", "test")}
        _seeds = sorted(head_df["seed"].unique().to_list())
        _line = lambda sp, col: f"{int((_n[sp][col] < 0).sum())} of {len(_n[sp])}"  # noqa: E731
        _c = head_df.filter((pl.col("variant") == "c") & (pl.col("split") == "test"))
        _ho = head_df.filter(pl.col("variant") == "head only")
        _txt = f"""
        Seeds finished: {_seeds}. Paired comparison within each run (same members), (c+d) against (a+d), over seeds × targets:
        lower ENCE in {_line('val', 'd_ence')} on validation and {_line('test', 'd_ence')} on test; lower NLL in {_line('val', 'd_nll')} on validation and {_line('test', 'd_nll')} on test.
        Mean change on test: ENCE {_n['test']['d_ence'].mean():+.3f}, NLL per target {_n['test']['d_nll'].mean():+.3f}.
        Without the factor, (c) has pull {_c['pull'].min():.2f}–{_c['pull'].max():.2f} (too wide); the head alone, without σ_stat, has pull {_ho['pull'].min():.2f}–{_ho['pull'].max():.2f} (a bit too narrow).
        """
        _order = ["a", "a+d", "c", "c+d"]
        _scale = alt.Scale(domain=_order, range=["#7a7a7a", "#d9780f", "#2a6fb0", "#6f42a8"])
        _base_df = head_df.filter((pl.col("split") == "test") & pl.col("variant").is_in(_order)).with_columns(pl.col("seed").cast(pl.Utf8))

        def _panel(_key, _title, _rule=None):
            _pts = alt.Chart(_base_df).mark_point(filled=True, size=70).encode(
                x=alt.X("target:N", sort=TARGETS, title=None), xOffset=alt.XOffset("variant:N", sort=_order), y=alt.Y(f"{_key}:Q", title=_title),
                color=alt.Color("variant:N", sort=_order, scale=_scale, title=None), shape=alt.Shape("seed:N", title="seed"),
                tooltip=["run", "variant", "target", alt.Tooltip(f"{_key}:Q", format=".3f")],
            )
            _ch = _pts if _rule is None else alt.layer(alt.Chart(pl.DataFrame({"y": [_rule]})).mark_rule(strokeDash=[5, 4]).encode(y="y:Q"), _pts)
            return _ch.properties(width=420, height=280)

        head_chart = alt.hconcat(_panel("pull", "ensemble pull width (test)", 1.0), _panel("ence", "ENCE (test)"))
        _tab = head_df.group_by(["split", "variant", "target"]).agg(
            pl.col("pull").mean().round(3), pl.col("cov68").mean().round(3), pl.col("ence").mean().round(3), pl.col("nll").mean().round(3)
        ).sort(["split", "variant", "target"])
        _out = mo.vstack([head_chart, mo.ui.table(_tab, selection=None, label="Mean over the finished seeds")])
    mo.vstack([
        mo.md(f"""
        ## 8. Global σ head without dropout

        An extra network predicts σ² of the ensemble mean's residuals (Bahl et al. 2026). (c): head + σ_stat instead of the mean of the members' σ²;
        (c+d): (c) with one variance factor per target from validation; (a), (a+d): standard combination without / with the factor.
        {_txt}
        """),
        _out,
    ])


@app.cell
def _(Path, mo):
    # schematic of the two workflows; drawn by docs/notes/make_note_figures.py (head_workflow), shared with the notes and slides
    _png = Path("docs/notes/figures/head_workflow.png")
    mo.vstack([
        mo.md(r"""
        ### 8.0 What is new: the workflow

        **A**, the standard deep ensemble: ten networks with the same architecture, each trained on its own NLL, each predicting $\mu_i$ and $\sigma_i^2$.
        The ensemble error bar is built from their outputs, then one factor per target (fitted on validation) fixes its average width.
        **B**, with the extra network: an 11th network of the same architecture is trained **at the same time** on the residual of the ensemble mean
        $\bar\mu$ (held fixed, so no gradient flows into the ten). Its $\sigma_\text{head}^2$ replaces the mean of the members' $\sigma_i^2$; the spread is added as before,
        and a factor is still fitted. Its loss enters the total with weight λ = M = 10 (the default in `source_jax/train.py`); its $\mu$ output is not used.
        """),
        mo.image(src=_png.read_bytes(), width=1000) if _png.exists() else mo.md("*Run `docs/notes/make_note_figures.py` to draw the schematic.*"),
    ])


@app.cell
def _(TARGETS, mo, preds):
    # controls for the one-spectrum picture of the head
    head_runs = [r for r, q in preds.items() if q["sigma2_global"] is not None]
    head_run_pick = mo.ui.dropdown(head_runs, value=head_runs[0], label="run") if head_runs else None
    head_target_pick = mo.ui.dropdown(TARGETS, value="CO", label="target")
    head_quantile = mo.ui.slider(0.05, 0.95, step=0.05, value=0.5, label="spectrum: quantile of the plain ensemble's σ (easy → hard)", show_value=True)
    mo.hstack([head_run_pick, head_target_pick, head_quantile], justify="start") if head_runs else None
    return head_quantile, head_run_pick, head_target_pick


@app.cell
def _(
    TARGETS,
    alt,
    combine,
    fit_variance_scale,
    head_quantile,
    head_run_pick,
    head_target_pick,
    mo,
    np,
    pl,
    preds,
):
    mo.stop(head_run_pick is None, mo.md("*No run with the global head finished yet.*"))
    # one test spectrum, one target: how (a+d) and (c+d) build the error bar from the same ten networks
    _q, _j = preds[head_run_pick.value], TARGETS.index(head_target_pick.value)
    _kc = fit_variance_scale(_q["pv"], _q["yv"], s2_syst_global=_q["sigma2_global_val"])
    _sa = np.sqrt(combine(_q["p"])["s2_tot"][:, _j])
    _n = int(np.argsort(_sa)[int(round(head_quantile.value * (len(_sa) - 1)))])
    _mus, _s2 = _q["p"][:, _n, _j, 0], _q["p"][:, _n, _j, 1]
    _m, _stat, _syst, _head, _truth = _mus.mean(), _mus.var(), _s2.mean(), _q["sigma2_global"][_n, _j], _q["y"][_n, _j]
    _old, _new = "before: each network brings its own σᵢ", "new: an extra network predicts σ of the mean"
    _rows = []
    for _panel in (_old, _new):
        _rows += [dict(panel=_panel, row=f"network {i + 1}", kind="network", c=float(v), lo=float(v - np.sqrt(s) if _panel == _old else v),
                       hi=float(v + np.sqrt(s) if _panel == _old else v), label="") for i, (v, s) in enumerate(zip(_mus, _s2))]
    for _panel, _row, _kind, _var, _lab in (
        (_old, "combined", "(a)", _syst + _stat, "mean σᵢ² + σ_stat²  (a)"),
        (_old, "× factor", "(a+d)", _q["k"][_j] * (_syst + _stat), f"× {_q['k'][_j]:.2f}  (a+d)"),
        (_new, "extra network", "head", _head, "σ_head (trained on the error of the mean)"),
        (_new, "combined", "(c)", _head + _stat, "σ_head² + σ_stat²  (c)"),
        (_new, "× factor", "(c+d)", _kc[_j] * (_head + _stat), f"× {_kc[_j]:.2f}  (c+d)"),
    ):
        _rows.append(dict(panel=_panel, row=_row, kind=_kind, c=float(_m), lo=float(_m - np.sqrt(_var)), hi=float(_m + np.sqrt(_var)), label=_lab))
    _df = pl.DataFrame(_rows).with_columns(pl.lit(float(_truth)).alias("truth"))
    _order = [f"network {i + 1}" for i in range(10)] + ["extra network", "combined", "× factor"]
    _kinds = ["network", "(a)", "(a+d)", "head", "(c)", "(c+d)"]
    _col = alt.Color("kind:N", scale=alt.Scale(domain=_kinds, range=["#7a7a7a", "#7a7a7a", "#d9780f", "#2a6fb0", "#2a6fb0", "#6f42a8"]), legend=None)
    _y = alt.Y("row:N", sort=_order, title=None)
    _xs = alt.Scale(domain=[float(_m - 2.2 * np.sqrt(_syst + _stat)), float(_m + 3.6 * np.sqrt(_syst + _stat))])
    spectrum_chart = alt.layer(
        alt.Chart().mark_rule(strokeDash=[5, 4], color="black").encode(x=alt.X("mean(truth):Q", scale=_xs)),
        alt.Chart().mark_rule(strokeWidth=2.5).encode(x=alt.X("lo:Q", scale=_xs, title=f"{head_target_pick.value} (test spectrum {_n}; dashed: truth)"), x2="hi:Q", y=_y, color=_col),
        alt.Chart().mark_point(filled=True, size=60).encode(x="c:Q", y=_y, color=_col, tooltip=["row", "kind", alt.Tooltip("c:Q", format=".4f"), alt.Tooltip("lo:Q", format=".4f"), alt.Tooltip("hi:Q", format=".4f")]),
        alt.Chart().mark_text(align="left", dx=6, fontSize=12).encode(x="hi:Q", y=_y, text="label:N", color=_col),
        data=_df,
    ).properties(width=430, height=330).facet(column=alt.Column("panel:N", sort=[_old, _new], title=None))
    mo.vstack([
        mo.md(rf"""
        ### 8a. What is new: one spectrum

        Left, the standard way (a+d): each network gives $\mu_i \pm \sigma_i$; the ensemble error bar is the mean of the $\sigma_i^2$ plus the spread of the $\mu_i$
        ($\sigma_\text{{stat}}^2$), then one factor per target. Each $\sigma_i$ was trained for the error of **its own network**, which is larger than the error of the mean
        (the members' errors partly cancel), so the factor has to shrink it. Right (c+d): the members' $\sigma_i$ are not used; an extra network, trained on the residual of
        **the mean**, gives $\sigma_\text{{head}}$, and the spread is added on top. Pick another spectrum or target with the controls; for typical spectra both end up similar,
        the differences show up in the statistics below.
        """),
        spectrum_chart,
    ])


@app.cell
def _(TARGETS, alt, combine, fit_variance_scale, mo, pl, preds, reliability):
    # variance budget and easy-vs-hard calibration of (a+d) and (c+d), all head runs, test set
    _bud, _tilt = [], []
    for _run, _q in preds.items():
        if _q["sigma2_global"] is None:
            continue
        _kc = fit_variance_scale(_q["pv"], _q["yv"], s2_syst_global=_q["sigma2_global_val"])
        _ca = combine(_q["p"])
        _nrm = _ca["s2_tot"]  # per spectrum: everything relative to the plain ensemble's variance
        for _j, _t in enumerate(TARGETS):
            for _var, _comp, _v in (("before", "mean of σᵢ²", _ca["s2_syst"]), ("before", "σ_stat² (before)", _ca["s2_stat"]),
                                    ("new", "σ_head²", _q["sigma2_global"]), ("new", "σ_stat² (new)", _ca["s2_stat"])):
                _bud.append(dict(run=_run, target=_t, variant=_var, part=_comp, value=float((_v[:, _j] / _nrm[:, _j]).mean()), needed=float(_q["k"][_j])))
        for _name, _kw in (("one factor per target (a+d)", dict(var_scale=_q["k"])), ("extra network + factor (c+d)", dict(s2_syst_global=_q["sigma2_global"], var_scale=_kc))):
            _c = combine(_q["p"], **_kw)
            for _j, _t in enumerate(TARGETS):
                _r = reliability(_c["mu"][:, _j], _c["s2_tot"][:, _j], _q["y"][:, _j])
                _tilt += [dict(run=_run, variant=_name, target=_t, group=g + 1, ratio=float(v)) for g, v in enumerate(_r["rmse"] / _r["rmv"])]
    mo.stop(not _bud, mo.md("*No run with the global head finished yet.*"))
    _parts = ["mean of σᵢ²", "σ_stat² (before)", "σ_head²", "σ_stat² (new)"]
    _b = pl.DataFrame(_bud).group_by(["target", "variant", "part"]).agg(pl.col("value").mean(), pl.col("needed").mean())
    _bars = alt.Chart(_b).mark_bar().encode(
        x=alt.X("target:N", sort=TARGETS, title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("variant:N", sort=["before", "new"]),
        y=alt.Y("sum(value):Q", title="variance, relative to the plain ensemble (a)"),
        color=alt.Color("part:N", sort=_parts, title=None, scale=alt.Scale(domain=_parts, range=["#7a7a7a", "#cfcfcf", "#2a6fb0", "#b3cde3"])),
        order=alt.Order("part_order:Q"), tooltip=["target", "variant", "part", alt.Tooltip("value:Q", format=".3f")],
    ).transform_calculate(part_order="indexof(" + str(_parts) + ", datum.part)")
    _need = alt.Chart(_b.group_by("target").agg(pl.col("needed").mean())).mark_tick(color="black", thickness=2.5, size=46).encode(
        x=alt.X("target:N", sort=TARGETS), y="needed:Q", tooltip=["target", alt.Tooltip("needed:Q", format=".3f", title="needed (factor of (a+d))")])
    budget_chart = alt.layer(_bars, _need).properties(width=380, height=300, title="How big is each part? Black: the size the fitted factor asks for")
    _t = pl.DataFrame(_tilt).group_by(["variant", "target", "group"]).agg(pl.col("ratio").mean())
    _band = _t.group_by(["variant", "group"]).agg(pl.col("ratio").mean().alias("mean"), pl.col("ratio").min().alias("lo"), pl.col("ratio").max().alias("hi"))
    _vs = ["one factor per target (a+d)", "extra network + factor (c+d)"]
    _cs = alt.Scale(domain=_vs, range=["#d9780f", "#6f42a8"])
    _ys = alt.Scale(domain=[0.75, 1.6], zero=False, nice=False)
    _gx = alt.X("group:Q", title="spectra sorted by their σ, 15 equal groups: easy → hard", scale=alt.Scale(domain=[1, 15]))
    tilt_chart = alt.layer(
        alt.Chart(pl.DataFrame({"y": [1.0]})).mark_rule(strokeDash=[5, 4]).encode(y="y:Q"),
        alt.Chart(_band).mark_area(opacity=0.15, clip=True).encode(x=_gx, y=alt.Y("lo:Q", title="actual RMSE / claimed σ in the group", scale=_ys), y2="hi:Q", color=alt.Color("variant:N", scale=_cs, title=None)),
        alt.Chart(_band).mark_line(point=True, clip=True).encode(x=_gx, y=alt.Y("mean:Q", scale=_ys), color=alt.Color("variant:N", scale=_cs, title=None),
                                                      tooltip=["variant", "group", alt.Tooltip("mean:Q", format=".3f"), alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f")]),
    ).properties(width=440, height=300, title="Right for easy and hard spectra? (line: mean of targets and seeds; band: range of targets)")
    _last = [_band.filter((pl.col("group") == 15) & (pl.col("variant") == v))["mean"][0] for v in _vs]
    mo.vstack([
        mo.md(rf"""
        ### 8b. What is new: all test spectra

        **Left:** the parts of the error bar, as variances relative to the plain ensemble (a), mean over test spectra and seeds. Grey: before, the mean of the members' $\sigma_i^2$ (dark)
        plus the spread (light). Blue: the head's $\sigma_\text{{head}}^2$ plus the same spread. Black: the size that calibration asks for (the factor of (a+d)).
        The members' $\sigma_i^2$ alone are already larger than needed: they describe the error of one network, not of the mean. The head is about the right size
        **by itself** (except NH3), so adding the spread on top overshoots again: the factor is still needed, but closer to 1. **Right:** the reliability diagram behind the ENCE, as a ratio: 1 = the claimed σ is right for that group of spectra.
        Both variants are a little too wide for easy spectra and too narrow for the hardest; the head mainly reduces the error of the hardest group
        (actual / claimed {_last[0]:.2f} for (a+d), {_last[1]:.2f} for (c+d)): small, as in the ENCE.
        """),
        mo.hstack([budget_chart, tilt_chart], justify="start"),
    ])


@app.cell
def _(Path, TARGETS, combine, json, np, summary):
    # learning rate schedule tests (own run directory), against the beta = 0 seeds; metrics on validation and test
    def _load(name, d):
        _meta = json.loads((d / "meta.json").read_text())
        _hist = [json.loads(line) for line in (d / "history.jsonl").read_text().splitlines()]
        _train = np.array([h["train_nll"][:10] for h in _hist])
        _out = dict(
            run=name, seed=_meta["train_cfg"]["seed"], epochs=len(_hist), nll=float(np.mean(_meta["best_val_nll"][:10])),
            train_curve=_train.mean(1), val_curve=np.array([np.mean(h["val_nll"][:10]) for h in _hist]),
            spikes=[i for i in range(1, len(_hist)) if _train[i].max() > 0],
        )
        for _sp in ("val", "test"):
            _z = np.load(d / f"predictions_{_sp}.npz")
            _p, _y = _z["predictions"].astype(float), _z["labels"].astype(float)
            _s, _c = summary(_p, _y), combine(_p)
            _get = lambda key: np.array([_s[key][t] for t in TARGETS])  # noqa: E731
            _out[_sp] = {
                "stat. pull width": _get("pull_stat_std"), "σ_stat/σ_syst": _get("sig_stat/sig_syst"),
                "median σ_stat/σ_syst": np.median(np.sqrt(_c["s2_stat"] / _c["s2_syst"]), 0),
                "member pull": ((_p[..., 0] - _y) / np.sqrt(_p[..., 1])).std((0, 1)), "rmse": _get("rmse"),
            }
        return _out

    _dirs = [(f"reference s{i}", Path(f"runs/2026_11_24_nodropout/out/beta0_seed{i}")) for i in range(3)]
    _dirs += [(d.name.replace("_seed", " s"), d) for d in sorted(Path("runs/2026_11_25_lr_schedule/out").glob("*/"))]
    sched = [_load(n, d) for n, d in _dirs if (d / "predictions_test.npz").exists() and (d / "meta.json").exists()]
    return (sched,)


@app.cell
def _(TARGETS, alt, mo, np, pl, sched):
    _ref = [r for r in sched if r["run"].startswith("reference")]
    _cyc = [r for r in sched if r["run"].startswith("cyc5")]
    # rule of slice 005: all 3 cyc5 seeds outside the range of the beta = 0 seeds (validation), same direction
    _rule = []
    for _key in ("stat. pull width", "σ_stat/σ_syst", "median σ_stat/σ_syst"):
        _b, _c = (np.array([r["val"][_key] for r in g]) for g in (_ref, _cyc))
        _up, _down = (_c > _b.max(0)).all(0), (_c < _b.min(0)).all(0)
        _rule.append({
            "quantity (validation)": _key + (" (not in the rule)" if _key.startswith("median") else ""),
            "above": ", ".join(t for t, v in zip(TARGETS, _up) if v) or "none", "below": ", ".join(t for t, v in zip(TARGETS, _down) if v) or "none",
            "mean change per target [%]": ", ".join(f"{100 * (v - 1):+.0f}" for v in _c.mean(0) / _b.mean(0)),
        })
    _fmt = lambda a: f"{a.min():.2f}–{a.max():.2f}"  # noqa: E731
    _tab = pl.DataFrame([
        {"run": r["run"], "epochs": r["epochs"], "member val NLL": round(r["nll"], 3), "final train NLL": round(float(r["train_curve"][-1]), 2),
         "final val NLL": round(float(r["val_curve"][-1]), 2), "spike epochs": ", ".join(map(str, r["spikes"])) or "none",
         "member pull (val)": _fmt(r["val"]["member pull"]), "RMSE T [K] (test)": round(float(r["test"]["rmse"][0]), 1),
         "RMSE CO2 (test)": round(float(r["test"]["rmse"][2]), 3)}
        for r in sched
    ])
    _order = [r["run"] for r in sched]
    _pal = {"reference": "#7a7a7a", "cyc5": "#d9780f", "lr3e-4": "#2a6fb0", "warmup10": "#12876f", "onecos198": "#c2185b"}
    _dom = list(_pal)
    _pts = pl.DataFrame([
        dict(run=r["run"], setting=r["run"].split(" ")[0], target=t, quantity=q, value=float(v))
        for r in sched for q in ("stat. pull width", "σ_stat/σ_syst") for t, v in zip(TARGETS, r["val"][q])
    ])

    def _panel(q):
        return alt.Chart(_pts.filter(pl.col("quantity") == q)).mark_point(filled=True, size=60).encode(
            x=alt.X("target:N", sort=TARGETS, title=None), xOffset=alt.XOffset("run:N", sort=_order),
            y=alt.Y("value:Q", title=f"{q} (validation)", scale=alt.Scale(type="log", nice=False, padding=10)),
            color=alt.Color("setting:N", sort=_dom, scale=alt.Scale(domain=_dom, range=list(_pal.values())), title=None),
            tooltip=["run", "target", alt.Tooltip("value:Q", format=".3f")],
        ).properties(width=440, height=280)

    # clipped, not filtered: filtering would join points across the gaps after the restarts
    _curves = pl.DataFrame([
        dict(run=r["run"], setting=r["run"].split(" ")[0], epoch=i, val_nll=float(v)) for r in sched for i, v in enumerate(r["val_curve"]) if i >= 10
    ])
    _curve_chart = alt.Chart(_curves).mark_line(strokeWidth=1.3, clip=True).encode(
        x=alt.X("epoch:Q"), y=alt.Y("val_nll:Q", title="mean member val NLL", scale=alt.Scale(domain=[-28.5, -16], nice=False)), detail="run:N",
        color=alt.Color("setting:N", sort=_dom, scale=alt.Scale(domain=_dom, range=list(_pal.values())), title=None), tooltip=["run", "epoch", alt.Tooltip("val_nll:Q", format=".3f")],
    ).properties(width=900, height=260, title="Validation NLL during training (epochs ≥ 10, clipped at −16)")
    mo.vstack([
        mo.md(r"""
        ## 9. Learning rate schedule ($\beta = 0$)

        Is the result limited by the inherited schedule (123 epochs, cosine restarts, peak lr 1e-3, warmup 3)? Runs in `runs/2026_11_25_lr_schedule/out`;
        the same numbers without a notebook: `checks/evaluate.py` there. Spike = any member with train NLL > 0 after epoch 0.

        - **Test 1, spikes** (`lr3e-4`, `warmup10`; one seed each): no spikes and the NLL is not worse, but the test RMSE is. Weak evidence, because spikes are not
          reproducible: the same seed and early schedule spikes at different epochs.
        - **Test 2, longer training** (`cyc5`, 198 epochs, 3 seeds; `onecos198`, one seed). Rule fixed beforehand: the schedule changes the picture if all 3 `cyc5` seeds
          leave the range of the 3 reference seeds, in the same direction, for at least **4 of 6** targets. The table shows 3 of 6: **it does not change the picture**.
          The median ratio was not part of the rule. `cyc5` gains 0.62–0.73 in NLL, but starts to over-fit (member pulls 1.04–1.11).
        """),
        mo.ui.table(_tab, selection=None),
        mo.ui.table(pl.DataFrame(_rule), selection=None, label="cyc5 against the reference seeds: targets where all 3 seeds are outside the range"),
        mo.hstack([_panel("stat. pull width"), _panel("σ_stat/σ_syst")], justify="start"),
        _curve_chart,
    ])


@app.cell
def _(Path, TARGETS, alt, json, mo, pl):
    # grouped split: same spectra, planets seen (references) vs not seen (grouped runs); written by runs/2026_11_25_grouped_split/checks/evaluate.py
    _g = [json.loads(p.read_text()) for p in sorted(Path("runs/2026_11_25_grouped_split/out/checks").glob("grouped_seed*.json"))]
    if not _g:
        _out = mo.md("*No evaluated grouped run found (run `runs/2026_11_25_grouped_split/checks/evaluate.py <seed>`).*")
    else:
        _rows = [dict(run=g["run"], target=t, ratio=g["rmse_ratio"][j], lo=g["rmse_ratio_lo"][j], hi=g["rmse_ratio_hi"][j]) for g in _g for j, t in enumerate(TARGETS)]
        _df = pl.DataFrame(_rows)
        _enc = dict(x=alt.X("target:N", sort=TARGETS, title=None), xOffset=alt.XOffset("run:N"), color=alt.Color("run:N", title=None))
        _ratio_chart = alt.layer(
            alt.Chart(pl.DataFrame({"y": [1.0]})).mark_rule(strokeDash=[5, 4]).encode(y="y:Q"),
            alt.Chart(pl.DataFrame({"y": [1.1]})).mark_rule(strokeDash=[2, 3], color="#c2185b").encode(y="y:Q"),
            alt.Chart(_df).mark_rule(strokeWidth=2).encode(y=alt.Y("lo:Q", title="RMSE: planet unseen / planet seen", scale=alt.Scale(domain=[0.8, 1.25])), y2="hi:Q", **_enc),
            alt.Chart(_df).mark_point(filled=True, size=80).encode(y="ratio:Q", tooltip=["run", "target", alt.Tooltip("ratio:Q", format=".3f"),
                                                                                        alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f")], **_enc),
        ).properties(width=520, height=280, title="Same test spectra; bar = 95 % planet bootstrap; pink: limit of rule (A)")
        _tab = pl.DataFrame([
            {"run": g["run"], "member pull (grouped)": ", ".join(f"{v:.2f}" for v in g["member_pull"]),
             "member pull (references)": f"{min(min(r) for r in g['member_pull_refs']):.2f}–{max(max(r) for r in g['member_pull_refs']):.2f}",
             "best val NLL": round(g["best_val_nll"], 3), "(A) RMSE": g["crit_A"], "(B) pulls": g["crit_B"]}
            for g in _g
        ])
        _out = mo.vstack([_ratio_chart, mo.ui.table(_tab, selection=None)])
    mo.vstack([
        mo.md(rf"""
        ## 10. Does it matter that test planets are in the training data?

        The data set has ~6,300 planets with many compositions each, split at random by spectrum: 99.5 % of the test spectra have their planet (same equilibrium
        temperature) in the training set. `runs/2026_11_25_grouped_split`: the same ensemble (β = 0, no dropout, 123 epochs) trained on a split by planet, compared with the
        three `beta0_seed*` references on the **same** {_g[0]['n_rows'] if _g else '?'} test spectra ({_g[0]['n_planets'] if _g else '?'} planets), which the references had seen the planets of.
        Rules fixed beforehand: planet recognition matters if (A) the RMSE ratio is > 1.10 with the bootstrap interval above 1 for T or 2 abundances, or (B) the member pull width is > 1.2 for 3 targets.
        **Both fail in all {len(_g)} seeds: no measurable effect at full N_train.**
        """),
        _out,
    ])


@app.cell
def _(Path, TARGETS, json, np):
    # N_train scan: metrics written by runs/2026_11_26_ntrain_scan/checks/evaluate.py; histories read from the runs
    SCAN = Path("runs/2026_11_26_ntrain_scan/out")
    scan = json.loads((SCAN / "checks/scan_summary.json").read_text())
    NS = [1000, 3000, 10000, 30000]
    ARM_NAMES = {"steps": "same steps (260k)", "epochs": "same epochs (123)"}
    scan_full_ratio = np.mean([scan["full"][str(s)]["ratio_val"] for s in range(3)], 0)
    scan_rows = []
    for _arm in ("steps", "epochs"):
        for _key, _m in scan[_arm].items():
            if _m is None:
                continue
            _n, _s, _b = _key.split("_")
            scan_rows.append(dict(arm=ARM_NAMES[_arm], n=int(_n), seed=int(_s), beta=float(_b), **{k: _m[k] for k in ("member_val_nll", "ens_val_nll")},
                                  pull_member=np.array(_m["pull_member_val"]), pull_ens=np.array(_m["pull_tot_val"]), ratio_rel=np.array(_m["ratio_val"]) / scan_full_ratio,
                                  rmse=np.array(_m["rmse_test"]), ens_nll_t=np.array(_m["ens_val_nll_t"])))
    for _s in range(3):
        _m = scan["full"][str(_s)]
        for _arm in ARM_NAMES.values():  # the full-N point belongs to both arms
            scan_rows.append(dict(arm=_arm, n=67745, seed=_s, beta=0.0, member_val_nll=_m["member_val_nll"], ens_val_nll=_m["ens_val_nll"],
                                  pull_member=np.array(_m["pull_member_val"]), pull_ens=np.array(_m["pull_tot_val"]), ratio_rel=np.array(_m["ratio_val"]) / scan_full_ratio,
                                  rmse=np.array(_m["rmse_test"]), ens_nll_t=np.array(_m["ens_val_nll_t"])))
    scan_curves = {}
    for _arm, _run in (("steps", "n1k_seed0"), ("epochs", "e123_n1k_seed0")):
        _h = [json.loads(line) for line in (SCAN / _run / "history.jsonl").read_text().splitlines()]
        scan_curves[ARM_NAMES[_arm]] = [((r["epoch"] + 1) * 32, float(np.mean(r["val_nll"][:10]))) for r in _h]  # 32 steps per epoch at N = 1k
    assert len(TARGETS) == len(scan_full_ratio)
    return ARM_NAMES, NS, scan_curves, scan_rows


@app.cell
def _(ARM_NAMES, NS, TARGETS, alt, mo, np, pl, scan_curves, scan_rows):
    _arms = list(ARM_NAMES.values())
    _col = alt.Scale(domain=_arms, range=["#d9780f", "#2a6fb0"])
    _b0 = [r for r in scan_rows if r["beta"] == 0]
    _x = alt.X("n:Q", scale=alt.Scale(type="log", domain=[700, 1e5]), title="training spectra")
    _nll = alt.Chart(pl.DataFrame([dict(arm=r["arm"], n=r["n"], seed=r["seed"], nll=r["member_val_nll"]) for r in _b0])).mark_point(filled=True, size=70).encode(
        x=_x, y=alt.Y("nll:Q", title="member val NLL"), color=alt.Color("arm:N", scale=_col, title=None), shape=alt.Shape("arm:N", title=None),
        tooltip=["arm", "n", "seed", alt.Tooltip("nll:Q", format=".3f")],
    ).properties(width=330, height=260, title="Fit quality")

    def _band(key, title, rule):
        _df = pl.DataFrame([dict(arm=r["arm"], n=r["n"], mean=float(r[key].mean()), lo=float(r[key].min()), hi=float(r[key].max())) for r in _b0]
                           ).group_by(["arm", "n"]).agg(pl.col("mean").mean(), pl.col("lo").min(), pl.col("hi").max())
        _enc = dict(x=_x, color=alt.Color("arm:N", scale=_col, title=None), xOffset=alt.XOffset("arm:N"))
        return alt.layer(
            alt.Chart(pl.DataFrame({"y": [rule]})).mark_rule(strokeDash=[5, 4]).encode(y="y:Q"),
            alt.Chart(_df).mark_rule(strokeWidth=2).encode(y=alt.Y("lo:Q", title=title), y2="hi:Q", **_enc),
            alt.Chart(_df).mark_point(filled=True, size=80).encode(y="mean:Q", tooltip=["arm", "n", alt.Tooltip("mean:Q", format=".3f"), alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f")], **_enc),
        ).properties(width=330, height=260)

    _pull = _band("pull_member", "member pull width (val)", 1.0).properties(title="Single networks (point: mean, bar: range over targets × seeds)")
    _ratio = _band("ratio_rel", "σ_stat/σ_syst relative to full N (val)", 1.0).properties(title="Disagreement relative to own σ")
    _cdf = pl.DataFrame([dict(arm=a, steps=s, nll=v) for a, c in scan_curves.items() for s, v in c])
    _curve = alt.Chart(_cdf).mark_line(clip=True).encode(
        x=alt.X("steps:Q", scale=alt.Scale(type="log"), title="gradient steps"), y=alt.Y("nll:Q", scale=alt.Scale(domain=[-12.5, 2]), title="val NLL (mean of members)"),
        color=alt.Color("arm:N", scale=_col, title=None), tooltip=["arm", "steps", alt.Tooltip("nll:Q", format=".2f")],
    ).properties(width=330, height=260, title="N = 1k, seed 0: validation loss during training")
    _rm = pl.DataFrame([dict(N=r["n"], seed=r["seed"], **{t: round(float(v), 4 if j else 1) for j, (t, v) in enumerate(zip(TARGETS, r["rmse"]))})
                        for r in _b0 if r["arm"] == ARM_NAMES["epochs"]]).sort(["N", "seed"])
    _fmt = lambda a: f"{np.min(a):.2f}–{np.max(a):.2f}"  # noqa: E731
    _over = {n: _fmt(np.concatenate([r["pull_ens"] for r in _b0 if r["n"] == n and r["arm"] == ARM_NAMES["epochs"]])) for n in NS}
    mo.vstack([
        mo.md(rf"""
        ## 11. Fewer training spectra (N_train scan)

        `runs/2026_11_26_ntrain_scan`: β = 0, M = 10, no dropout, **grouped split** (no test planet in training), random subsets of 1k, 3k, 10k, 30k spectra, seeds 0–2
        (each seed its own subset). Two ways of training: the **same number of steps** as at full N (260k; the schedule stretched) and the **same number of epochs** (123,
        the inherited schedule). Each member keeps its best validation epoch. Full N = the grouped runs of section 10. Rules (slice 005, fixed before the runs):
        S1 = σ_stat/σ_syst at 1k ≥ 1.5 × full N in ≥ 4 targets; S2 = member pull width > 1.2 in ≥ 3 targets; both in seeds 0 and 1, and a statement counts only if it holds in both arms.

        - **S2 (members over-confident) holds at 1k, 3k, 10k in both arms** (pull widths 1.1–1.6; full N: 0.97–1.06), at 30k only with the long schedule.
          At 1k even the ensemble (a) is over-confident for 4 targets (pull {_over[1000]}, same epochs).
        - **S1 holds only with the long schedule**: there, members at N ≤ 3k are selected early, at the lr peak (left plot), and differ more for that reason.
          With the short schedule the ratio stays near its full-N value. **S1 is not found.**
        - The short schedule fits better for N ≤ 3k (member val NLL about 2 lower), equal at 10k, worse at 30k. Test RMSE is about the same in both.
        """),
        mo.hstack([_curve, _nll], justify="start"),
        mo.hstack([_pull, _ratio], justify="start"),
        mo.ui.table(_rm, selection=None, label="Test RMSE (same epochs), original units"),
    ])


@app.cell
def _(ARM_NAMES, TARGETS, mo, np, pl, scan_rows):
    # repulsion at N = 1k: ensemble (a) val NLL per seed, against beta = 0 of the same seed
    _tab = []
    for _arm in ARM_NAMES.values():
        _base = {r["seed"]: r for r in scan_rows if r["arm"] == _arm and r["n"] == 1000 and r["beta"] == 0}
        for r in sorted((r for r in scan_rows if r["arm"] == _arm and r["n"] == 1000 and r["beta"] > 0), key=lambda r: (r["beta"], r["seed"])):
            _b = _base[r["seed"]]
            _tab.append({"arm": _arm, "β (loglik)": r["beta"], "seed": r["seed"], "ens val NLL": round(r["ens_val_nll"], 4), "β = 0, same seed": round(_b["ens_val_nll"], 4),
                         "gain": round(_b["ens_val_nll"] - r["ens_val_nll"], 4), "targets better": ", ".join(t for t, a, b in zip(TARGETS, r["ens_nll_t"], _b["ens_nll_t"]) if a < b),
                         "member val NLL": round(r["member_val_nll"], 3)})
    _spread = {a: float(np.ptp([r["ens_val_nll"] for r in scan_rows if r["arm"] == a and r["n"] == 1000 and r["beta"] == 0])) for a in ARM_NAMES.values()}
    mo.vstack([
        mo.md(f"""
        ### 11b. Repulsion with 1,000 training spectra

        Log-likelihood repulsion at N = 1k (β/N_train = 0.1, 0.3, 1). Ensemble (a) val NLL (original units, mean over targets and spectra; lower is better).
        Range of the three β = 0 seeds: {_spread[ARM_NAMES['steps']]:.3f} (same steps), {_spread[ARM_NAMES['epochs']]:.3f} (same epochs).
        β = 1e2 passed the first rule narrowly with seed 0 (same steps, its gain was all in T); the follow-up fixed beforehand (3 seeds, both arms, gain of the means > β = 0 range,
        better in T and ≥ 3 abundances) **fails in both arms**. 3e2 and 1e3 are worse. **Repulsion does not help at N = 1k either.**
        """),
        mo.ui.table(pl.DataFrame(_tab), selection=None),
    ])


@app.cell
def _(mo, nodrop0, np, pl, ref_run, results):
    # numbers for the text below
    _rows = [
        {"run": r, "member val NLL": float(v["member_nll"].mean()), "member pull": f"{v['member_pull'].min():.2f}–{v['member_pull'].max():.2f}",
         "ens. pull (a)": f"{v['ens_pull'].min():.2f}–{v['ens_pull'].max():.2f}", "cov68 (a+d)": f"{v['cov_ad'].min():.2f}–{v['cov_ad'].max():.2f}",
         "ENCE (a+d)": f"{v['ence_ad'].min():.2f}–{v['ence_ad'].max():.2f}", "RMSE T [K]": float(v["rmse"][0]), "RMSE NH3": float(v["rmse"][5])}
        for r, v in results.items()
    ]
    _rmse_gain = np.array([1 - results[r]["rmse"] / results[ref_run]["rmse"] for r in nodrop0])
    mo.vstack([
        mo.md(f"""
        ## Overview and findings so far (2026-11-26)

        1. **Dropout caused the over-wide error bars.** The networks' σ fits residuals with dropout on; with dropout off at evaluation σ is 2–3× too wide.
        2. **Without dropout the members are calibrated** (pull width 0.97–1.04 in 3 seeds) and more accurate: RMSE {100 * _rmse_gain.min():.0f}–{100 * _rmse_gain.max():.0f}% lower
           (over targets and seeds). The validation NLL gains about 9.4; best epochs are 119–122, little overfitting.
        3. **The ensemble (a) is still too wide**, now because averaging σ² ignores that the mean is better than one member. One factor per target (a+d) gives
           68% coverage of 0.67–0.74 and ENCE 0.06–0.15. The spread σ_stat is still too small (stat. pull width 1.5–2.6).
        4. **The slice 002 repulsion scan acted on dropout noise**, so its β values do not carry over (section 2).
        5. **Repulsion does not help without dropout** at seed 0 (section 7): loglik β = 1e2 to 1e4 changes the NLL by less than the scatter of the three β = 0 seeds (0.04)
           and adds practically no spread; 3e4 adds a little spread but costs 0.08 in NLL; 1e5 breaks members. μ space: typical spread unchanged at 1e3 (the mean ratio is raised by a few spectra), collapse at 1e4.
        6. **The global σ head** improves on the one-factor correction a little but consistently (3 seeds): (c+d) has a lower test NLL than (a+d) in 18 of 18 seed × target
           pairs and a lower ENCE in 16 of 18, on average by 0.016 (section 8). Without the factor the head is still too wide.
        7. **The learning rate schedule does not change the picture** (section 9): with 198 epochs only 3 of 6 targets leave the β = 0 range (the rule fixed beforehand
           needs 4). The NLL gains 0.62–0.73, but the members get over-confident (pulls 1.04–1.11). A lower peak lr or longer warmup costs RMSE (one seed each).
        8. **Test planets in the training data do not matter** at full N_train (section 10, 3 seeds): RMSE and pulls on the same spectra are unchanged.
        9. **With fewer than ~10k training spectra the members are over-confident** (pull widths 1.1–1.6, section 11). The ensemble's spread grows, but only in proportion
           to the members' σ; an apparent extra growth with the long schedule came from selecting members at the lr peak. For N ≤ 3k the 123-epoch schedule is better.
        10. **Repulsion does not help at N = 1k either** (section 11b).
        11. **Caveats.** The spectra are simulated and noise-free: whether this holds for noisy or real spectra (WASP-39b) is untested.
            The reference with dropout has one seed only.
        """),
        mo.ui.table(pl.DataFrame(_rows), selection=None),
    ])


if __name__ == "__main__":
    app.run()
