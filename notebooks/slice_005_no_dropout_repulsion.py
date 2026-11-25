import marimo

__generated_with = "0.24.2"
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
    Section 9 reads the learning rate schedule tests from `runs/2026_11_25_lr_schedule/out/`.
    Reference with dropout: `runs/2026_11_11_jax_ensemble/out/beta0_seed0`. Test set: 21,178 spectra; original units unless noted.
    **Pull** = (prediction − truth) / σ; width 1 and 68% coverage of 0.683 mean calibrated. (a) = standard combination,
    (a+d) = one variance factor per target fitted on the validation set.
    """)
    return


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
    return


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
    return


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
    return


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
    return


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
    return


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
    mo.vstack([mo.md("## 5. Coverage"), coverage_chart])
    return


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

        ENCE (0 = calibrated per spectrum) drops strongly with the single factor per target. The members disagree more than with dropout (σ_stat/σ_syst
        larger, errors less correlated), but σ_stat is still too small for the member error (stat. pull width 1.5–2.6, ideal 1).
        """),
        diversity_chart,
    ])
    return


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
    return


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
    return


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
    return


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
        ## Overview and findings so far (2026-11-25)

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
        8. **Caveats.** The spectra are simulated and noise-free: whether this holds for noisy or real spectra (WASP-39b) is untested.
           The reference with dropout has one seed only.
        """),
        mo.ui.table(pl.DataFrame(_rows), selection=None),
    ])
    return


if __name__ == "__main__":
    app.run()
