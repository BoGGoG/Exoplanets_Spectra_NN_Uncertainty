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

    from source_jax.eval.holdout import MAD_GAUSS, ensemble_stats
    from source_jax.eval.metrics import combine

    _ = alt.data_transformers.disable_max_rows()
    TARGETS = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]
    UNITS = {_t: ("K" if _t == "T" else "dex") for _t in TARGETS}
    OUT = Path("runs/2026_12_02_repulsion_unlabeled/out")
    REF_RUNS = [Path(f"runs/2026_11_26_hold_out/out/hot_b0_seed{_s}") for _s in (0, 1, 2)]  # slice 006 β = 0, same setup
    # settings of stage 2a (hot, seed 0), in reading order: run name -> (family, label)
    SETTINGS = {
        "hot_A_b1e4_h1": ("A", "A  β 1e4, h0"),
        "hot_A_b3e4_h1": ("A", "A  β 3e4, h0"),
        "hot_A_b3e4_h10": ("A", "A  β 3e4, 10 h0"),
        "hot_A_b3e5_h10": ("A", "A  β 3e5, 10 h0"),
        "hot_A_b3e6_h10": ("A", "A  β 3e6, 10 h0"),
        "hot_A0_b3e4_h1": ("A0", "A0 β 3e4, h0"),
        "hot_A0_b3e5_h10": ("A0", "A0 β 3e5, 10 h0"),
        "hot_B1": ("B1", "B1 bootstrap"),
        "hot_B2_s0.3": ("B2", "B2 prior s 0.3"),
        "hot_B2_s1": ("B2", "B2 prior s 1"),
        "hot_B2_s3": ("B2", "B2 prior s 3"),
    }
    REF_LABEL = "β = 0 (slice 006)"
    LABEL_ORDER = [REF_LABEL] + [_v[1] for _v in SETTINGS.values()]
    # colour = arm (first three categorical slots, validated all-pairs) + grey reference; shape = family (B1 vs B2 share the B hue)
    ARM = {"A": "A: repulsion at unlabeled spectra", "A0": "A0: repulsion at the training batch", "B1": "B: no repulsion", "B2": "B: no repulsion", "ref": REF_LABEL}
    ARM_COLORS = alt.Scale(domain=[REF_LABEL, ARM["A"], ARM["A0"], ARM["B1"]], range=["#8a8a8a", "#257de0", "#f47230", "#00b894"])
    FAMILY_SHAPES = alt.Scale(domain=["β = 0", "A", "A0", "B1", "B2"], range=["cross", "circle", "square", "triangle-up", "diamond"])
    return (
        ARM,
        ARM_COLORS,
        FAMILY_SHAPES,
        LABEL_ORDER,
        MAD_GAUSS,
        OUT,
        REF_LABEL,
        REF_RUNS,
        SETTINGS,
        TARGETS,
        UNITS,
        alt,
        combine,
        ensemble_stats,
        json,
        mo,
        np,
        pl,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Slice 008: repulsion at unlabeled spectra off the data

    **Where we come from (slice 006).** We train an ensemble of M = 10 networks; each predicts a mean $\mu_i$ and an error bar $\sigma_i$ for the six targets
    (temperature T and five log abundances), and the ensemble combines them as

    $$\bar\mu = \tfrac1M \textstyle\sum_i \mu_i, \qquad \sigma_{\rm syst}^2 = \tfrac1M \sum_i \sigma_i^2, \qquad \sigma_{\rm stat}^2 = \mathrm{Var}_i\,\mu_i, \qquad \sigma_{\rm tot}^2 = \sigma_{\rm stat}^2 + \sigma_{\rm syst}^2 .$$

    Slice 006 held out all planets hotter than 2000 K and found that off the data the error bars are about 2× too small for every target, and that
    repulsion on the training batch does nothing there. This slice tests three reasons for that:

    - **A: repulsion at unlabeled spectra.** The repulsion term acts on held-out *inputs* (spectra of the hot region, no labels), with a kernel per spectrum and a fixed
      bandwidth h. For WASP-39b this is legitimate: its spectrum is known, its labels are not.
    - **A0: the same kernel at the training batch** (control): if A helps and A0 does not, the *place* of the repulsion is what matters.
    - **B: diversity without repulsion.** B1 trains each network on a bootstrap sample (Poisson(1) weights); B2 adds to each network a frozen random network
      ("random prior", Osband et al. 2018) of size s in standardized units, which the network has to learn to cancel on the data.

    **The kernel (A, A0)**, per spectrum x, in standardized μ space:
    $R = (\beta / N_{\rm train}) \sum_x \sum_i \log \sum_j \exp(-|\mu_i(x) - \mu_j(x)|^2 / h)$.
    The push fades once the networks differ by much more than $\sqrt h$. $h_0$ = the β = 0 spread on validation spectra ($h_0$ = 6.9e-4); β was set from the
    ratio of the gradient norms of repulsion and NLL on a trained β = 0 ensemble (3e4 / 3e5 / 3e6 ≈ 1 / 10 / 100 % at 10 h₀).

    **Measure: the typical factor w** per target = median over spectra of |pull| / 0.6745, pull = (prediction − truth) / σ_tot. w = 1 is honest, w = 2 means
    a typical error bar is half the right size, w < 1 too wide. It is judged on `ood_test`: hot spectra of the test part, i.e. other planets than the repulsion points.

    **Rules (fixed before the runs, `docs/slices/008-repulsion-unlabeled.md`).** *V (validation may be slightly hurt):* V1 member val NLL at most +0.3 above β = 0,
    V2 ensemble val RMSE ≤ 1.15×, V3 no broken member. *P (helps off the data):* P1 σ_stat up by more than the β = 0 seed range, P2 |log w| ≤ 0.7 |log w(β = 0)|,
    both on more than half of the six targets; P3 ood RMSE ≤ 1.2×.

    **State: stage 2a only (hot region, seed 0, 11 settings).** One seed: P is not judged yet, the numbers decide which settings go on to seeds 1 and 2.
    The β = 0 reference is the mean of the 3 slice 006 seeds. The notebook reads the run directories when it runs: re-run it for new results.
    """)


@app.cell
def _(OUT, REF_RUNS, SETTINGS, combine, ensemble_stats, json, np):
    # per run and split: per-spectrum ensemble quantities + summary stats; the β = 0 reference per seed
    def _load(d, split):
        _z = np.load(d / f"predictions_{split}.npz")
        _p, _y = _z["predictions"].astype(np.float64), _z["labels"].astype(np.float64)
        _c = combine(_p)
        return dict(y=_y, mu=_c["mu"], sig_tot=np.sqrt(_c["s2_tot"]), sig_stat=np.sqrt(_c["s2_stat"]), sig_syst=np.sqrt(_c["s2_syst"]),
                    stats=ensemble_stats(_p, _y))

    runs = {}
    for _name in SETTINGS:
        _d = OUT / f"{_name}_seed0"
        if (_d / "predictions_ood_test.npz").exists():
            runs[_name] = {_s: _load(_d, _s) for _s in ("val", "ood_test")}
    ref_runs = [{_s: _load(_d, _s) for _s in ("val", "ood_test")} for _d in REF_RUNS if (_d / "predictions_ood_test.npz").exists()]
    _ev = OUT / "checks/evaluate.json"
    evaluation = json.loads(_ev.read_text()) if _ev.exists() else None
    return evaluation, ref_runs, runs


@app.cell
def _(ARM, LABEL_ORDER, REF_LABEL, SETTINGS, TARGETS, np, pl, ref_runs, runs):
    # one row per (setting, target): w on ood_test and val, σ_stat / σ_syst ratios to β = 0 on both splits
    def _ref_mean(split, key):
        return np.mean([_r[split]["stats"][key] for _r in ref_runs], 0)

    _ref = {(_s, _k): _ref_mean(_s, _k) for _s in ("val", "ood_test") for _k in ("w", "sig_stat", "sig_syst", "rmse")}
    _rows = []
    for _name, _r in runs.items():
        _fam, _lab = SETTINGS[_name]
        for _j, _t in enumerate(TARGETS):
            _rows.append(dict(
                setting=_lab, family=_fam, arm=ARM[_fam], target=_t,
                w_ood=float(_r["ood_test"]["stats"]["w"][_j]), w_val=float(_r["val"]["stats"]["w"][_j]),
                stat_val=float(_r["val"]["stats"]["sig_stat"][_j] / _ref["val", "sig_stat"][_j]),
                stat_ood=float(_r["ood_test"]["stats"]["sig_stat"][_j] / _ref["ood_test", "sig_stat"][_j]),
                syst_val=float(_r["val"]["stats"]["sig_syst"][_j] / _ref["val", "sig_syst"][_j]),
                syst_ood=float(_r["ood_test"]["stats"]["sig_syst"][_j] / _ref["ood_test", "sig_syst"][_j]),
                rmse_ood=float(_r["ood_test"]["stats"]["rmse"][_j] / _ref["ood_test", "rmse"][_j]),
            ))
    for _j, _t in enumerate(TARGETS):
        _rows.append(dict(setting=REF_LABEL, family="β = 0", arm=REF_LABEL, target=_t,
                          w_ood=float(_ref["ood_test", "w"][_j]), w_val=float(_ref["val", "w"][_j]),
                          stat_val=1.0, stat_ood=1.0, syst_val=1.0, syst_ood=1.0, rmse_ood=1.0))
    per_target = pl.DataFrame(_rows)
    w_ref = {_t: float(_ref["ood_test", "w"][_j]) for _j, _t in enumerate(TARGETS)}
    labels_present = [_l for _l in LABEL_ORDER if _l in set(per_target["setting"])]
    return labels_present, per_target, w_ref


@app.cell
def _(
    ARM_COLORS,
    FAMILY_SHAPES,
    TARGETS,
    alt,
    labels_present,
    mo,
    per_target,
    pl,
    w_ref,
):
    def _panel(target, first):
        _d = per_target.filter(pl.col("target") == target)
        _wr = w_ref[target]
        _y = alt.Y("setting:N", sort=labels_present, title=None, axis=alt.Axis(labelLimit=200) if first else None)
        _x = alt.X("w_ood:Q", title="w on ood_test", scale=alt.Scale(type="log", domain=[0.03, 4], clamp=True), axis=alt.Axis(values=[0.03, 0.1, 0.3, 1, 3]))
        # P2 window: |log w| ≤ 0.7 |log w(β = 0)|
        _win = alt.Chart(pl.DataFrame(dict(lo=[_wr ** -0.7], hi=[_wr ** 0.7]))).mark_rect(color="#8a8a8a", opacity=0.14).encode(
            x=alt.X("lo:Q", scale=alt.Scale(type="log", domain=[0.03, 4])), x2="hi:Q")
        _one = alt.Chart().mark_rule(color="#444", strokeDash=[4, 3]).encode(x=alt.datum(1.0))
        _pts = alt.Chart(_d).mark_point(size=90, filled=True, stroke="white", strokeWidth=1, opacity=0.95).encode(
            x=_x, y=_y,
            color=alt.Color("arm:N", scale=ARM_COLORS, title=None, legend=alt.Legend(orient="top", columns=4, labelLimit=400) if first else None),
            shape=alt.Shape("family:N", scale=FAMILY_SHAPES, legend=None),
            tooltip=["setting", "target", alt.Tooltip("w_ood:Q", format=".2f"), alt.Tooltip("rmse_ood:Q", format=".2f", title="ood RMSE × β = 0")],
        )
        return alt.layer(_win, _one, _pts).properties(width=150 if not first else 150, height=330, title=f"{target} (β = 0: w = {_wr:.2f})")

    _chart = alt.hconcat(*[_panel(_t, _i == 0) for _i, _t in enumerate(TARGETS)], spacing=8).resolve_scale(color="shared", shape="shared")
    mo.vstack([
        mo.md("""
    ## 1. The headline: how honest are the error bars on the held-out hot planets?

    One dot per setting, per target: w on `ood_test` (log axis). **Dashed line: w = 1, honest. Grey band: the P2 window**, |log w| ≤ 0.7 |log w(β = 0)|,
    i.e. the error bars are at least 30 % (in log) closer to honest than without repulsion. To the right of the band: still too small; to the left: too wide.
    The top row is β = 0 (mean of 3 seeds).

    **What to see.** The strong A pushes (β 3e5, 3e6; also 3e4 at 10 h₀) overshoot far to the left: the networks spread so much that the error bars become
    5–20× too wide. A at β 3e4, h₀ moves T, CO and NH3 strongly (CO into the window, T and NH3 past it) but leaves H2O, CO2, CH4 where they were.
    A0 (the same push at the training batch) moves a few targets a little, in both directions. B1 does nothing. The random priors (B2) move all targets towards 1, most evenly at s = 0.3.
    """),
        _chart,
    ])


@app.cell
def _(ARM, ARM_COLORS, FAMILY_SHAPES, SETTINGS, alt, evaluation, mo, pl):
    mo.stop(evaluation is None, mo.md("*Run `checks/evaluate.py` for the rules.*"))
    _lab = {_k: _v[1] for _k, _v in SETTINGS.items()}
    _rows = []
    for _k, _x in evaluation["settings"].items():
        if _k not in SETTINGS:
            continue
        _fam = SETTINGS[_k][0]
        _rows.append(dict(setting=_lab[_k], family=_fam, arm=ARM[_fam], dnll=_x["V"]["dnll"], log_w=_x["P"]["mean_abs_log_w"],
                          V="passes V" if _x["V"]["V"] else "fails V"))
    _ref_logw = next(iter(evaluation["settings"].values()))["P"]["mean_abs_log_w_ref"]
    _df = pl.DataFrame(_rows)
    _x = alt.X("dnll:Q", title="price: member val NLL − β = 0 (nats, log axis)", scale=alt.Scale(type="log", domain=[0.003, 30]), axis=alt.Axis(values=[0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]))
    _y = alt.Y("log_w:Q", title="mean |log w| over the six targets (0 = honest)", scale=alt.Scale(domain=[0, 2]))
    _vline = alt.Chart().mark_rule(color="#444", strokeDash=[4, 3]).encode(x=alt.datum(0.3))
    _vtxt = alt.Chart().mark_text(align="left", dx=4, dy=8, color="#444", fontSize=11).encode(x=alt.datum(0.3), y=alt.datum(2.0), text=alt.datum("V1 limit +0.3"))
    _htxt = alt.Chart().mark_text(align="left", dx=4, dy=-7, color="#8a8a8a", fontSize=11).encode(x=alt.datum(0.003), y=alt.datum(_ref_logw), text=alt.datum("β = 0"))
    _href = alt.Chart().mark_rule(color="#8a8a8a", strokeDash=[2, 3]).encode(y=alt.datum(_ref_logw))
    _pts = alt.Chart(_df).mark_point(size=120, filled=True, stroke="white", strokeWidth=1).encode(
        x=_x, y=_y, color=alt.Color("arm:N", scale=ARM_COLORS, title=None, legend=alt.Legend(orient="top", columns=4, labelLimit=400)),
        shape=alt.Shape("family:N", scale=FAMILY_SHAPES, legend=None),
        tooltip=["setting", "V", alt.Tooltip("dnll:Q", format="+.3f"), alt.Tooltip("log_w:Q", format=".3f")])
    _txt = alt.Chart(_df).mark_text(align="left", dx=9, dy=-2, fontSize=11, color="#333").encode(x=_x, y=_y, text="setting")
    mo.vstack([
        mo.md("""
    ## 2. Price and gain

    Each setting once: **x, the price on normal spectra** (mean member validation NLL above β = 0; the rule V1 allows +0.3, left of the dashed line);
    **y, the gain off the data** (mean |log w| over the six targets on `ood_test`; lower is more honest; grey dotted: β = 0, at price 0).
    A good setting sits low and left of the dashed line. Only two settings are left of it at all (A at h₀), and they gain little; the settings that gain most
    (B2) pay 5–15 nats; the strong and long-range A pushes pay +0.4–0.5 nats *and* lose (they overshoot to w ≪ 1).
    """),
        alt.layer(_vline, _vtxt, _href, _htxt, _pts, _txt).properties(width=760, height=380),
    ])


@app.cell
def _(ARM_COLORS, FAMILY_SHAPES, TARGETS, alt, mo, per_target, pl):
    def _panel(target, xf, yf, title, first):
        _d = per_target.filter(pl.col("target") == target)
        _sc = alt.Scale(type="log", domain=[0.5, 500], clamp=True)
        _ax = alt.Axis(values=[1, 3, 10, 30, 100, 300])
        _diag = alt.Chart(pl.DataFrame(dict(a=[0.5, 500]))).mark_line(color="#8a8a8a", strokeDash=[4, 3]).encode(x=alt.X("a:Q", scale=_sc), y=alt.Y("a:Q", scale=_sc))
        _pts = alt.Chart(_d).mark_point(size=80, filled=True, stroke="white", strokeWidth=1).encode(
            x=alt.X(f"{xf}:Q", scale=_sc, axis=_ax, title="on validation (× β = 0)"), y=alt.Y(f"{yf}:Q", scale=_sc, axis=_ax, title=f"{title} on ood_test (× β = 0)" if first else None),
            color=alt.Color("arm:N", scale=ARM_COLORS, title=None, legend=alt.Legend(orient="top", columns=4, labelLimit=400) if first else None),
            shape=alt.Shape("family:N", scale=FAMILY_SHAPES, legend=None),
            tooltip=["setting", "target", alt.Tooltip(f"{xf}:Q", format=".2f", title="val ×"), alt.Tooltip(f"{yf}:Q", format=".2f", title="ood_test ×")])
        return alt.layer(_diag, _pts).properties(width=165, height=165, title=target)

    def _row(xf, yf, title):
        return alt.hconcat(*[_panel(_t, xf, yf, title, _i == 0) for _i, _t in enumerate(TARGETS)], spacing=6)

    mo.vstack([
        mo.md("""
    ## 3. Where do the error bars grow: off the data, or everywhere?

    Honest error bars off the data are no use if they come from making *all* error bars wider. Per target and setting, the growth against β = 0 (median over
    spectra) on normal validation spectra (x) and on the held-out `ood_test` spectra (y), log axes; the dashed diagonal is "the same growth everywhere".
    **Above the diagonal: the change is concentrated off the data.**

    *Top:* the spread of the networks, σ_stat. *Bottom:* the error bar each network learns, σ_syst (the mean of the σ_i²).

    **What to see.** A lies far above the diagonal: on validation σ_stat and σ_syst stay within 4 % of β = 0 at h₀ (within 20 % for the strong pushes),
    off the data σ_stat grows up to ×80. It acts only where it was applied. B2 lies *below* the diagonal: σ_stat grows ×2–5 on validation at s = 0.3
    (up to ×38 at s = 3) but only ×1.1–1.9 off the data (up to ×11), and σ_syst grows on validation too (×1.5–3.7 at s = 0.3, up to ×27): the part of the
    random prior a network cannot cancel looks like noise to it, so it learns a larger σ. So B2's better w off the data is mostly "wider error bars
    everywhere" (val w 0.26–0.46; β = 0 is already too wide there at 0.54–0.78), and that is what its validation NLL pays for.
    A0 widens on validation (×1.2–1.4 at 3e4), where it fights the labels; at 3e5 one network breaks on CO (val RMSE ×19), hence its outliers.
    """),
        _row("stat_val", "stat_ood", "σ_stat"),
        _row("syst_val", "syst_ood", "σ_syst"),
    ])


@app.cell
def _(SETTINGS, TARGETS, mo, runs):
    _opts = {SETTINGS[_k][1]: _k for _k in SETTINGS if _k in runs}
    pick_setting = mo.ui.dropdown(options=_opts, value="A  β 3e4, h0" if "hot_A_b3e4_h1" in runs else next(iter(_opts)), label="setting")
    pick_target = mo.ui.dropdown(options=TARGETS, value="T", label="target")
    return pick_setting, pick_target


@app.cell
def _(
    ARM,
    MAD_GAUSS,
    REF_LABEL,
    SETTINGS,
    TARGETS,
    alt,
    mo,
    np,
    pl,
    ref_runs,
    runs,
):
    # w per T bin along T (validation + ood_test spectra together), for a fixed set of settings: one per arm + the A neighbour
    T_EDGES = np.r_[np.linspace(100, 2000, 11)[:-1], [2000, 2250, 2500, 2800, 3200, 3800, 5500]]
    _SHOW = ["hot_A_b3e4_h1", "hot_A_b1e4_h1", "hot_A0_b3e4_h1", "hot_B1", "hot_B2_s0.3"]

    def _both(r):
        return {_k: np.concatenate([r["val"][_k], r["ood_test"][_k]]) for _k in ("y", "mu", "sig_tot", "sig_stat")}

    def _w_rows(sp, label, arm, seed):
        _apull = np.abs(sp["mu"] - sp["y"]) / sp["sig_tot"]
        _out = []
        for _lo, _hi in zip(T_EDGES[:-1], T_EDGES[1:]):
            _sel = (sp["y"][:, 0] > _lo) & (sp["y"][:, 0] <= _hi)
            if _sel.sum() < 20:
                continue
            _w = np.median(_apull[_sel], 0) / MAD_GAUSS
            _out += [dict(setting=label, arm=arm, seed=seed, T=(_lo + _hi) / 2, target=_t, w=float(_w[_j])) for _j, _t in enumerate(TARGETS)]
        return _out

    _rows = []
    for _i, _r in enumerate(ref_runs):
        _rows += _w_rows(_both(_r), REF_LABEL, REF_LABEL, _i)
    for _k in _SHOW:
        if _k in runs:
            _rows += _w_rows(_both(runs[_k]), SETTINGS[_k][1], ARM[SETTINGS[_k][0]], 0)
    along_T = pl.DataFrame(_rows).group_by(["setting", "arm", "T", "target"]).agg(pl.col("w").mean()).sort("T")
    _dom = [REF_LABEL] + [SETTINGS[_k][1] for _k in _SHOW]
    _dash = alt.Scale(domain=_dom, range=[[1, 0], [1, 0], [5, 3], [1, 0], [5, 3], [1, 0]])
    _col = alt.Scale(domain=_dom, range=["#8a8a8a", "#257de0", "#257de0", "#f47230", "#00b894", "#00b894"])

    def _panel(target, first):
        _d = along_T.filter(pl.col("target") == target)
        _shade = alt.Chart(pl.DataFrame(dict(lo=[2000], hi=[5500]))).mark_rect(color="#8a8a8a", opacity=0.15).encode(
            x=alt.X("lo:Q", scale=alt.Scale(domain=[0, 5500], nice=False)), x2="hi:Q")
        _one = alt.Chart().mark_rule(color="#444", strokeDash=[4, 3]).encode(y=alt.datum(1))
        _lines = alt.Chart(_d).mark_line(strokeWidth=2.2, point=alt.OverlayMarkDef(size=28, filled=True)).encode(
            x=alt.X("T:Q", title="true T [K]", scale=alt.Scale(domain=[0, 5500], nice=False)),
            y=alt.Y("w:Q", title="w (error bar too small by)", scale=alt.Scale(type="log", domain=[0.05, 5], clamp=True)),
            color=alt.Color("setting:N", scale=_col, title=None,
                            legend=alt.Legend(orient="top", columns=6, labelLimit=300, symbolType="stroke", symbolStrokeWidth=3, symbolSize=400) if first else None),
            strokeDash=alt.StrokeDash("setting:N", scale=_dash, title=None, legend=None),
            tooltip=["setting", alt.Tooltip("T:Q", format=".0f"), alt.Tooltip("w:Q", format=".2f")],
        )
        return alt.layer(_shade, _one, _lines).properties(width=330, height=200, title=target)

    _c = [_panel(_t, _i == 0) for _i, _t in enumerate(TARGETS)]
    mo.vstack([
        mo.md("""
    ## 4. Along T: where along the temperature axis do the error bars change?

    Per T bin, w (median |pull| / 0.6745) for validation spectra (T < 2000 K) and the held-out `ood_test` spectra (grey, T > 2000 K), log axis, 1 = honest.
    β = 0 (grey, mean of 3 seeds), A at β 3e4 / h₀ (blue solid) and its weaker neighbour 1e4 / h₀ (blue dashed), A0 at the same β and h (orange), B1 (aqua dashed)
    and B2 s = 0.3 (aqua solid).

    **What to see.** Left of 2000 K, A lies on β = 0: the repulsion does not touch the normal spectra. In the held-out region it pulls T and NH3 below 1
    (too wide), CO to about 1, and leaves H2O, CO2, CH4 near β = 0. B2 lowers w everywhere, also on the normal spectra (already too wide there).
    """),
        alt.vconcat(alt.hconcat(*_c[:3]), alt.hconcat(*_c[3:])).resolve_scale(color="shared", strokeDash="shared"),
    ])
    return (T_EDGES,)


@app.cell
def _(
    REF_LABEL,
    SETTINGS,
    T_EDGES,
    UNITS,
    alt,
    mo,
    np,
    pick_setting,
    pick_target,
    pl,
    ref_runs,
    runs,
):
    # absolute values along T for one chosen setting against β = 0 seed 0 (as slice 006 section 3)
    _j = ["T", "H2O", "CO2", "CH4", "CO", "NH3"].index(pick_target.value)
    _Q = ["actual error (RMSE)", "claimed error bar (RMS σ_tot)", "spread of the networks (RMS σ_stat)"]
    _QC = alt.Scale(domain=_Q, range=["#1f1f1f", "#6a3fd0", "#b49be8"])

    def _rows(r, label):
        _sp = {_k: np.concatenate([r["val"][_k], r["ood_test"][_k]]) for _k in ("y", "mu", "sig_tot", "sig_stat")}
        _out = []
        for _lo, _hi in zip(T_EDGES[:-1], T_EDGES[1:]):
            _sel = (_sp["y"][:, 0] > _lo) & (_sp["y"][:, 0] <= _hi)
            if _sel.sum() < 20:
                continue
            _v = (np.sqrt(((_sp["mu"][_sel, _j] - _sp["y"][_sel, _j]) ** 2).mean()), np.sqrt((_sp["sig_tot"][_sel, _j] ** 2).mean()),
                  np.sqrt((_sp["sig_stat"][_sel, _j] ** 2).mean()))
            _out += [dict(ensemble=label, T=(_lo + _hi) / 2, quantity=_q, value=float(_x), n=int(_sel.sum())) for _q, _x in zip(_Q, _v)]
        return _out

    _lab = SETTINGS[pick_setting.value][1]
    _df = pl.DataFrame(_rows(ref_runs[0], f"{REF_LABEL}, seed 0") + _rows(runs[pick_setting.value], _lab))
    _shade = alt.Chart(pl.DataFrame(dict(lo=[2000], hi=[5500]))).mark_rect(color="#8a8a8a", opacity=0.15).encode(
        x=alt.X("lo:Q", scale=alt.Scale(domain=[0, 5500], nice=False)), x2="hi:Q")

    def _panel(label):
        _d = _df.filter(pl.col("ensemble") == label)
        _l = alt.Chart(_d).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=25, filled=True)).encode(
            x=alt.X("T:Q", title="true T [K]", scale=alt.Scale(domain=[0, 5500], nice=False)),
            y=alt.Y("value:Q", title=f"{pick_target.value} error / error bar [{UNITS[pick_target.value]}]", scale=alt.Scale(type="log")),
            color=alt.Color("quantity:N", scale=_QC, title=None, legend=alt.Legend(orient="top", columns=3, labelLimit=400, symbolStrokeWidth=3)),
            tooltip=["ensemble", "quantity", alt.Tooltip("T:Q", format=".0f"), alt.Tooltip("value:Q", format=".3g"), "n"])
        return alt.layer(_shade, _l).properties(width=480, height=300, title=label)

    mo.vstack([
        mo.md("""
    ### 4a. Absolute values for one setting

    Choose a setting and a target. Per T bin (validation + `ood_test`), root mean square over the spectra of the bin: **black** the actual error of the
    ensemble mean, **purple** the claimed error bar σ_tot, **light purple** its part from the networks disagreeing, σ_stat. Honest error bars follow the black
    line. Left: β = 0 (seed 0); right: the chosen setting. Shared log axis.
    """),
        mo.hstack([pick_setting, pick_target], justify="start"),
        alt.hconcat(_panel(f"{REF_LABEL}, seed 0"), _panel(_lab)).resolve_scale(y="shared"),
    ])


@app.cell
def _(SETTINGS, UNITS, alt, mo, np, pick_target, pl, ref_runs, runs):
    # per spectrum on ood_test: does σ_stat point at the spectra with large errors?
    _j = ["T", "H2O", "CO2", "CH4", "CO", "NH3"].index(pick_target.value)
    _SHOW = [("β = 0 (seed 0)", ref_runs[0] if ref_runs else None)] + [
        (SETTINGS[_k][1], runs.get(_k)) for _k in ("hot_A_b3e4_h1", "hot_A0_b3e4_h1", "hot_B2_s0.3")]
    _rng = np.random.default_rng(0)
    _panels = []
    for _lab, _r in _SHOW:
        if _r is None:
            continue
        _o = _r["ood_test"]
        _idx = _rng.choice(len(_o["y"]), size=min(1500, len(_o["y"])), replace=False)
        _d = pl.DataFrame(dict(err=np.abs(_o["mu"][_idx, _j] - _o["y"][_idx, _j]), sig_stat=_o["sig_stat"][_idx, _j], sig_tot=_o["sig_tot"][_idx, _j],
                               T=_o["y"][_idx, 0]))
        _lo = float(max(min(_d["err"].quantile(0.01), _d["sig_stat"].quantile(0.01)), 1e-6))
        _hi = float(max(_d["err"].max(), _d["sig_stat"].max()))
        _sc = alt.Scale(type="log", domain=[_lo, _hi], clamp=True)
        _diag = alt.Chart(pl.DataFrame(dict(a=[_lo, _hi]))).mark_line(color="#8a8a8a", strokeDash=[4, 3]).encode(x=alt.X("a:Q", scale=_sc), y=alt.Y("a:Q", scale=_sc))
        _pts = alt.Chart(_d).mark_circle(size=12, opacity=0.4, color="#1f1f1f").encode(
            x=alt.X("sig_stat:Q", scale=_sc, title=f"σ_stat [{UNITS[pick_target.value]}]"),
            y=alt.Y("err:Q", scale=_sc, title=f"|error| [{UNITS[pick_target.value]}]"),
            tooltip=[alt.Tooltip("T:Q", format=".0f"), alt.Tooltip("err:Q", format=".3g"), alt.Tooltip("sig_stat:Q", format=".3g"), alt.Tooltip("sig_tot:Q", format=".3g")])
        _rho = float(_r["ood_test"]["stats"]["rho_stat_err"][_j])
        _panels.append(alt.layer(_diag, _pts).properties(width=250, height=250, title=f"{_lab}: ρ = {_rho:.2f}"))
    mo.vstack([
        mo.md("""
    ### 4b. Single spectra: does the spread point at the large errors?

    1,500 held-out `ood_test` spectra for the target chosen above: the spread of the networks σ_stat (x) against the actual error (y), log axes; dashed:
    error = σ_stat. ρ = rank correlation over all `ood_test` spectra. A useful spread is large where the error is large (high ρ) *and* about the size of the
    error (cloud along the diagonal). Points above the diagonal: the networks agree on a wrong answer.

    **What to see (T).** At β = 0, A0 and B2 most points lie above the diagonal: the spread is too small for the error. With A (β 3e4, h₀) the cloud moves
    below it: the spread is now larger than the error for most spectra (too wide for T, as w = 0.41 said). The ordering (ρ) changes little:
    0.78 at β = 0, 0.82–0.84 for the others.
    """),
        alt.hconcat(*_panels),
    ])


@app.cell
def _(OUT, SETTINGS, alt, json, mo, pl):
    # training dynamics of the repulsion runs: the repulsion term and σ_stat at the repulsion points
    _rows = []
    for _k, (_fam, _lab) in SETTINGS.items():
        _f = OUT / f"{_k}_seed0/history.jsonl"
        if _fam not in ("A", "A0") or not _f.exists():
            continue
        for _line in _f.read_text().splitlines():
            _h = json.loads(_line)
            if "sigma_stat_rep" in _h and _h["epoch"] > 0:
                _rows.append(dict(family=_fam, setting=_lab, epoch=_h["epoch"], rep=max(_h["rep"], 1e-6), sig_rep=_h["sigma_stat_rep"]))
    _df = pl.DataFrame(_rows)
    _ORDER = {"A": [SETTINGS[_k][1] for _k in SETTINGS if SETTINGS[_k][0] == "A"], "A0": [SETTINGS[_k][1] for _k in SETTINGS if SETTINGS[_k][0] == "A0"]}
    # strength is a magnitude: one hue per arm, light -> dark (A blue, A0 orange)
    _RANGE = {"A": ["#84b9f3", "#338ced", "#257de0", "#1b64be", "#1757ac"], "A0": ["#f8a06f", "#c4501a"]}

    def _panel(fam, field, title, ytitle):
        _d = _df.filter(pl.col("family") == fam)
        return alt.Chart(_d).mark_line(strokeWidth=2).encode(
            x=alt.X("epoch:Q"), y=alt.Y(f"{field}:Q", title=ytitle, scale=alt.Scale(type="log")),
            color=alt.Color("setting:N", scale=alt.Scale(domain=_ORDER[fam], range=_RANGE[fam][: len(_ORDER[fam])]), title=fam,
                            legend=alt.Legend(orient="right", labelLimit=300)),
            tooltip=["setting", "epoch", alt.Tooltip(f"{field}:Q", format=".3g")],
        ).properties(width=380, height=220, title=title)

    mo.vstack([
        mo.md("""
    ## 5. During training

    *Left:* the repulsion term R (log axis); *right:* the spread of the networks at the repulsion points (standardized units; A: unlabeled hot spectra,
    A0: the training batch). Top A, bottom A0.

    **What to see.** In A with the strong or long-range pushes the spread at the unlabeled spectra jumps to 1–3 standardized units within about 25 epochs
    and stays there to the end, although the repulsion term has long faded (R down to 1e-3 – 1e-2): once pushed apart, nothing pulls the networks back
    there (no labels). That is why they overshoot. With h₀ the spread rises slowly to the last epoch (3e4: 0.1 → 0.34; 1e4: ≈ 0.17).
    In A0 the spread at the training batch *falls* during training (to 0.01–0.07) while R grows: the labels hold the networks together, and the
    repulsion only costs NLL.
    """),
        alt.vconcat(
            alt.hconcat(_panel("A", "rep", "A: repulsion term", "R"), _panel("A", "sig_rep", "A: σ_stat at the unlabeled spectra", "σ_stat (standardized)")),
            alt.hconcat(_panel("A0", "rep", "A0: repulsion term", "R"), _panel("A0", "sig_rep", "A0: σ_stat at the training batch", "σ_stat (standardized)")),
        ).resolve_scale(color="independent"),
    ])


@app.cell
def _(SETTINGS, TARGETS, evaluation, mo, pl):
    mo.stop(evaluation is None)
    _rows = []
    for _k, _x in evaluation["settings"].items():
        if _k not in SETTINGS:
            continue
        _v, _p = _x["V"], _x["P"]
        _rows.append({
            "setting": SETTINGS[_k][1], "seeds": len(_x["seeds"]),
            "V1 ΔNLL": round(_v["dnll"], 3), "V2 val RMSE × (max)": round(max(_v["rmse_ratio"]), 2),
            "V3 worst member ×": round(max(_v["worst_member_ratio"]), 2), "V": "✓" if _v["V"] else "✗",
            "P1 (n of 6)": f"{'✓' if _p['P1'] else '✗'} {_p['n_p1']}", "P2 (n of 6)": f"{'✓' if _p['P2'] else '✗'} {_p['n_p2']}",
            "P3": "✓" if _p["P3"] else "✗", "mean |log w|": round(_p["mean_abs_log_w"], 3),
            **{f"w {_t}": round(_w, 2) for _t, _w in zip(TARGETS, _x["ood_w"])},
        })
    _order = [_v[1] for _v in SETTINGS.values()]
    _df = pl.DataFrame(_rows).with_columns(pl.col("setting").replace_strict({_l: _i for _i, _l in enumerate(_order)}, default=99).alias("_o")).sort("_o").drop("_o")
    _ch = evaluation["choice"]
    _txt = ", ".join(f"{_a.split('_')[1]}: {('`' + _c + '`') if _c else 'none'}" for _a, _c in sorted(_ch.items()) if _a.startswith("hot"))
    mo.vstack([
        mo.md("""
    ## 6. All numbers and the rules (seed 0)

    From `runs/2026_12_02_repulsion_unlabeled/checks/evaluate.py` (`out/checks/evaluate.json`). ΔNLL: member val NLL above β = 0 (V1 ≤ 0.3); val RMSE: the worst
    target, ensemble mean against β = 0 (V2 ≤ 1.15); worst member: the worst member's val RMSE against the median β = 0 member (V3 ≤ 2). P1, P2: number of the six
    targets that pass (more than half needed). w on `ood_test`; β = 0: 1.72, 1.85, 1.55, 1.91, 2.92, 1.90, mean |log w| 0.659.
    """),
        mo.ui.table(_df, selection=None, page_size=20),
        mo.md(f"**Choice rule at seed 0** (per arm, among settings passing V and P3, the smallest mean |log w|): {_txt}."),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. What we learned so far (hot, seed 0)

    Log with all numbers: `docs/slices/008-repulsion-unlabeled.md` (2026-12-02 and 2026-12-03).

    1. **Repulsion at unlabeled spectra acts where it is applied, and only there.** A leaves the normal spectra untouched (validation σ_stat, σ_syst and w within
       5 %) and widens the spread on held-out planets it never saw (the repulsion points are other planets than `ood_test`). This is what slice 006 could not do.
    2. **The place matters.** The same push at the training batch (A0) fights the labels: +1.1 nats of validation NLL at β 3e4 / h₀, and almost no change off the data.
    3. **The push is hard to dose.** Nothing pulls the networks back at unlabeled points, so their spread there grows all through training. Strong or long-range
       pushes overshoot (error bars 3–20× too wide) and fail V; only β ≤ 3e4 with h = h₀ passes V.
    4. **One kernel over six targets pushes unevenly.** At β 3e4 / h₀ the networks spread along T, CO and NH3 (cheap directions) and not along H2O, CO2 and CH4
       (pinned down by strong spectral features); a weaker push does not fix that. No A setting passes P2. Next: one kernel per target.
    5. **Bootstrap (B1) does nothing off the data. Random priors (B2) give the most honest-looking w off the data, but by widening all error bars**, more on
       normal spectra than off the data, at 5–15 nats of validation NLL.

    **Next** (each with Marco's OK): the per-target kernel for A; possibly B2 at smaller s. Then the band region (stage 2b) and seeds 1, 2 (stage 3).
    """)


if __name__ == "__main__":
    app.run()
