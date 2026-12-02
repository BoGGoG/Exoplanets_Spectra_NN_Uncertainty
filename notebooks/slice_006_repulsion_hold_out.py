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

    from source_jax.eval.holdout import binned, ensemble_stats, growth_ratio, growth_ratio_robust, val_factor_transfer
    from source_jax.eval.metrics import combine, summary
    from source_jax.train import TrainConfig, lr_for_epoch

    _ = alt.data_transformers.disable_max_rows()
    TARGETS = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]
    # categorical slots 1-3 of the reference palette (validated all-pairs); one per ensemble variant
    VARIANTS = {"b0": "β = 0", "loglik3e4": "loglik β = 3e4", "mu1e3": "μ β = 1e3"}
    VAR_COLORS = alt.Scale(domain=list(VARIANTS.values()), range=["#257de0", "#f47230", "#00b894"])
    return (
        Path,
        TARGETS,
        TrainConfig,
        VARIANTS,
        VAR_COLORS,
        alt,
        binned,
        combine,
        ensemble_stats,
        growth_ratio,
        growth_ratio_robust,
        json,
        lr_for_epoch,
        mo,
        np,
        os,
        pl,
        summary,
        val_factor_transfer,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Slice 006: error bars away from the training data

    **Goal of the project:** predict the atmosphere of one real planet, WASP-39b, from its transmission spectrum, with honest error bars.
    The method: an ensemble of M = 10 networks, each trained with the Gaussian negative log-likelihood, so each network $i$ predicts a mean
    $\mu_i$ and an error bar $\sigma_i$ for each of the six targets (temperature T and five log abundances). The ensemble combines them as

    $$\bar\mu = \tfrac1M \textstyle\sum_i \mu_i, \qquad \sigma_{\rm syst}^2 = \tfrac1M \sum_i \sigma_i^2, \qquad \sigma_{\rm stat}^2 = \mathrm{Var}_i\,\mu_i, \qquad \sigma_{\rm tot}^2 = \sigma_{\rm stat}^2 + \sigma_{\rm syst}^2 .$$

    $\sigma_{\rm syst}$ is what each network has learned about how well spectra like this one can be predicted; $\sigma_{\rm stat}$ is how much
    the networks disagree. On spectra like the training spectra the networks agree (σ_stat is small) and every network's σ is right
    (slice 005). **The open question of this slice:** what happens where there was no training data? There the networks should disagree more,
    and function-space *repulsion* (an extra term in the loss that pushes the networks' outputs apart) might help them do so.

    This slice has three parts:

    - **A, the learning rate schedule.** Before comparing ensembles we fix one training schedule for all new runs (section 1).
    - **C, the hold-out test.** Train without a region of the data, then look at the error bars in that region, with and without repulsion (sections 2–5).
    - **B, the N_train scan with the new schedule** (section 6): does σ_stat shrink like $1/\sqrt{N}$ with more training spectra?

    All numbers are on simulated, noise-free spectra, split by planet, with 52 wavelength bins. Decisions use the validation set only; rules were
    fixed before the runs (`docs/slices/006-repulsion-hold-out.md`). The notebook reads the run directories when it runs: re-run it for new results.
    **Pull** = (prediction − truth) / σ. Width 1 and 68 % coverage of 0.683 mean calibrated.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Learning rate schedule (part A)

    Until now all networks were trained with the schedule inherited from the PyTorch code: cosine with warm restarts, peaks at
    1e-3, 6e-4, 3.6e-4, 2.2e-4 and a final decay to almost 0 at epoch 122. It works well, but its shape is tied to 123 epochs, and the learned σ depends on the
    learning rate (Butter et al. 2026: the smallest learned σ_syst scales like $\sqrt{\eta}$), so runs of different length are hard to compare.

    We tried three alternatives (top panel):

    - **constant**: warmup for 3 epochs, then a constant learning rate;
    - **constant_decay** (warmup–stable–decay): the same, plus a linear decay over the last 25 % of the epochs to lr/39;
    - for reference **cosine with restarts**.
    """)


@app.cell
def _(TrainConfig, alt, lr_for_epoch, pl):
    _rows = []
    for _name, _cfg in {
        "cosine with restarts (1e-3, 123 epochs)": TrainConfig(lr=1e-3, epochs=123, lr_schedule="cosine_restarts"),
        "constant (3e-4)": TrainConfig(lr=3e-4, epochs=150, lr_schedule="constant"),
        "constant_decay (6e-4)": TrainConfig(lr=6e-4, epochs=150, lr_schedule="constant_decay"),
    }.items():
        _rows += [dict(schedule=_name, epoch=e, lr=lr_for_epoch(_cfg, e)) for e in range(_cfg.epochs)]
    lr_chart = (
        alt.Chart(pl.DataFrame(_rows))
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("epoch:Q", title="epoch"),
            y=alt.Y("lr:Q", title="learning rate"),
            color=alt.Color("schedule:N", scale=alt.Scale(range=["#257de0", "#f47230", "#00b894"]), legend=alt.Legend(orient="bottom", columns=1, labelLimit=400)),
            tooltip=["schedule", "epoch", alt.Tooltip("lr:Q", format=".2e")],
        )
        .properties(width=560, height=320, title="The three schedules")
    )
    return (lr_chart,)


@app.cell
def _(Path, TARGETS, json, np, summary):
    # every run of part A: (family, lr, path)
    A_RUNS = [("constant", lr, f"runs/2026_11_26_constant_lr/out/lr{tag}_seed0") for lr, tag in ((3e-5, "3e-5"), (1e-4, "1e-4"), (3e-4, "3e-4"), (1e-3, "1e-3"))]
    A_RUNS += [("constant_decay", lr, f"runs/2026_11_26_lr_decay/out/wsd{tag}_seed0") for lr, tag in ((1e-4, "1e-4"), (3e-4, "3e-4"), (6e-4, "6e-4"), (1e-3, "1e-3"))]
    A_RUNS += [("cosine (52 bins)", 1e-3, "runs/2026_11_26_lr_decay/out/cos52_seed0")]

    a_hist, a_rows = [], []
    for _fam, _lr, _p in A_RUNS:
        _d = Path(_p)
        if not (_d / "history.jsonl").exists():
            continue
        for _line in (_d / "history.jsonl").read_text().splitlines():
            _h = json.loads(_line)
            a_hist.append(dict(family=_fam, peak_lr=f"{_lr:.0e}", epoch=_h["epoch"], lr=_h["lr"], val_nll=float(np.mean(_h["val_nll"][:10]))))
        if not ((_d / "predictions_val.npz").exists() and (_d / "meta.json").exists()):
            continue
        _z = np.load(_d / "predictions_val.npz")
        _s = summary(_z["predictions"].astype(float), _z["labels"].astype(float))
        _meta = json.loads((_d / "meta.json").read_text())
        a_rows.append(dict(
            schedule=_fam, peak_lr=f"{_lr:.0e}", member_val_nll=round(float(np.mean(_meta["best_val_nll"][:10])), 3),
            **{f"RMSE {t}": round(_s["rmse"][t], 4 if t != "T" else 1) for t in TARGETS},
            member_pull_width=f"{min(_s['pull_member_std'].values()):.2f}–{max(_s['pull_member_std'].values()):.2f}",
        ))
    return a_hist, a_rows


@app.cell
def _(a_hist, alt, lr_chart, mo, pl):
    _df = pl.DataFrame(a_hist).filter(pl.col("epoch") >= 3)
    _nll = (
        alt.Chart(_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("epoch:Q"),
            y=alt.Y("val_nll:Q", title="mean member val NLL (lower is better)", scale=alt.Scale(domain=[-28.5, -10], clamp=True)),
            # peak lr is a magnitude: one hue, light -> dark
            color=alt.Color("peak_lr:O", title="peak lr", scale=alt.Scale(scheme="blues", domain=["3e-05", "1e-04", "3e-04", "6e-04", "1e-03"])),
            tooltip=["family", "peak_lr", "epoch", alt.Tooltip("val_nll:Q", format=".3f"), alt.Tooltip("lr:Q", format=".2e")],
        )
        .properties(width=380, height=340)
        .facet(column=alt.Column("family:N", title=None, sort=["constant", "constant_decay", "cosine (52 bins)"]))
        .resolve_scale(color="shared")
    )
    mo.vstack([
        lr_chart,
        _nll,
        mo.md("""
    *Bottom:* validation NLL during training (mean of the 10 networks, values above −10 clipped). **At a constant learning rate the networks never get
    below about −23**, whatever the value: the optimizer noise keeps them from settling. With a final decay they reach the cosine level (≈ −27.5) within the
    last 38 epochs.
    """),
    ])


@app.cell
def _(Path, a_rows, json, mo, pl):
    _sched = Path("runs/2026_11_26_lr_decay/out/checks/schedule.json")
    _choice = json.loads(_sched.read_text()) if _sched.exists() else None
    _txt = (
        f"**Choice of stage 0 (rule fixed before the runs): `{_choice['name']}`** (`{_choice['overrides']}`); all hold-out runs below use it."
        if _choice else "*Stage 0 not decided yet (runs `wsd1e-3`, `wsd6e-4` still running).*"
    )
    mo.vstack([
        mo.md("""
    The table holds the finished runs of part A (validation set, ensemble-mean RMSE in original units: T in K, abundances in dex).
    The same member NLL does **not** mean the same accuracy: at peak lr 1e-4 and 3e-4 the decay schedule matches cosine in NLL, but the ensemble
    mean is 38 % (T) and 62 % (CO2) worse. A low peak learning rate gives narrow σ around worse means. The rule for the schedule therefore also asks for the RMSE:
    a decay candidate is used only if its RMSE is within 10 % of cosine on at least 4 of 6 targets, otherwise we keep cosine.
    """),
        mo.ui.table(pl.DataFrame(a_rows), selection=None),
        mo.md(_txt),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. The hold-out test (part C): what we test

    The labels of the simulated spectra are drawn independently of each other, so we can cut out a region of one label cleanly. We cut on the
    **temperature**, which also removes whole planets (the split is by planet). Two regions:

    - **`hot`: T > 2000 K** (10 % of the spectra). *Extrapolation*: the networks never saw anything that hot.
    - **`band`: 1000 K < T ≤ 1200 K** (13 %). *Interpolation*: a gap with training data on both sides. WASP-39b's temperature (≈ 1100–1200 K) lies in it.

    The held-out spectra are removed from training *and* validation, as in reality. Afterwards we predict them (`ood_val`: those from the
    train + val part, used by the rules; `ood_test`: those from the test part, only reported) and compare with normal validation spectra.

    **What "honest" means off the data.** On validation spectra σ_tot is already too wide (pull width 0.6–0.8), so we do not ask for pull width 1 on
    the held-out spectra. We ask whether **the error bars grow as much as the errors**:

    $$ r = \frac{\mathrm{RMSE}_{\rm ood} / \mathrm{RMSE}_{\rm val}}{\mathrm{median}\,\sigma_{\rm tot,ood} / \mathrm{median}\,\sigma_{\rm tot,val}} .$$

    r = 1: the error bars keep pace; **r > 1: over-confident off the data**. Repulsion "helps" if it brings r closer to 1 and makes σ_stat larger
    there, without hurting the normal spectra (rules O0–O2 in the slice file). Ensembles: β = 0 (no repulsion), repulsion in log-likelihood space
    (β = 3e4) and in μ space (β = 1e3): the strongest settings of slice 005 that did not break the training. Three seeds each.
    """)


@app.cell
def _(alt, mo, np, pl):
    from source_jax.data import load_grouped_split

    _x, _y, _tr, _va, _te = load_grouped_split(n_bins=52)
    _T = _y[:, 0]
    _edges = np.arange(0, 5600, 100)
    _h, _ = np.histogram(_T, _edges)
    _df = pl.DataFrame(dict(T_lo=_edges[:-1], T_hi=_edges[1:], spectra=_h))
    _regions = pl.DataFrame(dict(region=["band (held out)", "hot (held out)"], lo=[1000, 2000], hi=[1200, 5500]))
    _shade = alt.Chart(_regions).mark_rect(opacity=0.18, color="#6a4ce2").encode(x="lo:Q", x2="hi:Q", tooltip=["region"])
    _bars = alt.Chart(_df).mark_bar(color="#8a8a8a", stroke="white", strokeWidth=1).encode(
        x=alt.X("T_lo:Q", title="planet temperature T [K]", bin="binned"), x2="T_hi:Q", y=alt.Y("spectra:Q", title="spectra per 100 K"),
        tooltip=["T_lo", "T_hi", "spectra"],
    )
    _txt = alt.Chart(_regions).mark_text(align="left", dx=4, dy=8, baseline="top", color="#444").encode(x="lo:Q", y=alt.value(0), text="region")
    mo.vstack([
        (_shade + _bars + _txt).properties(width=760, height=230, title="Where the held-out regions lie in T (all 105,887 spectra)"),
        mo.md("The other five labels are spread evenly inside both regions (labels are independent), so the cut changes only what the networks know about T."),
    ])


@app.cell
def _(Path, json, mo, os, pl):
    _f = Path(os.environ.get("HOLDOUT_OUT", "runs/2026_11_26_hold_out/out")) / "checks/hold_out.json"
    hold_json = json.loads(_f.read_text()) if _f.exists() else None
    if hold_json is None:
        _out = mo.md("*`checks/evaluate.py` has not run yet: no distances.*")
    else:
        _rows = []
        for _reg, _d in hold_json["distance"].items():
            for _split in ("val", "ood_val"):
                _rows.append(dict(region=_reg, spectra=_split, **{f"q{q}": v for q, v in zip((10, 50, 90), _d[_split])}))
        _out = mo.vstack([
            mo.md("""
    **How far are the held-out spectra from the training spectra?** Distance from each spectrum to its nearest training spectrum, both as the network
    sees them (each spectrum standardized to mean 0, std 1), 10 / 50 / 90 % quantiles over 4,000 spectra. Hot spectra are clearly farther away;
    the band spectra only a little, as expected for a gap between known temperatures.
    """),
            mo.ui.table(pl.DataFrame(_rows), selection=None),
        ])
    _out
    return (hold_json,)


@app.cell
def _(
    Path,
    VARIANTS,
    binned,
    ensemble_stats,
    growth_ratio,
    growth_ratio_robust,
    json,
    np,
    os,
    val_factor_transfer,
):
    # all finished hold-out runs: per run the stats on val / ood_val / test / ood_test and binned curves along T (val + ood_val together)
    HO = Path(os.environ.get("HOLDOUT_OUT", "runs/2026_11_26_hold_out/out"))  # env: dry runs only
    T_EDGES = {"hot": np.r_[np.linspace(100, 2000, 11)[:-1], [2000, 2250, 2500, 2800, 3200, 3800, 5500]],
               "band": np.r_[np.linspace(100, 1000, 10)[:-1], [1000, 1050, 1100, 1150, 1200], np.linspace(1300, 2400, 8)]}

    def _load(d, split):
        _z = np.load(d / f"predictions_{split}.npz")
        return _z["predictions"].astype(np.float64), _z["labels"].astype(np.float64)

    ho_runs = []
    for _reg in ("hot", "band"):
        for _v, _label in VARIANTS.items():
            for _s in (0, 1, 2):
                _d = HO / f"{_reg}_{_v}_seed{_s}"
                if not (_d / "predictions_ood_test.npz").exists():
                    continue
                _p = {k: _load(_d, k) for k in ("val", "ood_val", "test", "ood_test")}
                _st = {k: ensemble_stats(*v) for k, v in _p.items()}
                _both = (np.concatenate([_p["val"][0], _p["ood_val"][0]], 1), np.concatenate([_p["val"][1], _p["ood_val"][1]]))
                ho_runs.append(dict(
                    region=_reg, variant=_label, seed=_s, stats=_st,
                    r=growth_ratio(_st["ood_val"], _st["val"]), r_robust=growth_ratio_robust(_st["ood_val"], _st["val"]), r_test=growth_ratio(_st["ood_test"], _st["test"]),
                    factor=val_factor_transfer(*_p["val"], *_p["ood_val"]),
                    curve=binned(*_both, 0, T_EDGES[_reg]),
                    member_val_nll=float(np.mean(json.loads((_d / "meta.json").read_text())["best_val_nll"][:10])),
                ))
    return HO, T_EDGES, ho_runs


@app.cell
def _(
    HO,
    Path,
    TARGETS,
    T_EDGES,
    VARIANTS,
    VAR_COLORS,
    alt,
    combine,
    ho_runs,
    mo,
    np,
    pl,
):
    # shared data and chart helpers for sections 3-3d: per-spectrum ensemble predictions of every hold-out run (val + held-out spectra),
    # curves binned along T for all targets, and the full-data reference
    mo.stop(not ho_runs)
    # error bars are averaged like the error, as root mean square over the spectra of a bin: honest error bars give RMSE = RMS σ_tot in every bin
    # (a median σ would not: the RMSE is set by the few spectra with large errors, which also have large σ)
    Q_ORDER = ["actual error (RMSE)", "claimed error bar (RMS σ_tot)", "spread of the networks (RMS σ_stat)"]
    REF_Q = "actual error, ensemble trained on all data"
    # error black, claimed error bar purple, its σ_stat part light purple dashed, full-data reference grey dotted
    Q_COLORS = alt.Scale(domain=Q_ORDER + [REF_Q], range=["#1f1f1f", "#6a3fd0", "#b49be8", "#8c8c8c"])
    Q_DASH = alt.Scale(domain=Q_ORDER + [REF_Q], range=[[1, 0], [1, 0], [6, 4], [2, 3]])
    HELD = {"hot": (2000, 5500), "band": (1000, 1200)}
    XMAX = {"hot": 5500, "band": 2450}
    UNITS = {_t: ("K" if _t == "T" else "dex") for _t in TARGETS}

    def _combined(d, splits):
        _p, _y = [], []
        for _split in splits:
            _z = np.load(d / f"predictions_{_split}.npz")
            _p.append(_z["predictions"].astype(np.float64))
            _y.append(_z["labels"].astype(np.float64))
        _c = combine(np.concatenate(_p, 1))
        return dict(y=np.concatenate(_y), mu=_c["mu"], sig_tot=np.sqrt(_c["s2_tot"]), sig_stat=np.sqrt(_c["s2_stat"]),
                    held=np.r_[np.zeros(len(_y[0]), bool), np.ones(sum(len(_v) for _v in _y[1:]), bool)])

    def _binned_rows(sp, region, variant, seed):
        _e = T_EDGES[region]
        _out = []
        for _lo, _hi in zip(_e[:-1], _e[1:]):
            _sel = (sp["y"][:, 0] > _lo) & (sp["y"][:, 0] <= _hi)
            if _sel.sum() < 20:
                continue
            _vals = (np.sqrt(((sp["mu"][_sel] - sp["y"][_sel]) ** 2).mean(0)),
                     np.sqrt((sp["sig_tot"][_sel] ** 2).mean(0)), np.sqrt((sp["sig_stat"][_sel] ** 2).mean(0)))
            _names = Q_ORDER if variant != "all data" else [REF_Q]
            for _j, _t in enumerate(TARGETS):
                for _name, _v in zip(_names, _vals):
                    _out.append(dict(region=region, variant=variant, seed=seed, T=(_lo + _hi) / 2, target=_t, quantity=_name,
                                     value=float(_v[_j]), n=int(_sel.sum())))
        return _out

    # per-spectrum ensemble predictions, key (region, variant label, seed)
    spec = {}
    for _reg in ("hot", "band"):
        for _v, _label in VARIANTS.items():
            for _s in (0, 1, 2):
                _d = HO / f"{_reg}_{_v}_seed{_s}"
                if (_d / "predictions_ood_val.npz").exists():
                    spec[(_reg, _label, _s)] = _combined(_d, ("val", "ood_val"))
    _rows = [_row for (_reg, _label, _s), _sp in spec.items() for _row in _binned_rows(_sp, _reg, _label, _s)]
    # full-data reference: β = 0, cosine, 52 bins, same grouped split; its validation spectra include both regions
    for _s, _d in enumerate([Path("runs/2026_11_26_lr_decay/out/cos52_seed0"), HO / "full_b0_seed1", HO / "full_b0_seed2"]):
        if (_d / "predictions_val.npz").exists():
            _sp = _combined(_d, ("val",))
            _rows += [_row for _reg in ("hot", "band") for _row in _binned_rows(_sp, _reg, "all data", _s)]
    curve_df = (
        pl.DataFrame(_rows).group_by(["region", "variant", "T", "target", "quantity"])
        .agg(pl.col("value").mean(), pl.col("n").first(), pl.len().alias("seeds")).sort("T")
    )
    # per spectrum: by how much is a typical error bar too small? median |pull| / 0.6745 (= 1 for honest Gaussian error bars).
    # Off the data σ varies a lot inside a bin (huge on a few spectra), so a ratio of bin averages can say "too wide" while most spectra are over-confident.
    _rrows = []
    for (_reg, _label, _s), _sp in spec.items():
        _e = T_EDGES[_reg]
        _apull = np.abs(_sp["mu"] - _sp["y"]) / _sp["sig_tot"]
        for _lo, _hi in zip(_e[:-1], _e[1:]):
            _sel = (_sp["y"][:, 0] > _lo) & (_sp["y"][:, 0] <= _hi)
            if _sel.sum() < 20:
                continue
            _w = np.median(_apull[_sel], 0) / 0.6745
            _rrows += [dict(region=_reg, variant=_label, seed=_s, T=(_lo + _hi) / 2, target=_t, ratio=float(_w[_j])) for _j, _t in enumerate(TARGETS)]
    ratio_df = pl.DataFrame(_rrows).group_by(["region", "variant", "T", "target"]).agg(pl.col("ratio").mean(), pl.len().alias("seeds")).sort("T")

    def x_T(region, lo=0, hi=None):
        return alt.X("T:Q", title="true T [K]", scale=alt.Scale(domain=[lo, hi or XMAX[region]], nice=False))

    def shade(region, lo=0, hi=None):
        _lo, _hi = HELD[region]
        _top = hi or XMAX[region]
        return alt.Chart(pl.DataFrame(dict(lo=[max(_lo, lo)], hi=[min(_hi, _top)]))).mark_rect(opacity=0.15, color="#8a8a8a").encode(
            x=alt.X("lo:Q", scale=alt.Scale(domain=[lo, _top], nice=False)), x2="hi:Q")

    def abs_panel(d, region, y_title, title, width, height):
        """Error, claimed error bar, σ_stat (and the full-data error if in d) along T, log scale."""
        _enc = dict(
            x=x_T(region),
            y=alt.Y("value:Q", title=y_title, scale=alt.Scale(type="log")),
            color=alt.Color("quantity:N", scale=Q_COLORS, title=None,
                            legend=alt.Legend(orient="top", columns=2, symbolType="stroke", symbolStrokeWidth=3, symbolSize=500, labelLimit=400, labelFontSize=12)),
            strokeDash=alt.StrokeDash("quantity:N", scale=Q_DASH, legend=None),
            tooltip=["variant", "quantity", alt.Tooltip("T:Q", format=".0f"), alt.Tooltip("value:Q", format=".3g"), "n", "seeds"],
        )
        _lines = alt.Chart(d).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=25, filled=True)).encode(**_enc)
        return alt.layer(shade(region), _lines).properties(width=width, height=height, title=title)

    def ratio_panel(d, region, title, width, height):
        """Typical over-confidence along T for all ensembles (median |pull| / 0.6745), log scale, 1 = honest."""
        _one = alt.Chart().mark_rule(color="#666", strokeDash=[4, 3]).encode(y=alt.datum(1))
        _line = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30, filled=True)).encode(
            x=x_T(region),
            y=alt.Y("ratio:Q", title="error bar too small by", scale=alt.Scale(type="log")),
            color=alt.Color("variant:N", scale=VAR_COLORS, title="ensemble"),
            tooltip=["variant", alt.Tooltip("T:Q", format=".0f"), alt.Tooltip("ratio:Q", format=".2f"), "seeds"],
        )
        return alt.layer(shade(region), _one, _line).properties(width=width, height=height, title=title)

    return UNITS, abs_panel, curve_df, ratio_df, ratio_panel, shade, spec, x_T


@app.cell
def _(VARIANTS, abs_panel, alt, curve_df, mo, pl, ratio_df, ratio_panel):
    def _region(region):
        _d = curve_df.filter((pl.col("region") == region) & (pl.col("target") == "T") & pl.col("variant").is_in([VARIANTS["b0"], "all data"]))
        _top = abs_panel(_d, region, "T error / error bar [K]", f"{region}: β = 0 ensemble (held-out region shaded grey)", 760, 330)
        _bot = ratio_panel(ratio_df.filter((pl.col("region") == region) & (pl.col("target") == "T")), region,
                           "By how much the error bar of a typical spectrum is too small (median |pull| / 0.674; 1 = honest, 2 = half the right size)", 760, 200)
        return alt.vconcat(_top, _bot, spacing=12).resolve_scale(color="independent", strokeDash="independent")

    mo.vstack([
        mo.md("""
    ## 3. Error and error bar along T

    For the temperature (the label that was cut), binned along the true T, validation and held-out spectra together, mean over the seeds present. Log scale.

    *Top panel of each region* (the β = 0 ensemble; the repulsion variants look the same): **black** is the actual error of the ensemble mean,
    **purple** the error bar the ensemble claims (σ_tot), **light purple dashed** the part of it that comes from the networks disagreeing (σ_stat),
    **grey dotted** the actual error of an ensemble trained on *all* the data (β = 0, 3 seeds, its validation spectra): the error we would have had with training data there.
    **Honest error bars follow the black line into the grey region.**

    *Bottom panel:* for each spectrum the pull (error / claimed error bar); per T bin the median |pull| divided by 0.674, the value for honest Gaussian
    error bars, for all three ensembles. It says **by how much the error bar of a typical spectrum is too small**: 1 = honest, 2 = half the right size,
    below 1 = too wide. On validation spectra it is 0.55–0.8 (the error bars are too wide there, as known); on the held-out spectra (β = 0, mean of 3 seeds)
    1.8 for T in hot and 3.8 in the band. The repulsion variants lie on top of β = 0.

    *Why two kinds of average:* the top panel averages error and error bar the same way (root mean square over the spectra of a bin), so honest error bars
    give black = purple. Off the data the error bars become very uneven, small for most spectra and huge for a few (hot, T: median σ_tot 33 K, but above
    1,800 K for 1 % of the spectra), and those few dominate any bin average. The bottom panel looks at each spectrum, so it shows what happens to most of them.
    The growth ratio r ≈ 10 of section 4 is a third number: it compares how much the RMSE and the *median* error bar grow from validation to held-out
    spectra over the whole region, which mixes the two kinds of average (its robust version, 2–5, is closer to this panel).
    """),
        _region("hot"),
        _region("band"),
    ])


@app.cell
def _(VARIANTS, abs_panel, alt, curve_df, mo, pl):
    def _row(region):
        _panels = [
            abs_panel(curve_df.filter((pl.col("region") == region) & (pl.col("target") == "T") & pl.col("variant").is_in([_v, "all data"])),
                      region, "T error / error bar [K]", f"{region} · {_v}", 330, 250)
            for _v in VARIANTS.values()
        ]
        return alt.hconcat(*_panels).resolve_scale(y="shared")

    mo.vstack([
        mo.md("""
    ### 3a. The absolute values, all three ensembles (T)

    The same curves for each ensemble side by side, each with the error of the full-data ensemble (grey dotted) as the reference.
    **Black vs grey:** how much worse the prediction gets because the region was missing from training. **Black vs purple:** whether the ensemble notices.
    **Light purple across the three panels:** whether repulsion makes the networks disagree more where the data is missing (it would lift the dashed line in the
    shaded region; it does not).
    """),
        _row("hot"),
        _row("band"),
    ])


@app.cell
def _(
    TARGETS,
    UNITS,
    VARIANTS,
    abs_panel,
    alt,
    curve_df,
    mo,
    pl,
    ratio_df,
    ratio_panel,
):
    def _grid(charts, ncol=3):
        return alt.vconcat(*[alt.hconcat(*charts[_i:_i + ncol]) for _i in range(0, len(charts), ncol)])

    def _abs(region):
        return _grid([
            abs_panel(curve_df.filter((pl.col("region") == region) & (pl.col("target") == _t) & pl.col("variant").is_in([VARIANTS["b0"], "all data"])),
                      region, f"error / error bar [{UNITS[_t]}]", _t, 330, 210)
            for _t in TARGETS
        ])

    def _ratio(region):
        return _grid([
            ratio_panel(ratio_df.filter((pl.col("region") == region) & (pl.col("target") == _t)), region, _t, 330, 170)
            for _t in TARGETS
        ])

    mo.vstack([
        mo.md("""
    ### 3b. All six targets along T

    Only T was cut, but the held-out spectra are new for every target: hot atmospheres look different, so the abundances are read from unfamiliar spectra too.
    Same encoding as above, binned along the true **T** (not along the abundance itself); abundances in dex.
    First the absolute values (β = 0 ensemble, with the full-data reference), then by how much the error bar of a typical spectrum is too small, for all three ensembles.

    **What to see.** *Hot:* every target becomes over-confident, not only T: a typical error bar is about 2× too small (CO 3×; on validation spectra
    0.55–0.6, i.e. too wide). The networks have never seen such spectra, so all six readings are extrapolations. For CO2 the RMS error bar (purple) lies
    *above* the error: a few spectra get error bars of several dex (99th percentile 4 dex, median 0.02 dex), which lifts the average while most spectra are
    over-confident. *Band:* only T is affected; the abundances keep the validation values (0.53–0.68): the spectra between 1000 and 1200 K are ordinary
    spectra for the abundances.
    """),
        mo.md("**hot: absolute values (β = 0)**"),
        _abs("hot"),
        mo.md("**hot: by how much the error bar of a typical spectrum is too small, all ensembles**"),
        _ratio("hot"),
        mo.md("**band: absolute values (β = 0)**"),
        _abs("band"),
        mo.md("**band: by how much the error bar of a typical spectrum is too small, all ensembles**"),
        _ratio("band"),
    ])


@app.cell
def _(VARIANTS, alt, mo, np, pl, shade, spec, x_T):
    _WIN = {"hot": (1500, 5500), "band": (700, 1500)}

    def _region(region):
        _sp = spec.get((region, VARIANTS["b0"], 0))
        if _sp is None:
            return mo.md(f"*No β = 0 seed-0 run for {region}.*")
        _lo, _hi = _WIN[region]
        _sel = np.flatnonzero((_sp["y"][:, 0] > _lo) & (_sp["y"][:, 0] <= _hi))
        _rng = np.random.default_rng(0)

        def _df(idx):
            return pl.DataFrame(dict(
                T=_sp["y"][idx, 0], error=_sp["mu"][idx, 0] - _sp["y"][idx, 0], sig=_sp["sig_tot"][idx, 0],
                spectra=np.where(_sp["held"][idx], "held out", "seen region"),
            ))

        _a = _df(_rng.choice(_sel, size=min(400, len(_sel)), replace=False)).with_columns(
            lo=pl.col("error") - pl.col("sig"), hi=pl.col("error") + pl.col("sig"))
        _x = x_T(region, _lo, _hi)
        _y = alt.Y("error:Q", title="predicted − true T [K]", scale=alt.Scale(type="symlog", constant=1))
        _zero = alt.Chart().mark_rule(color="#666").encode(y=alt.datum(0))
        _bars = alt.Chart(_a).mark_rule(color="#6a3fd0", opacity=0.5, strokeWidth=1.5).encode(
            x=_x, y=alt.Y("lo:Q", title="predicted − true T [K]", scale=alt.Scale(type="symlog", constant=1)), y2="hi:Q")
        _pts = alt.Chart(_a).mark_point(filled=True, size=22, color="#1f1f1f").encode(
            x=_x, y=_y, tooltip=["spectra", alt.Tooltip("T:Q", format=".0f"), alt.Tooltip("error:Q", format=".1f"), alt.Tooltip("sig:Q", format=".1f")])
        _top = alt.layer(shade(region, _lo, _hi), _zero, _bars, _pts).properties(
            width=760, height=300, title=f"{region}: 400 spectra, prediction error (black) with its claimed ±1σ error bar (purple); β = 0, seed 0")

        _b = _df(_rng.choice(_sel, size=min(4000, len(_sel)), replace=False)).with_columns(pull=(pl.col("error") / pl.col("sig")).clip(-12, 12))
        _ones = alt.Chart(pl.DataFrame(dict(lo=[-1.0], hi=[1.0]))).mark_rect(color="#6a3fd0", opacity=0.10).encode(y="lo:Q", y2="hi:Q")
        _pp = alt.Chart(_b).mark_circle(size=10, opacity=0.35, color="#1f1f1f").encode(
            x=_x, y=alt.Y("pull:Q", title="pull = error / error bar", scale=alt.Scale(domain=[-12, 12])),
            tooltip=["spectra", alt.Tooltip("T:Q", format=".0f"), alt.Tooltip("pull:Q", format=".2f")])
        _bot = alt.layer(shade(region, _lo, _hi), _ones, _zero, _pp).properties(
            width=760, height=230, title="pulls of 4,000 spectra (clipped at ±12); calibrated: 68 % inside the purple band ±1, centred on 0")
        return alt.vconcat(_top, _bot, spacing=12)

    mo.vstack([
        mo.md("""
    ### 3c. Individual spectra (T)

    The curves above are averages over bins. Here are single spectra near and inside the held-out region (β = 0 ensemble, seed 0; the other ensembles look
    the same). Top: each dot is one spectrum's error, the purple line its claimed ±1σ error bar (symmetric-log axis: linear within ±1 K, logarithmic beyond).
    **Honest error bars cross the zero line for about 68 % of the dots.** Bottom: the same as pulls (error divided by error bar) for more spectra. A cloud that
    is wider than the purple band means error bars that are too small; a cloud that is shifted off 0 means a bias that all networks share.
    """),
        _region("hot"),
        _region("band"),
    ])


@app.cell
def _(TARGETS, T_EDGES, VARIANTS, alt, mo, np, pl, shade, spec, x_T):
    # binned pull quantiles along T, β = 0, seeds pooled
    _rows = []
    for _reg in ("hot", "band"):
        _sps = [_v for (_r, _lab, _s), _v in spec.items() if _r == _reg and _lab == VARIANTS["b0"]]
        if not _sps:
            continue
        _y = np.concatenate([_v["y"] for _v in _sps])
        _pull = np.concatenate([(_v["mu"] - _v["y"]) / _v["sig_tot"] for _v in _sps])
        _e = T_EDGES[_reg]
        for _lo, _hi in zip(_e[:-1], _e[1:]):
            _sel = (_y[:, 0] > _lo) & (_y[:, 0] <= _hi)
            if _sel.sum() < 20:
                continue
            _q = np.percentile(_pull[_sel], [2.5, 16, 50, 84, 97.5], axis=0)
            for _j, _t in enumerate(TARGETS):
                _rows.append(dict(region=_reg, target=_t, T=(_lo + _hi) / 2, n=int(_sel.sum()),
                                  q025=_q[0, _j], q16=_q[1, _j], q50=_q[2, _j], q84=_q[3, _j], q975=_q[4, _j], seeds=len(_sps)))
    _pq = pl.DataFrame(_rows)
    _LIM = 10

    def _panel(region, target):
        _d = _pq.filter((pl.col("region") == region) & (pl.col("target") == target))
        _x = x_T(region)
        _ys = alt.Scale(domain=[-_LIM, _LIM], clamp=True)
        _ref = alt.Chart(pl.DataFrame(dict(lo=[-1.0], hi=[1.0]))).mark_rect(color="#6a3fd0", opacity=0.10).encode(y=alt.Y("lo:Q", scale=_ys), y2="hi:Q")
        _zero = alt.Chart().mark_rule(color="#666").encode(y=alt.datum(0))
        _w = alt.Chart(_d).mark_area(color="#1f1f1f", opacity=0.12).encode(x=_x, y=alt.Y("q025:Q", scale=_ys, title="pull"), y2="q975:Q")
        _i = alt.Chart(_d).mark_area(color="#1f1f1f", opacity=0.25).encode(x=_x, y=alt.Y("q16:Q", scale=_ys), y2="q84:Q")
        _m = alt.Chart(_d).mark_line(color="#1f1f1f", strokeWidth=2.5, point=alt.OverlayMarkDef(size=20, filled=True, color="#1f1f1f")).encode(
            x=_x, y=alt.Y("q50:Q", scale=_ys),
            tooltip=[alt.Tooltip("T:Q", format=".0f"), alt.Tooltip("q16:Q", format=".2f"), alt.Tooltip("q50:Q", format=".2f"), alt.Tooltip("q84:Q", format=".2f"), "n"])
        return alt.layer(shade(region), _ref, _w, _i, _zero, _m).properties(width=330, height=190, title=target)

    def _grid(region):
        _c = [_panel(region, _t) for _t in TARGETS]
        return alt.vconcat(alt.hconcat(*_c[:3]), alt.hconcat(*_c[3:]))

    mo.vstack([
        mo.md(f"""
    ### 3d. Pulls along T, all six targets

    Per T bin, the distribution of the pulls (error / claimed error bar) of the β = 0 ensemble, all seeds pooled, validation and held-out spectra together.
    Black line: median pull (off 0 = a bias shared by the networks). Dark band: 16–84 % of the pulls; light band: 2.5–97.5 %; clipped at ±{_LIM}.
    **Calibrated error bars: the dark band fills the purple band (±1) and the median sits on 0.** Narrower than purple = error bars too wide
    (as on the validation spectra); wider = too small.
    """),
        mo.md("**hot**"),
        _grid("hot"),
        mo.md("**band**"),
        _grid("band"),
    ])


@app.cell
def _(TARGETS, VAR_COLORS, alt, ho_runs, mo, pl):
    mo.stop(not ho_runs)
    _rows = [dict(region=_r["region"], variant=_r["variant"], seed=_r["seed"], target=t, r=float(_r["r"][j]), r_robust=float(_r["r_robust"][j]),
                  stat_ratio=float(_r["stats"]["ood_val"]["sig_stat"][j] / _r["stats"]["val"]["sig_stat"][j]),
                  rmse_ratio=float(_r["stats"]["ood_val"]["rmse"][j] / _r["stats"]["val"]["rmse"][j]),
                  cov68=float(_r["stats"]["ood_val"]["cov68"][j]), pull_mean=float(_r["stats"]["ood_val"]["pull_tot_mean"][j]), pull_after_val_factor=float(_r["factor"]["pull_std_ood"][j]))
             for _r in ho_runs for j, t in enumerate(TARGETS)]
    ho_df = pl.DataFrame(_rows)

    def _dots(field, title, ref, scale_type="log"):
        _base = alt.Chart().encode(
            x=alt.X("target:N", sort=TARGETS, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("variant:N"),
            y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(type=scale_type)),
            color=alt.Color("variant:N", scale=VAR_COLORS, title="ensemble"),
            tooltip=["region", "variant", "seed", "target", alt.Tooltip(f"{field}:Q", format=".3f")],
        )
        _rule = alt.Chart().mark_rule(color="#666", strokeDash=[4, 3]).encode(y=alt.datum(ref))
        _pts = _base.mark_point(size=70, filled=True, opacity=0.85, stroke="white", strokeWidth=1)
        return alt.layer(_rule, _pts, data=ho_df).properties(width=330, height=230).facet(column=alt.Column("region:N", title=None, sort=["hot", "band"]))

    mo.vstack([
        mo.md("""
    ## 4. All six targets: do the error bars keep pace?

    One dot per seed. **Growth ratio r** (top): 1 = the error bars grow as much as the errors on the held-out spectra; above 1 = over-confident there.
    **Error growth** (middle): RMSE on held-out / validation spectra; it shows which targets the cut actually made harder (mainly T). **Spread growth**
    (bottom): σ_stat on held-out / validation spectra, the part repulsion is meant to raise.
    """),
        _dots("r", "growth ratio r", 1.0),
        mo.md("The same with the median absolute error in place of the RMSE (*robust r*, reported, not judged): the RMSE is dominated by a few extreme spectra, the median σ is not."),
        _dots("r_robust", "robust growth ratio", 1.0),
        _dots("rmse_ratio", "RMSE held-out / val", 1.0),
        _dots("stat_ratio", "σ_stat held-out / val", 1.0),
        mo.md("""
    **Shared bias** (mean pull on held-out spectra, 0 = no bias): off the data the networks can all be wrong *in the same direction*. Then they agree with
    each other, σ_stat stays small, and no combination of the spread can reveal the error. In the band gap all networks put T about 10 K too high
    (pull mean ≈ +2.5); for the hot planets they put it too low.
    """),
        _dots("pull_mean", "mean pull (bias / σ_tot)", 0.0, scale_type="linear"),
    ])
    return (ho_df,)


@app.cell
def _(TARGETS, VARIANTS, VAR_COLORS, alt, hold_json, mo, pl):
    mo.stop(hold_json is None or not hold_json.get("against_full_data"), mo.md("*Comparison with the full-data model: run `checks/evaluate.py`.*"))
    _rows = []
    for _key, _a in hold_json["against_full_data"].items():
        _reg, _v, _s = _key.split("_")
        if _v not in VARIANTS:
            continue
        for _j, _t in enumerate(TARGETS):
            _rows.append(dict(region=_reg, variant=VARIANTS[_v], seed=_s, target=_t, error_growth=_a["error_growth"][_j],
                              errorbar_growth=_a["errorbar_growth"][_j], cov68=_a["cov68"][_j]))
    _df = (pl.DataFrame(_rows).group_by(["region", "variant", "target"])
           .agg(pl.col("error_growth").mean(), pl.col("errorbar_growth").mean(), pl.col("cov68").mean(), pl.len().alias("seeds")))
    _x = dict(x=alt.X("target:N", sort=TARGETS, title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("variant:N"),
              color=alt.Color("variant:N", scale=VAR_COLORS, title="ensemble"))
    _tip = ["region", "variant", "target", "seeds", alt.Tooltip("error_growth:Q", format=".2f"), alt.Tooltip("errorbar_growth:Q", format=".2f"),
            alt.Tooltip("cov68:Q", format=".2f")]
    _bar = alt.Chart().mark_rule(strokeWidth=2).encode(y="errorbar_growth:Q", y2="error_growth:Q", tooltip=_tip, **_x)
    _pts = alt.Chart().transform_fold(["error_growth", "errorbar_growth"], as_=["quantity", "value"]).mark_point(size=80, filled=True, stroke="white", strokeWidth=1).encode(
        y=alt.Y("value:Q", title="growth on held-out spectra (× full-data model)", scale=alt.Scale(type="log")),
        shape=alt.Shape("quantity:N", title=None, scale=alt.Scale(domain=["error_growth", "errorbar_growth"], range=["circle", "triangle-down"]),
                        legend=alt.Legend(labelExpr="datum.label == 'error_growth' ? 'error (median |error|)' : 'error bar (median σ_tot)'", labelLimit=300)),
        tooltip=_tip, **_x)
    _one = alt.Chart().mark_rule(color="#666", strokeDash=[4, 3]).encode(y=alt.datum(1.0))
    _chart = alt.layer(_one, _bar, _pts, data=_df).properties(width=330, height=250).facet(column=alt.Column("region:N", title=None, sort=["hot", "band", "co2"]))
    mo.vstack([
        mo.md("""
    ## 4b. The same spectra, with and without training data

    The cleanest view of the test. For the held-out *test* spectra we also have predictions of an ensemble trained on the full data (same split,
    β = 0, cosine): it saw planets like these. Per target, how much larger are the typical error (●, median |error|) and the typical error bar
    (▼, median σ_tot) of the ensemble that never saw the region? **Honest error bars grow as much as the errors: the two marks would meet.**
    The length of the line is the factor by which the error bars are too small off the data. Mean over the seeds present.
    """),
        _chart,
    ])


@app.cell
def _(TARGETS, VAR_COLORS, alt, ho_df, mo):
    _base = alt.Chart().encode(
        x=alt.X("target:N", sort=TARGETS, title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("variant:N"),
        color=alt.Color("variant:N", scale=VAR_COLORS, title="ensemble"),
        tooltip=["region", "variant", "seed", "target", alt.Tooltip("cov68:Q", format=".3f"), alt.Tooltip("pull_after_val_factor:Q", format=".3f")],
    )
    _facet = alt.Column("region:N", title=None, sort=["hot", "band"])
    _cov = alt.layer(
        alt.Chart().mark_rule(color="#666", strokeDash=[4, 3]).encode(y=alt.datum(0.683)),
        _base.mark_point(size=70, filled=True, stroke="white", strokeWidth=1).encode(y=alt.Y("cov68:Q", title="68 % coverage on held-out spectra", scale=alt.Scale(domain=[0, 1]))),
        data=ho_df,
    ).properties(width=330, height=230).facet(column=_facet)
    _fac = alt.layer(
        alt.Chart().mark_rule(color="#666", strokeDash=[4, 3]).encode(y=alt.datum(1.0)),
        _base.mark_point(size=70, filled=True, stroke="white", strokeWidth=1).encode(y=alt.Y("pull_after_val_factor:Q", title="pull width, σ scaled on val", scale=alt.Scale(type="log"))),
        data=ho_df,
    ).properties(width=330, height=230).facet(column=_facet)
    mo.vstack([
        mo.md("""
    ## 5. Coverage, and does a calibration on normal spectra carry over?

    **Top:** fraction of held-out spectra whose truth lies inside ±1 σ_tot (0.683 if calibrated). **Bottom:** in practice one would fit one factor per target on
    validation spectra so that the pulls there have width 1. Is that factor still right on the held-out spectra? Width 1 = yes; above 1 = the
    calibrated error bars are too small off the data.
    """),
        _cov, _fac,
    ])


@app.cell
def _(hold_json, mo, pl):
    mo.stop(hold_json is None or not hold_json.get("rules"), mo.md("*Rules: `checks/evaluate.py` has not run on finished runs yet.*"))
    _rows = []
    for _reg, _rr in hold_json["rules"].items():
        _b0 = _rr["b0"]
        _rows.append(dict(region=_reg, ensemble="β = 0", seeds=_b0["n_seeds"], result=f"O0 region hard: {_b0['O0']} (hard targets {', '.join(_b0['hard']) or 'none'})"))
        for _v, _name in (("loglik3e4", "loglik β = 3e4"), ("mu1e3", "μ β = 1e3")):
            if _v in _rr:
                _x = _rr[_v]
                _rows.append(dict(region=_reg, ensemble=_name, seeds=_x["n_seeds"],
                                  result=f"(a) {_x['a']}/{_x['n_hard']}, (b) {_x['b']}/{_x['n_hard']}, (b') {_x['b_other']}, (c) {_x['c']} → passes {_x['passes']}"))
    mo.vstack([mo.md("**Rules O0–O2** (`runs/2026_11_26_hold_out/checks/evaluate.py`, judged on `ood_val` and val, seed means; final only with 3 seeds):"),
               mo.ui.table(pl.DataFrame(_rows), selection=None)])


@app.cell
def _(Path, alt, json, mo, np, pl):
    # part B: N_train scan with the chosen schedule (only run if stage 0 chose constant_decay)
    _sched = Path("runs/2026_11_26_lr_decay/out/checks/schedule.json")
    _choice = json.loads(_sched.read_text()) if _sched.exists() else None
    _runs = []
    for _n, _tag in ((1000, "n1k"), (3000, "n3k"), (10000, "n10k"), (30000, "n30k")):
        for _s in (0, 1, 2):
            _runs.append((_n, _s, Path(f"runs/2026_11_26_ntrain_wsd/out/{_tag}_seed{_s}")))
    if _choice is not None:
        _runs.append((67745, 0, Path(_choice["seed0_run"])))
        _runs += [(67745, _s, Path(f"runs/2026_11_26_hold_out/out/full_b0_seed{_s}")) for _s in (1, 2)]
    _rows = []
    for _n, _s, _d in _runs:
        if not (_d / "predictions_test.npz").exists():
            continue
        _z = np.load(_d / "predictions_test.npz")
        _p = _z["predictions"].astype(float)
        _rows += [dict(N=_n, seed=_s, quantity="σ_stat (spread)", T_K=float(np.median(_p[..., 0, 0].std(0)))),
                  dict(N=_n, seed=_s, quantity="σ_syst (learned)", T_K=float(np.median(np.sqrt(_p[..., 0, 1].mean(0)))))]
    if _choice is not None and _choice["name"] == "cos52":
        _out = mo.md("## 6. N_train scan (part B)\n\nStage 0 kept the cosine schedule, which was already scanned in slice 005 (`runs/2026_11_26_ntrain_scan`): part B is not repeated.")
    elif len({r["N"] for r in _rows}) < 2:
        _out = mo.md("## 6. N_train scan (part B)\n\n*Waiting for the runs (stage 5 of the queue).*")
    else:
        _df = pl.DataFrame(_rows)
        _n0 = _df.filter(pl.col("quantity") == "σ_stat (spread)").group_by("N").agg(pl.col("T_K").mean()).sort("N")
        _ref = pl.DataFrame(dict(N=[1000, 67745])).with_columns((_n0["T_K"][0] * (pl.col("N") / 1000) ** -0.5).alias("T_K"), pl.lit("1/√N from N = 1k").alias("quantity"))
        _pts = alt.Chart(_df).mark_point(size=70, filled=True, stroke="white", strokeWidth=1).encode(
            x=alt.X("N:Q", scale=alt.Scale(type="log"), title="training spectra N"), y=alt.Y("T_K:Q", scale=alt.Scale(type="log"), title="median over test spectra, T [K]"),
            color=alt.Color("quantity:N", scale=alt.Scale(range=["#257de0", "#f47230", "#8a8a8a"]), title=None), tooltip=["N", "seed", "quantity", alt.Tooltip("T_K:Q", format=".2f")])
        _line = alt.Chart(_ref).mark_line(strokeDash=[4, 3], color="#8a8a8a").encode(x="N:Q", y="T_K:Q")
        _out = mo.vstack([mo.md("""
    ## 6. N_train scan (part B)

    Butter et al. (Sec. 3.3): with more training data the spread of the ensemble (σ_stat) should shrink like $1/\\sqrt{N}$, while the learned σ_syst stays
    flat if the data are noise-free and the network is big enough. Temperature, test set, one dot per seed.
    """), (_line + _pts).properties(width=520, height=320)])
    _out


@app.cell
def _(TARGETS, hold_json, mo, pl):
    mo.stop(hold_json is None or not hold_json.get("against_full_data"))
    _rows = []
    for _key in ("hot_b0_seed0", "hot_loglik1e5_seed0", "co2_b0_seed0", "co2_loglik3e4_seed0"):
        _a = hold_json["against_full_data"].get(_key)
        if _a is None:
            continue
        _f = lambda v: ", ".join(f"{x:.1f}" for x in v)  # noqa: E731
        _rows.append(dict(run=_key, error_grows=_f(_a["error_growth"]), error_bar_grows=_f(_a["errorbar_growth"]),
                          cov68=", ".join(f"{x:.2f}" for x in _a["cov68"])))
    mo.vstack([
        mo.md(f"""
    ## 6b. Exploratory (stage 6, seed 0, reported only)

    Two questions with the time left at the end of the queue. **Does a much stronger repulsion help?** Log-likelihood repulsion at β = 1e5 on the hot region:
    the spread for T doubles and the T coverage rises from 0.42 to 0.61, but one network breaks on normal spectra (CO error 2 dex) and the error bars stay 2.6–4.9×
    too small. **Is an abundance cut different?** Holding out log X_CO2 > −4.5 gives the same picture, milder: errors ×1.5–3, error bars ×1.2–1.6.
    Per target ({", ".join(TARGETS)}), held-out test spectra vs. the full-data ensemble:
    """),
        mo.ui.table(pl.DataFrame(_rows), selection=None),
    ])


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. What we learned

    Dated numbers in `docs/RESULTS.md` (2026-11-26 and 2026-11-27); notes section "Away from the training data".

    **Schedule (A).** A constant learning rate never converges (val NLL ≈ −23 instead of −27.6). One final decay reaches the cosine NLL only with a low peak,
    and then the ensemble mean is 15–60 % worse; a high peak gives good means but unstable networks. Cosine with restarts gets both, so the rule kept it
    (123 epochs, peak 1e-3). New β = 0 reference with 52 bins, 3 seeds: member val NLL −27.56 (the 52nd bin gains 0.29 over 51 bins; RMSE unchanged).
    Part B (N_train with a new schedule) was therefore not needed.

    **Hold-out (C), 3 seeds per ensemble.**

    1. *The ensemble notices the missing data, but far too little.* On the held-out spectra the networks disagree more (σ_stat 4–28× larger for the
       hot planets) and the disagreement points at the right spectra (rank correlation with the error ≈ 0.8). But the error bars grow 2–3.5× while the
       errors grow 7–11×: only 25–48 % of the truths lie inside ±1 σ_tot.
    2. *In a gap the networks share a bias.* Between 1000 and 1200 K all networks put T ≈ 10 K too high. They agree, so σ_stat stays small; the T error grows
       12×, the error bar 1.8×, and only 10 % of the true temperatures lie inside ±1 σ_tot. This gap is where WASP-39b is.
    3. *Repulsion on the training batch does nothing off the data* (both spaces, both regions, all targets within the seed spread). It acts where the networks
       are pinned down by the data, never in the held-out region.
    4. *A calibration factor fitted on normal spectra makes it worse off the data*; a larger weight for σ_stat, fitted on a held-out region, carries over between
       regions for T (√c ≈ 3.5; coverage 0.10 → 0.66 in the gap) but not for the abundances.
    5. *Side result:* the T RMSE of ≈ 50 K quoted so far is set by the 2 % of spectra above 3000 K; below 2000 K the error is ≈ 2 K.

    **Next** (IDEAS, "Towards WASP-39b"): repulsion also at *unlabeled* spectra (the held-out inputs here, the WASP-39b spectrum later); noise like the
    observation; a check of how far WASP-39b lies from the simulated spectra.
    """)


if __name__ == "__main__":
    app.run()
