import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.special import ndtr

    from source_jax.platon_sim import density

    ROOT = Path(__file__).resolve().parents[1]
    OUT = ROOT / "runs/2026_12_23_nine_gas_training/out"
    RUN = os.environ.get("NINE_GAS_RUN", "gauss_n300k_s0")      # the run shown; report.sh sets it
    BLUE, ORANGE, AQUA, PALE = "#257de0", "#f47230", "#00b894", "#9dc8f7"
    INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "legend.frameon": False})
    return (
        AQUA,
        BLUE,
        GRID,
        INK,
        MUTED,
        ORANGE,
        OUT,
        PALE,
        RUN,
        density,
        json,
        mo,
        ndtr,
        np,
        plt,
    )


@app.cell
def _(OUT, RUN, density, json, np):
    # (directory, label, color key, line style); only runs that have an evaluation are shown
    RUNS = [("gauss_n300k_s0", "300k planets, seed 0", "300k", "-"), ("gauss_n75k_s0", "75k planets, seed 0", "75k", "-"),
            ("gauss_n300k_s1", "300k planets, seed 1", "300k", "--"), ("gauss_n75k_s1", "75k planets, seed 1", "75k", "--"),
            ("gauss_n300k_s2", "300k planets, seed 2", "300k", ":"), ("gauss_n300k_s3", "300k planets, seed 3", "300k", "-."), ("gauss_n300k_s4", "300k planets, seed 4", "300k", (0, (1, 3)))]
    members = json.loads((OUT / RUN / "members.json").read_text()) if (OUT / RUN / "members.json").exists() else [RUN]      # more than one: a combined ensemble
    hist = {_n: [json.loads(_x) for _x in (OUT / _n / "history.jsonl").read_text().splitlines()] for _n, *_ in RUNS if (OUT / _n / "history.jsonl").exists()}
    hist = {_n: [_r for _r in _h if "val" in _r] for _n, _h in hist.items()}      # the last record of an aborted try has no scores
    finished = [_n for _n in hist if (OUT / _n / "result.json").exists()]
    with np.load(OUT / RUN / "dev.npz") as _f:
        dev = {_k: _f[_k] for _k in _f.files}
    params = [str(_n) for _n in dev["names"]]
    nice = ["T"] + [r"$\mathrm{" + "".join(f"_{_c}" if _c.isdigit() else _c for _c in _n[4:]) + "}$" for _n in params[1:]]
    SETS = [("D_ariel", "Ariel"), ("D_nirspec_prism", "NIRSpec PRISM"), ("D_soss_g395h_lrs", "SOSS + G395H + LRS")]

    def physical(z, k):
        """Parameter k from prior-sd units to K or log10 abundance."""
        return dev["low"][k] + (z / np.sqrt(12) + 0.5) * (dev["high"][k] - dev["low"][k])

    def net(prefix):
        """Mean and sd of the network's posterior (of the mixture for an ensemble), prior-sd units."""
        return density.moments(dev[prefix + "mu"], dev[prefix + "L"])

    return RUNS, SETS, dev, finished, hist, members, net, nice, physical


@app.cell
def _(RUN, dev, finished, hist, members, mo):
    _last = hist[members[0]][-1]["step"]
    _what = "one network (no ensemble)" if len(members) == 1 else f"**ensemble of {len(members)} separately trained networks** ({', '.join(members)})"
    mo.md(f"""
    # Slice 019: first look at the nine-gas network (preliminary)

    **Plan**
    - **One network for any binning** (0.2–29 µm, R ≤ 300, with error bars) → posterior of **T and nine gases**; compared with PLATON retrievals.
    - Set Transformer, one Gaussian with full covariance; trained on simulated PLATON spectra, noise and binning new at every step.

    **Read this first**
    - **Preliminary:** run `{RUN}`, {_what}, weights `{dev['weights']}` after {_last:,} steps; finished runs: {', '.join(finished) or 'none yet'}.
    - Shown: **validation planets** and the three retrieval sets already used for planning (**development data**). The final test sets are untouched.
    - A Gaussian cannot follow a flat posterior or an upper limit: judge it on **detected** parameters (network sd < 0.3 prior sd).

    **In short** (next) · 1. training · 2. predicted against true · 3. the horizontal line · 4. confident misses · 5. all instruments and noise levels · 6. calibration · 7. network against retrieval · 8. single planets{' · 9. ensemble or single network' if len(members) > 1 else ''}
    """)


@app.cell
def _(
    AQUA,
    BLUE,
    INK,
    MUTED,
    ORANGE,
    SETS,
    dev,
    mo,
    net,
    nice,
    np,
    physical,
    plt,
):
    _cat = lambda _k: np.concatenate([dev[_s + _k] for _s, _ in SETS])  # noqa: E731
    _r, _rs = _cat("_r_mean"), _cat("_r_sd")
    _m, _s2 = (np.concatenate([net(_s + "_")[_i] for _s, _ in SETS]) for _i in (0, 1))
    _diff, _wide = np.abs(_m - _r) / _rs, _s2 / _rs
    _other = _diff > 1
    _loose = ~_other & (_wide > 1.5)
    _same = ~_other & ~_loose
    _phys = lambda _z: np.stack([physical(_z[:, _k], _k) for _k in range(10)], 1)  # noqa: E731
    _mu, _sd = net("val_")
    _det, _true, _pred = _sd < 0.3, _phys(dev["val_z"]), _phys(_mu)
    _gas = _det.copy()
    _gas[:, 0] = False
    _dex, _dt = np.abs(_pred - _true)[_gas], np.abs(_pred - _true)[_det[:, 0], 0]
    _f2, _f3, _t200 = (_dex < np.log10(2)).mean(), (_dex < np.log10(3)).mean(), (_dt < 200).mean()

    _fig, _ax = plt.subplot_mosaic([["rt", "rg", "bar"], ["tt", "tg", "err"]], figsize=(17, 10.5), width_ratios=[1, 1, 1.25])
    _P, _R = _phys(_m), _phys(_r)
    for _key, _x, _y, _c, _lim in (("rt", _R[:, 0], _P[:, 0], BLUE, (300, 3000)), ("rg", _R[:, 1:], _P[:, 1:], BLUE, (-9, -3)),
                                   ("tt", _true[_det[:, 0], 0], _pred[_det[:, 0], 0], BLUE, (300, 3000)), ("tg", _true[_gas], _pred[_gas], BLUE, (-9, -3))):
        _a = _ax[_key]
        _a.plot(np.ravel(_x), np.ravel(_y), ".", ms=4 if _key[0] == "r" else 2.5, color=_c, alpha=0.4, rasterized=True)
        _a.plot(_lim, _lim, color=INK, lw=1)
        _a.set_xlim(_lim); _a.set_ylim(_lim); _a.set_aspect("equal")
    _ax["tg"].fill_between([-9, -3], [-9 - np.log10(2), -3 - np.log10(2)], [-9 + np.log10(2), -3 + np.log10(2)], color=MUTED, alpha=0.18, lw=0)
    _ax["tt"].fill_between([300, 3000], [100, 2800], [500, 3200], color=MUTED, alpha=0.18, lw=0)
    for _key, _t, _x, _y in (("rt", "Same answer as the retrieval? T (K)", "retrieval", "network"), ("rg", "Same answer as the retrieval? Nine gases (log₁₀ X)", "retrieval", "network"),
                             ("tt", "Right when it claims to know? T (gray: ± 200 K)", "true", "network"), ("tg", "Right when it claims to know? Gases (gray: factor 2)", "true", "network")):
        _ax[_key].set_title(_t, loc="left", fontsize=11); _ax[_key].set_xlabel(_x); _ax[_key].set_ylabel(_y)
    _yy, _left = np.arange(10)[::-1], np.zeros(10)
    for _w, _c, _l in ((_same, BLUE, "same answer"), (_loose, AQUA, "same, but error bar > 1.5 × too wide"), (_other, ORANGE, "different answer (> 1 retrieval sd)")):
        _v = 100 * _w.mean(0)
        _ax["bar"].barh(_yy, _v, left=_left, color=_c, edgecolor="white", lw=1.5, height=0.7, label=_l)
        for _q in range(10):
            if _v[_q] >= 5:
                _ax["bar"].text(_left[_q] + _v[_q] / 2, _yy[_q], f"{_v[_q]:.0f}", ha="center", va="center", fontsize=9, color="white" if _c == BLUE else INK)
        _left = _left + _v
    _ax["bar"].set_yticks(_yy, nice); _ax["bar"].set_xlim(0, 100); _ax["bar"].set_xlabel("% of the 300 spectra")
    _ax["bar"].legend(fontsize=9, ncol=1, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _lv = [("within a factor 1.5", np.log10(1.5)), ("within a factor 2", np.log10(2)), ("within a factor 3", np.log10(3)), ("within a factor 10", 1.0)]
    _v = [100 * (_dex < _t).mean() for _, _t in _lv]
    _ax["err"].barh(np.arange(4)[::-1], _v, color=BLUE, height=0.6)
    for _q, _w in enumerate(_v):
        _ax["err"].text(_w - 1.5, 3 - _q, f"{_w:.1f} %", ha="right", va="center", color="white", fontsize=11)
    _ax["err"].set_yticks(np.arange(4)[::-1], [_l for _l, _ in _lv]); _ax["err"].set_xlim(0, 100)
    _ax["err"].set_title("Detected gases: how far from the truth?", loc="left", fontsize=11); _ax["err"].set_xlabel("% of detected gas abundances")
    _fig.tight_layout()
    _vis = _cat("_visible")
    mo.vstack([mo.md(f"""
    ## In short: does it give usable answers?
    - **Same answer as the retrieval in {_same.mean() + _loose.mean():.0%} of cases** (mean within 1 retrieval sd; 300 spectra × 10 parameters); in {_loose.mean():.0%} with a clearly too wide error bar. {_other.mean():.0%} differ.
    - Part of that agreement is easy (both say "I don't know"). Only planets with a visible atmosphere: {_other[_vis].mean():.0%} differ.
    - **When it claims to know a gas, it is within a factor 2 of the truth in {_f2:.0%} and within a factor 3 in {_f3:.0%} of cases.** T: within 200 K in {_t200:.0%}.
    - "Claims to know" = its own error bar is small (< 0.3 prior sd: ± 0.5 dex, ± 234 K). So a user can tell from the output alone which answers to use.
    - Top row: 100 test planets × 3 instruments, 30 ppm. Bottom row: 10,000 validation spectra, random binning and noise, only what the network claims to know.
    """), _fig])


@app.cell
def _(BLUE, MUTED, ORANGE, RUNS, hist, mo, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 4))
    for _n, _label, _key, _ls in RUNS:
        if not hist.get(_n):
            continue
        _h, _c = hist[_n], {"300k": BLUE, "75k": ORANGE}[_key]
        _s = [_r["step"] / 1000 for _r in _h]
        _axes[0].plot(_s, [_r["val_ema"]["nll"] for _r in _h], color=_c, ls=_ls, lw=2, marker="o", ms=4, label=_label)
        _axes[1].plot(_s, [_r["val_ema"]["nll"] - _r["train_ema"]["nll"] for _r in _h], color=_c, ls=_ls, lw=2, marker="o", ms=4, label=_label)
    _axes[0].set_title("Validation loss (lower is better, knows nothing = 1.76)", loc="left", fontsize=10)
    _axes[0].set_ylabel("nll_val (nats per spectrum)")
    _axes[1].axhspan(-0.1, 0.1, color=MUTED, alpha=0.12, lw=0)
    _axes[1].set_title("Memorization: validation − training loss (gray: too small to say)", loc="left", fontsize=10)
    _axes[1].set_ylabel("difference (nats per spectrum)")
    for _ax in _axes:
        _ax.set_xlabel("training step (thousands)"); _ax.grid(axis="y"); _ax.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack([mo.md("## 1. Training\n- 10,000 fixed validation spectra, EMA weights, one evaluation every 5,000 steps."), _fig])


@app.cell
def _(BLUE, INK, PALE, dev, mo, net, nice, np, physical, plt):
    _mu, _sd = net("val_")
    _fig, _axes = plt.subplots(2, 5, figsize=(17, 7))
    for _k, _ax in enumerate(_axes.ravel()):
        _t, _p, _det = physical(dev["val_z"][:, _k], _k), physical(_mu[:, _k], _k), _sd[:, _k] < 0.3
        _ax.plot(_t[~_det], _p[~_det], ".", ms=1.5, color=PALE, alpha=0.5, rasterized=True)
        _ax.plot(_t[_det], _p[_det], ".", ms=2, color=BLUE, alpha=0.6, rasterized=True)
        _lim = [dev["low"][_k], dev["high"][_k]]
        _ax.plot(_lim, _lim, color=INK, lw=1)
        _rmse = np.sqrt(np.mean((_t - _p)[_det] ** 2)) if _det.any() else np.nan
        _ax.set_title(f"{nice[_k]}: {_det.mean():.0%} detected, RMSE {_rmse:.0f} K" if _k == 0 else f"{nice[_k]}: {_det.mean():.0%} detected, RMSE {_rmse:.2f}", fontsize=10, loc="left")
        _ax.set_xlabel("true" + (" (K)" if _k == 0 else " log₁₀ X"))
    for _ax in _axes[:, 0]:
        _ax.set_ylabel("predicted mean")
    _fig.tight_layout()
    mo.vstack([mo.md("""
    ## 2. Predicted against true
    - 10,000 validation planets, each with its own random binning and noise (5–500 ppm).
    - **Dark blue: detected** (network sd < 0.3 prior sd; RMSE is of these). **Pale: not detected.** The horizontal line = no information in the spectrum, see section 3.
    """), _fig])


@app.cell
def _(OUT, RUN, np):
    # written by runs/2026_12_23_nine_gas_training/diagnose.py
    def _load(name):
        with np.load(OUT / RUN / name) as _f:
            return {_k: _f[_k] for _k in _f.files}

    diag, miss = _load("diag_val.npz"), _load("outliers.npz")
    _order = ["A_random_snapped", "B_random_exact", "C_soss_g395h_lrs", "C_ariel", "C_nirspec_prism", "C_niriss_soss", "C_miri_mrs", "C_miri_lrs",
              "C_nirspec_g395h", "C_nirspec_g235h", "C_nirspec_g140h", "C_wfc3_g141", "C_wfc3_g102", "C_wfc3_g280"]
    twins = {_n: _load(f"twin_{_n}.npz") for _n in _order}
    return diag, miss, twins


@app.cell
def _(BLUE, INK, PALE, dev, diag, mo, net, nice, np, physical, plt):
    _mu, _sd = net("val_")
    _show = [0, 1, 2, 3, 4]
    _cls = [(0, 3, "S/N < 3"), (3, 30, "S/N 3–30"), (30, 300, "S/N 30–300"), (300, np.inf, "S/N > 300")]
    _fig, _axes = plt.subplots(4, 5, figsize=(17, 13), sharex="col", sharey="col")
    for _row, (_a, _b, _label) in zip(_axes, _cls):
        _q = (diag["sn"] >= _a) & (diag["sn"] < _b)
        for _ax, _k in zip(_row, _show):
            _det = _sd[:, _k] < 0.3
            for _w, _c, _ms in ((_q & ~_det, PALE, 3), (_q & _det, BLUE, 3)):
                _ax.plot(physical(dev["val_z"][_w, _k], _k), physical(_mu[_w, _k], _k), ".", ms=_ms, color=_c, alpha=0.6, rasterized=True)
            _lim = [dev["low"][_k], dev["high"][_k]]
            _ax.plot(_lim, _lim, color=INK, lw=1)
            _ax.set_title(f"{nice[_k]}: {_det[_q].mean():.0%} detected", loc="left", fontsize=10)
        _row[0].set_ylabel(f"{_label}  ({_q.mean():.0%} of spectra)\npredicted mean")
    for _ax, _k in zip(_axes[-1], _show):
        _ax.set_xlabel("true" + (" (K)" if _k == 0 else " log₁₀ X"))
    _fig.tight_layout()
    _low, _all = diag["sn"] < 3, (np.abs(_mu) < 0.1).all(1)
    mo.vstack([mo.md(f"""
    ## 3. Where does the horizontal line come from?
    - **It means "no information", not a wrong answer.** The best mean without information is the middle of the prior (log₁₀ X = −6, T = 1650 K), with an error bar as wide as the prior.
    - On the line the network's error bar is {np.median(_sd[np.abs(_mu) < 0.1]):.2f} × the prior sd (1 = knows nothing).
    - **{_low.mean():.0%} of the validation spectra have S/N < 3**: random planets, few bins, noise up to 500 ppm. {_all.mean():.0%} have all ten parameters on the line (median S/N {np.median(diag['sn'][_all]):.2f}).
    - S/N = strength of the noise-free features against the error bars, a property of the spectrum, not of the network.
    - **With more S/N the line dissolves** (top to bottom). What stays: gases too rare to be seen, or hidden by others. CO is the hardest.
    """), _fig])


@app.cell
def _(BLUE, INK, ORANGE, SETS, dev, mo, net, nice, np, physical, plt):
    _fig, _axes = plt.subplots(2, 5, figsize=(17, 7), sharex="col", sharey="col")
    _z = np.concatenate([dev[_s + "_z"] for _s, _ in SETS])
    _net = np.concatenate([net(_s + "_")[0] for _s, _ in SETS])
    _ret = np.concatenate([dev[_s + "_r_mean"] for _s, _ in SETS])
    for _k in range(5):
        for _ax, _p, _c, _who in ((_axes[0, _k], _net, BLUE, "network"), (_axes[1, _k], _ret, ORANGE, "retrieval")):
            _ax.plot(physical(_z[:, _k], _k), physical(_p[:, _k], _k), ".", ms=5, color=_c, alpha=0.7)
            _lim = [dev["low"][_k], dev["high"][_k]]
            _ax.plot(_lim, _lim, color=INK, lw=1)
            _r = np.sqrt(np.mean((_p[:, _k] - _z[:, _k]) ** 2)) * (dev["high"][_k] - dev["low"][_k]) / np.sqrt(12)
            _ax.set_title(f"{nice[_k]}, {_who}: RMSE " + (f"{_r:.0f} K" if _k == 0 else f"{_r:.2f}"), loc="left", fontsize=10)
        _axes[1, _k].set_xlabel("true" + (" (K)" if _k == 0 else " log₁₀ X"))
    for _ax in _axes[:, 0]:
        _ax.set_ylabel("posterior mean")
    _fig.tight_layout()
    _ns = np.concatenate([net(_s + "_")[1] for _s, _ in SETS])
    _rs = np.concatenate([dev[_s + "_r_sd"] for _s, _ in SETS])
    _dr = _rs < 0.3
    mo.vstack([mo.md(f"""
    ### Check: the PLATON retrievals show the same line
    - Same 300 spectra (100 planets × 3 instruments, 30 ppm) for both; RMSE over **all** of them, detected or not.
    - **Same pattern, almost the same error:** the information is mostly missing in the spectrum, not lost by the network.
    - What the network does lose: of all ten parameters, the retrievals detect {_dr.sum()} (posterior sd < 0.3 prior sd), the network {(_ns < 0.3).sum()}; its error bars there are {np.median(_ns[_dr] / _rs[_dr]):.1f} × wider (median).
    """), _fig])


@app.cell
def _(dev, miss, mo, net, nice, np, physical):
    _mu, _sd = net("val_")
    _det = _sd < 0.3
    _pull = np.abs(dev["val_z"] - _mu)[_det] / _sd[_det]
    _rows = []
    for _q in np.argsort(-miss["again"], kind="stable"):
        _k = miss["parameter"][_q]
        _f = "{:.0f} K" if _k == 0 else "{:.2f}"
        _rows.append(f"| {miss['spectrum'][_q]} | {nice[_k]} | {_f.format(physical(miss['z'][_q], _k))} | {_f.format(physical(miss['mu'][_q], _k))} | {miss['pull'][_q]:+.1f} | {miss['again'][_q]:.0%} |")
    _sys = (miss["again"] > 0.5).sum()
    mo.vstack([mo.md(f"""
    ## 4. The really wrong ones: confident misses
    - A real error = **small error bar and still far off**. Of {_det.sum():,} detected parameters, {(_pull > 3).mean():.2%} are off by more than 3 sd and {(_pull > 4).mean():.2%} ({(_pull > 4).sum()}) by more than 4 sd.
    - **Too many:** a perfect Gaussian would have 0.27 % and 0.006 %. The error bars are right on average, but have too thin tails.
    - Test: the same planet and bins with 175 new noise draws. **{_sys} of {len(miss['again'])} are wrong again in most draws: not bad luck with the noise.** The other {len(miss['again']) - _sys} come from an unusual noise draw.
    - Open: network error, or a true posterior that is not Gaussian (two gases that look alike)? A retrieval of these planets would tell.
    """), mo.md("| spectrum | parameter | true | predicted | off by (sd) | wrong again with new noise |\n|---|---|---|---|---|---|\n" + "\n".join(_rows))])


@app.cell
def _(AQUA, BLUE, GRID, MUTED, ORANGE, mo, ndtr, np, plt, twins):
    _title = lambda _n: {"A_random_snapped": "random bins (A)", "B_random_exact": "random, exact edges (B)", "C_soss_g395h_lrs": "SOSS + G395H + LRS"}.get(
        _n, _n[2:].replace("nirspec", "NIRSpec").replace("niriss", "NIRISS").replace("miri", "MIRI").replace("wfc3", "WFC3").replace("ariel", "Ariel").replace("_", " "))
    _fig, _axes = plt.subplots(1, 3, figsize=(17, 6), sharey=True)
    _y, _rows, _cov = np.arange(len(twins))[::-1], [], {_n: [] for _n in twins}
    _axes[2].axvspan(66.3, 70.3, color=MUTED, alpha=0.15, lw=0)
    for _j, (_l, _c, _m) in enumerate(zip(("10", "30", "100"), (BLUE, ORANGE, AQUA), "osD")):
        _v = []
        for _n, _d in twins.items():
            _det = _d["sd_" + _l] < 0.3
            _pit = _d["pit_" + _l] if "pit_" + _l in _d else ndtr((_d["z"] - _d["mu_" + _l]) / _d["sd_" + _l])
            _in = np.abs(_pit - 0.5) < 0.6827 / 2
            _p = _in[_det].mean()
            _cov[_n].append(100 * _p)
            _v.append((100 * _det[:, 0].mean(), 100 * _det[:, 1:].any(1).mean(), 100 * _p))
        for _ax, _x in zip(_axes, np.array(_v).T):
            _ax.plot(_x, _y + 0.2 * (1 - _j), _m, ms=7, color=_c, label=f"{_l} ppm")
    for _n, _d in twins.items():
        _rows.append(f"| {_title(_n)} | {np.median(_d['n_bins']):.0f} | " + " | ".join(f"{_d['nll_' + _l].mean():+.2f}" for _l in ("10", "30", "100")) + " |")
    for _ax, _t in zip(_axes, ("T detected (% of planets)", "at least one gas detected (% of planets)", "truth inside the 68 % interval, detected (gray: ± 2 %)")):
        _ax.set_title(_t, loc="left", fontsize=10); _ax.grid(axis="x", color=GRID)
        _ax.set_yticks(_y, [_title(_n) for _n in twins])
    for _ax in _axes[:2]:
        _ax.set_xlim(0, 100)
    _axes[0].legend(fontsize=9, loc="lower right")
    _fig.tight_layout()
    _weak = ", ".join(f"{_title(_n)} ({np.mean(_c):.0f} %)" for _n, _c in _cov.items() if np.mean(_c) < 66.3)
    _wide = ", ".join(f"{_title(_n)} ({np.mean(_c):.0f} %)" for _n, _c in _cov.items() if np.mean(_c) > 70.3)
    mo.vstack([mo.md(f"""
    ## 5. All test-set types: instruments and noise levels
    - **Same recipe as the test sets A–C, but 2,000 validation planets:** the real test planets are scored once, when the network is final.
    - The same planets everywhere, so differences come from the instrument and the noise alone.
    - Wide wavelength range and low noise → more detections. **B = A:** exact bin edges are no problem.
    - **Overconfident** (68 % interval contains the truth in < 66.3 %, mean of the three noise levels): {_weak or 'none'}.
    - **Error bars too wide** (> 70.3 %): {_wide or 'none'}.
    """), _fig, mo.md("| set | bins | loss at 10 ppm | 30 ppm | 100 ppm |\n|---|---|---|---|---|\n" + "\n".join(_rows)
                      + "\n\nLoss in nats per spectrum, lower is better. A Gaussian that knows nothing scores +1.76, not 0, because it cannot be flat.")])


@app.cell
def _(BLUE, GRID, MUTED, density, dev, mo, net, nice, np, plt):
    _mu, _sd = net("val_")
    _off = np.abs(density.pit(dev["val_mu"], dev["val_L"], dev["val_z"]) - 0.5)
    _det = _sd < 0.3
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 3.8), sharex=True)
    for _ax, _level in zip(_axes, (68.27, 90.0)):
        _x = np.arange(10)
        _in = _off < _level / 200
        _n = _det.sum(0)
        _c = np.array([100 * _in[_det[:, _k], _k].mean() if _n[_k] else np.nan for _k in _x])
        _ax.axhspan(_level - 2, _level + 2, color=MUTED, alpha=0.15, lw=0)
        _ax.errorbar(_x - 0.1, _c, 100 * np.sqrt(_c / 100 * (1 - _c / 100) / np.maximum(_n, 1)), fmt="o", ms=7, color=BLUE, label="detected (± standard error)")
        _ax.plot(_x + 0.1, 100 * _in.mean(0), "o", ms=7, mfc="white", color=MUTED, label="all spectra")
        _ax.set_xticks(_x, nice); _ax.grid(axis="y", color=GRID); _ax.set_ylabel("truth inside the interval (%)")
        _ax.set_title(f"central {_level:.0f} % interval (gray: target ± 2 %)", loc="left", fontsize=10)
        _ax.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack([mo.md("""
    ## 6. Calibration
    - How often the truth lies inside the network's interval, 10,000 validation spectra.
    - Expected miss: for a flat posterior the best Gaussian contains the truth in only 58 % of its ± 1 sd intervals.
    """), _fig])


@app.cell
def _(AQUA, BLUE, GRID, MUTED, ORANGE, SETS, dev, mo, net, nice, np, plt):
    _fig, _grid = plt.subplots(2, 2, figsize=(14, 7.4), sharex=True, sharey="col")
    _rows = []
    for _axes, _who in zip(_grid, ("all planets", "planets with a visible atmosphere")):
        _axes[0].axhspan(0, 0.3, color=MUTED, alpha=0.15, lw=0)
        _axes[1].axhspan(0.85, 1.2, color=MUTED, alpha=0.15, lw=0)
        for _j, ((_s, _label), _c, _m) in enumerate(zip(SETS, (BLUE, ORANGE, AQUA), "osD")):
            _mu, _sd = net(_s + "_")
            _q = dev[_s + "_visible"] if "visible" in _who else np.ones(len(_mu), bool)
            _center = np.median((np.abs(_mu - dev[_s + "_r_mean"]) / dev[_s + "_r_sd"])[_q], 0)
            _width = np.median((_sd / dev[_s + "_r_sd"])[_q], 0)
            _x = np.arange(10) + 0.2 * (_j - 1)
            _axes[0].plot(_x, _center, _m, ms=7, color=_c, label=_label)
            _axes[1].plot(_x, _width, _m, ms=7, color=_c, label=_label)
            _rows.append(f"| {_label} | {'visible' if 'visible' in _who else 'all'} ({_q.sum()}) | {(_center <= 0.3).sum()} of 10 | {((_width >= 0.85) & (_width <= 1.2)).sum()} of 10 | "
                         + " | ".join(f"{_a:.2f} / {_b:.2f}" for _a, _b in zip(_center, _width)) + " |")
        _axes[0].set_ylabel("|network − retrieval mean| / retrieval sd", fontsize=9)
        _axes[1].set_ylabel("network sd / retrieval sd", fontsize=9)
        _axes[0].set_title(f"Center, median of {_who} (gray: target ≤ 0.3)", loc="left", fontsize=10)
        _axes[1].set_title(f"Width, median of {_who} (gray: target 0.85–1.2)", loc="left", fontsize=10)
        for _ax in _axes:
            _ax.set_xticks(np.arange(10), nice)
            _ax.tick_params(labelbottom=True)
            _ax.grid(axis="y", color=GRID)
    _grid[0, 0].set_ylim(0, None)      # after both rows are drawn: the rows share the axis
    _grid[0, 1].legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack([mo.md("""
    ## 7. Network against retrieval
    - The same 100 planets per set, identical spectra (30 ppm); retrieval = PLATON + dynesty, all 13 parameters free.
    - Targets fixed before the training, **for all 100 planets** (top). Many of them have no visible atmosphere, where agreement is easy.
    - **Bottom: only planets with a visible atmosphere (S/N > 10): the harder test.**
    - SOSS + G395H + LRS combines instruments, which the training layouts never do.
    """), _fig, mo.md("| set | planets | center in target | width in target | " + " | ".join(nice) + " |\n|---|---|---|---|" + "---|" * 10 + "\n" + "\n".join(_rows)
                      + "\n\nPer parameter: center / width.")])


@app.cell
def _(BLUE, GRID, ORANGE, SETS, dev, mo, net, nice, np, physical, plt):
    _fig, _axes = plt.subplots(3, 10, figsize=(19, 7.5), sharey="row")
    for _j, (_s, _label) in enumerate(SETS):
        _mu, _sd = net(_s + "_")
        _pick = np.flatnonzero(dev[_s + "_visible"])[:8]          # the first eight planets with a visible atmosphere, not chosen by result
        for _k in range(10):
            _ax, _y = _axes[_j, _k], np.arange(len(_pick))
            _q = physical(dev[_s + "_r_q"][_pick][:, :, _k], _k)
            _m, _w = _mu[_pick, _k], _sd[_pick, _k]
            _ax.hlines(_y + 0.17, _q[:, 1], _q[:, 3], color=ORANGE, lw=3)
            _ax.plot(_q[:, 2], _y + 0.17, "o", ms=4, color=ORANGE)
            _ax.hlines(_y - 0.17, physical(_m - _w, _k), physical(_m + _w, _k), color=BLUE, lw=3)
            _ax.plot(physical(_m, _k), _y - 0.17, "o", ms=4, color=BLUE)
            _ax.plot(physical(dev[_s + "_z"][_pick, _k], _k), _y, "k|", ms=14, mew=1.5)
            _ax.set_xlim(dev["low"][_k], dev["high"][_k]); _ax.grid(axis="x", color=GRID)
            _ax.set_yticks(_y, [f"planet {_i}" for _i in _pick])
            if _j == 0:
                _ax.set_title(nice[_k] + (" (K)" if _k == 0 else ""), fontsize=11)
        _axes[_j, 0].set_ylabel(_label)
    _h = [plt.Line2D([], [], color=BLUE, lw=3, marker="o"), plt.Line2D([], [], color=ORANGE, lw=3, marker="o"), plt.Line2D([], [], color="k", marker="|", ms=12, mew=1.5, ls="")]
    _fig.legend(_h, ["network (mean ± sd)", "retrieval (median, 68 %)", "truth"], ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.03))
    _fig.tight_layout()
    mo.vstack([mo.md("""
    ## 8. Single planets
    - The first eight planets with a visible atmosphere (S/N > 10) of each set, not picked by result. Gases: log₁₀ X over the whole prior.
    """), _fig])


@app.cell
def _(
    AQUA,
    BLUE,
    GRID,
    INK,
    MUTED,
    ORANGE,
    OUT,
    RUN,
    json,
    members,
    mo,
    np,
    plt,
):
    # written by runs/2026_12_23_nine_gas_training/compare.py
    mo.stop(len(members) == 1)
    _c = json.loads((OUT / RUN / "compare.json").read_text())
    _n = len(members)
    _fig, _axes = plt.subplots(1, 3, figsize=(18, 5.5), width_ratios=[1, 1.5, 1.2])
    for _m, _v in _c["size"].items():
        _axes[0].plot([int(_m)] * len(_v), _v, "o", ms=6, color=BLUE, alpha=0.5)
    _axes[0].plot([int(_m) for _m in _c["size"]], [np.mean(_v) for _v in _c["size"].values()], color=INK, lw=1.5)
    _axes[0].set_xticks(range(1, _n + 1)); _axes[0].set_xlabel("networks in the ensemble"); _axes[0].set_ylabel("nll_val (nats per spectrum)")
    _axes[0].set_title("Validation loss (lower is better)", loc="left", fontsize=10)
    _y = np.arange(len(_c["twins"]))[::-1]
    _t = np.array([_v["cover_same"] for _v in _c["twins"].values()])
    _axes[1].axvspan(66.3, 70.3, color=MUTED, alpha=0.15, lw=0)
    _axes[1].plot(_t[:, :-1], _y, "o", ms=6, color=ORANGE, alpha=0.7); _axes[1].plot(_t[:, -1], _y, "D", ms=7, color=BLUE)
    _axes[1].set_yticks(_y, [_k.removeprefix("C_").replace("_", " ") for _k in _c["twins"]])
    _axes[1].set_title("Truth inside the 68 % interval, same cases (gray: ± 2 %)", loc="left", fontsize=10)
    _x, _lab = [], []
    for _j, (_s, _name) in enumerate((("D_ariel", "Ariel"), ("D_nirspec_prism", "PRISM"), ("D_soss_g395h_lrs", "SOSS + G395H + LRS"))):
        for _i, _who in enumerate(("all", "visible")):
            _q, _r = 2 * _j + _i, _c["retrieval"][_s][_who]
            _axes[2].plot([_q] * _n, [_w[0] for _w in _r["center"][:-1]], "o", ms=6, color=ORANGE, alpha=0.7)
            _axes[2].plot(_q, _r["center"][-1][0], "D", ms=7, color=BLUE)
            _axes[2].plot([_q] * _n, [_w[0] for _w in _r["width"][:-1]], "o", ms=6, mfc="white", color=ORANGE)
            _axes[2].plot(_q, _r["width"][-1][0], "D", ms=7, mfc="white", color=BLUE)
            _x.append(_q); _lab.append(f"{_name}\n{_who}")
    _axes[2].axhspan(0, 0.3, color=MUTED, alpha=0.15, lw=0); _axes[2].axhspan(0.85, 1.2, color=AQUA, alpha=0.15, lw=0)
    _axes[2].set_xticks(_x, _lab, fontsize=8, rotation=30); _axes[2].set_ylim(0, None)
    _axes[2].set_title("T against retrieval: center (filled, gray ≤ 0.3), width (open, green 0.85–1.2)", loc="left", fontsize=10)
    for _ax in _axes:
        _ax.grid(axis="y", color=GRID)
    _h = [plt.Line2D([], [], color=ORANGE, marker="o", ls=""), plt.Line2D([], [], color=BLUE, marker="D", ls="")]
    _fig.legend(_h, ["single networks", "ensemble"], ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    _fig.tight_layout()
    _per = lambda _v: " / ".join(f"{_w:,}" for _w in _v[:-1]) + f" → **{_v[-1]:,}**"  # noqa: E731
    mo.vstack([mo.md(f"""
    ## 9. Ensemble or single network?
    - Ensemble = mean of the posterior densities of {_n} networks trained with different seeds.
    - **Validation loss {_c['nll_val'][-1]:.3f}**, {_c['gain'][0]:.3f} ± {_c['gain'][1]:.3f} better than its single networks on average.
    - Single networks → ensemble: detected parameters {_per(_c['detected'])}; off by > 4 sd {_per(_c['miss4_own'])}.
    - On the same {_c['same']:,} parameters, detected by every single network: off by > 4 sd {_per(_c['miss4_same'])}.
    """), _fig])


if __name__ == "__main__":
    app.run()
