import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    os.environ.setdefault("JAX_PLATFORMS", "cpu")     # no GPU needed

    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT), str(ROOT / "runs/2026_12_23_nine_gas_head_check"), str(ROOT / "runs/2026_12_23_nine_gas_preflight")]
    import ar_head
    import jax
    import jax.numpy as jnp
    from checks import signed_norm
    from source_jax.binning import instruments
    from source_jax.binning import model as set_model
    from source_jax.platon_sim import loader, testsets

    BLUE, ORANGE, AQUA, PALE = "#257de0", "#f47230", "#00b894", "#9dc8f7"
    INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "legend.frameon": False})
    HEAD = ROOT / "runs/2026_12_23_nine_gas_head_check/out"
    NAMES = ["T", "H2O", "CO2", "CH4", "CO", "NH3", "HCN", "SO2", "C2H2", "CS2"]
    AXIS = ["T (K)"] + [f"log X {g}" for g in NAMES[1:]]
    return (
        AQUA,
        AXIS,
        BLUE,
        GRID,
        HEAD,
        INK,
        MUTED,
        NAMES,
        ORANGE,
        PALE,
        ROOT,
        ar_head,
        instruments,
        jax,
        jnp,
        json,
        loader,
        mo,
        np,
        plt,
        set_model,
        signed_norm,
        testsets,
    )


@app.cell
def _(mo):
    mo.md("""
    # Slice 019: head, noise and input normalization, before any training

    **Outputs: T and the nine gases (Marco, 2026-12-23).** Nothing here is a trained network. Updated 2026-12-23 after the independent review (new: 3.4, 4, 5).

    1. **The head**: how the network writes down a posterior. **This slice: one Gaussian.** Later: one parameter after the other, each as a flexible 1-d density.
    2. **The noise in the training data**: where σ comes from. Short answer: *we make σ up from a rule with a random level, then draw the noise from a Gaussian with exactly this σ.*
    3. **The input normalization**: what the network really sees.
    4. The decisions.
    5. What the independent review changed.
    """)


@app.cell
def _(mo):
    mo.md("""
    ## 1. The head

    - The encoder turns a spectrum (any number of bins) into a fixed list of numbers, the **summary**. The **head** turns the summary into a probability density q(T, log X₁ … log X₉).
    - Training: maximize ln q at the true parameters. The best possible q is then the exact posterior, **if the head can make that shape**.
    - R_p, M_p, R_s are no outputs. They still vary randomly in the training data, so q automatically **averages over them** (they are marginalized). In a retrieval the same is done by ignoring their columns.

    ### 1.1 The problem with one Gaussian (the head of slices 011–015)
    """)


@app.cell
def _(HEAD, ROOT, ar_head, np):
    draws_file = np.load(HEAD / "ar_D_ariel.npz")
    PLANET = 18
    target, drawn = (draws_file[k][PLANET].astype(float) for k in ("target", "draws"))   # in [0, 1]: (theta - low) / (high - low)
    low, high = ar_head.LOW, ar_head.HIGH
    gauss_mean, gauss_cov = target.mean(0), np.cov(target.T)
    rng_g = np.random.default_rng(0)
    gauss_draws = rng_g.multivariate_normal(gauss_mean, gauss_cov, 20000)
    _r = np.load(ROOT / f"runs/2026_12_22_nine_gas_retrievals/out/D_ariel/planet{PLANET}_live250_seed0.npz")
    truth = _r["truth"][:10]
    return (
        PLANET,
        drawn,
        draws_file,
        gauss_cov,
        gauss_draws,
        gauss_mean,
        high,
        low,
        target,
        truth,
    )


@app.cell
def _(
    AXIS,
    BLUE,
    INK,
    MUTED,
    ORANGE,
    PALE,
    drawn,
    gauss_cov,
    gauss_mean,
    high,
    low,
    np,
    plt,
    target,
    truth,
):
    _fig, _axes = plt.subplots(2, 5, figsize=(14, 5))
    for _i, _ax in enumerate(_axes.flat):
        _x = np.linspace(-0.25, 1.25, 400)
        _phys = low[_i] + (high[_i] - low[_i]) * _x
        _w = high[_i] - low[_i]
        _bins = np.linspace(low[_i], high[_i], 31)
        _ax.hist(low[_i] + _w * target[:, _i], _bins, density=True, color=PALE, label="retrieval")
        _s = np.sqrt(gauss_cov[_i, _i])
        _ax.plot(_phys, np.exp(-0.5 * ((_x - gauss_mean[_i]) / _s) ** 2) / (_s * np.sqrt(2 * np.pi) * _w), color=ORANGE, lw=2, label="one Gaussian")
        _ax.hist(low[_i] + _w * drawn[:, _i], _bins, density=True, histtype="step", color=BLUE, lw=2, label="proposed head")
        for _b in (low[_i], high[_i]):
            _ax.axvline(_b, color=MUTED, lw=0.8, ls=":")
        _ax.axvline(truth[_i], color=INK, lw=1.2, ls="--", label="truth")
        _ax.set_xlabel(AXIS[_i]); _ax.set_yticks([])
    _h, _l = _axes[0, 0].get_legend_handles_labels()
    _fig.legend(_h, _l, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.05))
    _fig.tight_layout()
    _fig


@app.cell
def _(HEAD, gauss_draws, json, mo, np):
    _out = ((gauss_draws < 0) | (gauss_draws > 1)).any(1).mean()
    _all = json.loads((HEAD / "ar_result.json").read_text())
    _med = [np.median(_all[k]["outside"]) for k in _all]
    mo.md(f"""
    - One test planet with the 52 Ariel bins at 30 ppm. Filled: PLATON retrieval. Dotted: limits of the prior.
    - **Three shapes occur**: a peak (gas detected), a plateau that falls off (**upper limit**), flat (nothing known). A Gaussian makes only the first.
    - The Gaussian puts probability where the prior has none: here {100 * _out:.0f} % of its draws have a parameter outside the prior; median over 100 planets {100 * min(_med):.0f}–{100 * max(_med):.0f} % (three instruments).
    - The proposed head was fitted to this planet's retrieval samples. So this shows **which shapes it can make**, not how well a network will learn them.
    """)


@app.cell
def _(mo):
    mo.md("""
    ### 1.2 One building block: a 1-d density on the prior range

    q_i(x) = w₀ · (uniform) + w₁ · (Gaussian₁ cut at the prior limits) + … + w₅ · (Gaussian₅ cut at the prior limits)

    - Five Gaussians + one uniform part. The network gives the 6 weights (sum 1), 5 centers, 5 widths = **16 numbers per parameter**.
    - "Cut" = zero outside the prior and rescaled to area 1. So **no probability is ever outside the prior**.
    - Wide or edge-centered pieces give plateaus and upper limits, narrow ones give detections. Examples made by hand, not fitted:
    """)


@app.cell
def _(AQUA, BLUE, ORANGE, ar_head, jnp, np, plt):
    _x = np.linspace(0, 1, 1000)
    _cases = [("detected", 0.05, [(0.95, 0.55, 0.04)]), ("upper limit", 0.0, [(0.8, 0.0, 0.3), (0.2, 0.3, 0.13)]), ("nothing known", 1.0, [])]
    _fig, _axes = plt.subplots(1, 3, figsize=(13, 2.9))
    for _ax, (_title, _w0, _parts) in zip(_axes, _cases):
        _tot = np.full_like(_x, _w0)
        if _w0:
            _ax.plot(-9 + 6 * _x, np.full_like(_x, _w0), color=AQUA, lw=1.6, label="uniform part")
        for _j, (_w, _m, _s) in enumerate(_parts):
            _p = _w * np.exp(np.asarray(ar_head.log_tn(jnp.asarray(_x), _m, _s)))
            _tot = _tot + _p
            _ax.plot(-9 + 6 * _x, _p, color=ORANGE, lw=1.6, label="cut Gaussians" if _j == 0 else None)
        _ax.plot(-9 + 6 * _x, _tot, color=BLUE, lw=2.4, ls="--" if _w0 == 1 else "-", label="sum = q")
        _ax.set_title(_title, fontsize=11); _ax.set_xlabel("log X"); _ax.set_yticks([]); _ax.set_ylim(0, None); _ax.legend(fontsize=9)
    _fig.tight_layout()
    _fig


@app.cell
def _(BLUE, MUTED, ORANGE, mo, np, plt):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    _fig, _ax = plt.subplots(figsize=(15, 6.6))
    _ax.set_xlim(0, 150); _ax.set_ylim(0, 66); _ax.axis("off")

    def _box(x, y, w, h, text, color, size=10):
        _ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=color, ec=MUTED, lw=1))
        _ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)

    def _arrow(a, b, color=MUTED, rad=0.0, lw=1.4):
        _ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"))

    _box(1, 53, 31, 9, "spectrum: any number of bins\n(edges, depth y, σ)", "#f3f3f3")
    _box(41, 53, 31, 9, "encoder\n(Set Transformer, unchanged)", "#f3f3f3")
    _box(81, 53, 31, 9, "summary of the spectrum\n(a fixed list of numbers)", "#dcebfb")
    _arrow((33, 57.5), (40, 57.5)); _arrow((73, 57.5), (80, 57.5))
    _xs = [4, 42, 80, 122]
    _names = ["T", "H2O", "CO2", "CS2"]
    _given = ["", "T", "T, H2O", "all nine before"]
    _g = np.linspace(0, 1, 200)
    _shapes = [np.exp(-0.5 * ((_g - 0.7) / 0.09) ** 2), np.exp(-0.5 * ((_g - 0.85) / 0.06) ** 2), 1 / (1 + np.exp((_g - 0.55) / 0.05)), np.ones_like(_g)]
    _draw = [0.74, 0.83, 0.3, 0.6]
    for _j, _x in enumerate(_xs):
        _box(_x, 34, 24, 7, f"small network {_j + 1 if _j < 3 else 10}", "#dcebfb")
        _arrow((96.5, 52), (_x + 12, 42.2), color=BLUE)
        _ax.text(_x + 11, 29.8, "16 numbers", ha="right", fontsize=9, color=MUTED)
        _arrow((_x + 12, 33.2), (_x + 12, 26.8))
        _ax.plot(_x + 2 + 20 * _g, 13 + 11 * _shapes[_j], color=BLUE, lw=2); _ax.plot([_x + 2, _x + 22], [13, 13], color=MUTED, lw=1)
        _ax.plot([_x + 2 + 20 * _draw[_j]] * 2, [13, 13 + 11 * np.interp(_draw[_j], _g, _shapes[_j])], color=ORANGE, lw=2)
        _ax.plot(_x + 2 + 20 * _draw[_j], 13, "o", color=ORANGE, ms=8, zorder=5)
        _ax.text(_x + 12, 7.5, f"q({_names[_j]}" + (f" | {_given[_j]})" if _given[_j] else ")"), ha="center", fontsize=11)
        if _j < 2:
            _arrow((_x + 3 + 20 * _draw[_j], 13.5), (_xs[_j + 1] - 0.5, 36.5), color=ORANGE, rad=0.12, lw=2)
    _ax.text(113, 37.5, "…", fontsize=22, ha="center", va="center"); _ax.text(113, 18, "…", fontsize=22, ha="center", va="center")
    _arrow((87.5, 13.5), (109, 35), color=ORANGE, rad=0.12, lw=2)
    _ax.text(75, 1.5, "Blue: every small network gets the summary.   Orange: the value drawn (in training: the true value) is passed on to all later networks.", ha="center", fontsize=10.5)
    mo.vstack([mo.md("### 1.3 The whole head in one picture"), _fig, mo.md("""
    - A sketch: curves drawn by hand. Four of the ten parameters shown; for simplicity each value is drawn with an arrow to the next network only, but **all** later ones get it.
    - The encoder is the same for both heads. **Only the part below the summary changes**: with the Gaussian head, one network turns the summary into 10 means and a covariance.
    """)])


@app.cell
def _(mo):
    mo.md("""
    ### 1.4 The chain: how ten 1-d densities become one 10-d posterior

    q(T, H2O, CO2, …) = q₁(T) · q₂(H2O | T) · q₃(CO2 | T, H2O) · … · q₁₀(CS2 | all before)

    - This is the product rule of probability: exact for any distribution, in any order. The approximation is only in the 1-d pieces.
    - Each q_i has its own small network. Input: **the summary of the spectrum + the values of the parameters before it**. Output: the 16 numbers.
    - **This is where correlations come from**: another T gives another density for H2O. Left: q₂(H2O | T) at three temperatures. Right: what comes out.
    """)


@app.cell
def _(
    AQUA,
    BLUE,
    ORANGE,
    PLANET,
    ar_head,
    drawn,
    draws_file,
    gauss_draws,
    jnp,
    np,
    plt,
    target,
):
    _p = {k[2:]: jnp.asarray(draws_file[k][PLANET]) for k in draws_file.files if k.startswith("p_")}
    _t = np.quantile(target[:, 0], [0.1, 0.5, 0.9])
    _g = np.linspace(0, 1, 1500)
    _fig, _axes = plt.subplots(1, 4, figsize=(15, 3.6), width_ratios=[1.25, 1, 1, 1])
    for _v, _col, _ls in zip(_t, (ORANGE, AQUA, BLUE), ("-", "--", "-.")):
        _raw = ar_head.raw_i(_p, 1, jnp.zeros(10).at[0].set(_v), 1.0)
        _q = np.exp(np.asarray(ar_head.log_q1(jnp.tile(_raw, (len(_g), 1)), jnp.asarray(_g)))) / 6
        _axes[0].plot(-9 + 6 * _g, _q, color=_col, ls=_ls, lw=2, label=f"T = {300 + 2700 * _v:.0f} K")
    _hw = 6 * 5 * target[:, 1].std()
    _mid = -9 + 6 * np.median(target[:, 1])
    _xl = (max(-9, _mid - _hw), min(-3, _mid + _hw))
    _axes[0].set_xlim(*_xl); _axes[0].set_xlabel("log X H2O"); _axes[0].set_yticks([]); _axes[0].legend(fontsize=9); _axes[0].set_title("q₂(H2O | T)", fontsize=11)
    for _ax, _d, _name in zip(_axes[1:], (target, gauss_draws, drawn), ("retrieval", "one Gaussian", "proposed head")):
        _ax.plot(300 + 2700 * _d[:4000, 0], -9 + 6 * _d[:4000, 1], ".", ms=2, alpha=0.35, color=BLUE)
        _ax.set_xlim(300 + 2700 * (target[:, 0].min() - 0.05), 300 + 2700 * (target[:, 0].max() + 0.05)); _ax.set_ylim(*_xl)
        _ax.set_xlabel("T (K)"); _ax.set_title(_name, fontsize=11)
    _axes[1].set_ylabel("log X H2O")
    _fig.tight_layout()
    _fig


@app.cell
def _(mo):
    mo.md("""
    **In use**

    - **Training:** the true parameters are known, so all ten factors are computed at once. Loss = −(ln q₁ + … + ln q₁₀), one number per spectrum. No sampling needed.
    - **Prediction:** draw T from q₁, put it into q₂, draw H2O, put both into q₃, … Ten small steps give one posterior sample; thousands run in parallel. The result is a list of samples, **like from a retrieval**.
    - Median, 68 % interval, upper limits, corner plots: from the samples.
    - **Ensemble:** average the densities of the members = take the same number of samples from each.
    - Order T, then the gases as in the database. Any order is allowed; not tested whether it matters.
    """)


@app.cell
def _(
    AXIS,
    BLUE,
    NAMES,
    ORANGE,
    PLANET,
    ar_head,
    drawn,
    draws_file,
    high,
    jnp,
    low,
    mo,
    np,
    plt,
):
    _p = {k[2:]: jnp.asarray(draws_file[k][PLANET]) for k in draws_file.files if k.startswith("p_")}
    _order = np.argsort(drawn[:, 0])
    _two = [drawn[_order[int(f * len(drawn))]] for f in (0.1, 0.9)]                  # two samples of the prototype: a cool and a hot one
    _g = np.linspace(0, 1, 3000)
    _fig, _axes = plt.subplots(1, 5, figsize=(17, 3.4))
    for _i, _ax in enumerate(_axes):
        _w = high[_i] - low[_i]
        for _x, _col, _ls, _lab in zip(_two, (BLUE, ORANGE), ("-", "--"), ("sample A", "sample B")):
            _raw = ar_head.raw_i(_p, _i, jnp.asarray(_x, jnp.float32), 1.0)
            _q = np.exp(np.asarray(ar_head.log_q1(jnp.tile(_raw, (len(_g), 1)), jnp.asarray(_g)))) / _w
            _ax.plot(low[_i] + _w * _g, _q, color=_col, ls=_ls, lw=2)
            _ax.plot(low[_i] + _w * _x[_i], 0, "o", ms=9, color=_col, clip_on=False, zorder=5, label=f"{_lab}: {low[_i] + _w * _x[_i]:.{0 if _i == 0 else 2}f}")
        _ax.set_yticks([]); _ax.set_xlabel(AXIS[_i]); _ax.set_ylim(0, 1.35 * _ax.get_ylim()[1]); _ax.legend(fontsize=8.5, loc="upper left")
        _ax.set_title(f"{_i + 1}. draw {NAMES[_i]}" + ("" if _i == 0 else f", given {', '.join(NAMES[:_i])}"), fontsize=10)
    _axes[1].set_xlim(-4.5, -3); _axes[3].set_xlim(-4.5, -3)
    _fig.tight_layout()
    mo.vstack([mo.md("### 1.5 Two posterior samples, step by step"), _fig, mo.md("""
    - The real prototype for the planet of 1.1, first five of ten steps. **Curve = the density of this step, dot = the value drawn from it.**
    - Step 1 is the same curve for both samples. Then T differs, so from step 2 on each sample has its own curves.
    - **The little spike in T and the sharp peaks in CO are not real**: this prototype was fitted to a few thousand samples of one planet and learned chance patterns (overfitting). In the real network this must be watched on validation.
    - After ten steps one sample = one possible atmosphere. Repeat 1,000s of times → the posterior.
    """)])


@app.cell
def _(PLANET, ar_head, draws_file, jnp, mo, np):
    _p = {k[2:]: jnp.asarray(draws_file[k][PLANET]) for k in draws_file.files if k.startswith("p_")}
    _lw, _mu, _s = (np.asarray(v) for v in ar_head.split(ar_head.raw_i(_p, 0, jnp.zeros(10), 1.0)))
    _cols = [f"| {'uniform' if k == 5 else f'Gaussian {k + 1}'} | {np.exp(_lw[k]):.3f} | {'–' if k == 5 else f'{300 + 2700 * _mu[k]:.0f}'} | {'–' if k == 5 else f'{2700 * _s[k]:.0f}'} |" for k in range(6)]
    mo.md("### 1.6 How many numbers does the head predict?\n\nFor one parameter 16. Example, T of the same planet:\n\n| piece | weight | center (K) | width (K) |\n|---|---|---|---|\n" + "\n".join(_cols) + """

    | | per spectrum |
    |---|---|
    | Gaussian head | 10 means + 10 variances + 45 correlations = **65** |
    | proposed head | 10 × (6 weights + 5 centers + 5 widths) = **160** |

    - **More, but not a different order of magnitude.** The Gaussian already needs 65, because of the correlations.
    - These numbers are **not 160 things to measure**. They only describe one curve per parameter; many are irrelevant (pieces with weight ≈ 0) and different sets give the same curve.
    - There are no 160 labels: the loss is one number, how probable the true parameters are under q. What limits the training is the number of spectra (300,000 planets, each seen with ever new noise and bins), not the number of outputs.
    - What can go wrong: a piece becomes extremely narrow on one training planet (overfitting; widths have a lower limit of 0.1 % of the prior range), pieces that are never used, a wrong factor early in the chain that spoils the later ones. Seen on validation: NLL and calibration.
    """)


@app.cell
def _(AQUA, BLUE, HEAD, MUTED, ORANGE, json, mo, np, plt):
    result = json.loads((HEAD / "ar_result.json").read_text())
    _sets = {"D_ariel": "Ariel", "D_nirspec_prism": "NIRSpec PRISM", "D_soss_g395h_lrs": "SOSS + G395H + LRS"}
    _kinds = {"mix3": ("three 10-d Gaussians", ORANGE, "s"), "marginals": ("1-d blocks, no chain", AQUA, "D"), "autoregressive": ("1-d blocks + chain (proposed)", BLUE, "o")}
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 3), sharey=True, sharex=True)
    for _ax, _vis in zip(_axes, (True, False)):
        for _y, _s in enumerate(_sets):
            _m = np.array(result[_s]["visible"]) == _vis
            for _o, (_k, (_lab, _col, _mk)) in zip((0.22, 0, -0.22), _kinds.items()):
                _v = np.array(result[_s][_k])[_m]
                _ax.errorbar(_v.mean(), _y + _o, xerr=_v.std() / np.sqrt(len(_v)), fmt=_mk, color=_col, ms=8, lw=2, label=_lab if _y == 0 else None)
        _ax.axvline(0, color=MUTED, lw=1); _ax.set_yticks(range(3), list(_sets.values())); _ax.grid(axis="x")
        _ax.set_title("planets with visible features (S/N > 10)" if _vis else "planets without", fontsize=11)
        _ax.set_xlabel("gain over one Gaussian, nats per spectrum")
    _axes[0].invert_yaxis()
    _h, _l = _axes[0].get_legend_handles_labels()
    _fig.legend(_h, _l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    _fig.tight_layout()
    mo.vstack([mo.md("### 1.7 How much is it worth?"), _fig])
    return (result,)


@app.cell
def _(mo, np, result):
    _rows = []
    for _s, _v in result.items():
        _a = np.array(_v["autoregressive"])
        _rows.append(f"| {_s[2:]} | {np.mean(_v['mix3']):.2f} | {np.mean(_v['marginals']):.2f} | **{_a.mean():.2f}** | {np.median(_a):.2f} | {(_a < 0).sum()} |")
    mo.md("| set (100 planets) | three Gaussians | no chain | proposed, mean | proposed, median | planets where it is worse than one Gaussian |\n|---|---|---|---|---|---|\n" + "\n".join(_rows) + """

    - Mean ln q on held-out retrieval samples minus the same for one Gaussian. +1 nat = posterior samples are typically e ≈ 2.7 times more probable (geometric mean). Bars: error of the mean.
    - **The gain is smaller than I said for 13 outputs** (≈ 2.3 nats lost by the Gaussian there, an estimate): the hard R_p–M_p–R_s ridge is not an output anymore. What remains is mostly the **bounds and flat shapes**.
    - **The chain helps the planets with visible features.** For the others it is ≈ 0.4 nats *worse* than no chain: there is little correlation to learn, and ten small networks fitted to a few thousand samples of one planet learn chance patterns. A trained network sees millions of spectra, so this should shrink; not shown yet.
    - It is worse than one Gaussian for some planets with very narrow posteriors: this small prototype did not fit them well (few samples, short fit). To watch in the real network.
    - The numbers are for the shapes only. **Whether a trained network gets this gain is what the head test (one member each) would show.**
    - These are test planets and they influenced the choice of the head: development data, not the final evaluation. Networks are chosen on validation.

    | | one Gaussian | proposed head |
    |---|---|---|
    | upper limits, "nothing known" | no | yes |
    | respects the prior | no | yes |
    | correlations | straight only | curved too |
    | result | mean + covariance | samples (and density) |
    | numbers from the network | 65 | 160 |
    | more to go wrong | no: known since 011 | new code, ten small networks |
    """)


@app.cell
def _(mo):
    mo.md("""
    ### 1.8 Has this been done before? Can it work?

    **The parts are standard, this exact combination is ours** (quick search, not a full literature review):

    | what | where | relation to our head |
    |---|---|---|
    | a network that outputs the weights, centers and widths of a mixture of Gaussians | mixture density networks, Bishop 1994 | our 1-d block |
    | product of 1-d conditionals, each a mixture density network | **RNADE**, Uria, Murray & Larochelle 2013 ([arXiv:1306.0186](https://arxiv.org/abs/1306.0186)) | **almost the same head**, without the cut at the prior and without a spectrum as input |
    | mixture density network trained on simulations to give a posterior | Papamakarios & Murray 2016 ([arXiv:1605.06376](https://arxiv.org/abs/1605.06376)) | same training idea |
    | autoregressive flows for atmospheric retrieval | Vasist 2023 (16 parameters), Khan 2026 (NEXONN, WASP-39b) | same chain, other 1-d pieces; both compared with MultiNest |

    - Not found: this chain with mixtures **cut at the prior limits**. The cut is our addition, so it needs its own tests (area = 1: checked in the prototype).
    - **What we know:** the shapes fit the retrieval posteriors (1.1, 1.7). **What we do not know:** whether our network learns them from spectra. Only training shows that.

    ### 1.9 Order of work: the Gaussian first

    - **Yes, Gaussian first** (Marco's suggestion). It is known code, and everything else is new: spectra, noise, 0.2–29 µm, up to 1,400 bins. If something fails, we know it is not the head.
    - It also gives the number the new head has to beat. Encoder, data and noise stay the same, so the comparison is clean.
    - **We already know what the Gaussian will not do:** upper limits, flat posteriors, the limits of the prior (1.1). So bad calibration of undetected gases is expected and no reason to change the rest.
    - **Then decide:** switch if this limits us, e.g. if undetected gases are badly calibrated, or upper limits are wanted for the paper.
    """)


@app.cell
def _(mo):
    mo.md("""
    ## 2. The noise in the training data

    **Your question: do we supply a random σ and then draw the noise from a Gaussian with this σ? Yes**, with one detail: σ is not random for each bin separately. One random **level** per spectrum, and a **rule** gives σ of every bin.

    For every spectrum, new at every training step:

    1. Take a planet from the database (noise-free) and a random binning → **y_clean** per bin.
    2. Draw one level **L** (ppm) for the whole spectrum.
    3. σ of each bin from the rule: **σ_i = L · √(R_i / 100)**, R_i = bin center / bin width. Twice the width → twice the photons → σ smaller by √2.
    4. Draw the noise: **y_i = y_clean,i + ε_i, with ε_i from a Gaussian of mean 0 and width σ_i**, independent per bin.
    5. The network gets **bin edges, y_i, σ_i**. Not L, not ε_i, not y_clean.

    **Where σ comes from:** training: our rule (an assumption; the database has no error bars). Test sets: the same rule, stored once. A real spectrum: **the published error bars**.
    """)


@app.cell
def _(ROOT, instruments, json, loader, np, testsets):
    val_dir = ROOT / "runs/2026_12_21_nine_gas_database/out/val"
    edges = np.array(json.loads((val_dir / "meta.json").read_text())["edges_um"])
    with np.load(val_dir / "shard_00000.npz") as _z:
        db = {k: _z[k] for k in ("depth", "offset", "step", "theta")}
    _lo, _hi = instruments.layout("ariel")
    _ia, _ib = loader.snap(edges, _lo, _hi)
    ariel_lo, ariel_hi = edges[_ia], edges[_ib]

    def bin_all(rows, ia, ib):
        """noise-free spectra ``rows`` in one layout"""
        n = len(rows)
        return loader.bin_cpu(db["depth"], db["offset"], db["step"], np.asarray(rows), edges, np.tile(ia, (n, 1)), np.tile(ib, (n, 1)), np.full(n, len(ia))).astype(float)

    ariel_clean = bin_all(np.arange(5000), _ia, _ib)
    ariel_lam = (ariel_lo + ariel_hi) / 2
    _s = testsets.sigma(ariel_lo, ariel_hi, 30.0)
    _w = _s ** -2 / (_s ** -2).sum()
    ariel_sn = np.sqrt((((ariel_clean - (ariel_clean * _w).sum(1, keepdims=True)) / _s) ** 2).sum(1))
    example = int(np.flatnonzero((ariel_sn > 30) & (ariel_sn < 60))[0])     # first validation planet with clear, not extreme features
    return (
        ariel_clean,
        ariel_hi,
        ariel_lam,
        ariel_lo,
        ariel_sn,
        bin_all,
        edges,
        example,
    )


@app.cell
def _(
    BLUE,
    MUTED,
    ORANGE,
    ariel_clean,
    ariel_hi,
    ariel_lam,
    ariel_lo,
    example,
    mo,
    np,
    plt,
    testsets,
):
    _rng = np.random.default_rng(4)
    _y = ariel_clean[example] * 1e6
    _L = 60.0
    _sig = testsets.sigma(ariel_lo, ariel_hi, _L) * 1e6
    _eps = _rng.standard_normal(len(_y)) * _sig
    _xe = (ariel_hi - ariel_lo) / 2
    _fig, _axes = plt.subplots(1, 4, figsize=(17, 3.5))
    _axes[0].errorbar(ariel_lam, _y, xerr=_xe, fmt=".", color=MUTED, lw=1); _axes[0].set_title("1. clean, binned", fontsize=11); _axes[0].set_ylabel("depth (ppm)")
    _axes[1].errorbar(ariel_lam, _sig, xerr=_xe, fmt=".", color=ORANGE, lw=1); _axes[1].set_title(f"2.–3. L = {_L:.0f} ppm → σ of each bin", fontsize=11); _axes[1].set_ylabel("σ (ppm)"); _axes[1].set_ylim(0, None)
    _axes[2].fill_between(ariel_lam, -_sig, _sig, step="mid", color="#fbd5bf", label="±σ")
    _axes[2].plot(ariel_lam, _eps, "o", ms=4, color=ORANGE, label="noise ε drawn"); _axes[2].set_title("4. one Gaussian draw per bin", fontsize=11); _axes[2].set_ylabel("ppm"); _axes[2].legend(fontsize=9)
    _axes[3].plot(ariel_lam, _y, "_", ms=8, color=MUTED, label="clean (hidden)")
    _axes[3].errorbar(ariel_lam, _y + _eps, yerr=_sig, fmt="o", ms=4, color=BLUE, lw=1.2, label="y ± σ (network input)")
    _axes[3].set_title("5. what the network gets", fontsize=11); _axes[3].set_ylabel("depth (ppm)"); _axes[3].legend(fontsize=9)
    for _ax in _axes:
        _ax.set_xscale("log"); _ax.set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"]); _ax.minorticks_off(); _ax.set_xlabel("wavelength (µm)")
    _fig.tight_layout()
    _R = ariel_lam / (ariel_hi - ariel_lo)
    _part = [("0.5–1.1 µm, three photometers", ariel_lam < 1.1), ("1.1–1.95 µm", (ariel_lam > 1.1) & (ariel_lam < 1.95)), ("1.95–3.9 µm", (ariel_lam > 1.95) & (ariel_lam < 3.85)), ("3.9–7.5 µm", ariel_lam > 3.85)]
    assert sum(m.sum() for _, m in _part) == len(_R)
    _span = lambda v, d: f"{v.min():.{d}f}" if np.ptp(v) < 0.05 * v.mean() else f"{v.min():.{d}f}–{v.max():.{d}f}"
    _rows = "\n".join(f"| {n} | {m.sum()} | {_span(_R[m], 0)} | {_span(_sig[m], 0)} |" for n, m in _part)
    mo.vstack([mo.md("### 2.1 One spectrum, step by step (Ariel bins)"), _fig, mo.md("""
    **Why does σ jump in the second plot?** L is the same everywhere (60 ppm). But σ depends on **R = bin center / bin width**, and Ariel's bins do not have the same R everywhere: its instruments have different resolution.
    """), mo.md("| Ariel range | bins | R of the bins | σ at L = 60 ppm |\n|---|---|---|---|\n" + _rows), mo.md("""
    - Narrow bins (high R) collect fewer photons → larger σ. Within one range R is constant, so σ is flat, although the bin center changes.
    - So the center alone does not matter, only center / width. With equal R everywhere σ would be one flat line.
    """)])


@app.cell
def _(
    BLUE,
    ariel_clean,
    ariel_hi,
    ariel_lam,
    ariel_lo,
    example,
    mo,
    np,
    plt,
    testsets,
):
    _rng = np.random.default_rng(11)
    _fig, _axes = plt.subplots(1, 4, figsize=(17, 3.2), sharey=True)
    for _ax, _L in zip(_axes, (10, 30, 100, 300)):
        _s = testsets.sigma(ariel_lo, ariel_hi, _L)
        _ax.errorbar(ariel_lam, (ariel_clean[example] + _s * _rng.standard_normal(52)) * 1e6, yerr=_s * 1e6, fmt="o", ms=3.5, lw=1.2, color=BLUE)
        _ax.set_title(f"L = {_L} ppm", fontsize=11); _ax.set_xscale("log"); _ax.set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"]); _ax.minorticks_off(); _ax.set_xlabel("wavelength (µm)")
    _axes[0].set_ylabel("depth (ppm)")
    _fig.tight_layout()
    mo.vstack([mo.md("### 2.2 The same planet, seen four times during training"), _fig, mo.md("""
    - Same planet, same true parameters, but another L and another noise draw each time (in training also another binning).
    - **Why the network must get σ:** the same wiggle is a detection at σ = 10 ppm and nothing at σ = 300 ppm. With σ as input it learns to widen the posterior when σ is large.
    - **σ says nothing about the planet:** L is drawn without looking at it. In slices 011–014 σ depended on the planet and the network read T from the error bars (fixed in 015).
    - The network trusts σ. If published error bars are too small, its posterior is too narrow, **as in any retrieval with a Gaussian likelihood**.
    """)])


@app.cell
def _(ROOT, np):
    _z = np.load(ROOT / "data/wasp39b_jwst/wasp39b_with_edges.npz", allow_pickle=True)
    w39 = dict(lo=_z["lo"], hi=_z["hi"], lam=(_z["lo"] + _z["hi"]) / 2, inst=_z["instrument"])
    w39["level"] = _z["sigma"] * 1e6 / np.sqrt(w39["lam"] / (w39["hi"] - w39["lo"]) / 100)      # sigma / sqrt(R / 100) in ppm: a constant if the rule held
    w39["w"] = np.log(w39["hi"] / w39["lo"])

    def shape(rng, lam, w, steps, tau_max=1.0, step_sd=0.8, limit=np.log(10)):
        """ln of the factor on sigma, mean 0 over the spectrum: smooth part (Legendre 1-4 in ln lambda) + with ``steps`` 1-3 pieces of own level"""
        u = 2 * np.log(lam / 0.2) / np.log(29.01 / 0.2) - 1
        g = np.polynomial.legendre.legvander(u, 4)[:, 1:] @ (rng.uniform(0, tau_max) * rng.standard_normal(4))
        if steps:
            cuts = np.sort(rng.uniform(np.log(lam.min()), np.log(lam.max()), rng.integers(0, 3)))
            g = g + (step_sd * rng.standard_normal(3))[np.searchsorted(cuts, np.log(lam))]
        g = g - (w * g).sum() / w.sum()
        return np.clip(g, -limit, limit)

    _o = w39["lam"]
    _r = np.log(w39["level"]); w39["mean"] = (w39["w"] * _r).sum() / w39["w"].sum()
    _rng = np.random.default_rng(2)
    close = {}
    for _name, _steps in (("smooth", False), ("steps", True)):
        _t = np.array([shape(_rng, _o, w39["w"], _steps) for _ in range(6000)])
        _d = np.sqrt((w39["w"] * (_t - (_r - w39["mean"])) ** 2).sum(1) / w39["w"].sum())
        close[_name] = dict(curves=_t, dist=_d)
    w39["rule_dist"] = np.sqrt((w39["w"] * (_r - w39["mean"]) ** 2).sum() / w39["w"].sum())
    return close, shape, w39


@app.cell
def _(BLUE, ORANGE, PALE, close, mo, np, plt, w39):
    _fig, _axes = plt.subplots(1, 3, figsize=(17, 3.8), sharey=True)
    _ord = np.argsort(w39["lam"])
    _ref = np.exp(w39["mean"])
    for _ax, _name, _title in zip(_axes, (None, "smooth", "steps"), ("a. rule only: σ = L √(R / 100)", "b. rule × smooth random curve", "c. rule × smooth curve × steps")):
        if _name is None:
            _ax.axhline(_ref, color=BLUE, lw=2, label="rule at the mean level of WASP-39b")
            _txt = w39["rule_dist"]
        else:
            for _j in range(12):
                _ax.plot(w39["lam"][_ord], _ref * np.exp(close[_name]["curves"][_j][_ord]), color=PALE, lw=1.2, label="12 random examples" if _j == 0 else None)
            _b = close[_name]["dist"].argmin()
            _ax.plot(w39["lam"][_ord], _ref * np.exp(close[_name]["curves"][_b][_ord]), color=BLUE, lw=2, label="closest of 6,000")
            _txt = close[_name]["dist"].min()
        _ax.plot(w39["lam"], w39["level"], ".", ms=5, color=ORANGE, label="WASP-39b, published σ")
        _ax.set_xscale("log"); _ax.set_yscale("log"); _ax.set_xticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"]); _ax.minorticks_off()
        _ax.set_xlabel("wavelength (µm)"); _ax.set_title(f"{_title}   (typical distance ×{np.exp(_txt):.2f})", fontsize=11); _ax.legend(fontsize=9, loc="upper left")
    _axes[0].set_ylabel("σ / √(R / 100)  (ppm)")
    _fig.tight_layout()
    mo.vstack([mo.md("### 2.3 Is the rule realistic? Compared with WASP-39b (NIRSpec PRISM + MIRI LRS)"), _fig])


@app.cell
def _(mo, np, w39):
    _a, _b = (w39["level"][w39["inst"] == k] for k in (0, 1))
    mo.md(f"""
    - Shown is σ with the bin width taken out. If the rule held, it would be **one flat line**.
    - Real: {_a.min():.0f}–{_a.max():.0f} ppm in PRISM, {_b.min():.0f}–{_b.max():.0f} ppm in LRS, with a U-shape in PRISM, a steep rise in LRS and scatter from bin to bin (star brightness, throughput, detector, number of transits). Between the instruments there is hardly a jump.
    - A network trained on the rule only (a) never sees this, and is out of its range on real data: what happened with WASP-39b in slice 015.
    - **A smooth curve (b) follows the trend. Steps (c) hardly improve it** (typical distance in the panel titles), so I would leave them out. What is left is mostly the scatter from bin to bin.

    **Recipe** (curve and scatter are explained in 2.4):

    | | recipe | why |
    |---|---|---|
    | level L | log-uniform **5–500 ppm** | test sets 10 / 30 / 100, WASP-39b ≈ {np.exp(w39['mean']):.0f} on average, margin on both sides |
    | half of the spectra | rule only | the test sets and the retrievals use it |
    | other half | rule × smooth curve (at most ×10 up or down) × small scatter per bin (5–40 %, as in slice 015) | real error bars |

    - The numbers (500, one half, ×10, 5–40 %) are **choices, not tuned**. WASP-39b is one example, and the only one checked.
    - Cost: part of the training goes to noise the test sets do not have. A wide range does **not** bias the posterior, because σ is always given.
    - Not included: noise correlated between bins, offsets between instruments, wrong error bars.
    """)


@app.cell
def _(
    AQUA,
    BLUE,
    MUTED,
    ORANGE,
    PALE,
    ariel_hi,
    ariel_lam,
    ariel_lo,
    mo,
    np,
    plt,
    shape,
    testsets,
):
    _rng = np.random.default_rng(8)
    _lam, _w = ariel_lam, np.log(ariel_hi / ariel_lo)
    _L = 60.0
    _rule = testsets.sigma(ariel_lo, ariel_hi, _L) * 1e6
    _curves = [np.exp(shape(_rng, _lam, _w, False)) for _ in range(40)]
    _curves = sorted(_curves, key=np.ptp)[-9::4]                                    # three clearly curved examples of the 40
    _dex = 10 ** _rng.uniform(np.log10(0.02), np.log10(0.15), 3)                     # size of the scatter, one per spectrum
    _scat = [10 ** (d * _rng.standard_normal(len(_lam))) for d in _dex]
    _fig, _axes = plt.subplots(3, 4, figsize=(17, 8), sharex=True, sharey="col")
    for _i in range(3):
        _final = _rule * _curves[_i] * _scat[_i]
        _axes[_i, 0].plot(_lam, _rule, "o", ms=4, color=MUTED)
        _axes[_i, 1].plot(_lam, _curves[_i], "-", lw=2, color=ORANGE)
        _axes[_i, 2].plot(_lam, _scat[_i], "o", ms=4, color=AQUA)
        _axes[_i, 2].text(0.03, 0.9, f"size {100 * (10 ** _dex[_i] - 1):.0f} %", transform=_axes[_i, 2].transAxes, fontsize=9)
        _axes[_i, 3].plot(_lam, _rule, "o", ms=3, color=PALE, label="plain rule")
        _axes[_i, 3].plot(_lam, _final, "o", ms=4, color=BLUE, label="final σ")
        for _j in (1, 2):
            _axes[_i, _j].axhline(1, color=MUTED, lw=0.8, ls=":")
            _axes[_i, _j].set_yscale("log"); _axes[_i, _j].set_yticks([0.5, 1, 2], ["×0.5", "×1", "×2"]); _axes[_i, _j].minorticks_off()
        _axes[_i, 3].set_yscale("log"); _axes[_i, 0].set_ylim(0, None); _axes[_i, 0].set_ylabel(f"spectrum {_i + 1}\nσ (ppm)"); _axes[_i, 3].set_ylabel("σ (ppm)")
    for _ax, _t in zip(_axes[0], (f"plain rule, L = {_L:.0f} ppm", "× curve (one per spectrum)", "× scatter (one factor per bin)", "= final σ")):
        _ax.set_title(_t, fontsize=11)
    for _ax in _axes[2]:
        _ax.set_xscale("log"); _ax.set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"]); _ax.minorticks_off(); _ax.set_xlabel("wavelength (µm)")
    _axes[0, 3].legend(fontsize=9)
    _fig.tight_layout()
    mo.vstack([mo.md("### 2.4 Curve and scatter: what they do to σ"), mo.md("**σ_bin = L · √(R_bin / 100) × curve(λ) × scatter_bin**, for half of the training spectra. The other half: without the last two factors."), _fig])


@app.cell
def _(mo):
    mo.md("""
    - **Curve:** one smooth random function of wavelength per spectrum. Its average over the spectrum is 1 (in ln σ), so L stays the overall level; at most ×10 up or down.
      *Why:* stars are fainter and detectors less sensitive at some wavelengths.
    - **Scatter:** one random factor per bin. Its typical size is drawn once per spectrum, 5–40 %. *Why:* published error bars differ between neighboring bins.
    - **σ is changed first, then the noise is drawn from a Gaussian with this final σ, and the network gets the same σ.** So the error bars are always correct, only less regular.
    - **Why at all:** with the plain rule, L and the bin widths fix every σ. The network would know only this one pattern, and real spectra would be outside its training range.
    - **Why only half:** the test sets and the retrievals use the plain rule.
    - Slice 015 had a similar option (`noise = "broad"`), for the old made-up generator. WASP-39b was still out of range there: variation helps only if it covers the real shapes.

    **Decided (Marco, 2026-12-23): half and half, for now.** Not in the training code yet.

    **To do, if there is time: measure the effect.** The split and the sizes are guesses. Test: two networks, equal except for the noise (plain rule only / half and half), compared on validation planets with

    1. plain-rule noise → what does the variation **cost**?
    2. curve + scatter noise → what does it **gain**?
    3. WASP-39b's real σ on simulated planets → does it help on **real error bars**?
    """)


@app.cell
def _(mo):
    mo.md("""
    ## 3. The input normalization

    The recipe of slices 012–015. **Section 3.4 changes level and size** so that it also works for a mean depth ≤ 0.

    Depths range over orders of magnitude between planets; the information is in small wiggles on top. So every spectrum is split into **level, size of the wiggles, shape**:

    | step | formula | meaning |
    |---|---|---|
    | weights | b_i = ln(right edge / left edge) | wide bins count more; result does not depend on how finely it is binned |
    | level | c = Σ b_i y_i / Σ b_i | mean depth ≈ (R_p / R_s)² |
    | size | s = √( Σ b_i (y_i / c − 1)² / Σ b_i + 0.001² ) | relative size of the wiggles, **noise included** |
    | **shape** | v_i = (y_i / c − 1) / s | mean 0, size 1 for every spectrum |
    | **error bar** | e_i = σ_i / (c · s) | σ in the same units as the shape |

    - c and s come from the **noisy** spectrum, as they must for real data.
    - **Nothing is thrown away:** ln c and ln s go to the head as two extra numbers, and y_i = c (1 + s v_i) gives the spectrum back.
    - The 0.001 avoids dividing by zero (one bin, perfectly flat).
    """)


@app.cell
def _(ariel_clean, ariel_sn, jax, jnp, np, set_model):
    CFG = set_model.SetConfig(d_out=10, y_mode="relative", lam_min=0.2, lam_max=29.01, head="bounded", c_weighted=True, amp_norm=True, snr_sigma=True,
                              precision_feats=True, encoder="settransformer")
    _net = set_model.DeepSetsGaussian(CFG, key=jax.random.PRNGKey(0))      # untrained; only its input code is used here

    def normalize(lo, hi, y, sigma):
        """c, s, v, e and the token features of one spectrum, from the model's own code (source_jax/binning/model.py)"""
        a = [jnp.asarray(q, jnp.float32) for q in (lo, hi, y, sigma)]
        m = jnp.ones(len(lo), bool)
        c, s = _net.spectrum_norm(a[0], a[1], a[2], m)
        tok, _ = _net._tokens_v2(*a, m)
        tok = np.asarray(tok, float)
        return float(c), float(s), tok[:, 2], np.exp(tok[:, 3]) * set_model.SNR_SIGMA_REF, tok

    _q = np.argsort(ariel_clean.mean(1))
    _vis = _q[(ariel_sn[_q] > 40) & (ariel_sn[_q] < 400)]
    shown = [int(_vis[int(f * (len(_vis) - 1))]) for f in (0.02, 0.35, 0.95)]            # small, medium, large depth, clear features
    shown.append(int(_q[(ariel_sn[_q] < 0.5)][(ariel_sn < 0.5).sum() // 2]))              # and a flat one
    return CFG, normalize, shown


@app.cell
def _(
    BLUE,
    GRID,
    ORANGE,
    ariel_clean,
    ariel_hi,
    ariel_lam,
    ariel_lo,
    mo,
    normalize,
    np,
    plt,
    shown,
    testsets,
):
    _rng = np.random.default_rng(21)
    _sig = testsets.sigma(ariel_lo, ariel_hi, 30.0)
    _fig, _axes = plt.subplots(2, 4, figsize=(17, 6.2), sharex=True)
    for _j, _p in enumerate(shown):
        _y = ariel_clean[_p] + _sig * _rng.standard_normal(52)
        _c, _s, _v, _e, _ = normalize(ariel_lo, ariel_hi, _y, _sig)
        _axes[0, _j].errorbar(ariel_lam, _y * 1e6, yerr=_sig * 1e6, fmt="o", ms=3.5, lw=1.2, color=ORANGE)
        _axes[1, _j].errorbar(ariel_lam, _v, yerr=_e, fmt="o", ms=3.5, lw=1.2, color=BLUE)
        _axes[1, _j].set_ylim(-4.5, 4.5); _axes[1, _j].axhline(0, color=GRID, zorder=0)
        _axes[0, _j].set_title(f"{'flat planet' if _j == 3 else 'planet ' + 'ABC'[_j]}: c = {_c * 1e6:,.0f} ppm, s = {_s:.4f}", fontsize=11)
        _axes[1, _j].set_xscale("log"); _axes[1, _j].set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"]); _axes[1, _j].minorticks_off(); _axes[1, _j].set_xlabel("wavelength (µm)")
    _axes[0, 0].set_ylabel("before: depth y ± σ (ppm)"); _axes[1, 0].set_ylabel("after: shape v ± e")
    _fig.tight_layout()
    mo.vstack([mo.md("### 3.1 Before and after: four validation planets, Ariel bins, 30 ppm"), _fig, mo.md("""
    - Top: every panel needs its own axis. Bottom: all on the same axis, the bands can be compared directly.
    - **Right: a flat planet.** Its noise is blown up to size 1 and looks like structure. The error bars grow with it (e ≈ 1), and that tells the network "this is only noise". Without σ as input this normalization would be dangerous.
    """)])


@app.cell
def _(bin_all, edges, loader, normalize, np, set_model, testsets):
    _rng = np.random.default_rng(5)
    _n = 3000
    _L = 10 ** _rng.uniform(np.log10(5), np.log10(500), _n)
    _lay = testsets.random_layouts(_n, seed=77019)
    _keep = {k: [] for k in ("y", "lnc", "lns", "v", "e")}
    _w = None
    for _i, (_a, _b) in enumerate(_lay):
        _ia, _ib = loader.snap(edges, _a, _b)
        _lo, _hi = edges[_ia], edges[_ib]
        _clean = bin_all([_i], _ia, _ib)[0]
        _sg = testsets.sigma(_lo, _hi, _L[_i])
        _y = _clean + _sg * _rng.standard_normal(len(_lo))
        _wt = np.log(_hi / _lo)
        _c = (_wt * _y).sum() / _wt.sum()
        if _c <= 0:
            continue
        _s = np.sqrt((_wt * (_y / _c - 1) ** 2).sum() / _wt.sum() + set_model.S_FLOOR ** 2)
        _keep["y"].append(_y * 1e6); _keep["v"].append((_y / _c - 1) / _s); _keep["e"].append(_sg / (_c * _s)); _keep["lnc"].append([np.log(_c)]); _keep["lns"].append([np.log(_s)])
    stats = {k: np.concatenate(v) for k, v in _keep.items()}
    n_skipped = _n - len(_keep["lnc"])
    # the shortcut above must equal the model's own code
    _c1, _s1, _v1, _e1, _ = normalize(_lo, _hi, _y, _sg)
    assert np.allclose(_v1, _keep["v"][-1], atol=2e-2) and np.allclose(_e1, _keep["e"][-1], rtol=2e-2)
    return n_skipped, stats


@app.cell
def _(BLUE, ORANGE, mo, n_skipped, np, plt, set_model, stats):
    _fig, _axes = plt.subplots(1, 5, figsize=(18, 3.1))
    _pos = stats["y"][stats["y"] > 0]
    _axes[0].hist(np.log10(_pos), 60, color=ORANGE); _axes[0].set_xlabel("before: log10 depth (ppm)")
    _axes[1].hist(stats["v"], np.linspace(-4, 4, 60), color=BLUE); _axes[1].set_xlabel("after: shape v")
    _axes[2].hist(np.log(stats["e"] / set_model.SNR_SIGMA_REF), 60, color=BLUE); _axes[2].set_xlabel("after: ln(e / 0.165)")
    for _ax, _k, _m, _s, _lab in ((_axes[3], "lnc", set_model.LOGC_CENTRE, set_model.LOGC_SCALE, "ln c"), (_axes[4], "lns", set_model.LOGS_CENTRE, set_model.LOGS_SCALE, "ln s")):
        _v = stats[_k]
        _b = np.linspace(-4.5, 4.5, 60)
        _ax.hist((_v - _v.mean()) / _v.std(), _b, color=BLUE, label="new constants")
        _ax.hist((_v - _m) / _s, _b, histtype="step", color=ORANGE, lw=2, label="constants of 011–015")
        _ax.set_xlabel(f"to the head: scaled {_lab}"); _ax.legend(fontsize=8)
    for _ax in _axes:
        _ax.set_yticks([])
    _fig.tight_layout()
    mo.vstack([mo.md("### 3.2 Over 3,000 validation planets with random binnings and L = 5–500 ppm (rule only)"), _fig, mo.md(f"""
    - Goal: every input near 0 with a spread near 1. v: mean {stats['v'].mean():.2f}, spread {stats['v'].std():.2f}.
    - ln c and ln s are shifted and scaled with fixed constants. The old ones were measured on the made-up generator; **new: ln c {stats['lnc'].mean():.2f} ± {stats['lnc'].std():.2f}, ln s {stats['lns'].mean():.2f} ± {stats['lns'].std():.2f}** (to be measured again with the final noise recipe).
    - If the noise makes the mean depth c ≤ 0, ln c is not defined: {n_skipped} of 3,000 here. In training ≈ 130 per million spectra (decided recipe) → **3.4**.
    """)])


@app.cell
def _(
    CFG,
    ariel_clean,
    ariel_hi,
    ariel_lo,
    example,
    mo,
    normalize,
    np,
    testsets,
):
    _rng = np.random.default_rng(3)
    _sg = testsets.sigma(ariel_lo, ariel_hi, 30.0)
    _y = ariel_clean[example] + _sg * _rng.standard_normal(52)
    _c, _s, _v, _e, _tok = normalize(ariel_lo, ariel_hi, _y, _sg)
    _rows = [f"| {ariel_lo[i]:.3f}–{ariel_hi[i]:.3f} | {_y[i] * 1e6:,.0f} | {_sg[i] * 1e6:.1f} | {_tok[i, 0]:.2f} | {_tok[i, 1]:.2f} | **{_tok[i, 2]:.2f}** | **{_tok[i, 3]:.2f}** | {_tok[i, -2]:.2f} | {_tok[i, -1]:.2f} |" for i in (0, 1, 10, 20, 35, 51)]
    mo.md("### 3.3 The numbers the network really gets\n\nSix of the 52 bins of the example planet of 2.1 (30 ppm):\n\n"
          "| bin (µm) | y (ppm) | σ (ppm) | position | width | shape v | error bar ln(e / 0.165) | weight | weight × v |\n|---|---|---|---|---|---|---|---|---|\n" + "\n".join(_rows) + f"""

    - Left of "position": before. From there on: one **token** per bin, {CFG.n_token} numbers = the 6 columns + 20 sine / cosine values of the position (so the network can tell close wavelengths apart).
    - Position: ln λ from −1 (0.2 µm) to 1 (29 µm). Width: ln(bin width / λ), scaled. Weight: (0.165 / e)², limited to 100 (precise bins count more).
    - Once per spectrum, to the head: ln c = {np.log(_c):.2f}, ln s = {np.log(_s):.2f} (scaled as in 3.2). With 3.4 instead: asinh(c / 20 ppm) = {np.arcsinh(_c / 2e-5):.2f}, ln A = {np.log(_c * _s):.2f}; the columns above stay.
    """)


@app.cell
def _(
    BLUE,
    GRID,
    INK,
    ORANGE,
    ariel_clean,
    ariel_hi,
    ariel_lam,
    ariel_lo,
    jnp,
    mo,
    np,
    plt,
    signed_norm,
    testsets,
):
    _p = int(np.argmin(ariel_clean.mean(1)))
    _sg = testsets.sigma(ariel_lo, ariel_hi, 500.0)
    _w = np.log(ariel_hi / ariel_lo)
    _rng = np.random.default_rng(4)
    for _ in range(1000):
        _y = ariel_clean[_p] + _sg * _rng.standard_normal(52)
        if _w @ _y < 0:
            break
    _v, _e, _level, _lna, _c, _a = (np.asarray(q, float) for q in signed_norm(*(jnp.asarray(q, jnp.float32) for q in (ariel_lo, ariel_hi, _y, _sg)), jnp.ones(52, bool)))
    assert _c < 0 and np.isfinite(_v).all() and np.allclose(_c + _a * _v, _y, atol=1e-9)
    _fig, _axes = plt.subplots(1, 3, figsize=(17, 3.8))
    _axes[0].errorbar(ariel_lam, _y * 1e6, yerr=_sg * 1e6, fmt="o", ms=3.5, lw=1.2, color=ORANGE)
    _axes[0].axhline(0, color=GRID, zorder=0); _axes[0].axhline(_c * 1e6, color=INK, lw=1, ls="--")
    _axes[0].set_title(f"noisy spectrum: true mean {(_w @ ariel_clean[_p]) / _w.sum() * 1e6:.0f} ppm, measured c = {_c * 1e6:.0f} ppm", fontsize=11); _axes[0].set_ylabel("depth y ± σ (ppm)")
    _axes[1].errorbar(ariel_lam, _v, yerr=np.exp(_e), fmt="o", ms=3.5, lw=1.2, color=BLUE)
    _axes[1].axhline(0, color=GRID, zorder=0); _axes[1].set_title("new normalization: finite, same shape", fontsize=11); _axes[1].set_ylabel("shape v ± e")
    for _ax in _axes[:2]:
        _ax.set_xscale("log"); _ax.set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"]); _ax.minorticks_off(); _ax.set_xlabel("wavelength (µm)")
    _x = np.linspace(-150, 300, 2000)
    _axes[2].plot(_x, np.arcsinh(_x / 20), color=BLUE, lw=2.5, label="new: asinh(c / 20 ppm)")
    _axes[2].plot(_x[_x > 0.3], np.log(_x[_x > 0.3] / 10), color=ORANGE, lw=2, ls="--", label="old: ln(c / 10 ppm)")
    _axes[2].axvline(0, color=GRID, zorder=0); _axes[2].set_xlabel("measured mean depth c (ppm)"); _axes[2].set_title("the level, as the head gets it (before scaling)", fontsize=11); _axes[2].legend(fontsize=9)
    _fig.tight_layout()
    mo.vstack([mo.md("### 3.4 Changed: a normalization that also works for c ≤ 0 (decided by Marco, 2026-12-23)"), _fig, mo.md("""
    - **Problem:** for a very shallow planet with large noise the measured mean depth can be ≤ 0. Then ln c does not exist, and **one such spectrum makes the gradient of its whole batch NaN**.
    - Rare per spectrum, common per batch: **128 ± 13 per million spectra** with the decided noise = **6 % of the batches** of 512.
    - Drawing again or dropping them would bias the small planets: 91 % of the cases come from the 1.6 % of the spectra with c < 100 ppm.

    | | old (012–015) | new |
    |---|---|---|
    | size of the wiggles | c · s | A = √( weighted var(y) + (0.001 c)² + (0.1 ppm)² ) |
    | shape | (y / c − 1) / s | (y − c) / A |
    | error bar | σ / (c s) | σ / A |
    | level, to the head | ln c | asinh(c / 20 ppm) |
    | size, to the head | ln s | ln A |

    - For normal spectra c · s = A, so the shape and the error bars stay the same (difference < 0.001 at 100 ppm). Only the two numbers per spectrum change.
    - Nothing is lost: y = c + A v, with the sign of c.
    - Not in the model yet (prototype: `runs/2026_12_23_nine_gas_preflight/checks.py`). Old models keep the old formula.
    """)])


@app.cell
def _(mo):
    mo.md("""
    ## 4. Decisions (Marco, 2026-12-23)

    | | decided |
    |---|---|
    | **Outputs** | T and the nine gases |
    | **Head** | **one Gaussian** in this slice. The autoregressive head comes later (could gain ≈ 0.7–0.9 nats, needed for upper limits) |
    | **Noise** | level 5–500 ppm, half plain rule, half with curve and scatter (2.3, 2.4); effect to be measured if there is time |
    | **Normalization** | as in section 3, with the changes of **3.4**; constants measured again on *training* planets |
    | **Target against the retrievals** | per parameter, median planet: center within 0.3 retrieval sd, width 0.85–1.2 × |

    - Comparison with the retrievals: samples against samples (medians, widths, intervals, ln q on the retrieval samples). The exact distance needs all 13 parameters and is not available anymore.
    """)


@app.cell
def _(mo):
    mo.md("""
    ## 5. What the independent review changed (2026-12-23)

    Seven concerns, all tested on the CPU, all confirmed (the last one only for ensembles). Details: `docs/slices/019-nine-gas-training.md`, "Independent review".

    | concern | found | now required |
    |---|---|---|
    | padded bins | zeros in padded bins → NaN; for Deep Sets and GRU **only in the gradient** | the model replaces padded values by safe ones first |
    | mean depth ≤ 0 | 6 % of the batches | 3.4 |
    | "skipped" updates | the weights still move by 67–90 % of a normal step | a rejected update changes nothing; stop if > 0.1 % are rejected |
    | checkpoints | another model configuration loads without a warning; the normalization constants are not saved | everything saved at the start and compared at every resume |
    | claims about the head | too strong, see below | corrected |
    | set D used for planning | yes, for the choice of the head | development and final evaluation separated, see below |
    | score of an ensemble | a matched Gaussian instead of the real mixture: ≤ 0.06 nats on average, **up to 38 for single spectra** | the real density everywhere |

    **Corrected statements on the head**

    - The distances to the retrievals (nats) are **estimates for fitted shapes**, not lower limits: ln Z and the samples have errors themselves.
    - R_p / R_s and M_p / R_s as coordinates gain only 0.1–0.2 nats. Most of the gain I had reported was the cut at the prior limits.
    - A Gaussian trained this way is *not expected* to be calibrated for undetected gases: on a flat posterior it contains **57.7 %** within ± 1 sd, not 68 %.
    - The retrievals are a reference, not the truth: their 68 % intervals contain it in 62.4 ± 1.8 % (Ariel), 65.3 ± 1.5 % (PRISM), 67.4 ± 1.5 % (combined).

    **Which data for what**

    | data | use |
    |---|---|
    | validation planets | development, choice of the model |
    | retrievals D: Ariel, PRISM, SOSS + G395H + LRS | **development** (already used for the head) |
    | retrievals D: random layouts | **sealed** until the network is frozen; then the held-out comparison. New layouts, but the same 100 planets as the other D sets |
    | test sets A–C, planets 100–9,999 | **final evaluation, once** |

    **Next:** code and tests on the CPU, then a short GPU probe. No network is trained yet.
    """)


if __name__ == "__main__":
    app.run()
