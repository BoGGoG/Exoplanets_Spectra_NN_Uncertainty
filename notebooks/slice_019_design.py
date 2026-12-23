import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import inspect
    import json
    import os
    import sys
    import textwrap
    import tomllib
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
    from source_jax.platon_sim import train as trainer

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
        ORANGE,
        PALE,
        ROOT,
        ar_head,
        inspect,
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
        textwrap,
        tomllib,
        trainer,
    )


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
def _(np):
    def normalize(lo, hi, y, sigma):
        # once per spectrum
        b = np.log(hi / lo)
        b = b / b.sum()
        c = (b * y).sum()
        A = np.sqrt((b * (y - c) ** 2).sum() + (1e-3 * c) ** 2 + 1e-7 ** 2)
        level, size = np.arcsinh(c / 20e-6), np.log(A)

        # per bin
        v = (y - c) / A
        e = sigma / A
        lam = (lo + hi) / 2
        u = np.log(lam / 0.2) / np.log(29.01 / 0.2)                        # position, 0 to 1
        angle = 2 * np.pi * u[:, None] * 2.0 ** np.arange(10)
        w = (0.2855 / e) ** 2
        w = w / (1 + w / 100)                                              # precision, at most 100
        tokens = np.column_stack([2 * u - 1, (np.log((hi - lo) / lam) + 3) / 2, v, np.log(e / 0.2855),
                                  np.sin(angle), np.cos(angle), w, w * v])
        return dict(b=b, c=c, A=A, v=v, e=e, tokens=tokens, level=level, size=size)

    return (normalize,)


@app.cell
def _(
    ROOT,
    ariel_clean,
    ariel_hi,
    ariel_lo,
    ariel_sn,
    example,
    jax,
    jnp,
    normalize,
    np,
    set_model,
    signed_norm,
    testsets,
    tomllib,
    trainer,
):
    # the function above must equal the prototype of the preflight checks and the inputs of the network that will be trained
    constants = tomllib.loads((ROOT / "runs/2026_12_23_nine_gas_training/config.toml").read_text())["model"]
    _cfg = trainer.set_config(set_model.SetConfig(**constants), 10, (0.2, 29.01))
    _net = set_model.DeepSetsGaussian(_cfg, key=jax.random.PRNGKey(0))     # untrained; only its input code is used
    _sg = testsets.sigma(ariel_lo, ariel_hi, 30.0)
    ex_y, ex_sigma = ariel_clean[example] + _sg * np.random.default_rng(3).standard_normal(52), _sg
    ex = normalize(ariel_lo, ariel_hi, ex_y, ex_sigma)
    _a = [jnp.asarray(q, jnp.float32) for q in (ariel_lo, ariel_hi, ex_y, ex_sigma)] + [jnp.ones(52, bool)]
    _v, _lne, _level, _size, _, _ = (np.asarray(q, float) for q in signed_norm(*_a))
    assert np.allclose(_v, ex["v"], atol=1e-3) and np.allclose(_lne, np.log(ex["e"]), atol=1e-3)
    assert np.allclose([_level, _size], [ex["level"], ex["size"]], atol=1e-3)
    _tok, _two = _net._tokens_v2(*_a)
    _tok, _two = np.asarray(_tok, float), np.concatenate(_two).astype(float)
    assert np.allclose(_two, [(ex["level"] - constants["asinhc_centre"]) / constants["asinhc_scale"], (ex["size"] - constants["loga_centre"]) / constants["loga_scale"]], atol=1e-3)
    assert _tok.shape == ex["tokens"].shape == (52, 26)
    assert np.allclose(_tok, ex["tokens"], atol=5e-3, rtol=5e-3)
    assert np.allclose(ex["c"] + ex["A"] * ex["v"], ex_y, atol=1e-12)

    _vis = lambda q: (ariel_sn[q] > 40) & (ariel_sn[q] < 400)
    _q = np.argsort(ariel_clean.mean(1))
    _ok = _q[_vis(_q)]
    shown = [int(_ok[int(f * (len(_ok) - 1))]) for f in (0.02, 0.35, 0.95)]                # small, medium, large depth, clear features
    shown.append(int(_q[(ariel_sn[_q] < 0.5)][(ariel_sn < 0.5).sum() // 2]))              # and a flat one
    return constants, ex, ex_sigma, ex_y, shown


@app.cell
def _(mo):
    mo.md(r"""
    # Slice 019: one network for the nine-gas PLATON spectra. Design and plan

    - **Goal:** one network that takes a transmission spectrum with **any binning** (0.2–29 µm, $R \le 300$) and its error bars, and returns the **posterior of T and nine gases**, close to what a PLATON retrieval gives.
    - **Status (2026-12-23): the design is decided, step 1 (code and tests) is done, nothing is trained yet.** Next: step 2, a short GPU probe.
    - **How to read this:** section 1 is the whole plan. Sections 2 and 3 start with the plan and the options for later; everything under **Details** can be skipped.

    | section | |
    |---|---|
    | **1** | **the plan**: design, steps, what counts as good, options for later |
    | **2** | the noise in the training data |
    | **3** | the input normalization |
    | **4** | what the independent review changed |
    | **Appendix** | the head: why a Gaussian first, and what could come later |
    """)


@app.cell
def _(BLUE, MUTED, mo, plt):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    HAVE, NEW = "#dcebfb", "#fde3d3"

    def draw_box(ax, x, y, w, h, text, color, size=10):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=color, ec=MUTED, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)

    def draw_arrow(ax, a, b, color=MUTED, rad=0.0, lw=1.4):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"))

    _fig, _ax = plt.subplots(figsize=(16, 5.6))
    _ax.set_xlim(0, 160); _ax.set_ylim(0, 56); _ax.axis("off")
    _ax.text(1, 52.5, "Training data: new bins and new noise at every step", fontsize=11.5, weight="bold")
    _ax.text(1, 26.5, "Network", fontsize=11.5, weight="bold")
    _top = [("1. planet", "300,000 stored PLATON\nspectra, no noise", HAVE), ("2. bins", "random binning or a\nreal instrument", HAVE),
            ("3. noise", "half of the spectra: regular σ,\nother half: irregular σ", NEW), ("4. normalization", "level c and size A\ntaken out", NEW)]
    _low = [("5. tokens", "26 numbers per bin", HAVE), ("6. Set Transformer", "any number of bins →\nfixed-length summary", HAVE),
            ("7. head", "one Gaussian for\nT and nine gases", HAVE), ("8. loss", "−ln q(true parameters)", HAVE)]
    for _row, _y in ((_top, 35), (_low, 9)):
        for _j, (_t, _s, _col) in enumerate(_row):
            draw_box(_ax, 2 + 40 * _j, _y, 32, 13, f"{_t}\n{_s}", _col, 10.5)
            if _j < 3:
                draw_arrow(_ax, (35 + 40 * _j, _y + 6.5), (41 + 40 * _j, _y + 6.5))
    _ax.plot([138, 138, 18], [34.4, 30.5, 30.5], color=MUTED, lw=1.4); draw_arrow(_ax, (18, 30.5), (18, 22.8))
    _ax.text(78, 31.4, "bin edges, shape v, error bar e", ha="center", fontsize=9.5, color=MUTED)
    _ax.plot([146, 146, 98], [34.4, 27, 27], color=BLUE, lw=1.6); draw_arrow(_ax, (98, 27), (98, 22.8), color=BLUE, lw=1.6)
    _ax.text(122, 24.3, "level and size: 2 numbers, directly to the head", ha="center", fontsize=9.5, color=BLUE)
    draw_box(_ax, 40, 1, 3, 2.6, "", HAVE); _ax.text(45, 2.3, "from earlier slices", va="center", fontsize=10)
    draw_box(_ax, 72, 1, 3, 2.6, "", NEW); _ax.text(77, 2.3, "new, written in step 1 (with the training loop around it)", va="center", fontsize=10)
    mo.vstack([mo.md("## 1. The plan\n\n### 1.1 How one training spectrum goes through"), _fig])
    return draw_arrow, draw_box


@app.cell
def _(mo):
    mo.md(r"""
    ### 1.2 The design (plan accepted by Marco, 2026-12-23)

    | part | choice | more |
    |---|---|---|
    | **Outputs** | T and nine gases (H2O, CO2, CH4, CO, NH3, HCN, SO2, C2H2, CS2). Not predicted: R_p, M_p, R_s. The network does not know them, so the posterior includes the uncertainty about them (marginalized) | |
    | **Planets** | 300,000 for training, 10,000 for validation, 10,000 for testing (slice 018) | |
    | **Bins** | random layouts, 25 % real instruments; one instrument at a time, no combinations | |
    | **Noise** | random level, 5–500 ppm. **Half of the spectra, chosen at random, get regular error bars, the other half irregular ones** (random curve over wavelength + scatter from bin to bin) | 2 |
    | **Normalization** | per spectrum: subtract the level, divide by the size of the wiggles; works for a mean depth ≤ 0 too | 3 |
    | **Encoder** | Set Transformer of slice 012 (128 wide, 2 layers, 4 heads) | |
    | **Head** | **one Gaussian** with full covariance (10 means + 55 covariance numbers) | Appendix |
    | **Training** | AdamW, learning rate $2 \times 10^{-3} \to 10^{-5}$ (cosine), 512 spectra per step, averaged weights (EMA) | |
    | **Members** | 1 for tests, 5 for the final run | |
    """)


@app.cell
def _(mo):
    mo.md("""
    ### 1.3 The steps

    | | step | what comes out | runs on | status |
    |---|---|---|---|---|
    | **1** | **Code and tests** | trainer, noise, new normalization, saved configuration; all tests P1–P6 pass | CPU | **done** (2026-12-23) |
    | **2** | **Probe** | speed and memory → how long the real runs take | GPU, short, ≤ 6 GB | **next**, waits for Marco's OK |
    | **3** | **First network** (1 member) | does it learn, is it calibrated for detected gases? | GPU | after 2 |
    | **4** | **Enough planets?** | the same run with 75,000 planets. Still > 0.1 nats better with 300,000 → simulate more | GPU | after 3 |
    | **5** | Variants | one or two, **only if 3 or 4 point to a problem** | GPU | optional |
    | **6** | **Final run** (5 members) | the network, then **frozen** | GPU, after the D queue of 018 | after 3–5 |
    | **7** | **Evaluation, once** | test sets and comparison with the retrievals | GPU / CPU | after 6 |
    | **8** | Results notebook, docs | | – | end |

    - Every training run needs Marco's OK first.
    - Not in this slice: another head, combined instruments in the training, WASP-39b, clouds, R > 300.

    **Step 1: what we have now**

    | checked (CPU) | result |
    |---|---|
    | extreme spectra: 1,000,000 draws of the training recipe | **no NaN or infinite input**; 131 with a mean depth ≤ 0 (expected 128 ± 13) |
    | which binnings reach the loss | every drawn spectrum exactly once with the same weight; long binnings are neither over- nor under-represented |
    | padded bins, filled-up micro-batches | loss and gradient unchanged |
    | a bad update | changes nothing in that member, the others go on |
    | stop and resume | bit for bit the uninterrupted run |
    | three old networks | same outputs and gradients as before, bit for bit |

    - A finished run can also be the start of a new one (`init_from`) or get another learning-rate decay (`branch_from`).
    - **Not tested yet:** everything on the GPU (speed, memory). Details: `docs/slices/019-nine-gas-training.md`, "Step 1".
    """)


@app.cell
def _(mo):
    mo.md("""
    ### 1.4 What counts as good (fixed before any training)

    | question | measured as | target |
    |---|---|---|
    | **As good as a retrieval?** | per parameter, median planet: network against PLATON retrieval | center within **0.3 retrieval sd**, width **0.85–1.2 ×** |
    | **Honest error bars?** | how often the 68 % / 90 % interval contains the truth, detected parameters | 68 ± 2 % / 90 ± 2 % |
    | **Any binning?** | shifted bin edges (set B) against stored edges (set A) | no difference |

    - For **undetected** gases the Gaussian is expected to miss 68 %: on a flat posterior it contains 57.7 % within ± 1 sd. Reported, but no reason to stop.
    - The retrievals are a reference, not the truth: their own 68 % intervals contain it in 62.4 ± 1.8 % (Ariel), 65.3 ± 1.5 % (PRISM), 67.4 ± 1.5 % (SOSS + G395H + LRS).

    **Which data for what**

    | data | use |
    |---|---|
    | validation planets | development, choice of the model |
    | retrievals D: Ariel, PRISM, SOSS + G395H + LRS | development (already used for planning) |
    | retrievals D: random layouts | **sealed** until the network is frozen, then the held-out comparison. New layouts, but the same 100 planets as the other D sets |
    | test sets A–C, planets 100–9,999 | **final evaluation, once** |
    """)


@app.cell
def _(mo):
    mo.md("""
    ### 1.5 Options for later (not in this slice)

    | option | would help with |
    |---|---|
    | another head (Appendix) | upper limits, undetected gases |
    | several instruments combined in the training | real data such as WASP-39b (PRISM + LRS) |
    | error bars from real instruments (2.2) | real data |
    | known M_p and R_s as extra inputs | narrower posteriors for planets where they are measured |
    | clouds | real planets |
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. The noise in the training data

    ### 2.1 The plan

    The stored spectra have no noise and no error bars. So at every training step we **make up error bars $\sigma$, draw the noise from a Gaussian with this $\sigma$, and give the network the noisy spectrum and $\sigma$**.

    For each spectrum a coin is tossed:

    | | **half of the spectra: regular** | **other half: irregular** |
    |---|---|---|
    | overall level | random, 5–500 ppm | random, 5–500 ppm |
    | from bin to bin | $\sigma$ depends only on $R$ = bin center / bin width ($\sqrt{R}$ rule) | the same rule **× a smooth random curve over wavelength × a random factor per bin** (scatter) |
    | why | the test sets and the PLATON retrievals use this rule | real error bars look like this |

    - **The curve is used only in the irregular half**, always together with the scatter.
    - "Half" means half of the *spectra*: one spectrum is completely regular or completely irregular. The next time the same planet comes, the coin is tossed again.
    """)


@app.cell
def _(
    AQUA,
    BLUE,
    INK,
    ORANGE,
    bin_all,
    edges,
    example,
    loader,
    mo,
    np,
    plt,
    shape,
    testsets,
):
    _e = np.geomspace(0.6, 12, 91)                                                       # bins of equal R (30): the plain rule is then a flat line
    _ia, _ib = loader.snap(edges, _e[:-1], _e[1:])
    _lo, _hi = edges[_ia], edges[_ib]
    _lam, _w = (_lo + _hi) / 2, np.log(_hi / _lo)
    _clean = bin_all([example], _ia, _ib)[0] * 1e6
    _rng = np.random.default_rng(12)
    _fig, _axes = plt.subplots(2, 2, figsize=(14, 6.4), sharex=True, sharey="col")
    _curves = sorted((np.exp(shape(_rng, _lam, _w, False)) for _ in range(40)), key=np.ptp)[-13::5]       # three clearly curved ones of 40
    for _row, _name in enumerate(("half of the spectra: regular", "other half: irregular (curve × scatter)")):
        for _j, (_L, _col) in enumerate(zip((15, 60, 240), (AQUA, BLUE, ORANGE))):
            _sg = testsets.sigma(_lo, _hi, _L) * 1e6
            if _row:
                _sg = _sg * _curves[_j] * 10 ** (10 ** _rng.uniform(np.log10(0.02), np.log10(0.15)) * _rng.standard_normal(len(_lam)))
            _axes[_row, 0].plot(_lam, _sg, "o", ms=3.5, color=_col, label=f"spectrum {_j + 1}")
            if _L == 60:
                _axes[_row, 1].errorbar(_lam, _clean + _sg * _rng.standard_normal(len(_lam)), yerr=_sg, fmt="o", ms=3.5, lw=1.2, color=_col)
                _axes[_row, 1].plot(_lam, _clean, color=INK, lw=1, zorder=5, label="without noise (hidden from the network)")
        _axes[_row, 0].set_yscale("log"); _axes[_row, 0].set_ylabel("σ (ppm)"); _axes[_row, 1].set_ylabel("depth (ppm)")
        _axes[_row, 0].set_title(f"{_name}\nerror bars of three spectra, all bins R ≈ 30", fontsize=11); _axes[_row, 1].set_title("spectrum 2: what the network gets", fontsize=11)
    for _ax in _axes[1]:
        _ax.set_xscale("log"); _ax.set_xticks([0.7, 1, 2, 4, 10], ["0.7", "1", "2", "4", "10"]); _ax.minorticks_off(); _ax.set_xlabel("wavelength (µm)")
    _axes[0, 0].set_ylim(1.5, 2500); _axes[0, 0].legend(fontsize=9, ncol=3, loc="upper left"); _axes[0, 1].legend(fontsize=9, loc="upper left")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(r"""
    - Same planet everywhere. **All bins have $R \approx 30$ here** (wider in µm at long wavelengths), so the regular $\sigma$ is a flat line. The random level sets its height.
    - The irregular examples were picked for a clearly visible curve; many are flatter.
    - **The error bars are always correct:** the noise is drawn with exactly the $\sigma$ the network gets. Irregular does not mean wrong.
    """)])


@app.cell
def _(BLUE, ariel_hi, ariel_lo, edges, loader, mo, np, plt, testsets):
    _L = 60.0
    _layouts = []
    for _name, _e in (("same R in every bin (as above)", np.geomspace(0.6, 12, 91)), ("same width in µm in every bin", np.linspace(0.6, 12, 91))):
        _ia, _ib = loader.snap(edges, _e[:-1], _e[1:])
        _layouts.append((_name, edges[_ia], edges[_ib]))
    _layouts.append(("Ariel bins", ariel_lo, ariel_hi))
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 3.2), sharex=True, sharey=True)
    for _ax, (_name, _lo, _hi) in zip(_axes, _layouts):
        _lam = (_lo + _hi) / 2
        _R = _lam / (_hi - _lo)
        _range = f"R ≈ {np.median(_R):.0f}" if np.ptp(_R) < 0.1 * np.median(_R) else f"R = {_R.min():.0f}–{_R.max():.0f}"
        _ax.errorbar(_lam, testsets.sigma(_lo, _hi, _L) * 1e6, xerr=(_hi - _lo) / 2, fmt="o", ms=3.5, lw=1, color=BLUE)
        _ax.set_title(f"{_name}\n{_range}", fontsize=11); _ax.set_xlabel("wavelength (µm)")
        _ax.set_xscale("log"); _ax.set_xticks([0.7, 1, 2, 4, 10], ["0.7", "1", "2", "4", "10"]); _ax.minorticks_off()
    _axes[0].set_ylabel("σ (ppm)"); _axes[0].set_ylim(0, None)
    _fig.tight_layout()
    mo.vstack([mo.md(rf"**Regular does not mean flat.** The regular $\sigma$ at the same level ($L = {_L:.0f}$ ppm) for three binnings:"), _fig, mo.md(r"""
    - $\sigma$ follows from the bin edges and $L$ alone; it is flat only if all bins have the same $R$.
    - In training the binnings are random or from real instruments, so the regular $\sigma$ often changes from bin to bin.
    """)])


@app.cell
def _(mo):
    mo.md(r"""
    ### 2.2 Options

    | option | status |
    |---|---|
    | regular $\sigma$ ($\sqrt{R}$ rule) | **used**, half of the spectra |
    | smooth curve + scatter per bin | **used**, other half |
    | another split than half / half, other sizes | possible later: the present values are guesses |
    | $\sigma$ curves of real instruments and stars (e.g. PandExo) | possible later: more realistic, more work |
    | jumps of $\sigma$ between instruments | tried on WASP-39b, hardly better, dropped |
    | noise correlated between bins, offsets between instruments, wrong error bars | not included; real data can have them |

    - **Decided (Marco, 2026-12-23): half and half, for now.** Its effect is not measured. If there is time: test in 2.7.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### Details of the noise

    For every spectrum, new at every training step:

    1. Take a planet from the database (noise-free) and a random binning → $y_{\text{clean}}$ per bin.
    2. Draw one level $L$ for the whole spectrum, log-uniform 5–500 ppm.
    3. Regular $\sigma$ of each bin: $\sigma_i = L \sqrt{R_i / 100}$, with $R_i$ = bin center / bin width. Twice the width → twice the photons → $\sigma$ smaller by $\sqrt{2}$.
    4. In half of the spectra: $\sigma_i \times \text{curve}(\lambda_i) \times \text{scatter}_i$ (2.5).
    5. Draw the noise: $y_i = y_{\text{clean},i} + \varepsilon_i$, with $\varepsilon_i \sim \mathcal{N}(0, \sigma_i^2)$, independent per bin.
    6. The network gets **bin edges, $y_i$, $\sigma_i$**. Not $L$, not $\varepsilon_i$, not $y_{\text{clean}}$.

    For a real spectrum $\sigma$ is **the published error bar**.
    """)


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
    _axes[1].errorbar(ariel_lam, _sig, xerr=_xe, fmt=".", color=ORANGE, lw=1); _axes[1].set_title(f"2. L = {_L:.0f} ppm → σ of each bin", fontsize=11); _axes[1].set_ylabel("σ (ppm)"); _axes[1].set_ylim(0, None)
    _axes[2].fill_between(ariel_lam, -_sig, _sig, step="mid", color="#fbd5bf", label="±σ")
    _axes[2].plot(ariel_lam, _eps, "o", ms=4, color=ORANGE, label="noise ε drawn"); _axes[2].set_title("3. one Gaussian draw per bin", fontsize=11); _axes[2].set_ylabel("ppm"); _axes[2].legend(fontsize=9)
    _axes[3].plot(ariel_lam, _y, "_", ms=8, color=MUTED, label="clean (hidden)")
    _axes[3].errorbar(ariel_lam, _y + _eps, yerr=_sig, fmt="o", ms=4, color=BLUE, lw=1.2, label="y ± σ (network input)")
    _axes[3].set_title("4. what the network gets", fontsize=11); _axes[3].set_ylabel("depth (ppm)"); _axes[3].legend(fontsize=9)
    for _ax in _axes:
        _ax.set_xscale("log"); _ax.set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"]); _ax.minorticks_off(); _ax.set_xlabel("wavelength (µm)")
    _fig.tight_layout()
    _R = ariel_lam / (ariel_hi - ariel_lo)
    _part = [("0.5–1.1 µm, three photometers", ariel_lam < 1.1), ("1.1–1.95 µm", (ariel_lam > 1.1) & (ariel_lam < 1.95)), ("1.95–3.9 µm", (ariel_lam > 1.95) & (ariel_lam < 3.85)), ("3.9–7.5 µm", ariel_lam > 3.85)]
    assert sum(m.sum() for _, m in _part) == len(_R)
    _span = lambda v, d: f"{v.min():.{d}f}" if np.ptp(v) < 0.05 * v.mean() else f"{v.min():.{d}f}–{v.max():.{d}f}"
    _rows = "\n".join(f"| {n} | {m.sum()} | {_span(_R[m], 0)} | {_span(_sig[m], 0)} |" for n, m in _part)
    mo.vstack([mo.md("### 2.3 One regular spectrum, step by step (Ariel bins)"), _fig, mo.md(r"""
    **Why does $\sigma$ jump in the second plot?** $L$ is the same everywhere (60 ppm). But $\sigma$ depends on **$R$ = bin center / bin width**, and Ariel's bins do not have the same $R$ everywhere: its instruments have different resolution.
    """), mo.md("| Ariel range | bins | $R$ of the bins | $\\sigma$ (ppm) |\n|---|---|---|---|\n" + _rows), mo.md(r"""
    - Narrow bins (high $R$) collect fewer photons → larger $\sigma$. Within one range $R$ is constant, so $\sigma$ is flat, although the bin center changes.
    - So the center alone does not matter, only center / width. With equal $R$ everywhere $\sigma$ would be one flat line.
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
    mo.vstack([mo.md("### 2.4 The same planet, seen four times during training"), _fig, mo.md(r"""
    - Same planet, same true parameters, but another $L$ and another noise draw each time (in training also another binning).
    - **Why the network must get $\sigma$:** the same wiggle is a detection at $\sigma = 10$ ppm and nothing at $\sigma = 300$ ppm. With $\sigma$ as input it learns to widen the posterior when $\sigma$ is large.
    - **$\sigma$ says nothing about the planet:** $L$ is drawn without looking at it. In slices 011–014 $\sigma$ depended on the planet and the network read $T$ from the error bars (fixed in 015).
    - The network trusts $\sigma$. If published error bars are too small, its posterior is too narrow, **as in any retrieval with a Gaussian likelihood**.
    """)])


@app.cell
def _(
    AQUA,
    BLUE,
    INK,
    MUTED,
    ORANGE,
    PALE,
    ariel_clean,
    ariel_hi,
    ariel_lam,
    ariel_lo,
    example,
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
    _clean = ariel_clean[example] * 1e6
    _z = np.random.default_rng(5).standard_normal(len(_lam))                         # the same draw in all rows: only σ differs
    _fig, _axes = plt.subplots(3, 5, figsize=(20, 8), sharex=True, sharey="col")
    for _i in range(3):
        _final = _rule * _curves[_i] * _scat[_i]
        _axes[_i, 0].plot(_lam, _rule, "o", ms=4, color=MUTED)
        _axes[_i, 1].plot(_lam, _curves[_i], "-", lw=2, color=ORANGE)
        _axes[_i, 2].plot(_lam, _scat[_i], "o", ms=4, color=AQUA)
        _axes[_i, 2].text(0.03, 0.9, f"size {100 * (10 ** _dex[_i] - 1):.0f} %", transform=_axes[_i, 2].transAxes, fontsize=9)
        _axes[_i, 3].plot(_lam, _rule, "o", ms=3, color=PALE, label="plain rule")
        _axes[_i, 3].plot(_lam, _final, "o", ms=4, color=BLUE, label="final σ")
        _axes[_i, 4].errorbar(_lam, _clean + _final * _z, yerr=_final, fmt="o", ms=3.5, lw=1.2, color=BLUE, label="y ± σ (network input)")
        _axes[_i, 4].plot(_lam, _clean, color=INK, lw=1, zorder=5, label="without noise (hidden)")
        _axes[_i, 4].set_ylabel("depth (ppm)")
        for _j in (1, 2):
            _axes[_i, _j].axhline(1, color=MUTED, lw=0.8, ls=":")
            _axes[_i, _j].set_yscale("log"); _axes[_i, _j].set_yticks([0.5, 1, 2], ["×0.5", "×1", "×2"]); _axes[_i, _j].minorticks_off()
        _axes[_i, 3].set_yscale("log"); _axes[_i, 0].set_ylim(0, None); _axes[_i, 0].set_ylabel(f"spectrum {_i + 1}\nσ (ppm)"); _axes[_i, 3].set_ylabel("σ (ppm)")
    for _ax, _t in zip(_axes[0], (f"plain rule, L = {_L:.0f} ppm", "× curve (one per spectrum)", "× scatter (one factor per bin)", "= final σ", "the same planet with this σ")):
        _ax.set_title(_t, fontsize=11)
    for _ax in _axes[2]:
        _ax.set_xscale("log"); _ax.set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"]); _ax.minorticks_off(); _ax.set_xlabel("wavelength (µm)")
    _axes[0, 3].legend(fontsize=9); _axes[0, 4].legend(fontsize=9)
    _fig.tight_layout()
    mo.vstack([mo.md("### 2.5 Curve and scatter: what they do to σ"), mo.md(r"$$\sigma_i = L \sqrt{\frac{R_i}{100}} \times \text{curve}(\lambda_i) \times \text{scatter}_i$$"), mo.md("**Irregular = the regular $\\sigma$ × curve × scatter**; a regular spectrum stops after the first column. Three irregular examples:"), _fig, mo.md(r"""
    - Last column: **same planet and same random draw in all rows**, only $\sigma$ differs. Each point is off by the same number of $\sigma$ in every row.
    """)])


@app.cell
def _(mo):
    mo.md(r"""
    - **Curve:** one smooth random function of wavelength per spectrum. Its average over the spectrum is 1 (in $\ln \sigma$), so $L$ stays the overall level; at most ×10 up or down.
      *Why:* stars are fainter and detectors less sensitive at some wavelengths.
    - **Scatter:** one random factor per bin. Its typical size is drawn once per spectrum, 5–40 %. *Why:* published error bars differ between neighboring bins.
    - Slice 015 had a similar option (`noise = "broad"`), for the old made-up generator. WASP-39b was still out of range there: variation helps only if it covers the real shapes.
    """)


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
    mo.vstack([mo.md("### 2.6 Why not only the regular rule? Compared with WASP-39b (NIRSpec PRISM + MIRI LRS)"), _fig])


@app.cell
def _(mo, np, w39):
    _a, _b = (w39["level"][w39["inst"] == k] for k in (0, 1))
    mo.md(rf"""
    - Shown is $\sigma$ with the bin width taken out. If the rule held, it would be **one flat line**.
    - Real: {_a.min():.0f}–{_a.max():.0f} ppm in PRISM, {_b.min():.0f}–{_b.max():.0f} ppm in LRS, with a U-shape in PRISM, a steep rise in LRS and scatter from bin to bin (star brightness, throughput, detector, number of transits). Between the instruments there is hardly a jump.
    - A network trained on the rule only (a) never sees this, and is out of its range on real data: what happened with WASP-39b in slice 015.
    - **A smooth curve (b) follows the trend. Steps (c) hardly improve it** (typical distance in the panel titles), so they are left out. What is left is mostly the scatter from bin to bin.

    **Recipe** (curve and scatter are explained in 2.5):

    | | recipe | why |
    |---|---|---|
    | level $L$ | log-uniform **5–500 ppm** | test sets 10 / 30 / 100, WASP-39b ≈ {np.exp(w39['mean']):.0f} on average, margin on both sides |
    | half of the spectra: regular | rule only | the test sets and the retrievals use it |
    | other half: irregular | rule × smooth curve (at most ×10 up or down) × small scatter per bin (5–40 %, as in slice 015) | real error bars |

    - The numbers (500, one half, ×10, 5–40 %) are **choices, not tuned**. WASP-39b is one example, and the only one checked.
    - Cost: part of the training goes to noise the test sets do not have. A wide range does **not** bias the posterior, because $\sigma$ is always given.
    - Not included: noise correlated between bins, offsets between instruments, wrong error bars.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### 2.7 If there is time: measure the effect

    Two networks, equal except for the noise (only regular / half and half), compared on validation planets with

    1. regular noise → what do the irregular spectra **cost**?
    2. irregular noise → what do they **gain**?
    3. WASP-39b's real $\sigma$ on simulated planets → do they help on **real error bars**?
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. The input normalization

    ### 3.1 The plan

    Depths differ by orders of magnitude between planets, and the information is in small wiggles on top. So every spectrum is split into three parts:

    | part | how | where it goes |
    |---|---|---|
    | **level** $c$ | mean depth | one number, to the head |
    | **size** $A$ | how strong the wiggles are | one number, to the head |
    | **shape** $v \pm e$ | $v = (y - c) / A$, error bar $e = \sigma / A$ | per bin, to the Set Transformer |

    - Nothing is lost: $y = c + A v$ gives the spectrum back.
    - Every spectrum is treated alone, from its noisy data. Nothing is averaged over planets.
    """)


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
        _n = normalize(ariel_lo, ariel_hi, _y, _sig)
        _axes[0, _j].errorbar(ariel_lam, _y * 1e6, yerr=_sig * 1e6, fmt="o", ms=3.5, lw=1.2, color=ORANGE)
        _axes[1, _j].errorbar(ariel_lam, _n["v"], yerr=_n["e"], fmt="o", ms=3.5, lw=1.2, color=BLUE)
        _axes[1, _j].set_ylim(-4.5, 4.5); _axes[1, _j].axhline(0, color=GRID, zorder=0)
        _axes[0, _j].set_title(f"{'flat planet' if _j == 3 else 'planet ' + 'ABC'[_j]}: c = {_n['c'] * 1e6:,.0f} ppm, A = {_n['A'] * 1e6:,.0f} ppm", fontsize=11)
        _axes[1, _j].set_xscale("log"); _axes[1, _j].set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"]); _axes[1, _j].minorticks_off(); _axes[1, _j].set_xlabel("wavelength (µm)")
    _axes[0, 0].set_ylabel("before: depth y ± σ (ppm)"); _axes[1, 0].set_ylabel("after: shape v ± e")
    _fig.tight_layout()
    mo.vstack([mo.md("**Before and after**, four validation planets (Ariel bins, 30 ppm):"), _fig, mo.md(r"""
    - Top: every panel needs its own axis. Bottom: all on the same axis, the bands can be compared directly.
    - **Right: a flat planet.** Its noise is blown up to size 1 and looks like structure. The error bars grow with it ($e \approx 1$), and that tells the network "this is only noise". Without $\sigma$ as input this normalization would be dangerous.
    """)])


@app.cell
def _(mo):
    mo.md(r"""
    ### 3.2 Options

    | option | status |
    |---|---|
    | level and size taken out per spectrum, **works for any mean depth** | **used** (new in this slice) |
    | the version of slices 012–015, with $\ln c$ | replaced: fails when noise makes the mean depth $\le 0$ (3.7) |
    | dropping or redrawing such spectra | rejected: would bias the small planets |

    No other normalization is planned for later.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### Details of the normalization

    ### 3.3 The recipe

    Input: bin edges $\lambda_i^{\text{lo}}, \lambda_i^{\text{hi}}$, noisy depth $y_i$, error bar $\sigma_i$.

    | | step | formula |
    |---|---|---|
    | 1 | weight of a bin = its width in $\ln \lambda$ | $b_i = \ln(\lambda_i^{\text{hi}} / \lambda_i^{\text{lo}})$, then divided by the sum, so $\sum_i b_i = 1$ |
    | 2 | **level** = weighted mean depth | $c = \sum_i b_i y_i$ |
    | 3 | **size** = weighted spread around it | $A = \sqrt{\sum_i b_i (y_i - c)^2 + (0.001\, c)^2 + (0.1\,\text{ppm})^2}$ |
    | 4 | **shape**, per bin | $v_i = (y_i - c) / A$ |
    | 5 | **error bar**, per bin, same units | $e_i = \sigma_i / A$ |
    | 6 | level and size, once per spectrum | $\operatorname{asinh}(c / 20\,\text{ppm})$ and $\ln A$, each shifted and scaled by fixed constants (3.6) |

    - $A$ contains wiggles *and* noise, because it comes from the noisy spectrum.
    - Because of the weights, $c$ hardly depends on how finely a range is binned. $A$ does: finer bins are noisier.
    - The two small terms in $A$ only avoid dividing by zero (one bin, perfectly flat).
    - $\operatorname{asinh}(c / 20\,\text{ppm}) \approx \ln(c / 10\,\text{ppm})$ for deep spectra, but also exists for $c \le 0$ (3.7).
    """)


@app.cell
def _(
    BLUE,
    INK,
    MUTED,
    ORANGE,
    ariel_lam,
    draw_arrow,
    draw_box,
    ex,
    ex_sigma,
    ex_y,
    mo,
    np,
    plt,
):
    _fig = plt.figure(figsize=(17, 10.4))
    _bg = _fig.add_axes([0, 0, 1, 1]); _bg.set_xlim(0, 170); _bg.set_ylim(0, 104); _bg.axis("off")
    _k = int(np.argmax(ex["v"]))                                                         # the bin followed through the figure

    # top: the same spectrum before and after, then as tokens
    _a1, _a2 = _fig.add_axes([0.05, 0.64, 0.25, 0.27]), _fig.add_axes([0.365, 0.64, 0.25, 0.27])
    _c, _A = ex["c"] * 1e6, ex["A"] * 1e6
    for _ax, _y, _s, _m, _h, _col in ((_a1, ex_y * 1e6, ex_sigma * 1e6, _c, _A, ORANGE), (_a2, ex["v"], ex["e"], 0, 1, BLUE)):
        _ax.axhspan(_m - _h, _m + _h, color="#f1f1f1"); _ax.axhline(_m, color=INK, lw=1.2, ls="--")
        _ax.errorbar(ariel_lam, _y, yerr=_s, fmt="o", ms=3.5, lw=1.2, color=_col)
        _ax.plot(ariel_lam[_k], _y[_k], "o", ms=13, mfc="none", mec=INK, mew=1.5)
        _ax.set_xscale("log"); _ax.set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"]); _ax.minorticks_off(); _ax.set_xlabel("wavelength (µm)")
        _ax.set_ylim(_m - 1.9 * _h, _m + 2.9 * _h)
    _a1.set_ylabel("depth y ± σ (ppm)"); _a2.set_ylabel("shape v ± e")
    _a1.text(0.52, _c + 0.08 * _A, f"level c = {_c:,.0f} ppm", fontsize=10); _a1.text(0.52, _c + 1.08 * _A, f"c ± A, size A = {_A:.0f} ppm", fontsize=10, color=MUTED)
    _a2.text(0.52, 0.08, "0", fontsize=10); _a2.text(0.52, 1.08, "± 1", fontsize=10, color=MUTED)
    _order = [0, 1, 2, 3, 24, 25] + list(range(4, 24))
    _tok = ex["tokens"][:, _order].T
    _map = plt.matplotlib.colors.LinearSegmentedColormap.from_list("bo", [BLUE, "#ffffff", ORANGE])
    _a3, _a4 = _fig.add_axes([0.735, 0.755, 0.24, 0.155]), _fig.add_axes([0.735, 0.64, 0.24, 0.105])
    for _ax, _rows, _lab in ((_a3, _tok[:6], ["position", "width", "shape v", "error bar", "precision w", "w · v"]), (_a4, _tok[6:], None)):
        _ax.imshow(_rows, aspect="auto", cmap=_map, vmin=-2, vmax=2, interpolation="nearest")
        _ax.add_patch(plt.Rectangle((_k - 0.5, -0.5), 1, len(_rows), fc="none", ec=INK, lw=1.8, clip_on=False))
        _ax.spines[:].set_visible(False); _ax.set_xticks([]); _ax.tick_params(length=0)
        _ax.set_yticks(range(6) if _lab else [9.5], _lab or ["sine, cosine\nof the position"])
    _a4.set_xlabel("the 52 bins (blue −2, white 0, orange +2)")
    for _x, _t in ((8.5, "1. Measure level and size"), (62, "2. Take them out"), (117, "3. One token (column) = 26 numbers per bin")):
        _bg.text(_x, 98, _t, fontsize=13, weight="bold")

    # middle: the equations
    for _x, _w, _col, _lines in (
        (4, 48, "#fdebe0", [r"$b_i = \ln(\lambda_i^\mathrm{hi} / \lambda_i^\mathrm{lo})$, scaled so that $\sum_i b_i = 1$", r"$c = \sum_i b_i\, y_i$",
                            r"$A = \sqrt{\sum_i b_i (y_i - c)^2 + (0.001\,c)^2 + (0.1\,\mathrm{ppm})^2}$"]),
        (62, 43, "#e3effc", [r"$v_i = (y_i - c)\, /\, A$", r"$e_i = \sigma_i\, /\, A$", "same factor for wiggles and error bars"]),
        (113, 54, "#e3effc", [r"position $2u - 1$,  $u = \ln(\lambda / 0.2) / \ln(29.01 / 0.2)$", r"width $(\ln(\Delta\lambda / \lambda) + 3) / 2$,   error bar $\ln(e / 0.2855)$",
                              r"$w = (0.2855 / e)^2$, at most 100,   sin, cos of $2\pi\, 2^k u$, $k = 0 \ldots 9$"])):
        draw_box(_bg, _x, 42, _w, 15, "", _col)
        for _j, _l in enumerate(_lines):
            _bg.text(_x + _w / 2, 53.6 - 4.2 * _j, _l, ha="center", va="center", fontsize=11.5)
    draw_arrow(_bg, (53, 49.5), (61, 49.5), lw=2); draw_arrow(_bg, (106, 49.5), (112, 49.5), lw=2)

    # bottom: the network
    draw_box(_bg, 4, 9, 48, 17, "", "#fdebe0")
    _bg.text(28, 22.8, "2 numbers per spectrum, scaled (3.6)", ha="center", va="center", fontsize=11.5, weight="bold")
    _bg.text(28, 17.8, r"level $\mathrm{asinh}(c\, /\, 20\,\mathrm{ppm})$", ha="center", va="center", fontsize=11.5)
    _bg.text(28, 13.2, r"size $\ln A$", ha="center", va="center", fontsize=11.5)
    draw_box(_bg, 66, 18, 35, 14, "Set Transformer\ncompares the bins with each other,\nany number of bins → fixed-length summary", "#dcebfb", 10.5)
    draw_box(_bg, 113, 9, 24, 17, "Head\nputs summary, level\nand size together", "#dcebfb", 10.5)
    draw_box(_bg, 147, 9, 20, 17, "Posterior\nT and nine gases", "#f3f3f3", 10.5)
    _bg.plot([140, 140, 83.5], [41.4, 37, 37], color=BLUE, lw=2); draw_arrow(_bg, (83.5, 37.2), (83.5, 32.6), color=BLUE, lw=2)
    _bg.text(112, 38, "52 tokens: the shape", ha="center", fontsize=11, color=BLUE)
    draw_arrow(_bg, (28, 41.4), (28, 26.6), color=ORANGE, lw=2); _bg.text(29.5, 33, "c and A", fontsize=11, color=ORANGE)
    draw_arrow(_bg, (53, 12.5), (112.4, 12.5), color=ORANGE, lw=2); _bg.text(83.5, 9, "directly to the head", ha="center", fontsize=11, color=ORANGE)
    draw_arrow(_bg, (101.6, 22), (112.4, 22), color=BLUE, lw=2); draw_arrow(_bg, (137.6, 17.5), (146.4, 17.5), lw=2)
    mo.vstack([mo.md("**The recipe in one picture** (the planet of 2.3, Ariel bins, 30 ppm; the circled bin is the outlined column on the right)"), _fig])


@app.cell
def _(ariel_clean, ariel_hi, ariel_lo, ex, ex_sigma, ex_y, mo, normalize, np):
    _b = np.log(ariel_hi / ariel_lo); _b = _b / _b.sum()
    _level = ariel_clean @ _b
    _size = np.sqrt((ariel_clean - _level[:, None]) ** 2 @ _b)
    _q = lambda v: "{:,.0f}–{:,.0f} ppm".format(*np.percentile(v * 1e6, [1, 99]))
    _other = normalize(ariel_lo, ariel_hi, 2 * ex_y + 0.005, 2 * ex_sigma)               # twice the wiggles, shifted by 5,000 ppm
    assert np.allclose(_other["v"], ex["v"], atol=0.05) and np.allclose(_other["e"], ex["e"], atol=0.05)
    mo.md(rf"""
    **Why this is a good normalization**

    - **Intuition:** like automatic brightness and contrast for a photo. Level = brightness, size = contrast, shape = the picture. The network sees every picture well exposed, and the two settings are handed to the head.
    - **Small signals become visible.** Mean depths span {_q(_level)} (98 % of the validation planets), but the median size of the wiggles is only {np.median(_size) * 1e6:,.0f} ppm (without noise). Without normalization the network would mostly see how deep the transit is.
    - **A pattern is learned only once.** Stretch and shift a spectrum, $y \to k y + d$ and $\sigma \to k \sigma$: $v$ and $e$ stay (almost) the same. A CO₂ band looks alike for a small and a large planet.
    - **Nothing is thrown away.** The size of the wiggles grows with the scale height, so with $T$: the head needs it, and gets it as $\ln A$.
    - **The noise stays honest.** $\sigma$ is divided by the same $A$, so $v_i / e_i = (y_i - c) / \sigma_i$: how significant a wiggle is does not change.
    - **Same for real data.** Each spectrum is normalized from itself alone. Only the constants in 3.6 come from the simulated spectra.
    - **The price:** for a noisy or flat spectrum $A$ measures mostly noise, and $v$ looks like structure. Only $e \approx 1$ tells the network (3.1), so $\sigma$ must always be an input.
    """)


@app.cell
def _(inspect, mo, normalize, textwrap):
    mo.md("**The same as code.** Checked in this notebook: the 26 numbers per bin and the two per spectrum equal what the network of step 1 gets."
          "\n\n```python\n" + textwrap.dedent(inspect.getsource(normalize)).strip() + "\n```")


@app.cell
def _(
    BLUE,
    GRID,
    INK,
    MUTED,
    ORANGE,
    PALE,
    ariel_hi,
    ariel_lam,
    ariel_lo,
    ex,
    ex_sigma,
    ex_y,
    mo,
    np,
    plt,
):
    _ppm = 1e6
    _c, _A = ex["c"] * _ppm, ex["A"] * _ppm
    _fig, _axes = plt.subplots(1, 4, figsize=(18, 3.7))
    _axes[0].bar(ariel_lam, 100 * ex["b"], width=ariel_hi - ariel_lo, color=PALE, edgecolor=MUTED, lw=0.5)
    _axes[0].set_title("step 1: weight b of each bin", fontsize=11); _axes[0].set_ylabel("share of the total (%)")
    _axes[1].axhspan(_c - _A, _c + _A, color="#fbd5bf", alpha=0.6, label=f"c ± A,  A = {_A:.0f} ppm")
    _axes[1].axhline(_c, color=INK, lw=1.2, ls="--", label=f"c = {_c:,.0f} ppm")
    _axes[1].errorbar(ariel_lam, ex_y * _ppm, yerr=ex_sigma * _ppm, fmt="o", ms=3.5, lw=1.2, color=ORANGE)
    _axes[1].set_title("steps 2–3: level c and size A", fontsize=11); _axes[1].set_ylabel("depth y ± σ (ppm)")
    _axes[2].axhspan(-1, 1, color="#fbd5bf", alpha=0.6); _axes[2].axhline(0, color=INK, lw=1.2, ls="--")
    _axes[2].errorbar(ariel_lam, ex["v"], yerr=ex["e"], fmt="o", ms=3.5, lw=1.2, color=BLUE)
    _axes[2].set_title("steps 4–5: shape v ± e", fontsize=11); _axes[2].set_ylabel("in units of A")
    _axes[3].plot(ariel_lam, ex["tokens"][:, 3], "o", ms=4, color=BLUE); _axes[3].axhline(0, color=GRID, zorder=0)
    _axes[3].set_title("error bar as the network gets it", fontsize=11); _axes[3].set_ylabel("ln(e / 0.2855)")
    for _ax in _axes:
        _ax.set_xscale("log"); _ax.set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"]); _ax.minorticks_off(); _ax.set_xlabel("wavelength (µm)")
    _axes[1].set_ylim(None, _axes[1].get_ylim()[1] + 0.35 * np.ptp(_axes[1].get_ylim())); _axes[1].legend(fontsize=9, loc="upper left")
    _fig.tight_layout()
    _i = int(np.argmax(ex["v"]))
    _y, _s, _v, _e = ex_y[_i] * _ppm, ex_sigma[_i] * _ppm, ex["v"][_i], ex["e"][_i]
    _tex = lambda q: f"{q:,.0f}".replace(",", "{,}")                                     # no space after the comma in LaTeX
    _tok = ex["tokens"]
    _rows = "\n".join(f"| {ariel_lo[i]:.3f}–{ariel_hi[i]:.3f} | {ex_y[i] * _ppm:,.0f} | {ex_sigma[i] * _ppm:.1f} | {_tok[i, 0]:.2f} | {_tok[i, 1]:.2f} | **{_tok[i, 2]:.2f}** | **{_tok[i, 3]:.2f}** | {_tok[i, -2]:.2f} | {_tok[i, -1]:.2f} |" for i in (0, 1, 10, 20, 35, 51))
    mo.vstack([mo.md("### 3.4 One spectrum, step by step (the planet of 2.3, Ariel bins, 30 ppm)"), _fig, mo.md(rf"""
    - **With numbers**, for the highest bin ({ariel_lam[_i]:.2f} µm): $y = {_tex(_y)}$ ppm, $\sigma = {_s:.1f}$ ppm
        - $v = (y - c) / A = ({_tex(_y)} - {_tex(_c)}) / {_A:.0f} = {_v:.2f}$
        - $e = \sigma / A = {_s:.1f} / {_A:.0f} = {_e:.2f}$
    - Second and third panel: the same picture, **only the axis changed**.
    - Once per spectrum: $\operatorname{{asinh}}(c / 20\,\text{{ppm}}) = {ex['level']:.2f}$, $\ln A = {ex['size']:.2f}$ ($A$ as a fraction, not in ppm).

    **What the network gets per bin** (six of the 52 bins; from "position" on):

    | bin (µm) | $y$ (ppm) | $\sigma$ (ppm) | position | width | shape $v$ | error bar | precision $w$ | $w v$ |
    |---|---|---|---|---|---|---|---|---|
    {_rows}

    - One **token** per bin = 26 numbers: these 6 + 20 sine / cosine values of the position (to tell close wavelengths apart).
    - Position: $\ln \lambda$, scaled from $-1$ (0.2 µm) to $1$ (29 µm). Width: $(\ln(\Delta\lambda / \lambda) + 3) / 2$, with $\Delta\lambda$ = bin width. Error bar: $\ln(e / 0.2855)$. Precision: $w = (0.2855 / e)^2$, softly limited to 100. 0.2855 is a fixed constant (3.6).
    """)])


@app.cell
def _(bin_all, edges, loader, normalize, np, shape, testsets):
    _rng = np.random.default_rng(5)
    _n = 3000
    _keep = {k: [] for k in ("y", "v", "lne", "level", "size")}
    for _i, (_a, _b) in enumerate(testsets.random_layouts(_n, seed=77019)):
        _ia, _ib = loader.snap(edges, _a, _b)
        _lo, _hi = edges[_ia], edges[_ib]
        _sg = testsets.sigma(_lo, _hi, 10 ** _rng.uniform(np.log10(5), np.log10(500)))
        if _rng.random() < 0.5:                                                          # the decided noise: half of the spectra with curve and scatter
            _size = 10 ** _rng.uniform(np.log10(0.02), np.log10(0.15))
            _sg = _sg * np.exp(shape(_rng, (_lo + _hi) / 2, np.log(_hi / _lo), False)) * 10 ** (_size * _rng.standard_normal(len(_lo)))
        _y = bin_all([_i], _ia, _ib)[0] + _sg * _rng.standard_normal(len(_lo))
        _r = normalize(_lo, _hi, _y, _sg)
        _keep["y"].append(_y * 1e6); _keep["v"].append(_r["v"]); _keep["lne"].append(_r["tokens"][:, 3])
        _keep["level"].append([_r["level"]]); _keep["size"].append([_r["size"]])
    stats = {k: np.concatenate(v) for k, v in _keep.items()}
    assert all(np.isfinite(v).all() for v in stats.values())
    return (stats,)


@app.cell
def _(BLUE, ORANGE, constants, mo, np, plt, stats):
    _scaled = {k: (stats[k] - constants[f"{c}_centre"]) / constants[f"{c}_scale"] for k, c in (("level", "asinhc"), ("size", "loga"))}
    _fig, _axes = plt.subplots(1, 5, figsize=(18, 3.1))
    _axes[0].hist(np.log10(stats["y"][stats["y"] > 0]), 60, color=ORANGE); _axes[0].set_xlabel("before: log10 depth (ppm)")
    _axes[1].hist(stats["v"], np.linspace(-4, 4, 60), color=BLUE); _axes[1].set_xlabel("per bin: shape v")
    _axes[2].hist(stats["lne"], 60, color=BLUE); _axes[2].set_xlabel("per bin: ln(e / 0.2855)")
    for _ax, _k, _lab in ((_axes[3], "level", "level, scaled"), (_axes[4], "size", "size, scaled")):
        _ax.hist(_scaled[_k], np.linspace(-4.5, 4.5, 60), color=BLUE); _ax.set_xlabel(f"per spectrum: {_lab}")
    for _ax in _axes:
        _ax.set_yticks([])
    _fig.tight_layout()
    mo.vstack([mo.md("### 3.5 Does it work? 3,000 validation planets, random bins, the decided noise"), _fig, mo.md(rf"""
    - Goal: inputs near 0 with a spread near 1. Shape $v$: mean {stats['v'].mean():.2f}, spread {stats['v'].std():.2f}. $\ln(e / 0.2855)$: mean {stats['lne'].mean():.2f}, spread {stats['lne'].std():.2f}.
    - Level and size, scaled with the constants of 3.6: mean {_scaled['level'].mean():.2f} and {_scaled['size'].mean():.2f}, spread {_scaled['level'].std():.2f} and {_scaled['size'].std():.2f}.
    - All values are finite.

    ### 3.6 The fixed constants

    | | shift (mean) | scale (spread) |
    |---|---|---|
    | level | {constants['asinhc_centre']} | {constants['asinhc_scale']} |
    | size | {constants['loga_centre']} | {constants['loga_scale']} |

    - Level: $\operatorname{{asinh}}(c / 20\,\text{{ppm}})$. Size: $\ln A$.
    - Scaled value = (value − shift) / scale. The same constants for every spectrum, saved with the network.
    - **Measured in step 1** on 100,000 noisy spectra of 10,000 *training* planets. The 3,000 spectra above are other planets (validation), so 3.5 is a real check.
    - Error bars: 0.2855, from the same spectra, so that the median precision $w$ is 0.2. Slice 012 used 0.165, measured on its own spectra.
    - **Outputs** are scaled too: $z = (\theta - \theta_{{\text{{mid}}}}) / (\Delta\theta / \sqrt{{12}})$, with the middle $\theta_{{\text{{mid}}}}$ and the range $\Delta\theta$ of the prior, so the prior has mean 0 and spread 1. $T$: 300–3,000 K, $\log X$: $-9$ to $-3$.
    """)])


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
    mo,
    normalize,
    np,
    plt,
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
    _r = normalize(ariel_lo, ariel_hi, _y, _sg)
    _v, _e, _c, _a = _r["v"], _r["e"], _r["c"], _r["A"]
    assert _c < 0 and np.isfinite(_r["tokens"]).all() and np.allclose(_c + _a * _v, _y, atol=1e-12)
    _fig, _axes = plt.subplots(1, 3, figsize=(17, 3.8))
    _axes[0].errorbar(ariel_lam, _y * 1e6, yerr=_sg * 1e6, fmt="o", ms=3.5, lw=1.2, color=ORANGE)
    _axes[0].axhline(0, color=GRID, zorder=0); _axes[0].axhline(_c * 1e6, color=INK, lw=1, ls="--")
    _axes[0].set_title(f"noisy spectrum: true mean {(_w @ ariel_clean[_p]) / _w.sum() * 1e6:.0f} ppm, measured c = {_c * 1e6:.0f} ppm", fontsize=11); _axes[0].set_ylabel("depth y ± σ (ppm)")
    _axes[1].errorbar(ariel_lam, _v, yerr=_e, fmt="o", ms=3.5, lw=1.2, color=BLUE)
    _axes[1].axhline(0, color=GRID, zorder=0); _axes[1].set_title("new normalization: finite, same shape", fontsize=11); _axes[1].set_ylabel("shape v ± e")
    for _ax in _axes[:2]:
        _ax.set_xscale("log"); _ax.set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"]); _ax.minorticks_off(); _ax.set_xlabel("wavelength (µm)")
    _x = np.linspace(-150, 300, 2000)
    _axes[2].plot(_x, np.arcsinh(_x / 20), color=BLUE, lw=2.5, label="new: asinh(c / 20 ppm)")
    _axes[2].plot(_x[_x > 0.3], np.log(_x[_x > 0.3] / 10), color=ORANGE, lw=2, ls="--", label="old: ln(c / 10 ppm)")
    _axes[2].axvline(0, color=GRID, zorder=0); _axes[2].set_xlabel("measured mean depth c (ppm)"); _axes[2].set_title("the level, as the head gets it (before scaling)", fontsize=11); _axes[2].legend(fontsize=9)
    _fig.tight_layout()
    mo.vstack([mo.md("### 3.7 What changed against slices 012–015, and why (decided by Marco, 2026-12-23)"), _fig])


@app.cell
def _(mo):
    mo.md(r"""
    - **Problem:** for a very shallow planet with large noise the measured mean depth can be $\le 0$. Then $\ln c$ does not exist, and **one such spectrum makes the gradient of its whole batch NaN**.
    - Rare per spectrum, common per batch: **128 ± 13 per million spectra** with the decided noise = **6 % of the batches** of 512.
    - Drawing again or dropping them would bias the small planets: 91 % of the cases come from the 1.6 % of the spectra with $c < 100$ ppm.

    | | old (012–015) | new |
    |---|---|---|
    | size of the wiggles | $c\, s$, with $s$ = spread of $y / c - 1$ | $A$ (3.3, step 3) |
    | shape | $(y / c - 1) / s$ | $(y - c) / A$ |
    | error bar | $\sigma / (c\, s)$ | $\sigma / A$ |
    | level, to the head | $\ln c$ | $\operatorname{asinh}(c / 20\,\text{ppm})$, exists for every mean depth |
    | size, to the head | $\ln s$ | $\ln A$ |

    - For normal spectra $c\, s = A$, so the shape and the error bars stay the same (difference < 0.001 at 100 ppm). Only the two numbers per spectrum change.
    - Nothing is lost: $y = c + A v$, with the sign of $c$.
    - Old models keep the old formula.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. What the independent review changed (2026-12-23)

    Seven concerns, all tested on the CPU, all confirmed (the last one only for ensembles). **All fixed in the code of step 1.** Details: `docs/slices/019-nine-gas-training.md`, "Independent review".

    | concern | found | now required |
    |---|---|---|
    | padded bins | zeros in padded bins → NaN; for Deep Sets and GRU **only in the gradient** | the model replaces padded values by safe ones first |
    | mean depth $\le 0$ | 6 % of the batches | the normalization of section 3 |
    | "skipped" updates | the weights still move by 67–90 % of a normal step | a rejected update changes nothing; stop if > 0.1 % are rejected |
    | checkpoints | another model configuration loads without a warning; the normalization constants are not saved | everything saved at the start and compared at every resume |
    | claims about the head | too strong | corrected (Appendix) |
    | set D used for planning | yes, for the choice of the head | development and final evaluation separated (1.4) |
    | score of an ensemble | a matched Gaussian instead of the real mixture: ≤ 0.06 nats on average, **up to 38 for single spectra** | the real density everywhere |
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## Appendix: the head

    **This slice uses one Gaussian.** The head described in A.2–A.3 is *not* used now; Marco decides after the Gaussian results.

    - The head turns the summary of the spectrum into a probability density $q(T, \log X_1, \dots, \log X_9)$.
    - **Why the Gaussian first:** known code, while spectra, noise, wavelength range and number of bins are all new. If something fails, it is not the head. It is also the baseline a later head has to beat.
    - **Reasons to switch later:** undetected gases badly calibrated, or upper limits needed for the paper.

    ### A.1 What one Gaussian cannot do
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
    return drawn, gauss_cov, gauss_draws, gauss_mean, high, low, target, truth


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
        _ax.hist(low[_i] + _w * drawn[:, _i], _bins, density=True, histtype="step", color=BLUE, lw=2, label="possible later head")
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
    - The later head was fitted to this planet's retrieval samples. So this shows **which shapes it can make**, not how well a network will learn them.
    """)


@app.cell
def _(BLUE, MUTED, ORANGE, draw_arrow, draw_box, mo, np, plt):
    _fig, _ax = plt.subplots(figsize=(15, 6.6))
    _ax.set_xlim(0, 150); _ax.set_ylim(0, 66); _ax.axis("off")

    draw_box(_ax, 1, 53, 31, 9, "spectrum: any number of bins\n(edges, depth y, σ)", "#f3f3f3")
    draw_box(_ax, 41, 53, 31, 9, "encoder\n(Set Transformer, unchanged)", "#f3f3f3")
    draw_box(_ax, 81, 53, 31, 9, "summary of the spectrum\n(a fixed list of numbers)", "#dcebfb")
    draw_arrow(_ax, (33, 57.5), (40, 57.5)); draw_arrow(_ax, (73, 57.5), (80, 57.5))
    _xs = [4, 42, 80, 122]
    _names = ["T", "H2O", "CO2", "CS2"]
    _given = ["", "T", "T, H2O", "all nine before"]
    _g = np.linspace(0, 1, 200)
    _shapes = [np.exp(-0.5 * ((_g - 0.7) / 0.09) ** 2), np.exp(-0.5 * ((_g - 0.85) / 0.06) ** 2), 1 / (1 + np.exp((_g - 0.55) / 0.05)), np.ones_like(_g)]
    _draw = [0.74, 0.83, 0.3, 0.6]
    for _j, _x in enumerate(_xs):
        draw_box(_ax, _x, 34, 24, 7, f"small network {_j + 1 if _j < 3 else 10}", "#dcebfb")
        draw_arrow(_ax, (96.5, 52), (_x + 12, 42.2), color=BLUE)
        _ax.text(_x + 11, 29.8, "16 numbers", ha="right", fontsize=9, color=MUTED)
        draw_arrow(_ax, (_x + 12, 33.2), (_x + 12, 26.8))
        _ax.plot(_x + 2 + 20 * _g, 13 + 11 * _shapes[_j], color=BLUE, lw=2); _ax.plot([_x + 2, _x + 22], [13, 13], color=MUTED, lw=1)
        _ax.plot([_x + 2 + 20 * _draw[_j]] * 2, [13, 13 + 11 * np.interp(_draw[_j], _g, _shapes[_j])], color=ORANGE, lw=2)
        _ax.plot(_x + 2 + 20 * _draw[_j], 13, "o", color=ORANGE, ms=8, zorder=5)
        _ax.text(_x + 12, 7.5, f"q({_names[_j]}" + (f" | {_given[_j]})" if _given[_j] else ")"), ha="center", fontsize=11)
        if _j < 2:
            draw_arrow(_ax, (_x + 3 + 20 * _draw[_j], 13.5), (_xs[_j + 1] - 0.5, 36.5), color=ORANGE, rad=0.12, lw=2)
    _ax.text(113, 37.5, "…", fontsize=22, ha="center", va="center"); _ax.text(113, 18, "…", fontsize=22, ha="center", va="center")
    draw_arrow(_ax, (87.5, 13.5), (109, 35), color=ORANGE, rad=0.12, lw=2)
    _ax.text(75, 1.5, "Blue: every small network gets the summary.   Orange: the value drawn (in training: the true value) is passed on to all later networks.", ha="center", fontsize=10.5)
    mo.vstack([mo.md(r"""
    ### A.2 The possible later head: one parameter after the other

    $$q(T, \mathrm{H_2O}, \mathrm{CO_2}, \dots) = q_1(T) \; q_2(\mathrm{H_2O} \mid T) \; q_3(\mathrm{CO_2} \mid T, \mathrm{H_2O}) \cdots q_{10}(\mathrm{CS_2} \mid \text{all before})$$
    """), _fig, mo.md("""
    - **Each 1-d density** = a uniform part + 5 Gaussians cut at the prior limits (16 numbers). This makes peaks, upper limits and flat posteriors, and never leaves the prior.
    - **Correlations** come from the chain: another T gives another density for H2O.
    - 160 numbers per spectrum instead of 65. The result is a list of samples, like from a retrieval.
    - The sketch is drawn by hand. Each value goes to **all** later networks, not only to the next one.
    - Known idea: almost RNADE (Uria et al. 2013, [arXiv:1306.0186](https://arxiv.org/abs/1306.0186)). The cut at the prior is our addition.
    """)])


@app.cell
def _(AQUA, BLUE, HEAD, MUTED, ORANGE, json, mo, np, plt):
    result = json.loads((HEAD / "ar_result.json").read_text())
    _sets = {"D_ariel": "Ariel", "D_nirspec_prism": "NIRSpec PRISM", "D_soss_g395h_lrs": "SOSS + G395H + LRS"}
    _kinds = {"mix3": ("three 10-d Gaussians", ORANGE, "s"), "marginals": ("1-d blocks, no chain", AQUA, "D"), "autoregressive": ("1-d blocks + chain (the later head)", BLUE, "o")}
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
    mo.vstack([mo.md("### A.3 How much could it gain?"), _fig])
    return (result,)


@app.cell
def _(mo, np, result):
    _mean = [np.mean(_v["autoregressive"]) for _v in result.values()]
    mo.md(rf"""
    - Mean gain **{min(_mean):.2f}–{max(_mean):.2f} nats** per spectrum over one Gaussian (three instruments, 100 planets each). +1 nat = the posterior samples are typically $e \approx 2.7$ times more probable.
    - Most of it comes from the prior limits and flat shapes. The chain helps only for planets with visible features.
    - **Estimates for shapes fitted to retrieval samples, no trained network**, on test planets (development data). Whether a network gets this gain, only training shows.
    """)


if __name__ == "__main__":
    app.run()
