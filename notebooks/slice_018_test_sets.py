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
    sys.path.insert(0, str(ROOT))
    from source_jax.platon_sim import testsets

    BLUE, ORANGE, AQUA, PALE = "#257de0", "#f47230", "#00b894", "#9dc8f7"
    INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "legend.frameon": False})
    RUN = ROOT / "runs/2026_12_22_nine_gas_test_sets"
    return BLUE, MUTED, ORANGE, PALE, ROOT, RUN, json, mo, np, plt, testsets


@app.cell
def _(RUN, json, np):
    def load(name, keys):
        """meta and only the arrays ``keys`` of a set (the files hold all levels)."""
        path = RUN / "out" / name
        with np.load(path / "data.npz") as z:
            d = {k: z[k] for k in keys}
        return d, json.loads((path / "meta.json").read_text())

    names = sorted(p.name for p in (RUN / "out").iterdir() if (p / "meta.json").exists())
    info = {}
    for _name in names:
        _d, _m = load(_name, ("n", "lo", "hi"))
        info[_name] = dict(meta=_m, n=_d["n"], R=(_d["lo"] + _d["hi"]) / 2 / (_d["hi"] - _d["lo"]),
                           size=(RUN / "out" / _name / "data.npz").stat().st_size / 1e9)
    return info, load


@app.cell
def _(info, mo):
    _m = info["A_random_snapped"]["meta"]
    _gb = sum(v["size"] for v in info.values())
    _nd = sum(k.startswith("D_") for k in info)
    mo.md(f"""
    # Slice 018, step 8: the fixed test sets A–D

    - **{len(info) - _nd} sets A–C, all on the same {_m['n_spectra']:,} test planets** (`{_m['source']}`, seed 2, never used for training or model selection): differences between sets come from the bins alone.
    - **{_nd} sets D** for the PLATON retrievals: planets 0–99 of these, on the bins, σ and noise of four A–C sets, but computed at **full resolution** (section 5).
    - Every set at **three noise levels, 10 / 30 / 100 ppm**; noise drawn once and stored, the noise-free values too. {_gb:.1f} GB in `runs/2026_12_22_nine_gas_test_sets/out/`.
    - Made by `runs/2026_12_22_nine_gas_test_sets/make.py` (CPU, minutes); recipe in `source_jax/platon_sim/testsets.py`; read with `testsets.read(path, level=30)`.
    - Sections: 1. the sets · 2. every choice · 3. the noise (test sets and training) · 4. examples · 5. set D: full resolution · 6. checks · 7. the retrievals on set D.
    """)


@app.cell
def _(info, mo, np):
    _what = {"A": "training layouts, edges moved to the stored grid (as in training)", "B": "the same layouts with exact edges",
             "C": "one instrument (or a combination), R ≤ 300", "D": "retrieval planets 0–99, full resolution"}
    def _row(name, v):
        m, n, R = v["meta"], v["n"], v["R"]
        ins = (" + ".join(m.get("instruments", [])) or "random") + (f" (as {m['source_set']})" if m["kind"] == "D" else "")
        return (f"| {name} | {_what[m['kind']]} | {ins} | {int(np.median(n)):,} ({n.min():,}–{n.max():,}) | {np.median(R):.0f} ({R.min():.1f}–{R.max():.0f}) | {v['size']:.2f} |")
    mo.md("## 1. The sets\n\n| set | tests | bins from | bins per spectrum, median (range) | R of the bins, median (range) | GB |\n|---|---|---|---|---|---|\n"
          + "\n".join(_row(k, v) for k, v in info.items())
          + "\n\n- R of a bin = center / width. A and B have the same number of bins per spectrum (moving the edges never drops a bin).")


@app.cell
def _(BLUE, info, np, plt):
    _n, _R = info["A_random_snapped"]["n"], info["A_random_snapped"]["R"]
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 3.2))
    _axes[0].hist(_n, bins=np.geomspace(1, _n.max() + 1, 40), color=BLUE, alpha=0.8)
    _axes[0].set_xscale("log"); _axes[0].set_xlabel("bins per spectrum (set A)"); _axes[0].set_yticks([])
    _axes[1].hist(_R, bins=np.geomspace(_R.min(), _R.max(), 40), color=BLUE, alpha=0.8)
    _axes[1].set_xscale("log"); _axes[1].set_xlabel("R of the bins (set A, all bins)"); _axes[1].set_yticks([])
    _fig.tight_layout()
    _fig


@app.cell
def _(info, mo, testsets):
    _a, _c = info["A_random_snapped"]["meta"], info["C_ariel"]["meta"]
    _d = _a["mixed_layout_defaults"]
    _ins = [k for k in info if k.startswith("C_")]
    _rows = [
        ("**Planets**", "", "", ""),
        ("Source", f"`{_a['source']}`: {_a['n_spectra']:,} planets of the database's test seed (2), all of them in every set", "Marco 2026-12-22", "explicit"),
        ("Planet order", "row i of every set = planet i of the test set (`index`)", "us", "implicit"),
        ("Not used", "`out/val` (seed 1) stays for model selection; `out/train` never", "CLAUDE.md rule", "explicit"),
        ("**A and B: random layouts**", "", "", ""),
        ("Recipe", f"`mixed_layout` with the training defaults: R {_d['r_range'][0]:g}–{_d['r_range'][1]:g}, {_d['lam_range'][0]:g}–{_d['lam_range'][1]:g} µm, "
                   f"{100 * _d['p_instrument']:.0f} % real instruments (R capped at one of 12 values from {_d['r_instrument']:g} to {_d['r_range'][1]:g}), "
                   f"{100 * _d['p_full']:.0f} % full range, pieces ≥ ×{_d['min_ratio']:g} in wavelength", "Marco 2026-12-21 (Claude's numbers, not tuned)", "explicit"),
        ("One layout per planet", f"generator (seed {_a['layout_seed']}, planet index): a subset of planets keeps its layouts", "us", "implicit"),
        ("A: edges", "moved to the nearest stored edge (`loader.snap`), bins keep ≥ 1 stored cell: exactly what training sees", "Marco 2026-12-21", "explicit"),
        ("B: edges", "the same layouts unmoved; `store.rebin` splits stored cells by the fraction inside the bin (cell assumed flat)", "Marco 2026-12-22", "explicit"),
        ("Edges given to the network", "A: the moved edges; B: the exact edges", "us", "explicit"),
        ("Narrow bins", f"{100 * (info['A_random_snapped']['R'] > 300).mean():.0f} % of the bins of A and B have R > 300 (up to ≈ {info['B_random_exact']['R'].max():.0f}): the random edge moves of `random_layout` narrow some bins; as in training", "mixed_layout", "implicit"),
        ("**C: instruments**", "", "", ""),
        ("Sets", ", ".join(k[2:] for k in _ins), "Marco 2026-12-22 (one per instrument + SOSS + G395H + LRS)", "explicit"),
        ("R cap", f"{_c['r_cap']:g} for every instrument but Ariel (fixed 52 bins); bins one per resolution element below the cap", "Marco 2026-12-22 (inputs at R ≤ 300 for now)", "explicit"),
        ("Cap rounding", "`instruments.layout` rounds up to whole bins per wavelength range: up to 2.3 % above the cap (MRS), as in training", "instruments.py", "implicit"),
        ("Instrument bins", "ranges, R(λ) and gaps from the instrument table (`binning/instruments.py`, sources there)", "slice 018 step 2", "explicit"),
        ("SOSS", "orders 2 (0.6–0.9 µm) and 1 (0.9–2.8 µm) in one set", "us", "explicit"),
        ("Combined set", "SOSS + G395H + LRS; the 5.0–5.18 µm overlap of G395H and LRS kept (as in real combined spectra)", "Marco 2026-12-22", "explicit"),
        ("Binning", "exact edges, `store.rebin`", "Marco 2026-12-22", "explicit"),
        ("**Noise**", "", "", ""),
        ("Levels L", ", ".join(f"{x:g}" for x in testsets.LEVELS_PPM) + " ppm = σ of a bin with R = 100", "Marco 2026-12-22", "explicit"),
        ("σ of a bin", "L × √(R_bin / 100), R_bin = center / width", "Marco 2026-12-22 (rule of steps 2–4, 9)", "explicit"),
        ("Same for every planet", "σ depends on the bins only", "slice 015", "explicit"),
        ("Noise", "y = y_clean + σ z, z standard normal, independent per bin, drawn once and stored", "Marco 2026-12-22", "explicit"),
        ("Shared draws", "the three levels share z; A and B share z", "us", "implicit"),
        ("Noise seed", f"generator ({_a['noise_seed']}, crc32 of the set name; 'random' for A and B)", "us", "implicit"),
        ("Not modeled", "star brightness and spectrum, throughput, number of transits, red noise, systematics, offsets between instruments", "us", "implicit"),
        ("**D: retrieval planets**", "", "", ""),
        ("Sources", ", ".join(info[k]["meta"]["source_set"] for k in info if k.startswith("D_")), "Marco 2026-12-22", "explicit"),
        ("Planets", "0–99 of the test set, the same in every D set: a random draw of the prior, fixed before any result", "Marco 2026-12-22", "explicit"),
        ("Spectra", "recomputed at full resolution (R = 20,000), exact edges; σ and z of the source set", "Marco 2026-12-22", "explicit"),
        ("Who gets them", "the retrieval **and** the network (identical y); the network also on the source rows of the same planets", "Marco 2026-12-22", "explicit"),
        ("Level", "30 ppm for the retrievals (files hold all three)", "Marco 2026-12-22", "explicit"),
        ("Retrieval", "dynesty (bound multi), 250 live points, one sampler seed, all 13 parameters free, database prior and forward model", "Marco 2026-12-22 (as step 9)", "explicit"),
        ("Reported apart", "planets with S/N > 10 (visible atmosphere)", "step 9 rule", "explicit"),
        ("**Storage**", "", "", ""),
        ("Format", "`data.npz` ragged: `n` bins per spectrum, flat lo, hi, y_clean, z, σ and y per level (float64), planet parameters; `meta.json` with the recipe", "us", "explicit"),
        ("Code version", f"commit `{_a['commit'][:7]}`" + (" + uncommitted changes in source_jax" if _a["dirty"] else ""), "", "implicit"),
    ]
    mo.md("## 2. Every choice\n\n- *explicit*: decided by someone; *default*: never changed; *implicit*: follows from the method. Database choices: `slice_018_nine_gas_data.py`.\n\n"
          "| choice | value | from | kind |\n|---|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in _rows))


@app.cell
def _(mo):
    mo.md("""
    ## 3. The noise

    **Test sets**
    - Each set has a **level L** (10, 30 or 100 ppm): the error bar σ of a bin with R = 100.
    - **Other bins: σ = L × √(R_bin / 100).** Photon noise: a bin twice as wide collects twice the photons, so its σ is √2 smaller. Assumes the same number of photons per ln λ at every wavelength.
    - **The noise is added:** y = y_clean + σ·z, z standard normal, independent per bin, **drawn once** and stored.
    - **The model gets the edges, y and σ** of every bin: the σ it is told is exactly the σ the noise was drawn with, like a published spectrum with its error bars.
    - **Why one stored draw:** every network and every retrieval sees identical numbers. Set D (for retrievals and network) has the bins, σ and z of its source set:
      differences come from the method, not the noise. For one draw the truth is not at the posterior center; coverage is measured over many planets.
    - **Left out on purpose:** σ is the same for every planet (slice 015: σ tied to the planet lets the network read the parameters from σ). σ is flat over 0.2–29 µm:
      real σ depends on the star, throughput and number of transits, and **in the mid-infrared it is much larger, so 30 ppm there is optimistic**. Hence three levels.
      Instrument-realistic σ (e.g. PandExo): later (IDEAS).

    **Training data**
    - The database (`out/train`) is **noise-free**; noise is drawn **new at every training step**, on the batch's random layout.
    - **Its recipe is not decided yet** (the network slice): the same rule with L drawn from a range, or the slice 015 noise shapes ("independent" / "broad"), which cover only 0.5–7.8 µm.
    - The test-set rule is the **simplest member** of that family (flat in ln λ): a model trained with L from a range containing 10–100 ppm sees these test sets in distribution.
    """)


@app.cell
def _(MUTED, info, load, np, plt):
    _ins = [k for k in info if k.startswith("C_") and k != "C_soss_g395h_lrs"]
    _cmap = plt.get_cmap("tab20")
    _fig, _ax = plt.subplots(figsize=(13, 4.4))
    for _k, _name in enumerate(_ins):
        _d, _ = load(_name, ("n", "lo", "hi", "sigma_30"))
        _m = slice(0, int(_d["n"][0]))
        _x = np.sqrt(_d["lo"][_m] * _d["hi"][_m])
        _o = np.argsort(_x)
        _ax.plot(_x[_o], _d["sigma_30"][_m][_o] * 1e6, ".", ms=2.5, color=_cmap(_k), label=_name[2:])
    _ax.axhline(30, color=MUTED, ls="--", lw=1)
    _ax.text(0.21, 31.5, "R = 100: 30 ppm", color=MUTED, fontsize=8)
    _ax.set_xscale("log"); _ax.set_yscale("log")
    _ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 29], ["0.2", "0.5", "1", "2", "5", "10", "29"])
    _ax.set_xlabel("wavelength (µm)"); _ax.set_ylabel("σ per bin at L = 30 ppm (ppm)")
    _ax.set_title("σ of every bin of every instrument set at L = 30 ppm (10 ppm: ÷ 3, 100 ppm: × 3.3)", loc="left", fontsize=10)
    _ax.legend(ncol=6, fontsize=8, markerscale=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    _fig.tight_layout()
    _fig


@app.cell
def _(info, load, mo, np):
    def _q(name):
        _d, _ = load(name, ("n", "sigma_30"))
        s = _d["sigma_30"][: int(_d["n"][0])] * 1e6
        return f"| {name[2:]} | {len(s)} | {s.min():.0f} | {np.median(s):.0f} | {s.max():.0f} |"
    mo.md("| instrument set (L = 30 ppm) | bins | σ min (ppm) | σ median | σ max |\n|---|---|---|---|---|\n"
          + "\n".join(_q(k) for k in info if k.startswith("C_")))


@app.cell
def _(mo):
    mo.md("""
    ## 4. Examples
    - Three test planets (the same in every panel). Top: set A (moved edges) and B (exact edges), noise-free; B (orange) covers A where they agree. Bottom: Ariel, NIRSpec PRISM and the combined set at
      L = 30 ppm, y with σ as error bars over y_clean.
    """)


@app.cell
def _(BLUE, ORANGE, PALE, info, load, np, plt):
    _n = info["A_random_snapped"]["n"]
    _start = np.concatenate([[0], np.cumsum(_n)])
    _cand = np.where((_n >= 20) & (_n <= 80))[0]
    _rng = np.random.default_rng(3)
    planets = np.sort(_rng.choice(_cand, 3, replace=False))     # fixed choice: 20-80 bins, so the bins are visible
    _A, _ = load("A_random_snapped", ("lo", "hi", "y_clean"))
    _B, _ = load("B_random_exact", ("lo", "hi", "y_clean"))
    _sets = [("C_ariel", "Ariel"), ("C_nirspec_prism", "NIRSpec PRISM"), ("C_soss_g395h_lrs", "SOSS + G395H + LRS")]
    _C = {k: load(k, ("n", "lo", "hi", "y_clean", "y_30", "sigma_30"))[0] for k, _ in _sets}
    _fig, _axes = plt.subplots(2, 3, figsize=(17, 7))
    for _j, _p in enumerate(planets):
        _s = slice(_start[_p], _start[_p + 1])
        _ax = _axes[0, _j]
        for _d, _c, _lab in ((_A, BLUE, "A: moved edges"), (_B, ORANGE, "B: exact edges")):
            _ax.hlines(_d["y_clean"][_s] * 1e6, _d["lo"][_s], _d["hi"][_s], color=_c, lw=1.6, label=_lab)
        _ax.set_xscale("log"); _ax.set_title(f"test planet {_p}: {_n[_p]} bins", fontsize=9)
        _ax = _axes[1, _j]
        _k, _lab = _sets[_j]
        _d = _C[_k]
        _m = int(_d["n"][0]); _s2 = slice(_p * _m, (_p + 1) * _m)
        _x = np.sqrt(_d["lo"][_s2] * _d["hi"][_s2])
        _ax.hlines(_d["y_clean"][_s2] * 1e6, _d["lo"][_s2], _d["hi"][_s2], color=PALE, lw=2, label="y_clean")
        _ax.errorbar(_x, _d["y_30"][_s2] * 1e6, _d["sigma_30"][_s2] * 1e6, fmt=".", ms=3, lw=0.6, color=BLUE, label="y ± σ")
        _ax.set_xscale("log"); _ax.set_title(f"test planet {_p}, {_lab}, L = 30 ppm", fontsize=9)
        _ax.set_xlabel("wavelength (µm)")
    _axes[0, 0].legend(fontsize=8); _axes[1, 0].legend(fontsize=8)
    for _ax in _axes.ravel():
        _lo, _hi = _ax.get_xlim()
        _t = [x for x in (0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 15, 20) if _lo <= x <= _hi]
        _ax.set_xticks(_t, [f"{x:g}" for x in _t]); _ax.xaxis.set_minor_formatter(plt.NullFormatter())
    for _ax in _axes[:, 0]:
        _ax.set_ylabel("transit depth (ppm)")
    _fig.tight_layout()
    _fig


@app.cell
def _(info, load, mo, np):
    def _cmp(name):
        _src = info[name]["meta"]["source_set"]
        _d, _ = load(name, ("n", "y_clean", "sigma_30"))
        _s, _ = load(_src, ("n", "y_clean"))
        _k = int(_d["n"].sum())
        _r = np.abs(_d["y_clean"] - _s["y_clean"][:_k]) / _d["sigma_30"]
        _per = np.maximum.reduceat(_r, np.concatenate([[0], np.cumsum(_d["n"])[:-1]]))
        return f"| {name} | {_src} | {np.median(_r):.4f} | {np.quantile(_r, .99):.3f} | {_r.max():.2f} | {(_per > 0.2).sum()} |"
    mo.md("## 5. Set D: full resolution against the stored spectra\n\n"
          "- The A–C sets are binned from the **stored R = 5,000 cells**; set D recomputes the same planets at **R = 20,000** on the same bins.\n"
          "- Difference of the noise-free values in units of σ (L = 30 ppm), all bins of the 100 planets:\n\n"
          "| set | source | median | 99 % | max | planets with a bin > 0.2 σ |\n|---|---|---|---|---|---|\n"
          + "\n".join(_cmp(k) for k in info if k.startswith("D_"))
          + "\n\n- **Exact edges split stored cells**, and a split cell is not resolved: in deep spectra (several % depth) that is ≈ ±1 σ over the whole range and up to **3 σ** in single bins (figure: the worst planet)."
          " With edges on the stored grid (A) the difference is only float rounding. The uint16 storage error itself is < 1 ppm.\n"
          "- Hence (Marco): **network and retrieval both get the full-resolution y of set D**; the network on the source rows of the same planets shows what the storage resolution costs it.")


@app.cell
def _(BLUE, ORANGE, info, load, np, plt):
    _name = "D_soss_g395h_lrs"
    _d, _ = load(_name, ("n", "lo", "hi", "y_clean", "sigma_30"))
    _s, _ = load(info[_name]["meta"]["source_set"], ("n", "y_clean"))
    _m = int(_d["n"][0])
    _r = (_d["y_clean"] - _s["y_clean"][: len(_d["y_clean"])]) / _d["sigma_30"]
    _p = int(np.abs(_r).reshape(-1, _m).max(1).argmax())       # the planet with the largest difference
    _sl = slice(_p * _m, (_p + 1) * _m)
    _x = np.sqrt(_d["lo"][_sl] * _d["hi"][_sl])
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 3.4))
    _axes[0].plot(_x, _s["y_clean"][_sl] * 1e6, ".", ms=3, color=ORANGE, label="stored R = 5,000 (C)")
    _axes[0].plot(_x, _d["y_clean"][_sl] * 1e6, ".", ms=2, color=BLUE, label="full resolution (D)")
    _axes[0].set_ylabel("transit depth (ppm)"); _axes[0].legend(fontsize=8)
    _axes[1].plot(_x, _r[_sl], ".", ms=3, color=BLUE)
    _axes[1].set_ylabel("D − C (σ at 30 ppm)")
    for _ax in _axes:
        _ax.set_xscale("log"); _ax.set_xlabel("wavelength (µm)")
        _ax.set_xticks([0.6, 1, 2, 3, 5, 10, 14], ["0.6", "1", "2", "3", "5", "10", "14"]); _ax.xaxis.set_minor_formatter(plt.NullFormatter())
    _fig.suptitle(f"Worst planet of {_name}: test planet {_p}, noise-free", x=0.01, ha="left", fontsize=10)
    _fig.tight_layout()
    _fig


@app.cell
def _(mo):
    mo.md("""
    ## 6. Checks
    """)


@app.cell
def _(info, load, mo, np, testsets):
    _A, _ = load("A_random_snapped", ("lo", "hi", "y_clean"))
    _B, _ = load("B_random_exact", ("lo", "hi", "y_clean", "sigma_30"))
    _diff = np.abs(_A["y_clean"] - _B["y_clean"]) / _B["sigma_30"]
    _n = info["A_random_snapped"]["n"]
    _per = np.maximum.reduceat(_diff, np.concatenate([[0], np.cumsum(_n)[:-1]]))
    _big = _diff > 0.1
    _width = np.abs((_A["hi"] - _A["lo"]) / (_B["hi"] - _B["lo"]) - 1)
    _rows = []
    for _name in info:
        _d, _ = load(_name, ("lo", "hi", "y_clean", "z", *(f"{a}_{l:g}" for l in testsets.LEVELS_PPM for a in ("sigma", "y"))))
        _rule = max(np.abs(_d[f"sigma_{l:g}"] / testsets.sigma(_d["lo"], _d["hi"], l) - 1).max() for l in testsets.LEVELS_PPM)
        _pull = (_d["y_30"] - _d["y_clean"]) / _d["sigma_30"]
        _fin = all(np.isfinite(_d[k]).all() for k in _d)
        _rows.append(f"| {_name} | {_rule:.0e} | {_pull.mean():+.3f} | {_pull.std():.3f} | {'yes' if _fin else '**NO**'} |")
    _lines = [
        "**A against B** (noise-free values, difference in units of σ at L = 30 ppm):",
        f"- Most bins hardly change: median {np.median(_diff):.4f} σ. Spectra with any bin > 0.1 σ: **{(_per > 0.1).sum()} of {len(_per):,}**; > 1 σ: {(_per > 1).sum()}; largest {_diff.max():.1f} σ.",
        f"- **Which:** spectra with huge features (median depth of these bins {np.median(_B['y_clean'][_big]) * 1e6:,.0f} ppm against {np.median(_B['y_clean']) * 1e6:,.0f} ppm overall: puffy planets). "
        f"Moving an edge by ≤ half a stored cell changes the bin width by only {100 * np.median(_width[_big]):.1f} % (median), but on a steep feature thousands of ppm deep that is more than σ.",
        "- **Not an error:** A and B are both exact averages over their own edges. The edges matter for these spectra, so **the network must use the edges it is given**: that is what B tests (real data never have our edges).",
        "",
        "**Every set:** σ follows the rule (largest relative deviation), noise (y − y_clean) / σ has mean 0 and sd 1 (L = 30 ppm), all values finite.",
        "",
        "| set | σ rule, max deviation | noise mean | noise sd | finite |",
        "|---|---|---|---|---|",
        *_rows,
    ]
    mo.md("\n".join(_lines))


@app.cell
def _(ROOT, np):
    # Only the three finished instrument sets: D_random_snapped stays sealed for slice 019 until its network is frozen
    RETRIEVED = {"D_ariel": "Ariel", "D_nirspec_prism": "NIRSpec PRISM", "D_soss_g395h_lrs": "SOSS + G395H + LRS"}
    _dir = ROOT / "runs/2026_12_22_nine_gas_retrievals/out"
    _low, _high = np.array([300.0, *[-9.0] * 9]), np.array([3000.0, *[-3.0] * 9])
    retrieved = {}
    for _s in RETRIEVED:
        _rows = []
        for _i in range(100):
            with np.load(_dir / _s / f"planet{_i}_live250_seed0.npz") as _z:
                _w, _x = _z["weights"], (_z["samples"][:, :10] - _low) / (_high - _low)
                _m = _w @ _x / _w.sum()
                _sd = np.sqrt(_w @ (_x - _m) ** 2 / _w.sum()) * np.sqrt(12)
                _rows.append(dict(sd=_sd, q=_z["quantile_of_truth"][:10], sn=float(_z["sn"]), visible=bool(_z["visible"]), minutes=float(_z["seconds"]) / 60, calls=int(_z["calls"]),
                                  n_eff=float(_z["n_eff"]), logz=float(_z["logz"]), logzerr=float(_z["logzerr"]), finished=bool(_z["finished"])))
                param_names = [str(_n) for _n in _z["names"][:10]]
        retrieved[_s] = {_k: np.array([_r[_k] for _r in _rows]) for _k in _rows[0]}
    return RETRIEVED, param_names, retrieved


@app.cell
def _(RETRIEVED, mo, np, retrieved):
    _pct = lambda v: f"{100 * v.mean():.1f} ± {100 * v.std() / np.sqrt(len(v)):.1f}"
    _rows = []
    for _k, _name in RETRIEVED.items():
        _d = retrieved[_k]
        _hit68, _hit90 = (np.abs(_d["q"] - 0.5) < 0.6827 / 2).mean(1), (np.abs(_d["q"] - 0.5) < 0.45).mean(1)
        _rows.append(f"| {_name} | {_d['finished'].sum()} | {_d['visible'].sum()} | {(_d['sd'] < 0.3).sum()} | {_pct(_hit68)} | {_pct(_hit90)} | "
                     f"{np.median(_d['minutes']):.1f} ({_d['minutes'].max():.0f}) | {np.median(_d['calls']) / 1e3:.0f}k | {np.median(_d['n_eff']):,.0f} | {np.median(_d['logzerr']):.2f} |")
    mo.md("## 7. The retrievals on set D\n\n"
          "- **What:** nested sampling with PLATON on 100 test planets per set, 30 ppm, all 13 parameters free. They are the reference for the networks.\n"
          "- **Found: no evidence of a problem.** The truth lies in the 68 % interval a little too rarely, but the three sets share the same 100 planets, and most of it is the draw of these planets"
          " (corrected: 65.3 / 67.6 / 69.6 %, `check_d.py`).\n"
          "- **Not shown:** D_random_snapped (still running; sealed until the slice 019 network is frozen).\n\n"
          "| set | finished | visible (S/N > 10) | measured parameters (of 1,000) | truth in 68 % interval | in 90 % | minutes per planet, median (max) | likelihoods | effective samples | error of ln Z |\n"
          "|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(_rows)
          + "\n\n- *Measured* = posterior sd < 0.3 × prior sd. T and the nine gases only. ± = planets as units. Minutes with five retrievals side by side.")


@app.cell
def _(BLUE, MUTED, ORANGE, PALE, RETRIEVED, np, param_names, plt, retrieved):
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 3.8), width_ratios=(3, 2))
    _x = np.arange(len(param_names))
    for _j, ((_k, _name), _c) in enumerate(zip(RETRIEVED.items(), (PALE, BLUE, ORANGE))):
        _d = retrieved[_k]
        _axes[0].bar(_x + 0.27 * (_j - 1), (_d["sd"][_d["visible"]] < 0.3).mean(0) * 100, 0.25, color=_c, label=_name)
        _q = np.sort(np.abs(_d["q"] - 0.5).ravel() * 2)
        _axes[1].plot(_q * 100, 100 * (np.arange(1, len(_q) + 1) / len(_q) - _q), color=_c, lw=1.8, label=_name)
    _axes[0].set_xticks(_x, [_n.replace("log_", "") for _n in param_names])
    _axes[0].set_ylabel("visible planets (%)")
    _axes[0].set_title("How often is a parameter measured? (posterior sd < 0.3 prior sd)", loc="left", fontsize=10)
    _axes[0].legend(fontsize=8)
    _axes[1].axhline(0, color=MUTED, lw=1, ls="--")
    _axes[1].set_xlabel("content of the central interval (%)")
    _axes[1].set_ylabel("truth inside − expected (points)")
    _axes[1].set_title("Coverage of every interval (below 0: too narrow, or an unlucky draw)", loc="left", fontsize=10)
    _fig.tight_layout()
    _fig


if __name__ == "__main__":
    app.run()
