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
    from source_jax.platon_sim import store

    BLUE, ORANGE, AQUA, PALE = "#257de0", "#f47230", "#00b894", "#9dc8f7"
    INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "legend.frameon": False})
    RUN = ROOT / "runs/2026_12_21_nine_gas_database"
    return BLUE, MUTED, ORANGE, PALE, RUN, json, mo, np, plt, store


@app.cell
def _(RUN, json, np):
    SMALL = ("theta", "rp", "mp", "rs", "ts", "planet", "offset", "step")   # everything but the spectra

    def read_small(out):
        """meta and all arrays except the packed spectra, shard by shard (the spectra of the training set alone are 15 GB)."""
        meta = json.loads((out / "meta.json").read_text())
        files = sorted(out.glob("shard_*.npz"))
        parts = []
        for f in files:
            with np.load(f) as z:
                parts.append({k: z[k] for k in SMALL})
        d = {k: np.concatenate([p[k] for p in parts]) for k in SMALL}
        d["max_depth"] = d["offset"] + d["step"] * 65535     # largest depth of each spectrum (fraction of the star)
        d["range"] = d["step"] * 65535                        # largest minus smallest depth
        return meta, d, files

    sets = {name: read_small(RUN / "out" / name) for name in ("train", "val", "test")}
    meta = sets["train"][0]
    cfg = meta["config"]
    edges = np.array(meta["edges_um"])
    names = [p.replace("log_", "") for p in meta["param_names"]]
    return cfg, edges, meta, names, read_small, sets


@app.cell
def _(mo, sets):
    _n = {k: len(v[1]["theta"]) for k, v in sets.items()}
    _gb = sum(f.stat().st_size for v in sets.values() for f in v[2]) / 1e9
    mo.md(f"""
    # Slice 018: the nine-gas PLATON database

    - **{_n['train']:,} training, {_n['val']:,} validation, {_n['test']:,} test spectra**, {_gb:.1f} GB on disk, noise-free, unbinned (R = 5,000, 0.2–29 µm).
    - Made by `runs/2026_12_21_nine_gas_database/make_large.sh` with `config.toml` there; read with `source_jax.platon_sim.generate.load`.
    - Sections: 1. the sets · 2. **every choice** made for the data (explicit or default) · 3. the prior after rejections · 4. depths and storage · 5. ten example spectra · 6. checks.
    """)


@app.cell
def _(mo, sets):
    def _row(name, meta, d, files):
        n = len(d["theta"])
        rej, deep = sum(meta["rejected"].values()), sum(meta["too_deep"].values())
        drawn = n + rej + deep
        return (f"| {name} | {n:,} | {meta['config']['seed']} | {len(files)} | {rej:,} ({100 * rej / drawn:.1f} %) | {deep:,} ({100 * deep / drawn:.3f} %) | "
                f"{sum(f.stat().st_size for f in files) / 1e9:.2f} | {sum(meta['seconds'].values()) / 60:.1f} |")

    mo.md("## 1. The sets\n\n| set | spectra | seed | shards | rejected: unbound | rejected: depth > 1 | GB | GPU min |\n|---|---|---|---|---|---|---|---|\n"
          + "\n".join(_row(k, v[0], v[1], v[2]) for k, v in sets.items())
          + "\n\n- Rejected draws are replaced by new ones, so each set has exactly its size; the percentages are of all draws.")


@app.cell
def _(cfg, edges, meta, mo):
    _p, _g = cfg["planet_ranges"], cfg["log_x"]
    _gases = ", ".join(_g)
    _same = len({tuple(r) for r in _g.values()}) == 1
    _gx = f"{_g['H2O'][0]:g} to {_g['H2O'][1]:g} for all nine" if _same else "; ".join(f"{k} {r[0]:g} to {r[1]:g}" for k, r in _g.items())
    _s = meta["platon_settings"]
    _rows = [
        ("**Planet**", "", "", ""),
        ("T (isothermal)", f"uniform {_p['T'][0]:g}–{_p['T'][1]:g} K", "Gaurav's table", "explicit"),
        ("R_p", f"uniform {_p['rp'][0]:g}–{_p['rp'][1]:g} R_J", "Gaurav's table; kept by Marco 2026-12-21", "explicit"),
        ("M_p", f"uniform {_p['mp'][0]:g}–{_p['mp'][1]:g} M_J (linear, not log)", "Gaurav's table", "explicit"),
        ("R_s", f"uniform {_p['rs'][0]:g}–{_p['rs'][1]:g} R_sun", "Gaurav's table", "explicit"),
        ("Dependence", "T, R_p, M_p, R_s independent: no mass–radius relation, no link of T to the star", "Gaurav's table", "implicit"),
        ("Puffy planets", "kept (scale heights up to several 1,000 km)", "Marco 2026-12-22", "explicit"),
        ("Star temperature", f"{cfg['t_star']:g} K for all (the Sun)", "PLATON's default", "default"),
        ("Orbit", "not a parameter; PLATON estimates it from T and the star, only for the unbound test", "PLATON", "implicit"),
        ("**Gases**", "", "", ""),
        ("Absorbers", f"{_gases} (column order of `theta` after T)", "Gaurav (5) + supervisor (HCN, SO2, C2H2, CS2)", "explicit"),
        ("log10 mixing ratio", f"uniform {_gx}, independent of each other and of T", "Gaurav's table; same range for the new gases: supervisor", "explicit"),
        ("Caps on CH4, NH3 when hot", "none (Gaurav's file has them, from Cerberus)", "supervisor 2026-12-21", "explicit"),
        ("Background", f"H2 + He, He / H2 = {cfg['he_h2']:g}, fills up to 1", "Gaurav", "explicit"),
        ("Profile", "mixing ratios constant with altitude; no chemistry, no quenching", "Gaurav (as ABC)", "implicit"),
        ("**Atmosphere and physics**", "", "", ""),
        ("Bottom", f"{cfg['p_bottom'] / 1e5:g} bar: R_p is defined here, opaque below", "Gaurav", "explicit"),
        ("Top", f"{cfg['p_top'] / 1e5:g} bar (Gaurav: 1e-6 bar)", "Marco 2026-12-22 (converged, slice log)", "explicit"),
        ("Layers", f"{cfg['n_layers']}, log-spaced (as thick as Gaurav's 100 to 1e-6 bar)", "Marco 2026-12-22", "explicit"),
        ("Clouds, hazes", f"none (cloud top {_s['cloudtop_pressure']}, particle density {_s['number_density']})", "Gaurav; PLATON's default", "default"),
        ("Rayleigh scattering", f"on, factor {_s['scattering_factor']}, slope {_s['scattering_slope']}", "PLATON's default", "default"),
        ("Collision-induced absorption", "on" if _s["add_collisional_absorption"] else "off", "PLATON's default", "default"),
        ("H⁻ absorption", "switched on, but no effect: no free electrons or H among the gases", "PLATON's default", "default"),
        ("Gravity, molecular weight", "g from M_p and R_p, falling with altitude; mean molecular weight from the composition", "PLATON", "implicit"),
        ("Star", "no spots, faculae or limb effects in the depth", "PLATON's default", "default"),
        ("Opacities", f"PLATON {meta['platon']} tables (commit `{meta['platon_commit'][:7]}`), editable install `~/Programs/platon`", "us", "implicit"),
        ("Opacity edges", "C2H2, SO2, CS2 tables start at 1.00, 1.25, 1.32 µm: a step in the spectrum there (section 5)", "PLATON", "implicit"),
        ("No optical absorbers", "no Na, K, TiO, VO, clouds: below ≈ 1 µm only Rayleigh scattering", "gas list (Gaurav + supervisor)", "implicit"),
        ("**Wavelengths and storage**", "", "", ""),
        ("Range", f"{edges[0]:.3f}–{edges[-1]:.3f} µm (config {cfg['lam_min']:g}–{cfg['lam_max']:g})", "supervisor (0.2–29 µm)", "explicit"),
        ("Resolution", f"PLATON's R = 20,000 grid, averages of {cfg['coarsen']} points → R = {20000 // cfg['coarsen']:,}, {len(edges) - 1:,} cells", "Marco 2026-12-21", "explicit"),
        ("First cell", "stretched to start at 0.2 µm (PLATON never returns its first point)", "us", "implicit"),
        ("Storage", f"{cfg['storage']}: per spectrum an offset and a step, error ≤ half a step (section 4)", "us", "explicit"),
        ("Noise, bins", "none stored: noise and bins are added when the data are used", "us", "explicit"),
        ("**Rejected draws**", "", "", ""),
        ("Unbound planets", "replaced by new draws (atmosphere beyond the Hill radius, or radius diverges)", "PLATON's test; replacing: us", "implicit"),
        ("Depth > 1", f"replaced by new draws (max_depth = {cfg['max_depth']:g})", "Marco 2026-12-22", "explicit"),
        ("Effect", "the prior of the stored planets is no longer exactly uniform (section 3)", "", "implicit"),
        ("**Sets and reproducibility**", "", "", ""),
        ("Sizes and seeds", "300,000 / 10,000 / 10,000, seeds 0 / 1 / 2, one folder each", "Marco 2026-12-22", "explicit"),
        ("Random numbers", f"each shard its own generator (seed, shard number); shards of {cfg['shard_size']:,}, draws in batches of {cfg['batch']}", "us", "implicit"),
        ("Consequence", "a larger set contains the smaller one with the same seed; changing the batch size changes the planets", "us", "implicit"),
        ("Split", "by seed: every spectrum is its own planet; `planet` numbers restart in every set", "us", "implicit"),
        ("**How the data will be used (decided, not in the files)**", "", "", ""),
        ("Training layouts", "`mixed_layout`, R ≤ 300, random edges moved to the next stored edge", "Marco 2026-12-21/22", "explicit"),
        ("Given grids", "real data and fixed test sets: `store.rebin` with the exact edges", "Marco 2026-12-22", "explicit"),
        ("MIRI MRS, NIRSpec gratings", "inputs at R ≤ 300 for now, high-R data binned down; **revisit**", "Marco 2026-12-22", "explicit"),
        ("M_p, R_s as inputs", "not for now; **probably later** (Marco asks the supervisor)", "Marco 2026-12-22", "explicit"),
        ("CO with Ariel", "close to the prior (≈ 0 % of planets visible); general model wanted, **keep in mind for Ariel retrievals**", "Marco 2026-12-22", "explicit"),
    ]
    mo.md("## 2. Every choice\n\n- *explicit*: decided by someone; *default*: a default of PLATON or our code, never changed; *implicit*: follows from the method.\n\n"
          "| choice | value | from | kind |\n|---|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in _rows))


@app.cell
def _(mo):
    mo.md("""
    ## 3. The prior after rejections (training set)
    - Gray dashed: the uniform prior that was drawn from. Differences come from the rejected draws only.
    """)


@app.cell
def _(BLUE, MUTED, cfg, names, plt, sets):
    _d = sets["train"][1]
    _cols = [("T", _d["theta"][:, 0], cfg["planet_ranges"]["T"], "K"), ("R_p", _d["rp"], cfg["planet_ranges"]["rp"], "R_J"),
             ("M_p", _d["mp"], cfg["planet_ranges"]["mp"], "M_J"), ("R_s", _d["rs"], cfg["planet_ranges"]["rs"], "R_sun")]
    _cols += [(f"log X {g}", _d["theta"][:, 1 + i], cfg["log_x"][g], "") for i, g in enumerate(names[1:])]
    _fig, _axes = plt.subplots(2, 7, figsize=(17, 4.6))
    for _ax, (_name, _x, (_lo, _hi), _unit) in zip(_axes.ravel(), _cols):
        _ax.hist(_x, bins=40, range=(_lo, _hi), density=True, color=BLUE, alpha=0.8)
        _ax.axhline(1 / (_hi - _lo), color=MUTED, ls="--", lw=1)
        _ax.set_title(_name, fontsize=10)
        _ax.set_xlabel(_unit, fontsize=8)
        _ax.set_yticks([])
    _axes.ravel()[-1].axis("off")
    _fig.tight_layout()
    _fig


@app.cell
def _(mo, sets):
    _d = sets["train"][1]
    _lowm = _d["mp"] < 0.1
    mo.md(f"""
    - Training set, read off the histograms: low masses are rarer than drawn (M_p < 0.1 M_J: {100 * _lowm.mean():.1f} % kept against {100 * (0.1 - 0.01) / (5 - 0.01):.1f} % drawn), because light, large, hot planets are unbound most often.
    - The gases stay uniform: the rejections hardly depend on them.
    """)


@app.cell
def _(mo):
    mo.md("""
    ## 4. Depths and storage (training set)
    - **Scale height** H = k_B T / (μ m_u g) with μ = 2.3, g = G M_p / R_p² at 10 bar: how puffy a planet is.
    - **Feature size**: largest minus smallest depth of a spectrum. **Storage error**: half a uint16 step.
    """)


@app.cell
def _(BLUE, ORANGE, np, plt, sets):
    _d = sets["train"][1]
    G, K_B, M_U, M_J, R_J = 6.674e-11, 1.380649e-23, 1.66054e-27, 1.89813e27, 7.1492e7
    height = K_B * _d["theta"][:, 0] / (2.3 * M_U * G * _d["mp"] * M_J / (_d["rp"] * R_J) ** 2) / 1e3     # km
    _fig, _axes = plt.subplots(1, 4, figsize=(17, 3.4))
    _items = [(height, "scale height (km)"), (_d["max_depth"], "largest depth (fraction of the star)"),
              (_d["range"] * 1e6, "feature size (ppm)"), (_d["step"] / 2 * 1e6, "storage error, half a step (ppm)")]
    for _ax, (_x, _label) in zip(_axes, _items):
        _ax.hist(_x, bins=np.geomspace(max(_x.min(), 1e-6), _x.max(), 50), color=BLUE, alpha=0.8)
        _ax.set_xscale("log")
        _ax.set_xlabel(_label)
        _ax.set_yticks([])
        _ax.axvline(np.median(_x), color=ORANGE, lw=1.2)
    _axes[0].set_title("orange: median", loc="left", fontsize=9)
    _fig.tight_layout()
    _fig
    return (height,)


@app.cell
def _(height, mo, np, sets):
    _d = sets["train"][1]
    _q = lambda x, p: np.quantile(x, p)  # noqa: E731
    mo.md(f"""
    | quantity | 1 % | median | 99 % | max |
    |---|---|---|---|---|
    | scale height (km) | {_q(height, .01):,.0f} | {_q(height, .5):,.0f} | {_q(height, .99):,.0f} | {height.max():,.0f} |
    | largest depth | {_q(_d['max_depth'], .01):.4f} | {_q(_d['max_depth'], .5):.4f} | {_q(_d['max_depth'], .99):.3f} | {_d['max_depth'].max():.3f} |
    | feature size (ppm) | {_q(_d['range'], .01) * 1e6:,.0f} | {_q(_d['range'], .5) * 1e6:,.0f} | {_q(_d['range'], .99) * 1e6:,.0f} | {_d['range'].max() * 1e6:,.0f} |
    | storage error (ppm) | {_q(_d['step'], .01) / 2 * 1e6:.3f} | {_q(_d['step'], .5) / 2 * 1e6:.3f} | {_q(_d['step'], .99) / 2 * 1e6:.2f} | {_d['step'].max() / 2 * 1e6:.2f} |

    - **Storage error far below any noise** (30 ppm per R = 100 bin assumed elsewhere in the slice) for {100 * (_d['step'] / 2 * 1e6 < 1).mean():.1f} % of the spectra (below 1 ppm).
    - {100 * (_d['range'] * 1e6 < 30).mean():.0f} % of the spectra have features smaller than 30 ppm in total: flat, mostly dense planets (slice log, step 4).
    """)


@app.cell
def _(mo):
    mo.md("""
    ## 5. Ten example spectra (test set)
    - Chosen by feature size, from small (top left) to large. **Light blue: the stored spectrum at R = 5,000** (thin line; its spread is the dense line structure, not noise or an uncertainty); dark blue: binned to R = 100 with `store.rebin`. Noise-free.
    - **Below ≈ 1 µm only Rayleigh scattering** (a straight line over log wavelength): none of the nine gases absorbs there (no Na, K, TiO, VO).
    - **Jump near 1 µm** (top row, 4th): PLATON's C2H2 opacity table starts there (also SO2 at 1.25, CS2 at 1.32 µm): a step of the tables, not physics (caveat in the slice file).
    """)


@app.cell
def _(BLUE, PALE, edges, names, np, plt, sets, store):
    _d, _files = sets["test"][1], sets["test"][2]
    _order = np.argsort(_d["range"])
    _pick = _order[(np.linspace(0.02, 0.98, 10) * (len(_order) - 1)).astype(int)]   # quantiles 2 % ... 98 % of the feature size
    _size = int(np.load(_files[0])["theta"].shape[0])
    _spec = []
    for _i in _pick:
        with np.load(_files[_i // _size]) as _z:
            _j = _i % _size
            _spec.append(store.unpack(_z["depth"][_j:_j + 1], _z["offset"][_j:_j + 1], _z["step"][_j:_j + 1])[0].astype(float))
    _spec = np.array(_spec)
    _e100 = np.geomspace(0.2, 29.0, int(np.log(29.0 / 0.2) * 100) + 1)
    _b100 = store.rebin(edges, _spec, _e100[:-1], _e100[1:])
    _mid, _c100 = np.sqrt(edges[1:] * edges[:-1]), np.sqrt(_e100[1:] * _e100[:-1])
    _fig, _axes = plt.subplots(2, 5, figsize=(17, 6), sharex=True)
    for _ax, _i, _s, _b in zip(_axes.ravel(), _pick, _spec, _b100):
        _ax.plot(_mid, _s * 1e6, color=PALE, lw=0.4)
        _ax.plot(_c100, _b * 1e6, color=BLUE, lw=1)
        _ax.set_xscale("log")
        _ax.set_xticks([0.3, 1, 3, 10, 29], ["0.3", "1", "3", "10", "29"])
        _th = _d["theta"][_i]
        _top = ", ".join(f"{names[1 + k]} {_th[1 + k]:.1f}" for k in np.argsort(-_th[1:])[:2])
        _ax.set_title(f"{_th[0]:.0f} K, {_d['rp'][_i]:.2f} R_J, {_d['mp'][_i]:.2f} M_J, {_d['rs'][_i]:.2f} R_sun\n{_top}", fontsize=8.5)
    for _ax in _axes[:, 0]:
        _ax.set_ylabel("transit depth (ppm)")
    for _ax in _axes[1]:
        _ax.set_xlabel("wavelength (µm)")
    _fig.tight_layout()
    _fig


@app.cell
def _(mo):
    mo.md("""
    ## 6. Checks
    """)


@app.cell
def _(RUN, mo, np, read_small, sets):
    _all = np.concatenate([v[1]["theta"] for v in sets.values()])
    _dup = len(_all) - len(np.unique(_all, axis=0))
    _pilot = RUN / "out/data"
    _pm, _pd, _ = read_small(_pilot)
    _np = len(_pd["theta"])
    _same = np.array_equal(_pd["theta"], sets["train"][1]["theta"][:_np]) and np.array_equal(_pd["offset"], sets["train"][1]["offset"][:_np])
    _finite = all(np.isfinite(v[1]["offset"]).all() and np.isfinite(v[1]["step"]).all() for v in sets.values())
    _deep = max(v[1]["max_depth"].max() for v in sets.values())
    _ok = lambda b: "yes" if b else "**NO**"  # noqa: E731
    mo.md(f"""
    | check | result |
    |---|---|
    | identical planets within or across the three sets | {_dup} |
    | first {_np:,} training spectra = the pilot (same seed, same config) | {_ok(_same)} |
    | all offsets and steps finite | {_ok(_finite)} |
    | largest depth in all sets ≤ max_depth = 1 | {_ok(_deep <= 1)} ({_deep:.3f}) |
    """)


if __name__ == "__main__":
    app.run()
