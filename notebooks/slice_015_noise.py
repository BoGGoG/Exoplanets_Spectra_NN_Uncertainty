import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    import sys
    from pathlib import Path

    os.environ.setdefault("JAX_PLATFORMS", "cpu")  # the notebook only draws a few thousand noise shapes

    import altair as alt
    import jax
    import marimo as mo
    import numpy as np
    import polars as pl

    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))

    from source_jax.atmo import generator as G

    _ = alt.data_transformers.disable_max_rows()

    # run outputs and data are gitignored and live in the main checkout
    MAIN = REPO if (REPO / "runs/2026_12_15_noise_independent/out/st_s0").exists() else REPO.parent / "Exoplanets_Marco"
    DATA = MAIN / "data"
    NEW_DIR = MAIN / "runs/2026_12_15_noise_independent/out"
    OLD_DIR = MAIN / "runs/2026_12_12_model_improvements"
    INK, GREY, BLUE, ORANGE, GREEN = "#1f2a44", "#9aa0a6", "#257de0", "#f47230", "#2e9e5b"
    PARAMS = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]
    LAM_TICKS = [0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 10]
    return (
        BLUE,
        DATA,
        G,
        GREY,
        INK,
        LAM_TICKS,
        NEW_DIR,
        OLD_DIR,
        ORANGE,
        PARAMS,
        alt,
        jax,
        json,
        mo,
        np,
        pl,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Slice 015: a realistic noise model

    - Problem (slice 014): the generator's σ ∝ scale height → **the model read T from the error bars**.
    - New generator option `noise = "independent"`: level 0.3–300 ppm log-uniform, shape of a random ABC spectrum, **independent of the planet** (section 1, 2).
    - Retrained the 100k Set Transformer on it (2 seeds, section 3).
    - **New model on new noise ≈ old model on old noise**; the old model fails on the new noise (T worse than the prior); on the old noise the new model loses almost nothing (section 4).
    - Real JWST error bars are flatter / bluer than ABC's → option `noise = "broad"` (random tilt); the independent model copes (RMSE +0.01–0.04) but flags more (section 1, 4). Broad run: prepared, not yet trained.
    - Open: σ × k test on the new model, WASP-39b with its real error bars, the broad run.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Noise shapes: generator vs ABC vs real JWST

    - Shape S(λ) = σ · √(Δλ / 0.1 µm) (σ of a 0.1 µm wide bin), normalized to 1 at 1.5 µm.
    - **old**: photon noise of a 5500 K star (slice 011; level ∝ scale height).
    - **ABC / independent**: 2000 ABC spectra (Ariel Big Challenge), drawn at random, level independent of the planet.
    - **broad**: ABC shape × random smooth tilt (Legendre in ln λ, τ_max 2.0, ×/÷ 20 at most, per-bin cap 1.0 × depth) and per-spectrum jitter 0.02–0.15 dex.
    - **WASP-39b PRISM**: the real error bars (Rustamkulov et al. 2023, FIREFLy).
    """)


@app.cell
def _(DATA, G, jax, np):
    # shapes on a common grid: 5-95 % bands of the ABC table and of the broad mode (no jitter), the old photon shape
    gen = G.make()
    lam_grid = np.exp(np.linspace(np.log(0.5), np.log(12.0), 160)).astype(np.float32)
    _n = 4000
    _k1, _k2, _k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    _j = jax.random.randint(_k1, (_n,), 0, gen.shape_log.shape[0])
    _tau = G.BROAD_TAU_MAX * jax.random.uniform(_k2, (_n,))
    _coef = _tau[:, None] * jax.random.normal(_k3, (_n, G.BROAD_DEG))
    _lam = np.broadcast_to(lam_grid, (_n, lam_grid.size))
    ln_abc = np.log(np.asarray(G.noise_shape(gen, _j, _lam)))
    ln_broad = ln_abc + np.asarray(G.broad_tilt(_coef, _lam))
    ln_old = np.log(np.asarray(G.photon_shape(lam_grid)))

    wasp = dict(np.load(DATA / "wasp39b_jwst/wasp39b_with_errors.npz"))
    _p = wasp["instrument"] == 0
    _s = wasp["sigma"][_p] * np.sqrt((wasp["hi"][_p] - wasp["lo"][_p]) / G.WIDTH_REF)
    wasp_lam = wasp["lam"][_p]
    wasp_shape = _s / np.exp(np.interp(np.log(G.LAM_REF), np.log(wasp_lam), np.log(_s)))
    return lam_grid, ln_abc, ln_broad, ln_old, wasp, wasp_lam, wasp_shape


@app.cell
def _(
    BLUE,
    GREY,
    INK,
    LAM_TICKS,
    ORANGE,
    alt,
    lam_grid,
    ln_abc,
    ln_broad,
    ln_old,
    np,
    pl,
    wasp_lam,
    wasp_shape,
):
    _bands = pl.concat([
        pl.DataFrame({"lam": lam_grid, "lo": np.exp(np.percentile(_l, 5, 0)), "hi": np.exp(np.percentile(_l, 95, 0)),
                      "med": np.exp(np.median(_l, 0)), "noise": _name})
        for _l, _name in ((ln_broad, "broad (5–95 %)"), (ln_abc, "ABC / independent (5–95 %)"))
    ])
    _x = alt.X("lam:Q", scale=alt.Scale(type="log", domain=[0.5, 12]), axis=alt.Axis(values=LAM_TICKS), title="wavelength (µm)")
    _y = alt.Y("lo:Q", scale=alt.Scale(type="log"), title="noise shape S(λ) (1 at 1.5 µm)")
    _col = alt.Color("noise:N", scale=alt.Scale(domain=["broad (5–95 %)", "ABC / independent (5–95 %)", "old (photon)", "WASP-39b PRISM"],
                                                range=[ORANGE, BLUE, GREY, INK]), title=None)
    _area = alt.Chart(_bands).mark_area(opacity=0.25).encode(_x, _y, alt.Y2("hi:Q"), _col)
    _med = alt.Chart(_bands).mark_line(strokeWidth=1.5).encode(_x, alt.Y("med:Q"), _col)
    _old = alt.Chart(pl.DataFrame({"lam": lam_grid, "lo": np.exp(ln_old), "noise": "old (photon)"})).mark_line(strokeDash=[5, 3]).encode(_x, _y, _col)
    _w = alt.Chart(pl.DataFrame({"lam": wasp_lam, "lo": wasp_shape, "noise": "WASP-39b PRISM"})).mark_point(size=12, filled=True).encode(
        _x, _y, _col, tooltip=["lam", "lo"])
    (_area + _med + _old + _w).properties(
        width=700, height=380,
        title=alt.Title("Noise shapes: generator modes vs the real WASP-39b error bars",
                        subtitle=["bands: 4000 draws; ABC = 2000 Ariel Big Challenge spectra; old = slice 011 generator (5500 K photon noise)",
                                  "WASP-39b: NIRSpec PRISM error bars (FIREFLy), σ √(Δλ / 0.1 µm), normalized at 1.5 µm"]))


@app.cell
def _(mo):
    mo.md(r"""
    - ABC shapes are **much redder** than the real PRISM error bars: only **6 %** of the PRISM bins lie inside the ABC 5–95 % band; broad: **76 %**.
    - Choice of τ_max (`runs/2026_12_15_noise_broad/calibrate.py`; real local slopes from WASP-39b PRISM / MIRI and the Carter et al. 2024 instruments):

    | τ_max | real slopes inside 5–95 % | PRISM bins inside band |
    |---|---|---|
    | 0 (= independent) | 4 / 7 | 0.06 |
    | 1.0 | 5 / 7 | 0.26 |
    | 1.5 | 6 / 7 | 0.58 |
    | **2.0** (chosen) | 6 / 7 | 0.76 |
    | 3.0 | 6 / 7 | 0.93 |
    """)


@app.cell
def _(DATA, np):
    # absolute noise level of a 0.1 um bin: ABC spectra (5-95 %) and the real WASP-39b spectrum
    _a = np.load(DATA / "abc/abc_level1.npz")
    _s = _a["noise"] * np.sqrt(_a["width"] / 0.1)
    abc_lam = np.median(_a["lam"], 0)
    abc_q = np.percentile(_s, [5, 50, 95], axis=0)
    return abc_lam, abc_q


@app.cell
def _(BLUE, G, INK, LAM_TICKS, ORANGE, abc_lam, abc_q, alt, np, pl, wasp):
    _ppm = 1e6
    _abc = pl.DataFrame({"lam": abc_lam, "lo": abc_q[0] * _ppm, "hi": abc_q[2] * _ppm, "med": abc_q[1] * _ppm})
    _wl = wasp["lam"]
    _real = pl.DataFrame({"lam": _wl, "s": wasp["sigma"] * np.sqrt((wasp["hi"] - wasp["lo"]) / G.WIDTH_REF) * _ppm,
                          "instrument": np.where(wasp["instrument"] == 0, "WASP-39b PRISM", "WASP-39b MIRI")})
    _x = alt.X("lam:Q", scale=alt.Scale(type="log", domain=[0.5, 12]), axis=alt.Axis(values=LAM_TICKS), title="wavelength (µm)")
    _band = alt.Chart(_abc).mark_area(opacity=0.25, color=BLUE).encode(_x, alt.Y("lo:Q", scale=alt.Scale(type="log"),
                                                                                   title="σ of a 0.1 µm bin (ppm)"), alt.Y2("hi:Q"))
    _med = alt.Chart(_abc).mark_line(color=BLUE).encode(_x, alt.Y("med:Q"))
    _pts = alt.Chart(_real).mark_point(size=12, filled=True).encode(
        _x, alt.Y("s:Q"), alt.Color("instrument:N", scale=alt.Scale(range=[ORANGE, INK]), title=None), tooltip=["lam", "s", "instrument"])
    _lim = alt.Chart(pl.DataFrame({"y": [G.SIGMA_REF_RANGE[0] * _ppm, G.SIGMA_REF_RANGE[1] * _ppm]})).mark_rule(
        strokeDash=[4, 3], color="#888").encode(y="y:Q")
    (_band + _med + _pts + _lim).properties(
        width=700, height=340,
        title=alt.Title("Noise level: ABC vs the real WASP-39b error bars",
                        subtitle=["blue: ABC 5 / 50 / 95 % per bin (105,887 spectra); points: WASP-39b PRISM + MIRI LRS (Powell et al. 2024)",
                                  "dashed: range of the generator's σ at 1.5 µm (0.3–300 ppm, log-uniform)"]))


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Does the noise still tell T?

    - Model-free check (`runs/2026_12_15_noise_independent/check_independence.py`, 20k spectra): R² of T from the σ features + ln c (gradient boosting, 5-fold) vs ln c alone.
    - ln c (the mean depth) is a model input anyway; the noise must add **nothing** beyond it.

    | noise | Ariel layout | random layouts |
    |---|---|---|
    | old (scale height) | **0.325** | **0.259** |
    | independent | 0.161 | 0.164 |
    | broad | 0.164 | 0.161 |
    | ln c alone | 0.165 | 0.167 |

    - Old noise: σ adds ≈ 0.1–0.16 R² on T. New modes: nothing.
    - The level is capped at σ_ref ≤ 0.03 · c (broad: also every bin ≤ 1.0 · c): depends on the planet only through c, which the model sees.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Training on `noise = "independent"`

    - Recipe of slice 012 (`out_st_s{0,1}`): Set Transformer, 5 members, 100k steps, batch 512, lr 2e-3 cosine, EMA. Only change: the noise.
    - Validation set: also the new noise → not comparable with the old curves in absolute value.
    """)


@app.cell
def _(BLUE, NEW_DIR, ORANGE, alt, json, pl):
    _rows = []
    for _s in (0, 1):
        for _line in (NEW_DIR / f"st_s{_s}/history.jsonl").read_text().splitlines():
            _h = json.loads(_line)
            _rows.append(dict(step=_h["step"], nll=_h["nll_ensemble"], seed=f"seed {_s}"))
    alt.Chart(pl.DataFrame(_rows)).mark_line(point=True).encode(
        alt.X("step:Q", title="training step"), alt.Y("nll:Q", title="validation NLL (ensemble)", scale=alt.Scale(zero=False)),
        alt.Color("seed:N", scale=alt.Scale(range=[BLUE, ORANGE]), title=None), tooltip=["step", "nll", "seed"],
    ).properties(width=520, height=300, title=alt.Title("Training curves (noise = independent)",
                                                       subtitle="validation: 2048 spectra with the new noise, random layouts"))


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Old vs new model on old vs new noise

    - Same θ and planets in A / A_n / A_b (and ariel, F): **only the noise differs**.
    - `_n` = independent (ABC shapes), `_b` = broad shapes (not seen in training by either model).
    - Old model = slice 012 `out_st_s{0,1}` (trained on the old noise); new = this slice.
    """)


@app.cell
def _(NEW_DIR, OLD_DIR, PARAMS, json, np, pl):
    _models = {"old": OLD_DIR / "out_st_s{}", "new": NEW_DIR / "st_s{}"}
    _sets = ["A", "ariel", "F", "C", "C2", "A_n", "ariel_n", "F_n", "A_b", "ariel_b", "F_b"]
    _rows = []
    for _m, _p in _models.items():
        for _s in (0, 1):
            _d = json.loads((_p.parent / _p.name.format(_s) / "eval/summary.json").read_text())
            for _k in _sets:
                if _k not in _d["sets"]:
                    continue
                _x = _d["sets"][_k]
                _rows.append(dict(model=_m, seed=_s, set=_k, nll=_x["nll"], cov68=float(np.mean(_x["cov68"])),
                                  flagged=_x["D_frac_flagged"], D_err_rho=_x["D_err_spearman"], D_flag=_d["D_flag"],
                                  **{f"rmse {_n}": _v for _n, _v in zip(PARAMS, _x["rmse_rel_prior"])}))
    cross = pl.DataFrame(_rows)
    cross_mean = (cross.group_by("model", "set", maintain_order=True)
                  .agg(pl.exclude("seed").mean()).with_columns(pl.exclude("model", "set").round(2)))
    return (cross_mean,)


@app.cell
def _(BLUE, ORANGE, alt, cross_mean):
    _order = ["A", "ariel", "F", "C", "C2", "A_n", "ariel_n", "F_n", "A_b", "ariel_b", "F_b"]
    _base = alt.Chart(cross_mean).encode(
        alt.X("set:N", sort=_order, title="test set"), alt.XOffset("model:N", sort=["old", "new"]),
        alt.Color("model:N", scale=alt.Scale(domain=["old", "new"], range=[BLUE, ORANGE]), title="model"))
    _t = _base.mark_bar().encode(alt.Y("rmse T:Q", title="RMSE / prior sd, T"), tooltip=["model", "set", "rmse T", "rmse CO"])
    _rule = alt.Chart().mark_rule(strokeDash=[4, 3], color="#888").encode(y=alt.datum(1.0))
    _f = _base.mark_bar().encode(alt.Y("flagged:Q", title="fraction flagged (D > D_flag)"), tooltip=["model", "set", "flagged", "D_flag"])
    ((_t + _rule).properties(width=620, height=240, title=alt.Title(
        "T error: old vs new model", subtitle="mean of 2 seeds; dashed: the prior (no information); _b sets: old model not evaluated"))
     & _f.properties(width=620, height=200, title=alt.Title(
        "Flagged by member disagreement D", subtitle="threshold = 95 % of D on the model's own reference set (old: A, new: A_n)")))


@app.cell
def _(cross_mean, mo):
    mo.vstack([mo.md("**All numbers** (mean of 2 seeds; RMSE / prior sd per parameter; cov68: mean over parameters, ideal 0.68)"),
               mo.ui.table(cross_mean, page_size=25, selection=None)])


@app.cell
def _(mo):
    mo.md(r"""
    - **Old model on new noise: fails** (T RMSE/prior 1.15–1.46 > 1, NLL positive): it relied on σ.
    - **New model on new noise**: T 0.62 (A_n), 0.36 (ariel_n), ≈ the old model on the old noise (0.64, 0.39).
    - **New model on the old noise**: almost unchanged (A 0.64 → 0.67).
    - Calibrated: cov68 0.66–0.72.
    - D tracks the error better: Spearman ρ(D, error) −0.73…−0.79 on the new-noise sets (old model on A: −0.55).
    - **D_flag 0.99** (old 0.36): long D tail on A_n; 23–25 % of ariel_n flagged → to look at.
    - Broad shapes (unseen): RMSE +0.01–0.04, more flagged (F_b 18 % vs F_n 3 %) → D notices the unfamiliar shapes.
    """)


@app.cell
def _(NEW_DIR, np, pl):
    _a = np.load(NEW_DIR / "st_s0/eval/arrays.npz")
    d_rows = pl.concat([pl.DataFrame({"D": _a[f"{_k}__D"], "set": _k}) for _k in ("A_n", "ariel_n", "F_n", "F_b")]).filter(
        pl.col("D").is_finite())
    return (d_rows,)


@app.cell
def _(NEW_DIR, alt, d_rows, json, np, pl):
    _flag = json.loads((NEW_DIR / "st_s0/eval/summary.json").read_text())["D_flag"]
    _h = alt.Chart(d_rows.with_columns(pl.col("D").log10().alias("log10 D"))).mark_line().encode(
        alt.X("log10 D:Q", bin=alt.Bin(maxbins=60), title="log10 D (member disagreement)"),
        alt.Y("count():Q", title="spectra"), alt.Color("set:N", title=None))
    _r = alt.Chart().mark_rule(color="#888", strokeDash=[4, 3]).encode(x=alt.datum(float(np.log10(_flag))))
    (_h + _r).properties(width=560, height=280, title=alt.Title(
        "Member disagreement D (new model, seed 0)", subtitle=f"dashed: flag threshold D_flag = {_flag:.2f} (95 % on A_n)"))


@app.cell
def _(mo):
    mo.md(r"""
    ## Next

    - σ × k scan on the new model (reading rule: median T and CO move < 0.03 z for k = 0.5…2; flags ≤ 2× the k = 1 count).
    - WASP-39b with its **real** error bars (PRISM + MIRI), old vs new model.
    - Broad run (`runs/2026_12_15_noise_broad`, fixed per-bin cap): after Marco's OK.
    - What drives the long D tail on the new noise (SNR?).
    """)


if __name__ == "__main__":
    app.run()
