import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
    import os
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    _ = alt.data_transformers.disable_max_rows()

    # stored results only (no PLATON, no GPU); run outputs are gitignored: next to this notebook, or in another checkout
    RUN = next(r for r in (REPO, REPO.parent / "Exoplanets_Marco", REPO.parent / "Exoplanets_Marco_017")
               if (r / "runs/2026_12_18_platon_gaurav/out/ariel_bins.npz").exists()) / "runs/2026_12_18_platon_gaurav/out"
    GAURAV = REPO / "data/Gaurav"

    INK, GREY, BLUE, ORANGE = "#0b0b0b", "#9aa0a6", "#257de0", "#f47230"
    BINS = ["Ariel (ABC)", "Gaurav (spectres)"]
    bin_color = alt.Color("bins:N", title=None, scale=alt.Scale(domain=BINS, range=[BLUE, ORANGE]), legend=alt.Legend(orient="top"))

    def lam_x(field="lam:Q", domain=(0.47, 7.8)):
        return alt.X(field, title="wavelength (µm)", scale=alt.Scale(type="log", domain=list(domain), nice=False),
                     axis=alt.Axis(values=[v for v in (0.5, 0.6, 0.7, 0.8, 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 11) if v < domain[1]], format="~g"))

    return BINS, GAURAV, GREY, INK, RUN, alt, bin_color, lam_x, mo, np, pl


@app.cell
def _(GAURAV, RUN, np):
    his = np.load(GAURAV / "platon7_binned_spec.npy")
    his_params = np.load(GAURAV / "platon7_params.npy")
    rerun = np.load(RUN / "gaurav_nb/binned_by_spectres.npy")
    rerun_params = np.load(RUN / "gaurav_nb/platon7_params.npy")
    ab = dict(np.load(RUN / "ariel_bins.npz"))

    valid = np.isfinite(his).all(1)
    lam, ariel, mid = ab["lam"], ab["ariel"], ab["mid"]
    diff = np.full(his.shape, np.nan)
    diff[valid] = his[valid] - ab["on_ariel"][valid]
    feature = np.ptp(ab["on_ariel"], axis=1)
    in_sigma = np.abs(diff[valid]) / feature[valid, None] / ab["noise_over_feature"]
    width_ratio = np.diff(mid) / ab["width"]
    jwst = dict(np.load("data/wasp39b_jwst/wasp39b_with_edges.npz"))   # runs/2026_12_21_wasp39b_bins
    changed = np.abs(width_ratio - 1) > 0.01
    return (
        ab,
        ariel,
        changed,
        diff,
        feature,
        his,
        his_params,
        in_sigma,
        jwst,
        lam,
        mid,
        rerun,
        rerun_params,
        width_ratio,
    )


@app.cell
def _(changed, his, in_sigma, lam, mo, np, rerun):
    _same = np.array_equal(rerun.astype(his.dtype), his, equal_nan=True)
    _worst = np.argsort(-np.median(in_sigma, 0))[:3]
    _w = ", ".join(f"{lam[i]:.2f}" for i in sorted(_worst))
    mo.md(f"""
    # Gaurav's PLATON data: reproduced, and its bins compared with Ariel's

    *Slice 017, 2026-12-21. Scripts: `runs/2026_12_18_platon_gaurav/`.*

    - **Reproduced:** his notebook + his binning step give his file **{"bit for bit" if _same else "NOT EXACTLY"}** ({len(his):,} spectra × 52 bins). [section 1]
    - **Same 52 bin centers as Ariel, but not the same bins:** he passes only the centers; the package `spectres` guesses the edges. **{changed.sum()} of 52 bins** get another width. [sections 2, 3]
    - **It matters in a few bins:** largest typical change at {_w} µm, **{np.sort(np.median(in_sigma, 0))[-3]:.1f}–{np.median(in_sigma, 0).max():.1f} σ** of typical Ariel noise. [section 4]
    - **Fix:** average his R = 1000 spectra over the real edges; no new PLATON run needed.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Reproducing his file

    1. **Spectra:** his `model_gen.ipynb`, code unchanged except the input path (`taurex_params_clean.npy`, not sent → `platon7_params.npy`, the same parameters according to Gaurav) → R = 1000, 0.4–10 µm
    2. **Binning:** his snippet (message of 2026-12-20)

    ```python
    from spectres import spectres_numba
    binned_models = spectres_numba(binned_wv, platon_wv*1e6, platon_spec)
    ```

    `spectres` works in float64, his file is stored in float32, so we round to float32 before comparing.
    """)


@app.cell
def _(his, his_params, mo, np, pl, rerun, rerun_params):
    _r = rerun.astype(his.dtype)
    _nan_h, _nan_r = np.isnan(his).any(1), np.isnan(_r).any(1)
    _ok = ~_nan_h & ~_nan_r
    _rows = [
        ("Input parameters", f"{his_params.shape[0]:,} × {his_params.shape[1]}", np.array_equal(his_params, rerun_params)),
        ("Failed spectra (NaN rows)", f"{_nan_h.sum()} his, {_nan_r.sum()} rerun", np.array_equal(_nan_h, _nan_r)),
        ("Binned depths, every bit", f"{(_r[_ok] == his[_ok]).sum():,} of {his[_ok].size:,} equal", _r[_ok].tobytes() == his[_ok].tobytes()),
        ("Largest difference", f"{np.abs(_r[_ok] - his[_ok]).max():g}", bool((_r[_ok] == his[_ok]).all())),
    ]
    mo.ui.table(pl.DataFrame([dict(check=a, result=b, identical="✓ yes" if c else "✗ NO") for a, b, c in _rows]), selection=None, show_download=False)


@app.cell
def _(his_params, mo, np):
    _p = his_params
    _names = ["R⋆ (R☉)", "R_p (R_J)", "M_p (M_J)", "T (K)", "log X H₂O", "log X CH₄", "log X CO", "log X CO₂", "log X NH₃"]
    _note = {5: f"above 2000 K at most {_p[_p[:, 3] > 2000, 5].max():.1f}", 8: f"above 1600 K at most {_p[_p[:, 3] > 1600, 8].max():.1f}"}
    _lines = [
        "### All settings of his run", "",
        f"**Planets** ({len(_p):,} rows, in the column order of his file; ranges read from the file, the code that drew them was not sent)", "",
        "| parameter | min | median | max | note |", "|---|---|---|---|---|",
        *(f"| {_n} | {_p[:, _j].min():.4g} | {np.median(_p[:, _j]):.4g} | {_p[:, _j].max():.4g} | {_note.get(_j, '')} |" for _j, _n in enumerate(_names)),
    ]
    mo.md("\n".join(_lines))


@app.cell
def _(mo):
    mo.md(r"""
    **Set by him** (`model_gen.ipynb`)

    | setting | value | PLATON default |
    |---|---|---|
    | gases with opacity, `include_opacities` | H₂O, CH₄, CO, CO₂, NH₃ | 14 gases |
    | background gas | H₂ + He fill the rest, He/H₂ = 0.17 (number ratio) | – |
    | chemistry, `logZ`, `CO_ratio` | `None`, `None`: free, constant with height (`gases`, `vmrs`) | 0, 0.53: equilibrium |
    | temperature profile | isothermal | – (must be given) |
    | pressure grid | 0.1 Pa (10⁻⁶ bar) to 10⁶ Pa (10 bar), 100 layers, log-spaced | – (must be given) |
    | radius defined at, `ref_pressure` | **10⁶ Pa (10 bar)** | 10⁵ Pa (1 bar) |
    | H⁻ absorption, `add_H_minus_absorption` | **off** (no effect: it needs H and electrons among the gases) | on |
    | gas absorption, `add_gas_absorption` | on | on |
    | collision-induced absorption, `add_collisional_absorption` | on (H₂–H₂, H₂–He) | on |
    | Rayleigh scattering, `add_scattering` | on | on |
    | opacity sampling, `downsample` | 1 = full R = 20,000 | 1 |
    | output bins | 0.4–10 µm, R = 1000, 3221 bins | no binning |
    | precision | 32 bit (`JAX_ENABLE_X64 = False`) | 32 bit |
    | failed planets | row of NaN | error |
    """)


@app.cell
def _(mo):
    mo.md(r"""
    **Not set by him → PLATON 7.0 defaults** (read from the function signatures)

    | setting | default | meaning here |
    |---|---|---|
    | `cloudtop_pressure`, `cloud_fraction` | ∞, 1 | no clouds |
    | `scattering_factor`, `scattering_slope`, `scattering_ref_wavelength` | 1, 4, 1 µm | pure Rayleigh, no haze |
    | `ri`, `number_density` | `None`, 0 | no Mie particles |
    | `part_size`, `part_size_std`, `frac_scale_height` | 1 µm, 0.5, 1 | unused without particles |
    | `T_star` | `None` | bins not weighted with the star's spectrum; "unbound" check uses the Sun, 5772 K |
    | `T_het`, `het_cov_frac`, `T_het2`, `het2_cov_frac` | `None` | no star spots |
    | `stellar_blackbody`, `stellar_grid`, `logg_star`, `feh_star` | `False`, `None`, 4.5, 0 | unused without `T_star` |
    | `custom_abundances`, `include_condensation`, `P_quench` | `None`, `True`, 10⁻⁹⁹ Pa | unused with free chemistry |
    | `zero_opacities` | `[]` | no gas switched off |
    | `min_abundance`, `min_cross_sec` | 10⁻⁹⁹, 10⁻⁹⁹ | lower limits, only for numerics |
    | `throughputs` (of the bins) | `None` | every wavelength in a bin counts the same |
    | `full_output` | `False` | only wavelengths and depths returned |

    - **Constants of PLATON:** R☉ = 6.957 × 10⁸ m, R_J = 7.1492 × 10⁷ m, M_J = 1.89819 × 10²⁷ kg
    - **Binning to 52 bins:** `spectres_numba` with its defaults (`spec_errs=None`, `fill=0`)
    - **Our rerun:** PLATON 7.0 (commit `d1cff72`), `spectres` 3.0.0. His own versions are *not known*; the results are identical
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Where do the bins come from?

    ### Ariel

    - From the **public Ariel Big Challenge (ABC) database**: Changeat & Yip 2023, [arXiv:2206.14633](https://arxiv.org/abs/2206.14633), [Zenodo 6770103](https://zenodo.org/records/6770103)
    - `observations.hdf5` holds for every planet `instrument_wlgrid` (centers) **and `instrument_width`** (widths); the same for all 105,887 spectra
    - Edges = center ± width / 2. They match **Ariel's instruments at Tier 2 resolution** (ArielRad paper, Mugnai et al. 2020, [arXiv:2009.07824](https://arxiv.org/abs/2009.07824)):

    | instrument | range (µm) | bins | resolution |
    |---|---|---|---|
    | VISPhot, FGS1, FGS2 | 0.5–0.6, 0.6–0.8, 0.8–1.1 | 3 | photometers, one bin each |
    | NIRSpec | 1.10–1.95 | 6 | R ≈ 10 |
    | AIRS-CH0 | 1.95–3.90 | 33 | R ≈ 50 |
    | AIRS-CH1 | 3.90–7.80 | 10 | R ≈ 15 |

    - **Our `wavelengths.npy` (= his `wavelength_binned.npy`) has only the centers.** The widths were never in that file, so he could not know them.

    ### All binnings and their sources

    | binning | bins | range (µm) | where the edges come from | source |
    |---|---|---|---|---|
    | **Ariel (ABC)** | 52 | 0.50–7.51 | published: center ± width / 2 | Changeat & Yip 2023, [arXiv:2206.14633](https://arxiv.org/abs/2206.14633); data [Zenodo 6770103](https://zenodo.org/records/6770103) |
    | **Gaurav** | 52 | 0.48–7.51 | made by `spectres`: halfway between the Ariel centers | Gaurav's message, 2026-12-20; `spectres`: Carnall 2017, [arXiv:1705.05165](https://arxiv.org/abs/1705.05165) |
    | **JWST NIRSpec PRISM** (WASP-39b) | 207 | 0.53–5.36 | *reconstructed by us*: only the centers are published; whole detector pixels, checked with the published light curves | Rustamkulov et al. 2023, [Nature 614, 659](https://doi.org/10.1038/s41586-022-05677-y) (FIREFLy reduction); data [Zenodo 7388032](https://zenodo.org/records/7388032) |
    | **JWST MIRI LRS** (WASP-39b) | 26 | 5.0–11.5 | published: center ± half width | Powell et al. 2024, [Nature 626, 979](https://doi.org/10.1038/s41586-024-07040-9) (Tiberius reduction); data [Zenodo 10055845](https://zenodo.org/records/10055845) |

    - JWST bins = those of **our WASP-39b spectrum** (`observation_wasp39b.npy`), not a fixed JWST grid: every reduction chooses its own. Details: `runs/2026_12_21_wasp39b_bins/`
    """)


@app.cell
def _(
    BINS,
    GREY,
    alt,
    ariel,
    bin_color,
    changed,
    jwst,
    lam,
    lam_x,
    mid,
    mo,
    np,
    pl,
):
    _dom = (0.47, 11.8)
    _d = pl.concat([
        pl.DataFrame(dict(bin=np.arange(52), center=lam, lo=_lo, hi=_hi, changed=changed)).with_columns(
            bins=pl.lit(_n), row=pl.col("bin").mod(2).cast(pl.String))
        for _n, _lo, _hi in ((BINS[0], ariel[0], ariel[1]), (BINS[1], mid[:-1], mid[1:]))])
    _tip = ["bins:N", alt.Tooltip("center:Q", format=".3f"), alt.Tooltip("lo:Q", title="from", format=".3f"), alt.Tooltip("hi:Q", title="to", format=".3f")]
    _bars = alt.Chart().mark_bar(height=13, stroke="white", strokeWidth=1).encode(
        x=lam_x("lo:Q", _dom), x2="hi:Q", y=alt.Y("row:N", title=None, axis=None),
        color=alt.condition("datum.changed", bin_color, alt.value("#c4c8cd")), tooltip=_tip)
    # shading: everything covered by a differing bin in either set, overlapping stretches merged
    _spans = []
    for _lo, _hi in sorted((min(ariel[0, i], mid[i]), max(ariel[1, i], mid[i + 1])) for i in np.where(changed)[0]):
        if _spans and _lo <= _spans[-1][1]:
            _spans[-1][1] = max(_spans[-1][1], _hi)
        else:
            _spans.append([_lo, _hi])
    _shade = alt.Chart(pl.DataFrame(_spans, schema=["lo", "hi"], orient="row")).mark_rect(color="#ffe9a8", opacity=0.7).encode(x=lam_x("lo:Q", _dom), x2="hi:Q")
    _edges = alt.Chart(pl.DataFrame(dict(lam=[1.1, 1.95, 3.9]))).mark_rule(color=GREY, strokeDash=[4, 4]).encode(x=lam_x("lam:Q", _dom))
    _chart = alt.layer(_bars, data=_d).properties(width=1000, height=46)
    _rows = [
        (_shade + _chart.transform_filter(alt.datum.bins == b) + _edges).properties(width=1000, height=46, title=alt.Title(b, anchor="start"))
        for b in BINS]
    for _k, _name, _col in ((0, "JWST NIRSpec PRISM (WASP-39b)", "#00a383"), (1, "JWST MIRI LRS (WASP-39b)", "#8a4fd0")):
        _m = jwst["instrument"] == _k
        _j = pl.DataFrame(dict(center=jwst["lam"][_m], lo=jwst["lo"][_m], hi=jwst["hi"][_m], row=[str(i % 2) for i in range(_m.sum())]))
        _rows.append(alt.Chart(_j).mark_bar(height=13, color=_col).encode(
            x=lam_x("lo:Q", _dom), x2="hi:Q", y=alt.Y("row:N", title=None, axis=None), tooltip=_tip[1:],
        ).properties(width=1000, height=46, title=alt.Title(f"{_name}: {_m.sum()} bins", anchor="start")))
    mo.vstack([
        mo.md("""
    ## 3. The sets of bins side by side

    - `spectres` puts every edge **halfway between two centers**. Right for evenly spaced bins, wrong **where one instrument ends and the next begins** (dashed lines) and for the photometers
    - **Colored on yellow = the 9 bins whose width differs** (by more than 1 %) · gray = same width · neighboring bins alternate between two rows
    - **JWST** (green, purple) for comparison: the bins of our WASP-39b spectrum, about as wide as Ariel's near 2 µm, 2–4× finer at 1.1–1.9 and 2.8–3.7 µm, > 8× finer below 1.1 and at 4–5.4 µm. PRISM and MIRI overlap at 5.0–5.4 µm
    """),
        alt.vconcat(*_rows, spacing=8)])


@app.cell
def _(BINS, INK, alt, ariel, changed, lam, mid, mo, np, pl):
    # every bin on its own scale: 0 = short-wavelength edge, 1 = long-wavelength edge of the Ariel bin
    _kinds = ["in both", f"only {BINS[0]}: he misses it", f"only {BINS[1]}: he adds it"]
    _parts, _labels = [], []
    for _i in np.where(changed)[0]:
        _a, _b, _g, _h = ariel[0, _i], ariel[1, _i], mid[_i], mid[_i + 1]
        _w, _name = _b - _a, f"{lam[_i]:.2f} µm"
        _pieces = [(_kinds[0], max(_a, _g), min(_b, _h)), (_kinds[1], _a, _g), (_kinds[1], _h, _b), (_kinds[2], _g, _a), (_kinds[2], _b, _h)]
        _parts += [dict(bin=_name, kind=_k, lo=_l, hi=_r, x=(_l - _a) / _w, x2=(_r - _a) / _w) for _k, _l, _r in _pieces if _r > _l]
        _miss, _add = (sum(_r - _l for _k, _l, _r in _pieces if _k == _n and _r > _l) / _w for _n in _kinds[1:])
        _labels.append(dict(bin=_name, text=f"misses {_miss:.0%}, adds {_add:.0%}"))
    _y = alt.Y("bin:N", sort=None, title="bin center", axis=alt.Axis(labelFontSize=12))
    _sx = alt.Scale(domain=[-0.75, 3.6], nice=False)
    _ax = alt.Axis(values=[-0.5, 0, 0.5, 1, 1.5, 2, 2.5], format="~g")
    _bars = alt.Chart(pl.DataFrame(_parts)).mark_bar(height=18, stroke="white", strokeWidth=1).encode(
        x=alt.X("x:Q", title="position in the Ariel bin (0 = short-wavelength edge, 1 = long-wavelength edge)", scale=_sx, axis=_ax), x2="x2:Q", y=_y,
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=_kinds, range=["#d3d6da", "#257de0", "#f47230"]), legend=alt.Legend(orient="top", labelLimit=400)),
        tooltip=["bin:N", "kind:N", alt.Tooltip("lo:Q", title="from (µm)", format=".3f"), alt.Tooltip("hi:Q", title="to (µm)", format=".3f")])
    _frame = alt.Chart(pl.DataFrame(dict(x=[0.0, 1.0]))).mark_rule(color=INK, strokeDash=[4, 4]).encode(x="x:Q")
    _text = alt.Chart(pl.DataFrame(_labels)).mark_text(align="left", color=INK, fontSize=12).encode(x=alt.datum(2.7), y=_y, text="text:N")
    mo.vstack([
        mo.md("""
    ### Where exactly the 9 bins differ

    - Each bin stretched so that the **Ariel bin runs from 0 to 1** (dashed lines)
    - **Blue** = light Ariel collects but his bin leaves out · **orange** = light his bin takes from outside · percent of the Ariel width
    """),
        (_bars + _frame + _text).properties(width=1000, height=300)])


@app.cell
def _(ariel, changed, in_sigma, lam, mid, mo, np, pl, width_ratio):
    _why = {0: "end of the grid: width taken from the neighbor", 1: "shifted to the red", 2: "misses 0.80–0.83 and 1.05–1.10 µm", 3: "reaches into FGS2",
            8: "red end cut off", 9: "reaches into NIRSpec", 41: "stretched over the gap to the next bin", 42: "stretched into the gap", 51: "end of the grid"}
    _i = np.where(changed | (np.median(in_sigma, 0) > 0.5))[0]
    mo.ui.table(pl.DataFrame([{
            "center (µm)": f"{lam[i]:.2f}", "Ariel bin": f"{ariel[0, i]:.3f} – {ariel[1, i]:.3f}", "Gaurav's bin": f"{mid[i]:.3f} – {mid[i + 1]:.3f}",
            "width, his / Ariel": f"{width_ratio[i]:.2f}", "what happens": _why.get(int(i), ""),
            "typical change (σ)": f"{np.median(in_sigma[:, i]):.2f}"} for i in _i]), selection=None, show_download=False, page_size=20)


@app.cell
def _(ariel, changed, mid, mo, np):
    mo.md(f"""
    - The other bins have the same width but are **shifted slightly to the red**: at most {np.abs(mid[:-1] - ariel[0])[~changed].max() * 1e3:.0f} nm (centers are evenly spaced in log λ, halfway is computed in λ)
    - Ariel's bins overlap a little at the photometers and leave a gap at {ariel[1, 41]:.2f}–{ariel[0, 42]:.2f} µm; `spectres` can do neither
    """)


@app.cell
def _(GREY, INK, alt, changed, in_sigma, lam, lam_x, mo, np, pl):
    _d = pl.DataFrame(dict(lam=lam, median=np.median(in_sigma, 0), q95=np.quantile(in_sigma, 0.95, axis=0), changed=changed))
    _y = alt.Y("median:Q", title="|change| / typical Ariel noise σ", scale=alt.Scale(type="log", domain=[3e-4, 10]), axis=alt.Axis(values=[0.001, 0.01, 0.1, 1, 10], format="~g"))
    _tip = [alt.Tooltip("lam:Q", title="center (µm)", format=".2f"), alt.Tooltip("median:Q", format=".3f"), alt.Tooltip("q95:Q", title="95 %", format=".2f")]
    _c = alt.Color("kind:N", title=None, scale=alt.Scale(domain=["width differs", "same width, shifted"], range=[INK, GREY]), legend=alt.Legend(orient="top"))
    _base = alt.Chart(_d).transform_calculate(kind="datum.changed ? 'width differs' : 'same width, shifted'")
    _bar = _base.mark_rule(strokeWidth=2).encode(x=lam_x(), y=_y, y2="q95:Q", color=_c, tooltip=_tip)
    _pt = _base.mark_point(filled=True, size=70, opacity=1).encode(x=lam_x(), y=_y, color=_c, tooltip=_tip)
    _one = alt.Chart(pl.DataFrame(dict(y=[1.0]))).mark_rule(color=GREY, strokeDash=[4, 4]).encode(y="y:Q")
    _big = _d.filter(pl.col("median") > 0.4)
    _txt = alt.Chart(_big).mark_text(align="left", dx=7, dy=3, color=INK).encode(x=lam_x(), y=_y, text=alt.Text("lam:Q", format=".2f"))
    _k = in_sigma.max(1)
    mo.vstack([
        mo.md(f"""
    ## 4. How much do the spectra change?

    - Same R = 1000 spectra, averaged once over his bins and once over Ariel's: **only the bins differ**
    - Point = median planet, line up to the 95 % planet. **{(_k > 1).mean():.0%} of the spectra** change by more than 1 σ in at least one bin
    - Matters: **0.70, 0.95, 1.16 µm** (and 1.88 µm for some planets). The wide bin at 3.72 µm changes too, but the noise is larger there
    - *σ:* his planets have no noise, so we take (noise / feature size) of the median ABC planet, per bin. A yardstick, not the noise of these planets
    """),
        (_one + _bar + _pt + _txt).properties(width=1000, height=300)])


@app.cell
def _(
    BINS,
    GREY,
    ab,
    alt,
    ariel,
    bin_color,
    diff,
    feature,
    his,
    his_params,
    lam,
    lam_x,
    mid,
    mo,
    np,
    pl,
):
    def _planet(k, name):
        _r = int(ab["ex_rows"][k])
        _m = (ab["wl"] > 0.47) & (ab["wl"] < 7.8)
        _fine = pl.DataFrame(dict(lam=ab["wl"][_m], depth=1e6 * ab["ex_spec"][k].astype(float)[_m]))
        _b = pl.concat([pl.DataFrame(dict(center=lam, lo=_lo, hi=_hi, depth=1e6 * _v.astype(float))).with_columns(bins=pl.lit(_n))
                        for _n, _lo, _hi, _v in ((BINS[0], ariel[0], ariel[1], ab["on_ariel"][_r]), (BINS[1], mid[:-1], mid[1:], his[_r]))])
        _y = alt.Y("depth:Q", title="transit depth (ppm)", scale=alt.Scale(zero=False))
        _l = alt.Chart(_fine).mark_line(color=GREY, strokeWidth=1, opacity=0.6).encode(x=lam_x(), y=_y)
        _s = alt.Chart(_b).mark_rule(strokeWidth=4).encode(x=lam_x("lo:Q"), x2="hi:Q", y=_y, color=bin_color)
        _d = pl.DataFrame(dict(lam=lam, d=1e6 * diff[_r]))
        _e = alt.Chart(_d).mark_rule(strokeWidth=3, color="#0b0b0b").encode(x=lam_x(), y=alt.Y("d:Q", title="his − Ariel (ppm)"), y2=alt.datum(0))
        _z = alt.Chart(pl.DataFrame(dict(y=[0]))).mark_rule(color=GREY).encode(y="y:Q")
        _p = his_params[_r]
        _i = int(np.abs(diff[_r]).argmax())
        return [mo.md(f"""
    **{name}** (row {_r})

    - T = {_p[3]:.0f} K, R_p = {_p[1]:.2f} R_J, M_p = {_p[2]:.2f} M_J, R⋆ = {_p[0]:.2f} R☉; log X: H₂O {_p[4]:.1f}, CH₄ {_p[5]:.1f}, CO {_p[6]:.1f}, CO₂ {_p[7]:.1f}, NH₃ {_p[8]:.1f}
    - Largest change: **{1e6 * diff[_r, _i]:+.0f} ppm at {lam[_i]:.2f} µm**, {abs(diff[_r, _i]) / feature[_r]:.0%} of the feature size ({1e6 * feature[_r]:.0f} ppm)
    """), alt.vconcat((_l + _s).properties(width=1000, height=260), (_z + _e).properties(width=1000, height=90), spacing=6)]

    mo.vstack([
        mo.md("**Three planets, ranked by their largest change.** Gray: PLATON at R = 1000. Where the two bins lie on each other only the upper color is visible"),
        *_planet(0, "Typical planet"), *_planet(1, "Strong change (90 %)"), *_planet(2, "Very strong change (99 %)")])


if __name__ == "__main__":
    app.run()
