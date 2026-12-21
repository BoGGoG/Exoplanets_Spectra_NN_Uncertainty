import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
    import importlib.util
    import json
    import os
    import sys
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    REPO = Path(__file__).resolve().parents[1]
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))

    # numpy only: the notebook never imports PLATON or JAX and needs no GPU
    from source_jax.platon_sim import store

    _ = alt.data_transformers.disable_max_rows()

    # run outputs are gitignored: next to this notebook, or in the main checkout / the worktree of the slice
    OUT = next(r for r in (REPO, REPO.parent / "Exoplanets_Marco", REPO.parent / "Exoplanets_Marco_017")
               if (r / "runs/2026_12_16_platon_abc/out/compare.npz").exists()) / "runs"

    _spec = importlib.util.spec_from_file_location("abc_score", REPO / "runs/2026_12_16_platon_abc/score.py")
    score = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(score)

    INK, GREY, BLUE, ORANGE, AQUA = "#0b0b0b", "#9aa0a6", "#257de0", "#f47230", "#00b894"
    GASES = list(score.GASES)
    return (
        AQUA,
        BLUE,
        GASES,
        GREY,
        INK,
        ORANGE,
        OUT,
        alt,
        json,
        mo,
        np,
        pl,
        score,
        store,
    )


@app.cell
def _(alt):
    def lam_x(field="lam:Q"):
        """Log wavelength axis with fixed ticks."""
        return alt.X(field, title="wavelength (µm)", scale=alt.Scale(type="log", domain=[0.49, 7.8], nice=False),
                     axis=alt.Axis(values=[0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7], format="~g"))

    return (lam_x,)


@app.cell
def _(mo):
    mo.md(r"""
    # PLATON 7 as our simulator

    *Slice 017, 2026-12-16. Code: `source_jax/platon_sim/`.*

    - **Why:** ABC (TauREx) is realistic but a fixed set; our generator of slice 011 is unlimited but made up. PLATON can be **both realistic and unlimited**.
    - **Works:** its spectra agree with ABC, typical difference **0.4 σ** (made-up generator: 4.3 σ). [section 2]
    - **Fast:** **0.17 ms** per spectrum on the GPU, 100,000 spectra in 17 s. [section 3]
    - **Data sets:** one command; pilot of 10,000 spectra looks like ABC. [section 4]
    - **Weak spots:** CH₄ near 0.95 µm, CO₂ at 4.3 µm; nothing above 4000 K. [sections 2, 5]

    σ = the noise of the ABC spectra (Ariel).
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. From a planet to a spectrum

    - One planet (1200 K, 1.2 R_J, 0.6 M_J, Sun-like star); **change one thing at a time**
    - Hotter → puffier atmosphere → larger features · more gas → deeper bands · clouds cut off the bottom
    """)


@app.cell
def _(AQUA, BLUE, ORANGE, OUT, alt, lam_x, pl):
    _howto = pl.read_csv(OUT / "2026_12_16_platon_pilot/out/howto.csv")

    def _panel(change):
        _d = _howto.filter(pl.col("change") == change)
        _v = _d["value"].unique(maintain_order=True).to_list()
        return alt.Chart(_d).mark_line(strokeWidth=2).encode(
            x=lam_x(), y=alt.Y("depth:Q", title="transit depth (ppm)", scale=alt.Scale(zero=False)),
            color=alt.Color("value:N", title=change, sort=_v, scale=alt.Scale(domain=_v, range=[BLUE, ORANGE, AQUA])),
        ).properties(width=480, height=220, title=f"Effect of {change}")

    alt.concat(*[_panel(_c) for _c in _howto["change"].unique(maintain_order=True)], columns=2).resolve_scale(color="independent")


@app.cell
def _(OUT, np, score):
    # 500 ABC planets recomputed with PLATON; the 6 that PLATON rejects (unbound) are left out
    _c = score.load(OUT / "2026_12_16_platon_abc/out/compare.npz")
    _ok = np.isfinite(_c["platon"]).all(1)
    cmp = {k: (v[_ok] if v.shape[:1] == _ok.shape else v) for k, v in _c.items()}
    rms = score.rms_sigma(cmp["platon"], cmp["abc"], cmp["noise"])
    diff = score.shape(cmp["platon"], cmp["abc"], cmp["noise"]) / cmp["noise"]
    return cmp, diff, rms


@app.cell
def _(GASES, cmp, mo, np, rms, score):
    _n, _abc, _p = cmp["noise"], cmp["abc"], cmp["platon"]
    _matters = np.stack([score.rms_sigma(cmp[f"no_{g}"], _p, _n) > 1 for g in GASES], 1)
    _slope = np.median(score.slope(_p, _abc, _n))
    _off = np.median(score.wmean(_p - _abc, _n)[:, 0] / score.depth_of_one_h(cmp))
    _gas = " · ".join(f"{g} {np.median(rms[_matters[:, j]]):.2f}" for j, g in enumerate(GASES))
    mo.md(rf"""
    ## 2. Is it right? PLATON against ABC

    - Same planets, same gases, same 52 bins: **{len(rms)} ABC planets** recomputed (6 more rejected as too puffy)
    - Limits were fixed **before** the comparison:

    | check | good if | PLATON |
    |---|---|---|
    | typical difference | ≤ 0.5 σ | **{np.median(rms):.2f} σ** |
    | strength of the features / ABC | 0.95–1.05 | **{_slope:.3f}** |
    | constant offset (scale heights) | ≤ 0.5 | **{_off:.2f}** |
    | typical difference where a gas matters | ≤ 0.5 σ | {_gas} |

    - Only **CH₄** is slightly above; {100 * np.mean(rms > 1.5):.0f} % of the planets differ by more than 1.5 σ
    - The rule does catch mistakes: forgetting helium gives {np.median(score.rms_sigma(cmp["no_He"], _abc, _n)):.2f} σ and features {100 * (np.median(score.slope(cmp["no_He"], _abc, _n)) - 1):.0f} % too strong
    """)


@app.cell
def _(mo):
    mo.md("""
    **Ten planets, from best to worst agreement**

    - Chosen by rank, not by hand: evenly spaced over all planets sorted by their difference
    - Top: PLATON (blue) and ABC ± σ (black) · bottom: difference in σ, gray = within ± 1 σ
    """)


@app.cell
def _(BLUE, GASES, INK, alt, cmp, diff, lam_x, np, pl, rms):
    def _panel(rank):
        _i = np.argsort(rms)[rank]
        _d = pl.DataFrame(dict(lam=cmp["lam"], abc=1e6 * cmp["abc"][_i], lo=1e6 * (cmp["abc"] - cmp["noise"])[_i], hi=1e6 * (cmp["abc"] + cmp["noise"])[_i],
                               platon=1e6 * cmp["platon"][_i], diff=diff[_i])).with_columns(s1=pl.lit("PLATON"), s2=pl.lit("ABC ± σ"))
        _b = alt.Chart(_d).encode(x=lam_x())
        _y = alt.Scale(zero=False)
        _key = alt.Scale(domain=["PLATON", "ABC ± σ"], range=[BLUE, INK])
        _name = {0: " (best)", len(rms) - 1: " (worst)"}.get(rank, "")
        _gas = " · ".join(f"{g} {v:.1f}" for g, v in zip(GASES, cmp["theta"][_i, 1:]))
        _title = alt.Title(f"Planet {rank + 1} of {len(rms)}{_name}: typical difference {rms[_i]:.2f} σ",
                           subtitle=f"T = {cmp['theta'][_i, 0]:.0f} K · log X: {_gas}", anchor="start")
        _top = (_b.mark_line(strokeWidth=2).encode(y=alt.Y("platon:Q", title="transit depth (ppm)", scale=_y), color=alt.Color("s1:N", scale=_key, title=None))
                + _b.mark_rule().encode(y=alt.Y("lo:Q", scale=_y), y2="hi:Q", color=alt.Color("s2:N", scale=_key, title=None))
                + _b.mark_point(filled=True, size=25).encode(y=alt.Y("abc:Q", scale=_y), color=alt.Color("s2:N", scale=_key, title=None))
                ).properties(width=560, height=210, title=_title)
        _low = (alt.Chart(pl.DataFrame({"a": [-1], "b": [1]})).mark_rect(color="#e1e0d9", opacity=0.7).encode(y=alt.Y("a:Q", title="difference (σ)"), y2="b:Q")
                + _b.mark_line(color=BLUE, point=alt.OverlayMarkDef(color=BLUE, size=15), strokeWidth=1).encode(y="diff:Q")).properties(width=560, height=80)
        return alt.vconcat(_top, _low, spacing=6)

    alt.concat(*[_panel(round(_r)) for _r in np.linspace(0, len(rms) - 1, 10)], columns=2)


@app.cell
def _(BLUE, alt, cmp, diff, lam_x, mo, np, pl):
    _q = np.quantile(diff, [0.05, 0.5, 0.95], axis=0)
    _d = pl.DataFrame(dict(lam=cmp["lam"], lo=_q[0], median=_q[1], hi=_q[2]))
    _b = alt.Chart(_d).encode(x=lam_x())
    _band = _b.mark_area(color=BLUE, opacity=0.2).encode(y=alt.Y("lo:Q", title="PLATON − ABC (σ)"), y2="hi:Q")
    _line = _b.mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(color=BLUE, size=25)).encode(
        y="median:Q", tooltip=[alt.Tooltip(f"{k}:Q", format=".2f") for k in ("lam", "median", "lo", "hi")])
    _text = alt.Chart(pl.DataFrame(dict(lam=[0.97, 4.4], y=[float(_q[0, 2]), float(_q[0, np.argmin(abs(cmp["lam"] - 4.31))])], t=["CH4", "CO2"]))).mark_text(
        align="left", dx=6).encode(x=lam_x(), y="y:Q", text="t:N")
    mo.vstack([
        mo.md("""
    **Where do they differ?** Line = median planet, band = 90 % of the planets

    - **CH₄, 0.95 µm:** PLATON absorbs too little; its CH₄ data is *zero* below about 0.8 µm
    - **CO₂, 4.3 µm:** peak a bit too low when there is much CO₂
    - Not caused by our settings (bin edges, layers, pressure range). Other molecular data is the *likely* reason, not confirmed
    """),
        (_band + _line + _text).properties(width=900, height=260)])


@app.cell
def _(OUT, json, pl):
    bench = pl.DataFrame([json.loads(_l) for _l in (OUT / "2026_12_16_platon_benchmark/out/results.jsonl").read_text().splitlines()], infer_schema_length=None)
    return (bench,)


@app.cell
def _(BLUE, GREY, alt, bench, mo, pl):
    _rows = [("PLATON's own function, CPU", "public_ariel", "cpu"), ("PLATON's own function, GPU", "public_ariel", "gpu"),
             ("batched, 8 per call", "map_ariel_8", "gpu"), ("batched, 32 per call", "map_ariel_32", "gpu"), ("batched, 128 per call", "map_ariel_128", "gpu"),
             ("batched, 512 per call", "map_ariel_512", "gpu"), ("batched 128, 14 gases", "map_ours_14gases_128", "gpu"),
             ("batched 128, T–P profile", "map_ours_tp_128", "gpu"), ("made-up generator (011), 512", "generator011_ariel_512", "gpu")]
    _ms = {(r["name"], r["backend"]): r["ms_per_spectrum"] for r in bench.iter_rows(named=True)}
    _d = pl.DataFrame([dict(what=w, ms=_ms[(n, b)], ours=n.startswith("map")) for w, n, b in _rows])
    _b = alt.Chart(_d).encode(y=alt.Y("what:N", sort=None, title=None, axis=alt.Axis(labelLimit=300)),
                              x=alt.X("ms:Q", title="ms per spectrum (log scale)", scale=alt.Scale(type="log", domain=[0.003, 100]), axis=alt.Axis(values=[0.01, 0.1, 1, 10, 100], format="~g")))
    _c = _b.mark_point(filled=True, size=110).encode(color=alt.condition("datum.ours", alt.value(BLUE), alt.value(GREY)), tooltip=["what:N", alt.Tooltip("ms:Q", format=".3f")])
    _t = _b.mark_text(align="left", dx=10).encode(text=alt.Text("ms:Q", format=".2~g"))
    mo.vstack([
        mo.md("""
    ## 3. How fast is it?

    - PLATON has no batch mode → we wrote one (`platon_sim/forward.py`); **same numbers as PLATON** (to 1e-5), **11× faster**; blue = ours
    - 100,000 spectra: **17 s** · 1 million: **3 min** · all-new spectra for a 100k-step run (51 million): **2.4 h**
    - 1.1 GB of GPU memory. The spectra run one after another on the GPU; truly in parallel is *slower* and runs out of memory at 16
    """),
        (_c + _t).properties(width=700, height=270)])


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Making a data set

    ```bash
    python -m source_jax.platon_sim.generate --config runs/2026_12_16_platon_pilot/config.toml
    ```

    - **Pilot:** 10,000 spectra in 12 s; real ABC planets (T ≤ 4000 K), five gases, no clouds
    - **Stored at R = 2,500** (28 kB per spectrum), computed at R = 20,000. Error < 0.1 σ for 99 % of the bins, up to layouts of R = 300
    - **No noise and no bins inside:** both are added in training, so one set works for every binning
    - 1.2 % of the draws rejected (atmosphere not bound) → very puffy planets are slightly rarer than in ABC
    """)


@app.cell
def _(OUT, json, np, store):
    _dir = OUT / "2026_12_16_platon_pilot/out/data"
    pilot_edges = np.array(json.loads((_dir / "meta.json").read_text())["edges_um"])
    pilot_depth = np.concatenate([np.load(f)["depth"] for f in sorted(_dir.glob("shard_*.npz"))])
    _z = np.load("data/abc/abc_level1.npz")
    abc_lam, _w = _z["lam"][0], _z["width"][0]
    abc_depth = _z["depth"][_z["planet_temp_model"] <= 4000]
    pilot_binned = store.rebin(pilot_edges, pilot_depth, abc_lam - _w / 2, abc_lam + _w / 2)
    return abc_depth, abc_lam, pilot_binned


@app.cell
def _(BLUE, INK, abc_depth, abc_lam, alt, lam_x, mo, np, pilot_binned, pl):
    _sets = {"ABC": abc_depth, "PLATON pilot": pilot_binned}
    _color = alt.Color("set:N", title=None, scale=alt.Scale(domain=list(_sets), range=[INK, BLUE]))
    _shape, _hist = [], []
    _edges = np.linspace(0.5, 4.2, 50)
    for _s, _x in _sets.items():
        _r = 100 * (_x / _x.mean(1, keepdims=True) - 1)
        for _q, _name in ((0.1, "10 % / 90 %"), (0.5, "median"), (0.9, "10 % / 90 % ")):
            _shape.append(pl.DataFrame(dict(lam=abc_lam, y=np.quantile(_r, _q, axis=0))).with_columns(set=pl.lit(_s), line=pl.lit(_name)))
        _h = np.histogram(np.log10(1e6 * np.ptp(_x, 1)), _edges, density=True)[0]
        _hist.append(pl.DataFrame(dict(size=10 ** (0.5 * (_edges[1:] + _edges[:-1])), density=_h)).with_columns(set=pl.lit(_s)))
    _a = alt.Chart(pl.concat(_shape)).mark_line(strokeWidth=2).encode(
        x=lam_x(), y=alt.Y("y:Q", title="depth relative to the mean (%)"), color=_color, detail="line:N",
        strokeDash=alt.condition("datum.line == 'median'", alt.value([1, 0]), alt.value([4, 4])),
        tooltip=["set:N", "line:N", alt.Tooltip("lam:Q", format=".2f"), alt.Tooltip("y:Q", format=".1f")],
    ).properties(width=520, height=270, title="Shape: median (solid), 10 % and 90 % (dashed)")
    _b = alt.Chart(pl.concat(_hist)).mark_line(interpolate="step", strokeWidth=2).encode(
        x=alt.X("size:Q", title="feature size (ppm)", scale=alt.Scale(type="log", domain=[3, 16000], nice=False), axis=alt.Axis(values=[10, 100, 1000, 10000])),
        y=alt.Y("density:Q", title="density"), color=_color, tooltip=["set:N", alt.Tooltip("size:Q", format=".0f"), alt.Tooltip("density:Q", format=".2f")],
    ).properties(width=380, height=270, title="Size of the features")
    mo.vstack([
        mo.md(f"**The pilot looks like ABC:** typical feature {1e6 * np.median(np.ptp(pilot_binned, 1)):.0f} ppm (ABC {1e6 * np.median(np.ptp(abc_depth, 1)):.0f} ppm)"),
        alt.hconcat(_a, _b)])


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. What next

    - **Recommendation:** make ≈ 300,000 spectra once (≈ 1.5 min, 8 GB), **new noise and new bins in every training step**
      - each spectrum is seen ≈ 170 times in a 100k-step run; *not tested* whether that is enough variety
      - if the network memorizes: replace part of the set during training (≈ 15–20 min per run)
    - **Limits:** T ≤ 4000 K (0.6 % of ABC dropped) · CH₄ below 1 µm · CO₂ peak · very puffy planets
    - **For WASP-39b still missing:** clouds, SO₂, Na / K. PLATON has them; not tested here
    """)


if __name__ == "__main__":
    app.run()
