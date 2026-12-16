"""Extract the plot data of Part 2 of notebooks/slice_016_overview.py from stored results (no training).

Run from the repo root (CPU, about a minute):
    JAX_PLATFORMS=cpu ~/miniconda3/envs/exoplanets-jax/bin/python docs/overview/extract_plots.py [simulators training ...]

Writes small CSV tables to docs/overview/data/ (tracked). Sections 4 to 7 reuse notebooks/slice_013_binning_eval.py (run headless), so
the numbers are the same as there.
"""
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
MAIN = REPO if (REPO / "runs/2026_12_12_model_improvements/out_dec200_st_s0").exists() else REPO.parent / "Exoplanets_Marco"
RUNS = MAIN / "runs"
OUT = REPO / "docs/overview/data"
os.chdir(REPO)
sys.path[:0] = [str(REPO), str(REPO / "notebooks")]

from source_jax.atmo import generator as G  # noqa: E402
from source_jax.data import read_split  # noqa: E402
from source_jax.eval.metrics import combine  # noqa: E402

PARAMS = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]
MAD = 0.6745  # median |z| of a standard normal


def save(name, rows, digits=5):
    table = rows if isinstance(rows, pl.DataFrame) else pl.DataFrame(rows, infer_schema_length=None)
    floats = [c for c, t in table.schema.items() if t in (pl.Float64, pl.Float32)]
    table = table.with_columns(pl.col(floats).round_sig_figs(digits))
    table.write_csv(OUT / f"{name}.csv")
    print(f"{name}.csv: {table.height} rows, {(OUT / f'{name}.csv').stat().st_size / 1024:.0f} kB")


def load(path):
    z = np.load(path)
    return z["predictions"].astype(np.float64), z["labels"].astype(np.float64)


# ---------- 1 task, 2 dropout (our data, 51 bins, no noise; test set) ----------
def error_bars():
    dropout = RUNS / "2026_11_11_jax_ensemble/out/beta0_seed0"
    without = [RUNS / f"2026_11_24_nodropout/out/beta0_seed{s}" for s in (0, 1, 2)]
    pred_d, y = load(dropout / "predictions_test.npz")
    preds_n = [load(d / "predictions_test.npz")[0] for d in without]

    pull_d = (pred_d[..., 0] - y) / np.sqrt(pred_d[..., 1])
    pulls_n = [(p[..., 0] - y) / np.sqrt(p[..., 1]) for p in preds_n]
    edges = np.linspace(-4, 4, 65)
    rows = []
    for label, pull in (("with dropout", pull_d), ("without dropout", pulls_n[0])):
        density = np.histogram(pull, edges)[0] / pull.size / np.diff(edges)
        rows += [dict(model=label, pull=float(c), density=float(d)) for c, d in zip((edges[1:] + edges[:-1]) / 2, density)]
    save("dropout_pulls", rows)

    rmse_d = np.sqrt(((pred_d[..., 0].mean(0) - y) ** 2).mean(0))
    rows = []
    for s, p in enumerate(preds_n):
        rmse_n = np.sqrt(((p[..., 0].mean(0) - y) ** 2).mean(0))
        rows += [dict(parameter=PARAMS[j], seed=s, change=float(rmse_n[j] / rmse_d[j] - 1)) for j in range(6)]
    save("dropout_rmse", rows)
    cov = lambda pull: np.round((np.abs(pull) < 1).mean((0, 1)), 2)
    print("  1 sigma coverage of single networks: with", cov(pull_d), "without", cov(pulls_n[0]))

    # example for section 1: picked, warm giant with all molecules detectable (median predicted error bars)
    x, labels = read_split("test", data_dir=MAIN / "data/cleaned_up_version/train_test_split")
    assert np.allclose(labels, y, atol=1e-2)
    ok = np.flatnonzero((y[:, 0] > 1000) & (y[:, 0] < 1300) & (y[:, [1, 2, 3, 5]] > -6).all(1))
    combined = combine(preds_n[0])
    i = int(ok[0])
    lo, hi = (np.asarray(a)[1:] for a in G.ariel_layout())
    save("task_spectrum", [dict(wavelength=float(np.sqrt(a * b)), depth=float(100 * d)) for a, b, d in zip(lo, hi, x[i])])
    save("task_posterior", [dict(parameter=p, true=float(y[i, j]), mean=float(combined["mu"][i, j]), sd=float(np.sqrt(combined["s2_tot"][i, j])))
                            for j, p in enumerate(PARAMS)], 8)


# ---------- 3 away from the training data ----------
def away():
    hold = RUNS / "2026_11_26_hold_out/out"
    rows = []
    for region in ("hot", "band"):
        parts = [load(hold / f"{region}_b0_seed0/predictions_{s}.npz") for s in ("test", "ood_test")]
        pred, y = np.concatenate([p[0] for p in parts], 1), np.concatenate([p[1] for p in parts])
        c = combine(pred)
        pick = np.random.default_rng(0).permutation(len(y))
        inside = (y[:, 0] > 2000) if region == "hot" else ((y[:, 0] > 1000) & (y[:, 0] <= 1200))
        if region == "band":
            pick = pick[(y[pick, 0] > 700) & (y[pick, 0] < 1500)]
            for i in pick[:400]:
                rows.append(dict(T=float(y[i, 0]), error=float(c["mu"][i, 0] - y[i, 0]), sigma=float(np.sqrt(c["s2_tot"][i, 0])), held_out=bool(inside[i])))
    save("gap_spectra", rows)

    ev = json.loads((RUNS / "2026_12_02_repulsion_unlabeled/out/checks/evaluate.json").read_text())
    rows = []
    for region, setting, idx in (("hot", "hot_Apt_b5e1_h1", range(6)), ("band", "band_A_b3e3_h1", [0])):
        for j in idx:
            for label, w in (("plain ensemble", ev["reference"][region]["ood_w"]), ("repulsion at the new spectra", ev["settings"][setting]["ood_w"])):
                rows.append(dict(region=region, parameter=PARAMS[j], model=label, w=float(w[j])))
    save("repulsion", rows)


# ---------- 4 to 7: one network for any binning (from the 013 notebook) ----------
def binning():
    import slice_013_binning_eval as nb13

    _, d = nb13.app.run()
    os.chdir(REPO)
    from source_jax.binning.layouts import log_edges, random_layout

    # 4: one planet, four binnings (as figure 03_four_binnings)
    e300, e100, e8 = log_edges(0.5, 7.8, 300), log_edges(0.5, 7.8, 100), log_edges(0.5, 7.8, 8)
    r_lo, r_hi = random_layout(np.random.default_rng(5), r_range=(20.0, 60.0), lam_range=(0.5, 7.8))[:2]
    fine = d["bin_example"](e300[:-1], e300[1:], 0)[0]
    save("binnings_truth", [dict(wavelength=float(np.sqrt(a * b)), depth=float(100 * v)) for a, b, v in zip(e300[:-1], e300[1:], fine)], 6)
    rows = []
    for k, (name, lo, hi) in enumerate([("Ariel", d["ARIEL_LO"], d["ARIEL_HI"]), ("fine", e100[:-1], e100[1:]), ("coarse", e8[:-1], e8[1:]), ("random", r_lo, r_hi)]):
        _, sd, y = d["bin_example"](lo, hi, 100 + k)
        rows += [dict(binning=f"{name}: {len(lo)} bins", lo=float(a), hi=float(b), depth=float(100 * v), sigma=float(100 * s)) for a, b, v, s in zip(lo, hi, y, sd)]
    save("binnings", rows, 6)

    short = {d["SP_KEY"]: "Ariel-only network", d["DS_KEY"]: "Deep Sets (011)", d["ST_KEY"]: "Set Transformer (final)"}
    save("rbar", [dict(model=short[m], set=s, error=float(v)) for m, sets in d["RBAR"].items() for s, v in sets.items()])

    # 5: toy with the exact answer
    k68 = np.sqrt(-2 * np.log(1 - 0.683))
    t = np.linspace(0, 2 * np.pi, 61)
    rows, truth = [], []
    for name, r in d["TOY_EX"].items():
        panel = name.split(" (")[0]
        for who, m, c in (("network", r["mix_mean"][0], r["mix_cov"][0]), ("exact answer", r["exact_mean"][0], r["exact_cov"][0])):
            p = m[None] + k68 * (np.linalg.cholesky(c) @ np.stack([np.cos(t), np.sin(t)])).T
            rows += [dict(panel=panel, who=who, k=i, r=float(u), a=float(v)) for i, (u, v) in enumerate(p)]
    save("toy_ellipses", rows)
    from source_jax.binning.toy import PRIOR_SD
    rows = []
    for n, f in d["TOY_S"].items():
        flagged = float(np.mean(f["D"] > d["TOY_FLAG"]))
        for who, est in (("network", f["est"]), ("exact answer", f["exact_mean"])):
            rows.append(dict(bins=n, who=who, error=float((np.sqrt(np.mean((est - f["theta"]) ** 2, 0)) / PRIOR_SD).mean()), flagged=flagged))
    save("toy_bins", rows)

    # 6: model variants of 012 against their 100k baseline
    base_dir = RUNS / "2026_12_12_model_improvements"
    rbar = lambda run, s: float(np.mean(json.loads((base_dir / run / "eval/summary.json").read_text())["sets"][s]["rmse_rel_prior"]))
    variants = {"norm": "normalized input", "ds2ab": "deeper Deep Sets", "ds2d": "wider Deep Sets", "gru": "recurrent network (GRU)", "st": "Set Transformer"}
    rows = []
    for s in ("ariel", "A"):
        base = np.mean([rbar(f"out_base_s{k}", s) for k in (0, 1)])
        rows += [dict(variant=label, seed=k, set=s, change=rbar(f"out_{v}_s{k}", s) / base - 1) for v, label in variants.items() for k in (0, 1)]
    save("variants", rows)

    # 7: final model on the Ariel bins
    post = d["POST"][d["ST_KEY"]]
    p = post["ariel"]
    sel = np.random.default_rng(0).choice(len(p["theta"]), 1000, replace=False)
    save("final_points", [dict(parameter=PARAMS[j], true=float(p["theta"][i, j]), predicted=float(p["mean"][i, j])) for j in range(6) for i in sel], 4)
    rows = []
    for j in range(6):
        order = np.array_split(np.argsort(p["theta"][:, j]), 20)
        rows += [dict(parameter=PARAMS[j], true=float(np.median(p["theta"][o, j])), **{q: float(np.quantile(p["mean"][o, j], v)) for q, v in (("q16", .16), ("q50", .5), ("q84", .84))})
                 for o in order]
    save("final_bands", rows)
    save("final_coverage", [dict(parameter=PARAMS[j], set=s, level=lv, inside=float(np.mean(np.abs(post[s]["pull"][:, j]) < z)))
                            for s in ("ariel", "A") for j in range(6) for lv, z in ((68, 1.0), (95, 1.96))])


# ---------- 8 what the network looks at, 9 WASP-39b ----------
def look_inside():
    ig_dir = RUNS / "2026_12_14_integrated_gradients/out"
    from source_jax.atmo.bands import BANDS
    save("bands", [dict(parameter=m, wavelength=c) for m, bands in BANDS.items() for c, a, w in bands])

    z = np.load(ig_dir / "sigma_scan.npz")
    i1 = int(np.argmin(np.abs(z["ks"] - 1)))
    sd = np.load(ig_dir / "ig_ariel_frozen.npz")["prior_sd"]
    print("  prior sd T", sd[0])
    save("sigma_scan", [dict(parameter=PARAMS[j], k=float(k), shift=float(np.median(z["ariel__mean"][i, :, j] - z["ariel__mean"][i1, :, j])),
                             shift_unit=float(sd[j] * np.median(z["ariel__mean"][i, :, j] - z["ariel__mean"][i1, :, j])))
                        for j in range(6) for i, k in enumerate(z["ks"])])

    z = np.load(RUNS / "2026_12_15_wasp39b_ig/out/wasp39b_ig.npz")
    save("wasp_spectrum", [dict(wavelength=float(np.sqrt(a * b)), depth=float(100 * y)) for a, b, y in zip(z["native__lo"], z["native__hi"], z["native__y"])])
    save("wasp_scan", [dict(parameter=PARAMS[j], k=float(k), mean=float(z["native__mean"][i, j]), sd=float(z["native__sd"][i, j]),
                            flagged=bool(z["native__D"][i] > z["d_flag"])) for j in range(6) for i, k in enumerate(z["ks"])])


# ---------- the simulators ----------
def simulators():
    import jax
    import jax.numpy as jnp

    from source_jax.atmo import bands as BD
    from source_jax.binning.layouts import from_edges, log_edges, random_layout
    from source_jax.binning.toy import Toy, noise_sd

    gen = G.make()

    def spectra(theta, lo, hi, r0=G.R_JUP, g=10.0, rstar=G.R_SUN):
        n = len(theta)
        nuis = {"r0": jnp.full(n, r0, jnp.float32), "g": jnp.full(n, g, jnp.float32), "rstar": jnp.full(n, rstar, jnp.float32)}
        tile = lambda a: jnp.asarray(np.tile(a, (n, 1)), jnp.float32)
        return np.asarray(G.binned_depth(gen, jnp.asarray(theta, jnp.float32), nuis, tile(lo), tile(hi)))

    # what each parameter does: one planet (1 Jupiter radius, g = 10 m/s^2, Sun-like star), one parameter changed at a time
    base = np.array([1200.0, -4.5, -6.0, -6.0, -4.5, -6.5])
    values = {"T": [600, 1200, 1800], "H2O": [-7, -5, -3], "CO2": [-8, -6, -4], "CH4": [-8, -6, -4], "CO": [-6, -4.5, -3], "NH3": [-8, -6, -4]}
    e = log_edges(0.5, 7.8, 60)
    rows = []
    for j, (p, vs) in enumerate(values.items()):
        theta = np.tile(base, (3, 1))
        theta[:, j] = vs
        for level, v, d in zip(("low", "middle", "high"), vs, spectra(theta, e[:-1], e[1:])):
            rows += [dict(parameter=p, level=level, value=float(v), wavelength=float(np.sqrt(a * b)), depth=float(100 * x)) for a, b, x in zip(e[:-1], e[1:], d)]
    save("sim_effects", rows)

    # made-up cross sections at 1000 K (band envelopes, without the line ripple)
    lam = np.geomspace(0.5, 7.8, 240)
    lnc, amp, wid, floor, scale, _ = BD.band_arrays()
    rows = []
    for k, m in enumerate(BD.MOLECULES):
        sigma = (floor[k] + (amp[k] * np.exp(-0.5 * ((np.log(lam)[:, None] - lnc[k]) / wid[k]) ** 2)).sum(1)) * scale[k] / BD.CM2
        rows += [dict(curve=m, wavelength=float(x), sigma=float(v)) for x, v in zip(lam, sigma)]
    n_ref = BD.P_CIA / (G.K_B * 1000.0) * 1e-6  # molecules per cm^3 at 0.1 bar, 1000 K
    rows += [dict(curve="H2 continuum", wavelength=float(x), sigma=float(v)) for x, v in
             zip(lam, BD.rayleigh_h2(lam) / BD.CM2 + BD.cia_coefficient(lam) / BD.CM5 * n_ref * 0.85)]
    save("sim_sigma", rows)

    # generator against our data: shape on the Ariel bins, noise-free (as in slices 011, 013)
    lo, hi = G.ariel_layout()
    data = np.load(MAIN / "data/cleaned_up_version/cache/spectra.npy")
    n = 20000
    tile = lambda a: jnp.asarray(np.tile(a, (n, 1)), jnp.float32)
    made = np.asarray(G.simulate(jax.random.PRNGKey(0), gen, tile(lo), tile(hi), jnp.ones((n, len(lo)), bool))["mu"], np.float64)
    rows = []
    for source, d in (("our data (TauREx)", data), ("our generator", made)):
        shape = (d - d.min(1, keepdims=True)) / (d.max(1) - d.min(1))[:, None]
        q = np.percentile(shape, [25, 50, 75], axis=0)
        rows += [dict(source=source, wavelength=float(np.sqrt(a * b)), q25=float(x), q50=float(y), q75=float(z)) for a, b, x, y, z in zip(lo, hi, *q)]
    save("sim_ballpark", rows)

    # toy: template, and one spectrum measured in a few bins
    toy = Toy.make()
    save("toy_template", [dict(wavelength=float(x), f=float(y), envelope=float(np.exp(-0.5 * ((x - 2.05) / 0.32) ** 2) + 0.5 * np.exp(-0.5 * ((x - 6.5) / 1.2) ** 2)))
                          for x, y in zip(toy.grid[::20], toy.f[::20])])
    b_lo, b_hi = from_edges(log_edges(0.5, 9.5, 8.0))
    fbar, sd = toy.fbar(b_lo, b_hi), noise_sd(b_hi - b_lo, 1.0)
    y = 1.0 + fbar + sd * np.random.default_rng(4).standard_normal(len(b_lo))
    save("toy_bins_example", [dict(lo=float(a), hi=float(b), y=float(v), sigma=float(s)) for a, b, v, s in zip(b_lo, b_hi, y, sd)])

    # random binnings used in training
    rng = np.random.default_rng(7)
    rows = []
    for k in range(10):
        l, h = random_layout(rng, r_range=(0.5, 100.0), lam_range=(0.5, 7.8))[:2]
        rows += [dict(layout=k + 1, bins=len(l), lo=float(a), hi=float(b)) for a, b in zip(l, h)]
    save("layouts", rows)
    counts = np.array([len(random_layout(rng, r_range=(0.5, 100.0), lam_range=(0.5, 7.8))[0]) for _ in range(20000)])
    edges = np.unique(np.round(np.geomspace(1, 400, 25)))
    hist = np.histogram(counts, edges)[0] / len(counts)
    save("layout_bins", [dict(lo=float(a), hi=float(b), share=float(c)) for a, b, c in zip(edges[:-1], edges[1:], hist)])
    print("  bins per layout: median", np.median(counts), "max", counts.max())

    # input normalization: three planets on the Ariel bins, before and after
    key = jax.random.PRNGKey(0)
    theta = G.sample_theta(key, gen, 400)
    nuis = G.sample_nuisance(jax.random.fold_in(key, 1), theta, gen)
    tile = lambda a: jnp.asarray(np.tile(a, (400, 1)), jnp.float32)
    depth = np.asarray(G.binned_depth(gen, theta, nuis, tile(lo), tile(hi)), np.float64)
    w = np.log(hi / lo) / np.log(hi / lo).sum()
    c = (w * depth).sum(1, keepdims=True)
    rel = depth / c - 1
    s = np.sqrt((w * rel**2).sum(1, keepdims=True))
    order = np.argsort(s[:, 0])
    rows = []
    for name, i in (("small atmosphere", order[40]), ("medium", order[200]), ("large atmosphere", order[360])):
        rows += [dict(planet=name, wavelength=float(np.sqrt(a * b)), before=float(u), after=float(v)) for a, b, u, v in zip(lo, hi, rel[i], (rel / s)[i])]
    save("normalization", rows)
    print("  spread s, 5 and 95 %:", np.percentile(s, [5, 95]))


# ---------- training ----------
def training():
    read = lambda d: [json.loads(x) for x in (d / "history.jsonl").read_text().splitlines() if x.strip()]
    h = read(RUNS / "2026_11_24_nodropout/out/beta0_seed0")
    save("training_cnn", [dict(epoch=r["epoch"] + 1, lr=r["lr"], train=float(np.mean(r["train_nll"])), validation=float(np.mean(r["val_nll"]))) for r in h])
    rows = []
    for model, parent, branch in (("Deep Sets (011)", "2026_12_09_atmo_deepsets/out_g_s0", "2026_12_09_atmo_deepsets/out_dec200_g_s0"),
                                  ("Set Transformer (final)", "2026_12_12_model_improvements/out_long_st_s0", "2026_12_12_model_improvements/out_dec200_st_s0")):
        parts = [r for r in read(RUNS / parent) if r["step"] <= 200000], read(RUNS / branch)
        print(f"  {model}: {sum(p[-1]['time_s'] for p in parts) / 3600:.1f} h")
        rows += [dict(model=model, step=r["step"], lr=r["lr"], train=float(np.mean(r["train_nll_members"])), validation=float(np.mean(r["nll_members"]))) for p in parts for r in p]
    save("training_any", rows)

    # how many spectra are needed (slice 005, same 123 epochs at every size; full = the runs with all training spectra)
    scan = json.loads((RUNS / "2026_11_26_ntrain_scan/out/checks/scan_summary.json").read_text())
    runs = [(int(k.split("_")[0]), int(k.split("_")[1]), v) for k, v in scan["epochs"].items() if k.endswith("_0")] + [(67745, int(k), v) for k, v in scan["full"].items()]
    save("train_size", [dict(spectra=n, seed=s, parameter=PARAMS[j], rmse=v["rmse_test"][j], pull=v["pull_member_val"][j]) for n, s, v in runs for j in range(6)])


# ---------- accuracy and error bars along the temperature (our data) ----------
def along_temperature():
    typical = lambda e: float(np.median(np.abs(e)) / MAD)
    pred, y = load(RUNS / "2026_11_26_lr_decay/out/cos52_seed0/predictions_test.npz")
    c = combine(pred)
    err, sd = c["mu"] - y, np.sqrt(c["s2_tot"])
    rows = []
    for label, a, b in (("below 1000 K", 0, 1000), ("1000–2000 K", 1000, 2000), ("2000–3000 K", 2000, 3000), ("above 3000 K", 3000, 1e9), ("all", 0, 1e9)):
        m = (y[:, 0] > a) & (y[:, 0] <= b)
        rows += [dict(range=label, spectra=int(m.sum()), parameter=PARAMS[j], rmse=float(np.sqrt(np.mean(err[m, j] ** 2))), typical=typical(err[m, j]),
                      sigma=float(np.median(sd[m, j]))) for j in range(6)]
    save("accuracy", rows)

    # hot planets (> 2000 K) removed from training: typical error and typical error bar along T
    parts = [load(RUNS / f"2026_11_26_hold_out/out/hot_b0_seed0/predictions_{s}.npz") for s in ("test", "ood_test")]
    pred, y = np.concatenate([p[0] for p in parts], 1), np.concatenate([p[1] for p in parts])
    c = combine(pred)
    err, sd = c["mu"] - y, np.sqrt(c["s2_tot"])
    edges = [300, 500, 700, 900, 1100, 1300, 1500, 1750, 2000, 2250, 2500, 2800, 3200, 4000]
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (y[:, 0] > a) & (y[:, 0] <= b)
        if m.sum() >= 30:
            rows += [dict(parameter=PARAMS[j], T=float(np.median(y[m, 0])), spectra=int(m.sum()), error=typical(err[m, j]), sigma=float(np.median(sd[m, j]))) for j in range(6)]
    save("hot_removed", rows)


# ---------- one planet in four binnings: the predictions; when the networks warn; pulls of the final model ----------
def final_extra():
    import jax
    import jax.numpy as jnp

    from source_jax.atmo.train import load as load_model, mixture_z, predict_z
    from source_jax.binning.layouts import log_edges, random_layout

    run = RUNS / "2026_12_12_model_improvements/out_dec200_st_s0"
    models = load_model(run)[0]
    m0, s0 = G.prior_moments()
    gen = G.make()
    key = jax.random.PRNGKey(48)  # the planet of fig_binnings (slice 013)
    theta = G.sample_theta(key, gen, 1)
    nuis = G.sample_nuisance(jax.random.fold_in(key, 1), theta, gen)
    e100, e8 = log_edges(0.5, 7.8, 100), log_edges(0.5, 7.8, 8)
    r_lo, r_hi = random_layout(np.random.default_rng(5), r_range=(20.0, 60.0), lam_range=(0.5, 7.8))[:2]
    stored = pl.read_csv(OUT / "binnings.csv")
    rows = []
    for k, (name, lo, hi) in enumerate([("Ariel", *G.ariel_layout()), ("fine", e100[:-1], e100[1:]), ("coarse", e8[:-1], e8[1:]), ("random", r_lo, r_hi)]):
        lo_, hi_ = (jnp.asarray(np.asarray(a)[None], jnp.float32) for a in (lo, hi))
        mu, sd = np.asarray(G.binned_depth(gen, theta, nuis, lo_, hi_)), np.asarray(G.noise_sd(theta, nuis, lo_, hi_))
        y = mu + sd * np.random.default_rng(100 + k).standard_normal(mu.size)
        label = f"{name}: {len(lo)} bins"
        assert np.allclose(stored.filter(pl.col("binning") == label)["depth"], 100 * y[0], rtol=1e-5)  # same measurement as in the figure
        mean, cov = mixture_z(*predict_z(models, np.asarray(lo_), np.asarray(hi_), y, sd, np.ones_like(y, bool)))
        rows += [dict(binning=label, parameter=PARAMS[j], true=float(theta[0, j]), mean=float(m0[j] + s0[j] * mean[0, j]), sd=float(s0[j] * np.sqrt(cov[0, j, j]))) for j in range(6)]
    save("binnings_answer", rows)

    summary = json.loads((run / "eval/summary.json").read_text())
    save("warning", [dict(bins=int(s[1:]), flagged=float(v["D_frac_flagged"])) for s, v in summary["sets"].items() if s.startswith("S")])
    print("  D threshold", summary["D_flag"], {s: round(summary["sets"][s]["D_frac_flagged"], 3) for s in ("A", "F", "ariel", "C", "C2")})

    rows = []
    edges = np.linspace(-4, 4, 41)
    with np.load(run / "eval/arrays.npz") as z:
        for s in ("ariel", "A"):
            mean, cov = mixture_z(z[f"{s}__mu"].astype(np.float64), z[f"{s}__L"].astype(np.float64))
            pull = (mean - (z[f"{s}__theta"] - m0) / s0) / np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
            assert np.allclose((np.abs(pull) < 1).mean(0), summary["sets"][s]["cov68"], atol=0.02)
            for j in range(6):
                density = np.histogram(pull[:, j], edges)[0] / len(pull) / np.diff(edges)
                rows += [dict(parameter=PARAMS[j], set=s, pull=float(x), density=float(v)) for x, v in zip((edges[1:] + edges[:-1]) / 2, density)]
    save("final_pulls", rows)


# ---------- training curves of the experiments with learning rate, batch size, length, encoder (seed 0, raw weights) ----------
def curves():
    read = lambda d: [json.loads(x) for x in (RUNS / d / "history.jsonl").read_text().splitlines() if x.strip()]
    rows = []

    # CNN on our data: one point per epoch, mean of the 10 networks
    def cnn(figure, run, folder):
        for r in read(folder):
            rows.append(dict(figure=figure, run=run, step=r["epoch"] + 1, lr=r["lr"], validation=float(np.mean(r["val_nll"])), train=float(np.mean(r["train_nll"])),
                             error=float(np.mean(r["val_rmse_ensmean"]))))

    cnn("cnn_schedule", "restarts", "2026_11_26_lr_decay/out/cos52_seed0")
    cnn("cnn_schedule", "constant", "2026_11_26_constant_lr/out/lr3e-4_seed0")
    cnn("cnn_schedule", "constant, then decay", "2026_11_26_lr_decay/out/wsd3e-4_seed0")
    for rate in ("3e-5", "1e-4", "3e-4", "1e-3"):
        cnn("cnn_constant", rate, f"2026_11_26_constant_lr/out/lr{rate}_seed0")
    for rate in ("1e-4", "3e-4", "6e-4", "1e-3"):
        cnn("cnn_decay", rate, f"2026_11_26_lr_decay/out/wsd{rate}_seed0")
    cnn("cnn_cycles", "4 cycles, 123 passes", "2026_11_24_nodropout/out/beta0_seed0")
    cnn("cnn_cycles", "5 cycles, 198 passes", "2026_11_25_lr_schedule/out/cyc5_seed0")
    cnn("cnn_cycles", "1 long cycle, 198 passes", "2026_11_25_lr_schedule/out/onecos198_seed0")

    # toy: distance to the exact answer (median KL of the ensemble on 512 validation spectra)
    def toy(figure, run, folder, batch):
        for r in read(folder):
            rows.append(dict(figure=figure, run=run, step=r["step"], spectra=r["step"] * batch / 1e6, lr=r["lr"], error=r["kl_median_ensemble"]))

    for rate, folder in (("1e-4", "out_lr1e-4"), ("3e-4", "out_lr3e-4"), ("1e-3", "out_lr1e-3_clip"), ("2e-3", "out_lr2e-3_clip"), ("3e-3", "out_lr3e-3_clip"), ("5e-3", "out_lr5e-3_clip")):
        toy("toy_rate", rate, f"2026_12_08_stage0a_lr/{folder}", 128)
    toy("toy_restarts", "one cosine", "2026_12_08_stage0a_lr/out_lr2e-3_clip", 128)
    toy("toy_restarts", "2 restarts", "2026_12_08_stage0a_restarts/out_r2_g0.5", 128)
    toy("toy_restarts", "4 restarts", "2026_12_08_stage0a_restarts/out_r4_g0.5", 128)
    toy("toy_batch", "batch 128, 90k steps", "2026_12_08_stage0a_lr/out_lr2e-3_clip", 128)
    toy("toy_batch", "batch 128, 270k steps", "2026_12_03_stage0a/out_diag_270k", 128)
    toy("toy_batch", "batch 512, 90k steps", "2026_12_08_stage0a_steps12/out_o2_s0", 512)
    toy("toy_batch", "batch 512, 1M steps (final)", "2026_12_09_stage0a_pool/out_l_s0", 512)

    # realistic spectra: validation on 2048 random layouts, ensemble of 5
    def real(figure, run, history, batch=512, offset=0):
        for r in history:
            rows.append(dict(figure=figure, run=run, step=r["step"] + offset, spectra=(r["step"] + offset) * batch / 1e6, lr=r["lr"], validation=r["nll_ensemble"],
                             train=float(np.mean(r["train_nll_members"])), error=float(np.mean(r["rmse_rel_prior"]))))

    base = "2026_12_12_model_improvements"
    short = read(f"{base}/out_st_s0")
    long = [r for r in read(f"{base}/out_long_st_s0") if r["step"] <= 200000] + read(f"{base}/out_dec200_st_s0")
    # a continuation starts at the last point of its parent, with its own first learning rate
    joined = lambda parent, rate, d: [{**parent, "step": 0, "lr": rate}] + read(d)
    real("real_length", "100k steps", short)
    real("real_length", "100k + 2 restarts", joined(short[-1], 1e-3, "2026_12_14_warm_restart/out_s0"), offset=100000)
    real("real_length", "250k steps (final)", long)
    real("real_length", "final + low constant rate", joined(long[-1], 1e-4, "2026_12_14_constant_lr/out_s0"), offset=250000)
    real("real_batch", "batch 512, 100k steps", short)
    real("real_batch", "batch 128, 100k steps", read("2026_12_14_batch_size/out_b128_s0"), 128)
    real("real_batch", "batch 512, 25k steps", read("2026_12_14_batch_size/out_b512_25k_s0"))
    for run, folder in (("Deep Sets (011)", "out_base_s0"), ("+ normalized input", "out_norm_s0"), ("wider Deep Sets", "out_ds2d_s0"), ("GRU", "out_gru_s0"), ("Set Transformer", "out_st_s0")):
        real("real_encoder", run, read(f"{base}/{folder}"))
    save("curves", rows)

    # the first long runs of 011 that diverged, and the same runs after the fix: every network on its own
    rows = []
    for version, folder in (("first version", "out_diverged_g_s0"), ("after the fix", "out_g_s0")):
        for r in read(f"2026_12_09_atmo_deepsets/{folder}"):
            rows += [dict(version=version, step=r["step"], network=k + 1, validation=float(min(v, 1e30)) if np.isfinite(v) else 1e30) for k, v in enumerate(r["nll_members"])]
    save("curves_diverged", rows)
    print(pl.DataFrame(rows).group_by("version", "network").agg(pl.col("step").max(), pl.col("validation").last()).sort("version", "network"))


# ---------- Ariel-only networks (with and without tokens) against the final model, and example spectra with predictions ----------
def examples():
    import jax.numpy as jnp
    import slice_013_binning_eval as nb13

    _, d = nb13.app.run()
    os.chdir(REPO)
    from source_jax.atmo.train import mixture_z
    from source_jax.binning.layouts import log_edges

    base = RUNS / "2026_12_12_model_improvements"
    networks = {"plain network, Ariel only": ("out_flatnorm_s0", "out_flatnorm_s1"), "Set Transformer, Ariel only": ("out_dec200_stsp_s0",),
                "Deep Sets, any binning (011)": (), "Set Transformer, any binning (final)": ("out_dec200_st_s0", "out_dec200_st_s1")}
    rows = []
    for name, runs in networks.items():
        folders = [base / r for r in runs] or [RUNS / f"2026_12_09_atmo_deepsets/out_dec200_g_s{k}" for k in (0, 1)]
        sets = [json.loads((f / "eval/summary.json").read_text())["sets"] for f in folders]
        for s in sets[0]:
            if s in ("ariel", "merged", "F", "C2"):
                per = np.mean([np.asarray(x[s]["rmse_rel_prior"]) for x in sets], 0)  # mean over the training seeds
                rows += [dict(model=name, set=s, parameter=p, error=float(v)) for p, v in zip(PARAMS + ["all"], [*per, per.mean()])]
    save("ariel_only", rows)
    print(pl.DataFrame(rows).filter(pl.col("parameter") == "all"))

    # random test spectra, drawn once in slice 013 (EX_IDX), not picked
    m0, s0 = G.prior_moments()
    fine = log_edges(0.5, 7.8, 300)
    stored = {n: np.load(base / r[0] / "eval/arrays.npz") for n, r in networks.items() if r}
    final = "Set Transformer, any binning (final)"
    bins, truth, answers = [], [], []
    for s in ("ariel", "F", "A"):
        for k, spec in enumerate(d["test_spectra"](s, d["EX_IDX"][s][:4])):
            tag, i = dict(set=s, example=k + 1), spec["index"]
            bins += [dict(**tag, lo=float(a), hi=float(b), depth=float(100 * y), sigma=float(100 * e)) for a, b, y, e in zip(spec["lo"], spec["hi"], spec["y"], spec["sigma"])]
            curve = np.asarray(G.binned_depth(d["GEN"], jnp.asarray(spec["theta"][None], jnp.float32), spec["nuis"],
                                              jnp.asarray(fine[None, :-1], jnp.float32), jnp.asarray(fine[None, 1:], jnp.float32)))[0]
            truth += [dict(**tag, wavelength=float(np.sqrt(a * b)), depth=float(100 * y)) for a, b, y in zip(fine[:-1], fine[1:], curve)]
            for n in stored if s == "ariel" else [final]:
                z = stored[n]
                assert np.allclose(z[f"{s}__theta"][i], spec["theta"], rtol=1e-4, atol=1e-3)  # every network saw this same spectrum
                mean, cov = mixture_z(z[f"{s}__mu"][:, i:i + 1].astype(np.float64), z[f"{s}__L"][:, i:i + 1].astype(np.float64))
                answers += [dict(**tag, model=n, parameter=PARAMS[j], true=float(spec["theta"][j]), mean=float(m0[j] + s0[j] * mean[0, j]),
                                 sd=float(s0[j] * np.sqrt(cov[0, j, j]))) for j in range(6)]
    save("examples_bins", bins, 6)
    save("examples_truth", truth, 6)
    save("examples_answers", answers)
    print("prior range of T", d["PRIOR_RANGE"][0])
    a = pl.DataFrame(answers).with_columns(pull=(pl.col("mean") - pl.col("true")) / pl.col("sd"))
    print(a.group_by("set", "model").agg((pl.col("pull").abs() < 1).mean().alias("in1"), pl.col("pull").abs().max()))


# ---------- 11, 12: integrated gradients (the plots of slice 014, sections 2 and 4) ----------
def attribution():
    ig_dir = RUNS / "2026_12_14_integrated_gradients/out"
    arrays = {name: dict(np.load(ig_dir / f"ig_{name}_frozen.npz")) for name in ("ariel", "A")}
    outputs = {"prediction": 0, "error bar": 6}  # the 12 outputs: posterior mean, log sd

    def shape(r):  # |normalized spectrum| per bin, as the network sees it: (y / c - 1) / s
        return np.where(r["M"], np.abs((r["y"] / r["c"][:, None] - 1) / r["s"][:, None]), 0.0)

    # Ariel bins: mean |IG| per ln(wavelength), for the third of the spectra with the highest / lowest true value
    r = arrays["ariel"]
    n = int(r["M"][0].sum())
    lo, hi = r["LO"][0, :n], r["HI"][0, :n]
    size = shape(r)[:, :n].mean(0)
    save("ig_spectrum", [dict(wavelength=float(np.sqrt(a * b)), size=float(v)) for a, b, v in zip(lo, hi, size)])
    rows, corr = [], []
    for j in range(6):
        t1, t2 = np.quantile(r["theta"][:, j], [1 / 3, 2 / 3])
        profile = {}
        for output, k in outputs.items():
            value = np.abs(r["ig"][:, k + j, :n]) / np.log(hi / lo)
            profile[output] = value.mean(0)
            for group, sel in (("highest third", r["theta"][:, j] >= t2), ("lowest third", r["theta"][:, j] < t1)):
                rows += [dict(parameter=PARAMS[j], output=output, group=group, lo=float(a), hi=float(b), importance=float(v)) for a, b, v in zip(lo, hi, value[sel].mean(0))]
        c = lambda a, b: float(np.corrcoef(a, b)[0, 1])
        corr.append(dict(parameter=PARAMS[j], prediction_errorbar=c(profile["prediction"], profile["error bar"]), prediction_spectrum=c(profile["prediction"], size)))
    save("ig_ariel", rows)
    save("ig_correlation", corr, 2)
    print(pl.DataFrame(corr))

    # random binnings: |IG| of every bin spread over its range, density per ln(wavelength), area 1
    r = arrays["A"]
    grid = np.linspace(np.log(0.5), np.log(7.8), 81)
    overlap = np.clip(np.minimum(np.log(r["HI"])[..., None], grid[1:]) - np.maximum(np.log(r["LO"])[..., None], grid[:-1]), 0, None)
    overlap = np.where(r["M"][..., None], overlap, 0.0)
    share = overlap / np.maximum(np.log(r["HI"] / r["LO"]), 1e-12)[..., None]
    centers = np.exp((grid[1:] + grid[:-1]) / 2)
    rows = []
    for j in range(6):
        for output, k in outputs.items():
            density = np.einsum("bn,bng->g", np.abs(r["ig"][:, k + j]), share) / np.diff(grid)
            density /= (density * np.diff(grid)).sum()
            rows += [dict(parameter=PARAMS[j], output=output, wavelength=float(x), density=float(v)) for x, v in zip(centers, density)]
    save("ig_random", rows)
    size = np.einsum("bn,bng->g", shape(r), overlap) / np.maximum(overlap.sum((0, 1)), 1e-12)
    save("ig_random_spectrum", [dict(wavelength=float(x), size=float(v)) for x, v in zip(centers, size)])

    # single spectra with the sign of the contributions: the first Ariel test spectra, and WASP-39b
    bins, values = [], []

    def single(name, lo, hi, y, sigma, ig, start, end, true=None):
        bins.extend(dict(spectrum=name, lo=float(a), hi=float(b), depth=float(100 * d), sigma=float(100 * e)) for a, b, d, e in zip(lo, hi, y, sigma))
        for j in range(6):
            values.extend(dict(spectrum=name, parameter=PARAMS[j], lo=float(a), hi=float(b), push=float(v / np.log(b / a)), start=float(start[j]), end=float(end[j]),
                               true=None if true is None else float(true[j])) for a, b, v in zip(lo, hi, ig[j]))

    r = arrays["ariel"]
    unit = lambda z: r["prior_mean"] + r["prior_sd"] * z
    for b in range(3):
        single(f"Ariel {b + 1}", lo, hi, r["y"][b, :n], r["sigma"][b, :n], r["ig"][b, :6, :n], unit(r["f0"][b, :6]), unit(r["f"][b, :6]), r["theta"][b])
    w = np.load(RUNS / "2026_12_15_wasp39b_ig/out/wasp39b_ig.npz")
    k1 = int(np.argmin(np.abs(w["ks_ig"] - 1)))
    m = len(w["native__lo"])
    single("WASP-39b", w["native__lo"], w["native__hi"], w["native__y"], w["native__sigma"], w["native__ig_ig"][k1, :6, :m], unit(w["native__ig_f0"][k1, :6]), unit(w["native__ig_f"][k1, :6]))
    save("ig_single_bins", bins, 6)
    save("ig_single", values)


# ---------- 13 noise independent of the planet (slice 015, stored evaluations) ----------
def noise():
    at_ref = lambda lam, s: np.exp(np.interp(np.log(1.5), np.log(lam), np.log(s)))  # sigma of a 0.1 um bin at 1.5 um
    z = np.load(MAIN / "data/abc/abc_level1.npz")
    lam = np.median(z["lam"], 0)
    order = np.argsort(lam)
    lam, s = lam[order], (z["noise"] * np.sqrt(z["width"] / 0.1))[:, order]
    i = int(np.searchsorted(lam, 1.5))
    t = (np.log(1.5) - np.log(lam[i - 1])) / (np.log(lam[i]) - np.log(lam[i - 1]))
    s = s / np.exp((1 - t) * np.log(s[:, i - 1]) + t * np.log(s[:, i]))[:, None]
    low, mid, high = np.percentile(s, [5, 50, 95], axis=0)
    save("noise_shape_abc", [dict(wavelength=float(a), low=float(b), mid=float(c), high=float(d)) for a, b, c, d in zip(lam, low, mid, high)])
    grid = np.exp(np.linspace(np.log(0.5), np.log(7.8), 80)).astype(np.float32)
    old = np.asarray(G.photon_shape(grid), dtype=np.float64)
    save("noise_shape_old", [dict(wavelength=float(a), size=float(b)) for a, b in zip(grid, old / at_ref(grid, old))])
    w = np.load(MAIN / "data/wasp39b_jwst/wasp39b_with_errors.npz")
    real, prism = w["sigma"] * np.sqrt((w["hi"] - w["lo"]) / 0.1), w["instrument"] == 0
    real = real / at_ref(w["lam"][prism], real[prism])
    save("noise_shape_wasp", [dict(wavelength=float(a), size=float(b), instrument="NIRSpec PRISM" if p else "MIRI") for a, b, p in zip(w["lam"], real, prism) if a <= 7.8])
    inside = (real > np.interp(w["lam"], lam, low)) & (real < np.interp(w["lam"], lam, high))
    print("  PRISM bins inside the 5-95 % band of the new training noise:", round(float(inside[prism].mean()), 3))

    rows = []
    models = {"old": RUNS / "2026_12_12_model_improvements/out_st_s{}", "new": RUNS / "2026_12_15_noise_independent/out/st_s{}",
              "broad": RUNS / "2026_12_15_noise_broad/out/st_s{}"}
    for model, path in models.items():
        for seed in (0, 1):
            sets = json.loads((Path(str(path).format(seed)) / "eval/summary.json").read_text())["sets"]
            for name, (bins, kind) in {"ariel": ("Ariel bins", "old"), "ariel_n": ("Ariel bins", "new"), "ariel_b": ("Ariel bins", "broad"),
                                       "A": ("random binnings", "old"), "A_n": ("random binnings", "new"), "A_b": ("random binnings", "broad")}.items():
                if name in sets:
                    e = sets[name]
                    rows.append(dict(model=model, seed=seed, bins=bins, noise=kind, error_T=e["rmse_rel_prior"][0], error_mean=float(np.mean(e["rmse_rel_prior"])),
                                     inside=float(np.mean(e["cov68"])), warned=e["D_frac_flagged"]))
    save("noise_models", rows)

    # error bars x k, depths fixed (015: sigma_scan.py, seed 0, 1000 spectra per set): shift of the mean, in prior widths
    scans = Path("runs/2026_12_15_noise_independent/out")
    scans = next(d / scans for d in (MAIN, REPO.parent / "Exoplanets_Marco_015") if (d / scans / "sigma_scan_new_st_s0.npz").exists())
    shifts = []
    for model in ("old", "new", "broad"):
        z = np.load(scans / f"sigma_scan_{model}_st_s0.npz")
        one = int(np.argmin(np.abs(z["ks"] - 1)))
        for name, (bins, kind) in {"ariel": ("Ariel bins", "old"), "ariel_n": ("Ariel bins", "new"), "A": ("random binnings", "old"), "A_n": ("random binnings", "new"),
                                   "ariel_b": ("Ariel bins", "broad"), "A_b": ("random binnings", "broad")}.items():
            if f"{name}__mean" not in z:
                continue
            moved = z[f"{name}__mean"] - z[f"{name}__mean"][one]
            shift, typical = np.median(moved, axis=1), np.median(np.abs(moved), axis=1)  # systematic; size for a single spectrum
            warned = (z[f"{name}__D"] > z["d_flag"]).mean(1)
            shifts += [dict(model=model, bins=bins, noise=kind, parameter=PARAMS[j], k=float(k), shift=float(shift[i, j]), typical=float(typical[i, j]), warned=float(warned[i]))
                       for i, k in enumerate(z["ks"]) for j in range(6)]
    save("noise_scan", shifts, 4)
    print(pl.DataFrame(shifts).with_columns(pl.col("shift").abs()).group_by("model", "noise", "bins", "parameter", maintain_order=True).agg(pl.col("shift").max())
          .pivot("parameter", index=["model", "noise", "bins"]))
    print(pl.DataFrame(rows).group_by("bins", "noise", "model", maintain_order=True).mean().drop("seed"))

    # WASP-39b with its published error bars (015, step 5; all 216 bins)
    real = Path("runs/2026_12_16_wasp39b_real_sigma/out")
    real = next(d / real for d in (MAIN, REPO.parent / "Exoplanets_Marco_015") if (d / real / "wasp39b_real.npz").exists())
    z, rows = np.load(real / "wasp39b_real.npz"), []
    for model in ("old", "new", "broad"):
        for seed in (0, 1):
            key = f"native__{model}_s{seed}__"
            rows += [dict(model=model, seed=seed, parameter=PARAMS[j], k=float(k), mean=float(z[key + "mean"][i, j]), sd=float(z[key + "sd"][i, j]), warned=bool(z[key + "D"][i] > z[key + "d_flag"]))
                     for i, k in enumerate(z["ks"]) for j in range(6)]
    save("wasp_real_scan", rows)
    rows, model = [], None
    for text in (real / "shape_check.log").read_text().splitlines():  # the shape check has only a log
        if head := re.match(r"--- (old|new|broad)_s(\d)", text):
            model, seed = head.group(1), int(head.group(2))
        elif hit := re.match(r"\s+(real|flat shape|ABC median shape)\s+D\s+([\d.]+)\s+flagged ([\d.]+)\s+T\s+(\d+) K", text):
            rows.append(dict(model=model, seed=seed, shape=hit.group(1), T=float(hit.group(4)), warned=float(hit.group(3)) > 0.5))
    assert len(rows) == 18, rows
    save("wasp_real_shape", rows)

    # 16 noise shapes: published, training-like (ABC median), and mixtures that swap one of 7 wavelength windows (015, step 5c)
    z = np.load(real / "window_swap.npz")
    rows = [dict(model=model, seed=seed, shape=str(shape), parameter=PARAMS[j], mean=float(z[f"{model}_s{seed}__mean"][i, j]), warned=bool(z[f"{model}_s{seed}__D_rel"][i] > 1))
            for model in ("old", "new", "broad") for seed in (0, 1) for i, shape in enumerate(z["names"]) for j in range(6)]
    save("wasp_swap", rows)
    print(pl.DataFrame(rows).filter(pl.col("model") != "old").group_by("parameter", maintain_order=True).agg(low=pl.col("mean").min(), high=pl.col("mean").max()))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    steps = dict(error_bars=error_bars, away=away, binning=binning, look_inside=look_inside, attribution=attribution, simulators=simulators, training=training, curves=curves, examples=examples,
                 along_temperature=along_temperature, final_extra=final_extra, noise=noise)
    for step in sys.argv[1:] or steps:  # names as arguments: only these
        steps[step]()
