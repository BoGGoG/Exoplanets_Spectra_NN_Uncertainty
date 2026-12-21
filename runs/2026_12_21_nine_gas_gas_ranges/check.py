"""Slice 018, step 4: from which abundance is each gas visible? GPU.
    python check.py [--n PLANETS] [--n-high PLANETS] [--out DIR] [--only-report]
Every planet of the nine-gas prior (seed 98, stream 2) with gas k at log X = -9, -8.5, ..., -3 against the same planet without gas k (log X = -30); the other
eight gases stay at their values from the prior. Top pressure 1e-6 bar (used for now, Marco 2026-12-21); the first --n-high planets
also with 1e-9 bar and equally thick layers (100 / 143), to see whether the answer depends on it. Two measures of the difference, constant offset removed:
  rms: per bin, in units of the assumed noise (plan of the slice; gets smaller when the same data are cut into more bins),
  S/N: square root of the summed squares over all bins (hardly depends on the number of bins, so it can compare instruments).
Both assume that everything else about the planet is known, so they are upper limits of what a retrieval can see. Noise: 30 ppm per bin of R = 100, scaled with
1 / sqrt(bin width); 10 and 100 ppm follow by scaling."""
import argparse, json, sys, time, tomllib
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
CASES = {"1e-6 bar": (1e-1, 100), "1e-9 bar": (1e-4, 143)}                          # top (Pa), layers
LEVELS, ABSENT = np.arange(-9, -2.9, .5), -30.0
LAYOUTS = {"ariel": ("ariel", None), "prism": ("nirspec_prism", None), "g395h": ("nirspec_g395h", None), "g395h, R 100": ("nirspec_g395h", 100)}
NOISE, NOISES, RMS_MIN, SN_MIN, B = 30.0, (10, 30, 100), 1.0, 3.0, 210               # ppm at R = 100; thresholds; spectra per call
a = argparse.ArgumentParser(); a.add_argument("--n", type=int, default=300); a.add_argument("--n-high", type=int, default=100); a.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
a.add_argument("--only-report", action="store_true"); a = a.parse_args(); a.out.mkdir(parents=True, exist_ok=True)

def compute():
    from source_jax.binning import instruments as I
    from source_jax.platon_sim import forward as F, generate as G, store
    cfg = G.Config(**tomllib.loads((ROOT / "runs/2026_12_21_nine_gas_database/config.toml").read_text())); gases = list(cfg.log_x); K, L = len(gases), len(LEVELS)
    rng = np.random.default_rng([98, 2]); p = G.draw_planets(rng, None, replace(cfg, batch=a.n)); lo, hi = np.array(list(cfg.log_x.values())).T
    x = np.column_stack([p["T"], rng.uniform(lo, hi, (a.n, K)), p["rp"], p["mp"], p["rs"]])
    rows = np.repeat(x[:, None], K * (L + 1), 1).reshape(a.n, K, L + 1, -1)           # last index: 0 = without the gas, then the levels
    for k in range(K): rows[:, k, :, 1 + k] = np.concatenate([[ABSENT], LEVELS])
    
    calc = F.range_calculator(cfg.lam_min, cfg.lam_max, tuple(gases), ref_pressure=cfg.p_bottom)
    rms, ok = np.full((2, len(CASES), len(LAYOUTS), a.n, K, L), np.nan), np.zeros((len(CASES), a.n), bool)
    for c, (top, layers) in enumerate(CASES.values()):
        n_pl = a.n if c == 0 else min(a.n, a.n_high); flat = rows[:n_pl].reshape(-1, x.shape[1]); total = len(flat); flat = np.concatenate([flat, np.repeat(flat[-1:], -total % B, 0)])
        m = F.unbinned(F.make(calc=calc, atm=replace(cfg, p_top=top, n_layers=layers).atmosphere()), calc)
        edges = store.coarse_edges(m.lam, cfg.coarsen); edges[0] = .2; bins = {n: I.layout(i, r) for n, (i, r) in LAYOUTS.items()}
        binned, bad, t0 = {n: [] for n in LAYOUTS}, [], time.time()
        for i in range(0, len(flat), B):
            y = flat[i:i + B]; d, u = F.depths(m, y[:, 0], y[:, 1:1 + K], *y[:, 1 + K:].T, cfg.t_star, coarsen=cfg.coarsen); d = np.asarray(d, float) * 1e6; bad.append(np.asarray(u))
            for n, (b0, b1) in bins.items(): binned[n].append(store.rebin(edges, d, b0, b1))
        bad = np.concatenate(bad)[:total].reshape(n_pl, -1).any(1); ok[c, :n_pl] = ~bad
        print(f"{list(CASES)[c]}: {total} spectra, {time.time() - t0:.0f} s, {bad.sum()} of {n_pl} planets rejected as unbound", flush=True)
        for j, (n, (b0, b1)) in enumerate(bins.items()):
            s = NOISE * np.sqrt((b0 + b1) / 2 / (b1 - b0) / 100); w = s ** -2 / (s ** -2).sum()
            d = np.concatenate(binned[n])[:total].reshape(n_pl, K, L + 1, -1); d = d[:, :, 1:] - d[:, :, :1]; d -= (d * w).sum(-1, keepdims=True)
            rms[0, c, j, :n_pl], rms[1, c, j, :n_pl] = np.sqrt(((d / s) ** 2).mean(-1)), np.sqrt(((d / s) ** 2).sum(-1))
        assert np.isfinite(rms[:, c][:, :, ok[c]]).all()
    np.savez(a.out / "visibility.npz", rms=rms[0], sn=rms[1], ok=ok, x=x, levels=LEVELS, gases=gases, cases=list(CASES), layouts=list(LAYOUTS), noise=NOISE)

def first(share, q):
    """log X at which the share of planets reaches q (linear between the levels); nan if never, -9 if already there."""
    i = np.argmax(share >= q)
    if share[i] < q: return np.nan
    return LEVELS[0] if i == 0 else float(np.interp(q, share[i - 1:i + 1], LEVELS[i - 1:i + 1]))

def report():
    z = np.load(a.out / "visibility.npz"); res, txt = {}, []
    f = lambda v: "  -  " if np.isnan(v) else f"{v:5.1f}"  # noqa: E731
    for c, case in enumerate(z["cases"]):
        ok = z["ok"][c]; T = z["x"][ok, 0]; txt.append(f"\n===== {case}: {ok.sum()} planets")
        for name, thr in (("rms", RMS_MIN), ("sn", SN_MIN)):
            txt.append(f"\n{case}, visible = {name} > {thr:g}: log X where 5 % / 50 % of the planets show the gas; share at -7 and at -3 (30 ppm)")
            txt.append("gas   " + "".join(f"{f'{l} {s}ppm':>19s}" for l in z["layouts"] for s in NOISES))
            for k, g in enumerate(z["gases"]):
                line = f"{g:5s} "
                for j, l in enumerate(z["layouts"]):
                    for s in NOISES:
                        share = (z[name][c, j][ok][:, k] * NOISE / s > thr).mean(0); r = dict(log_x_5=first(share, .05), log_x_50=first(share, .5), share=share.round(4).tolist())
                        res[f"{case}|{name}|{l}|{s}|{g}"] = r; line += f"{f(r['log_x_5']) + ' / ' + f(r['log_x_50']):>19s}"
                txt.append(line + "   " + "  ".join(f"{(z[name][c, j][ok][:, k, 4] > thr).mean():.0%}/{(z[name][c, j][ok][:, k, -1] > thr).mean():.0%}" for j in range(len(z["layouts"]))))
        txt.append(f"\n{case}: median S/N at log X = -3, 30 ppm, by temperature (< 1000 K | 1000-2000 K | > 2000 K)")
        for k, g in enumerate(z["gases"]):
            txt.append(f"{g:5s} " + "   ".join(f"{l}: " + " | ".join(f"{np.median(z['sn'][c, j][ok][t, k, -1]):.1f}" if t.any() else "-" for t in (T < 1000, (T >= 1000) & (T <= 2000), T > 2000)) for j, l in enumerate(z["layouts"])))
    both = z["ok"].all(0); txt.append(f"\nshare visible (sn > {SN_MIN:g}, 30 ppm), 1e-9 minus 1e-6 bar, same {both.sum()} planets: largest difference over all abundances, in % points")
    for k, g in enumerate(z["gases"]):
        s = (z["sn"][:, :, both][:, :, :, k] > SN_MIN).mean(2); dd = s[1] - s[0]
        txt.append(f"{g:5s} " + "   ".join(f"{l}: {100 * dd[j][np.abs(dd[j]).argmax()]:+.0f}" for j, l in enumerate(z["layouts"])))
    (a.out / "result.json").write_text(json.dumps(res, indent=1)); (a.out / "report.txt").write_text("\n".join(txt) + "\n"); print("\n".join(txt))

if not a.only_report: compute()
report()
