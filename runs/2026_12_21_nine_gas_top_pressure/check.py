"""Slice 018, step 3: top pressure 1e-6 bar (Gaurav) against 1e-9 bar (PLATON's lowest), number of layers, and rejected planets. GPU, ~1 min.
Same planets of the nine-gas prior (seed 98) in every case. Reference: 1e-9 bar with 286 layers (thin layers, highest top).
Shift of 13 parameters: linear estimate as in ../2026_12_21_nine_gas_resolution/bias.py, 30 ppm per bin of R = 100."""
import json, sys, tomllib
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from source_jax.binning import instruments as I
from source_jax.platon_sim import forward as F, generate as G, store
OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
CASES = {"1e-6 bar, 100": (1e-1, 100), "1e-6 bar, 200": (1e-1, 200), "1e-7 bar, 100": (1e-2, 100), "1e-8 bar, 100": (1e-3, 100),
         "1e-9 bar, 100": (1e-4, 100), "1e-9 bar, 143": (1e-4, 143), "1e-9 bar, 286": (1e-4, 286)}     # top (Pa), layers
REF, N, M, N_REJ, B = "1e-9 bar, 286", 600, 150, 20000, 200
cfg = G.Config(**tomllib.loads((ROOT / "runs/2026_12_21_nine_gas_database/config.toml").read_text()))
def draw(n, seed):
    rng = np.random.default_rng([98, seed]); p = G.draw_planets(rng, None, replace(cfg, batch=n)); lo, hi = np.array(list(cfg.log_x.values())).T
    return np.column_stack([p["T"], rng.uniform(lo, hi, (n, 9)), p["rp"], p["mp"], p["rs"]])
def make(calc, case):
    top, layers = CASES[case]; return F.unbinned(F.make(calc=calc, atm=replace(cfg, p_top=top, n_layers=layers).atmosphere()), calc)
def run(model, x, b=B):
    o = [F.depths(model, y[:, 0], y[:, 1:10], y[:, 10], y[:, 11], y[:, 12], cfg.t_star, coarsen=cfg.coarsen) for y in np.array_split(x, len(x) // b)]
    return np.concatenate([np.asarray(a, float) for a, _ in o]) * 1e6, np.concatenate([np.asarray(u) for _, u in o])

# 1. rejected planets: needs only the planet and the pressures, so a tiny wavelength range
small = F.range_calculator(1.40, 1.42, tuple(cfg.log_x), ref_pressure=cfg.p_bottom); x = draw(N_REJ, 0); rej = {}
kT, G_N, mu = 1.380649e-23 * x[:, 0], 6.674e-11, 2.3 * 1.6605e-27
h = kT * (x[:, 10] * 7.1492e7) / (mu * G_N * x[:, 11] * 1.89813e27)          # scale height / planet radius
for c in ("1e-6 bar, 100", "1e-7 bar, 100", "1e-8 bar, 100", "1e-9 bar, 100"):
    u = run(make(small, c), x, 2000)[1]; rej[c] = u
    print(f"rejected {c}: {u.mean():.2%}; their H/R_p {np.quantile(h[u], [.05, .5]).round(3)}, median mass {np.median(x[u, 11]):.3f} M_J, median T {np.median(x[u, 0]):.0f} K; accepted max H/R_p {h[~u].max():.3f}", flush=True)
dens = 1.326 * x[:, 11] / x[:, 10] ** 3; print("density of the additionally rejected planets (g/cm3), quantiles 5/50/95 %:", np.quantile(dens[rej['1e-9 bar, 100'] & ~rej['1e-6 bar, 100']], [.05, .5, .95]).round(3))

# 2. spectra
calc = F.range_calculator(cfg.lam_min, cfg.lam_max, tuple(cfg.log_x), ref_pressure=cfg.p_bottom); x = draw(N, 1)
spec, ok = {}, np.ones(N, bool)
for c in CASES:
    m = make(calc, c); spec[c], u = run(m, x); ok &= ~u
edges = store.coarse_edges(m.lam, cfg.coarsen); edges[0] = .2
x, spec = x[ok], {c: s[ok] for c, s in spec.items()}; print("planets accepted in all cases", ok.sum(), "of", N)
step = np.column_stack([x[:, 0] * .01, np.full((len(x), 9), .05), x[:, 10] * .001, x[:, 11] * .02, x[:, 12] * .001])[:M]; step[:, 0] *= np.where(x[:M, 0] > 2900, -1, 1)
good, J = np.ones(M, bool), []
for p in range(13):
    y = x[:M].copy(); y[:, p] += step[:, p]; d, u = run(m, y, 150); good &= ~u; J.append((d - spec[REF][:M]) / step[:, p][:, None])
rng13 = np.array([cfg.planet_ranges["T"], *cfg.log_x.values(), *(cfg.planet_ranges[k] for k in ("rp", "mp", "rs"))]); sd0 = np.ptp(rng13, axis=1) / np.sqrt(12)
res = {}
print(f"per case: largest error of a bin, median planet / 95 % (ppm) | planets with a parameter shifted > 0.5 / > 1 of its uncertainty ({good.sum()} planets)")
for n in ("ariel", "wfc3_g141", "niriss_soss_o1", "nirspec_prism", "nirspec_g395h", "miri_mrs"):
    lo, hi = I.layout(n); hi = np.minimum(hi, edges[-1]); s = 30 * np.sqrt((lo + hi) / 2 / (hi - lo) / 100)
    ref = store.rebin(edges, spec[REF], lo, hi); Jb = np.stack([store.rebin(edges, j, lo, hi) for j in J], 2) / s[None, :, None]
    row = {}
    for c in CASES:
        if c == REF: continue
        e = store.rebin(edges, spec[c], lo, hi) - ref; sh = []
        for i in np.where(good)[0]:
            C = np.linalg.inv(np.einsum("na,nb->ab", Jb[i], Jb[i]) * np.outer(sd0, sd0) + np.eye(13)); sh.append(np.abs(C @ (sd0 * (Jb[i].T @ (e[i] / s)))) / np.sqrt(np.diag(C)))
        sh = np.array(sh).max(1); mx = np.abs(e).max(1)
        row[c] = dict(max_ppm_median=float(np.median(mx)), max_ppm_p95=float(np.quantile(mx, .95)), over_half=float((sh > .5).mean()), over_1=float((sh > 1).mean()), max_shift=float(sh.max()))
    res[n] = row; print(f"{n:15s}", " || ".join(f"{c}: {r['max_ppm_median']:.1f}/{r['max_ppm_p95']:.0f} | {r['over_half']:.0%} {r['over_1']:.0%}" for c, r in row.items()), flush=True)
(OUT / "result.json").write_text(json.dumps(dict(rejected={c: float(u.mean()) for c, u in rej.items()}, instruments=res), indent=1))
