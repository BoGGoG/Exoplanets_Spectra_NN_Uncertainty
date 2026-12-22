"""Slice 018, step 2: is R = 5,000 fine enough to store? 300 planets of the nine-gas prior at PLATON's full resolution (GPU, ~1 min), then, on the CPU:
bins made from stored cells (R = 10,000 / 5,000 / 2,500) minus bins made from the full grid, for all instruments and for constant R.
Also: uint16 rounding, and PLATON's own sampling error (half the difference between bins from the even and from the odd grid points).
sigma = 30 ppm for a bin of R = 100, times sqrt(R / 100) for others (same photon rate). Usage: python check.py [compute]"""
import json, sys, tomllib
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from source_jax.binning import instruments as I
from source_jax.binning.layouts import from_edges, log_edges
from source_jax.platon_sim import generate as G, store
OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
SIGMA100, N, SEED = 30.0, 300, 99     # ppm; seed 99 is not used by any data set

if "compute" in sys.argv:
    from source_jax.platon_sim import forward as F
    toml = tomllib.loads((ROOT / "runs/2026_12_21_nine_gas_database/config.toml").read_text())
    cfg = replace(G.Config(**toml), n=N, seed=SEED, coarsen=1, batch=100)
    atm = cfg.atmosphere(); calc = F.range_calculator(cfg.lam_min, cfg.lam_max, atm.gases, ref_pressure=atm.p_bottom)
    model = F.unbinned(F.make(calc=calc, atm=atm), calc)
    run = lambda *a: tuple(np.asarray(x) for x in F.depths(model, *a, coarsen=1))
    d, rejected, _ = G.make_shard(run, None, cfg, 0, N)
    np.savez(OUT / "full.npz", lam=model.lam, rejected=rejected, **d); print("computed", d["depth"].shape, "rejected", rejected)

z = np.load(OUT / "full.npz"); lam, depth = np.asarray(z["lam"], float), z["depth"].astype(float) * 1e6     # ppm
def edges_of(l, k):
    e = store.coarse_edges(l, k); e[0] = 0.2
    return e
full = edges_of(lam, 1)
stored = {20000 // k: (edges_of(lam, k), store.coarsen(depth, k)) for k in (2, 4, 8)}
packed = store.unpack(*store.pack(stored[5000][1])).astype(float)
half = [(edges_of(lam[i::2], 1), depth[:, i::2]) for i in (0, 1)]
half[1][0][0] = 0.2

layouts = {n: I.layout(n) for n in I.NAMES} | {f"R{r}": from_edges(log_edges(0.21, 28.9, r)) for r in (100, 1000, 2700, 3700)}
res = {}
for name, (lo, hi) in layouts.items():
    lo, hi = np.maximum(lo, 0.2), np.minimum(hi, full[-1])
    ref = store.rebin(full, depth, lo, hi)
    sigma = SIGMA100 * np.sqrt((lo + hi) / 2 / (hi - lo) / 100)
    err = {f"stored {r}": store.rebin(e, v, lo, hi) - ref for r, (e, v) in stored.items()}
    err["uint16"] = store.rebin(stored[5000][0], packed, lo, hi) - store.rebin(stored[5000][0], stored[5000][1], lo, hi)
    err["PLATON sampling"] = (store.rebin(*half[0], lo, hi) - store.rebin(*half[1], lo, hi)) / 2
    res[name] = dict(bins=len(lo), signal_ppm=float(np.median(np.std(ref, 1))))
    for k, e in err.items():
        s = np.abs(e) / sigma; chi = np.sqrt((s ** 2).sum(1))      # whole spectrum: size of the error in sigma, all bins together
        res[name][k] = dict(rms_ppm=float(np.sqrt((e ** 2).mean())), p99=float(np.quantile(s, .99)), max=float(s.max()),
                            chi_median=float(np.median(chi)), chi_p95=float(np.quantile(chi, .95)), chi_max=float(chi.max()))
(OUT / "result.json").write_text(json.dumps(res, indent=1))
print("per bin: 99 % of bins below (sigma) | whole spectrum: median planet / 95 % of planets (sigma)")
keys = list(err)
print(f"{'layout':15s}{'bins':>6s}" + "".join(f"{k:>24s}" for k in keys))
for n, r in res.items():
    print(f"{n:15s}{r['bins']:6d}" + "".join(f"{r[k]['p99']:9.3f} | {r[k]['chi_median']:4.2f}/{r[k]['chi_p95']:5.2f}" for k in keys))
