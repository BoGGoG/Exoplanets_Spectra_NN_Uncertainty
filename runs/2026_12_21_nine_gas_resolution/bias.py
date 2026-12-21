"""Slice 018, step 2b: how far do the binning errors of check.py move the retrieved parameters? First 100 planets of check.py (run that first).
Linear estimate: shift = (J' C^-1 J + P)^-1 J' C^-1 error, in units of the parameter's own uncertainty; J from finite differences (GPU, seconds),
P = prior (SD of the uniform ranges), 13 free parameters (T, 9 gases, R_p, M_p, R_s). sigma as in check.py.
Also: stored R = 5,000 with the bin edges moved to the nearest stored edge ("aligned"; reference = full grid with the same moved edges)."""
import json, sys, tomllib
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from source_jax.binning import instruments as I
from source_jax.platon_sim import forward as F, generate as G, store
OUT = Path(__file__).parent / "out"; M = 100
cfg = G.Config(**tomllib.loads((ROOT / "runs/2026_12_21_nine_gas_database/config.toml").read_text()))
z = np.load(OUT / "full.npz"); lam = np.asarray(z["lam"], float); depth = z["depth"][:M].astype(float) * 1e6
x0 = np.column_stack([z["theta"], z["rp"], z["mp"], z["rs"]])[:M]; names = ["T", *cfg.log_x, "rp", "mp", "rs"]
step = np.column_stack([x0[:, 0] * .01, np.full((M, 9), .05), x0[:, 10] * .001, x0[:, 11] * .02, x0[:, 12] * .001])
step[:, 0] *= np.where(x0[:, 0] > 2900, -1, 1)
ranges = np.array([cfg.planet_ranges["T"], *cfg.log_x.values(), *(cfg.planet_ranges[k] for k in ("rp", "mp", "rs"))]); prior_sd = np.ptp(ranges, axis=1) / np.sqrt(12)
atm = cfg.atmosphere(); calc = F.range_calculator(cfg.lam_min, cfg.lam_max, atm.gases, ref_pressure=atm.p_bottom); model = F.unbinned(F.make(calc=calc, atm=atm), calc)
def run(x):
    d, unbound = F.depths(model, x[:, 0], x[:, 1:10], x[:, 10], x[:, 11], x[:, 12], cfg.t_star, coarsen=1); return np.asarray(d, float) * 1e6, np.asarray(unbound)
base, _ = run(x0); assert np.abs(base / depth - 1).max() < 1e-5
J, ok = [], np.ones(M, bool)
for p in range(13):
    x = x0.copy(); x[:, p] += step[:, p]; d, u = run(x); ok &= ~u; J.append((d - base) / step[:, p][:, None])
def edges_of(l, k):
    e = store.coarse_edges(l, k); e[0] = .2; return e
full = edges_of(lam, 1); st = {r: (edges_of(lam, 20000 // r), store.coarsen(depth, 20000 // r)) for r in (10000, 5000, 2500)}
half = [(edges_of(lam[i::2], 1), depth[:, i::2]) for i in (0, 1)]
res = {}
print("planets", ok.sum(), "| share of planets with at least one of 13 parameters shifted by > 0.5 and > 1 of its uncertainty [30 ppm at R = 100]")
def snap(x):
    """The nearest edge of the cells stored at R = 5,000."""
    e = st[5000][0]; j = np.clip(np.searchsorted(e, x), 1, len(e) - 1)
    return np.where(x - e[j - 1] < e[j] - x, e[j - 1], e[j])
def shifts(lo, hi, errs):
    s = 30 * np.sqrt((lo + hi) / 2 / (hi - lo) / 100); Jb = np.stack([store.rebin(full, j, lo, hi) for j in J], 2) / s[None, :, None]
    out = {k: [] for k in errs}
    for i in np.where(ok)[0]:
        C = np.linalg.inv(np.einsum("na,nb->ab", Jb[i], Jb[i]) * np.outer(prior_sd, prior_sd) + np.eye(13)); sd = np.sqrt(np.diag(C))
        for k, e in errs.items(): out[k].append(np.abs(C @ (prior_sd * (Jb[i].T @ (e[i] / s)))) / sd)
    return {k: np.array(v) for k, v in out.items()}
for n in ("ariel", "wfc3_g141", "niriss_soss_o1", "nirspec_prism", "nirspec_g395h", "miri_mrs"):
    lo, hi = I.layout(n); hi = np.minimum(hi, full[-1]); ref = store.rebin(full, depth, lo, hi)
    errs = {f"stored {r}": store.rebin(*v, lo, hi) - ref for r, v in st.items()} | {"PLATON sampling": (store.rebin(*half[0], lo, hi) - store.rebin(*half[1], lo, hi)) / 2}
    a, b = snap(lo), snap(hi); keep = b > a; a, b = a[keep], b[keep]
    r = shifts(lo, hi, errs) | shifts(a, b, {"stored 5000, aligned": store.rebin(*st[5000], a, b) - store.rebin(full, depth, a, b)})
    res[n] = {k: dict(p95=float(np.quantile(v, .95)), p99=float(np.quantile(v, .99)), max=float(v.max()), planets_over_half=float((v.max(1) > .5).mean()),
                      planets_over_1=float((v.max(1) > 1).mean())) for k, v in r.items()}
    print(f"{n:15s}", " | ".join(f"{k}: {x['planets_over_half']:.0%} {x['planets_over_1']:.0%} (max {x['max']:.2g})" for k, x in res[n].items()), flush=True)
(OUT / "bias.json").write_text(json.dumps(res, indent=1))
