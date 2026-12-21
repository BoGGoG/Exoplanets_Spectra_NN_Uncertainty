"""Step 7: how coarse may the stored spectrum be? 300 ABC planets at R = 20,000, stored at 20,000 / k, binned to the Ariel bins and to random
layouts; error in units of the noise, compared with binning at full resolution. Noise: ABC's, scaled to other bin widths as 1/sqrt(width)."""
import sys; from pathlib import Path; import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from source_jax.platon_sim import forward as F, single as S, store
from source_jax.binning.layouts import random_layout
z = np.load("data/abc/abc_level1.npz"); T = z["planet_temp_model"]; rng = np.random.default_rng(7)
i = rng.choice(np.where(T <= 4000)[0], 300, replace=False); th = np.stack([np.log10(z[f"{g}_model"][i]) for g in S.GASES], 1)
calc = F.range_calculator(0.49, 7.9); m = F.unbinned(F.make(calc=calc), calc)
out = [F.depths(m, T[i][a:a+50], th[a:a+50], z["planet_radius"][i][a:a+50], z["planet_mass"][i][a:a+50], z["star_radius"][i][a:a+50]) for a in range(0, 300, 50)]
d = np.concatenate([np.asarray(o[0], float) for o in out]); ok = ~np.concatenate([np.asarray(o[1]) for o in out]); d, noise = d[ok], z["noise"][i][ok]
lam, w = z["lam"][0], z["width"][0]; e1 = store.coarse_edges(m.lam, 1); print("planets", len(d), "points", d.shape[1], "range", e1[[0, -1]])
sig_ref = noise * np.sqrt(w)   # noise * sqrt(width), per planet and Ariel bin
def sigma(lo, hi): c = .5 * (lo + hi); return np.stack([np.interp(c, lam, s) for s in sig_ref]) / np.sqrt(hi - lo)
sets = {"Ariel 52 bins": [(lam - w / 2, lam + w / 2)]}
for nm, rr in (("random R 0.5-100 (training)", (.5, 100)), ("random R 150-300", (150, 300)), ("random R 300-1000", (300, 1000))):
    sets[nm] = [random_layout(rng, r_range=rr, lam_range=(.5, 7.8)) for _ in range(40)]
print("99 % quantile of |error| / noise over planets and bins (max in brackets)")
for nm, lays in sets.items():
    ref = [store.rebin(e1, d, *l) for l in lays]; sg = [sigma(*l) for l in lays]; row = []
    for k in (2, 4, 8, 20, 40):
        e, c = store.coarse_edges(m.lam, k), store.coarsen(d, k)
        x = np.concatenate([np.abs(store.rebin(e, c, *l) - r) / s for l, r, s in zip(lays, ref, sg)], 1); row.append(f"R{20000//k}: {np.quantile(x, .99):.3f} ({x.max():.2f})")
    for k in (2, 4):   # PLATON itself evaluated on every k-th wavelength only
        e = store.coarse_edges(m.lam[::k], 1); x = np.concatenate([np.abs(store.rebin(e, d[:, ::k], *(np.clip(a, e[0], e[-1]) for a in l)) - r) / s for l, r, s in zip(lays, ref, sg)], 1)
        row.append(f"every {k}th point: {np.quantile(x, .99):.3f}")
    print(f"{nm:28s}", " | ".join(row))
b = store.rebin(e1, d, lam - w / 2, lam + w / 2)
mm = F.make(lam - w / 2, lam + w / 2); q = np.concatenate([np.asarray(F.depths(mm, T[i][a:a+50], th[a:a+50], z["planet_radius"][i][a:a+50], z["planet_mass"][i][a:a+50], z["star_radius"][i][a:a+50])[0]) for a in range(0, 300, 50)])[ok]
x = abs(q - b) / noise; print("our binning vs PLATON's own (Ariel bins): |diff| / noise median, 99 %", np.median(x).round(3), np.quantile(x, .99).round(3))
for k in (4, 8, 20): print(f"R{20000//k}: {d.shape[1]//k*4/1e3:.0f} kB per spectrum, 100k = {d.shape[1]//k*4e5/1e9:.1f} GB, 1M = {d.shape[1]//k*4e6/1e9:.1f} GB")
