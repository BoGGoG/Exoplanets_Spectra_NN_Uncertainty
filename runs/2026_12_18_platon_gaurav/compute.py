"""Our batched PLATON (slice 017) on Gaurav's 98,725 parameter rows, binned to the 52 Ariel bins; saved next to his spectra for compare.py.
Gaurav's columns: R_star [R_sun], R_p [R_jup], M_p [M_jup], T, log X of H2O, CH4, CO, CO2, NH3. t_star = Sun's (he gave none)."""
import sys, time; from pathlib import Path; import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from source_jax.platon_sim import forward as F, store
G = ROOT / "data/Gaurav"; OUT = Path(__file__).parent / "out"
p = np.load(G / "platon7_params.npy"); g = np.load(G / "platon7_binned_spec.npy"); wl_g = np.load(G / "wavelength_binned.npy")
z = np.load(ROOT / "data/abc/abc_level1.npz"); lam, w = z["lam"][0], z["width"][0]
assert np.allclose(lam, wl_g, rtol=1e-4), "Gaurav's grid is not the ABC grid"
rs, rp, mp, T = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
log_x = p[:, [4, 7, 5, 6, 8]]          # -> H2O, CO2, CH4, CO, NH3 (our order)
calc = F.range_calculator(0.49, 7.9); m = F.unbinned(F.make(calc=calc), calc); edges = store.coarse_edges(m.lam, 8)
B, ours, unb = 512, [], []
t0 = time.time()
for i in range(0, len(p), B):
    d, u = (np.asarray(a) for a in F.depths(m, T[i:i+B], log_x[i:i+B], rp[i:i+B], mp[i:i+B], rs[i:i+B], coarsen=8))
    ours.append(store.rebin(edges, d, lam - w / 2, lam + w / 2)); unb.append(u)
    if i == 0: print(f"first batch incl. compile {time.time() - t0:.1f} s", flush=True)
print(f"{len(p)} spectra in {time.time() - t0:.1f} s", flush=True)
np.savez(OUT / "ours.npz", ours=np.concatenate(ours), unbound=np.concatenate(unb), gaurav=g, params=p, lam=lam, width=w)
