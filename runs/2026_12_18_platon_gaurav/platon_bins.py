"""Hypothesis: his 52-bin file came from his notebook with WAVELENGTH_BINS = the 52 ABC bins (PLATON's own binning). His physics settings
copied from gaurav_notebook.py; run on the 300 rows where the R = 1000 output averaged differs most from his file, plus 2000 random rows."""
from pathlib import Path; import numpy as np
from platon.TP_profile import Profile; from platon.transit_depth_calculator import TransitDepthCalculator; from platon.constants import M_jup, R_jup, R_sun
D = Path(__file__).parent / "out"; nb = D / "gaurav_nb"; G = Path("/home/bigbogo/Documents/Projects/Exoplanets/Exoplanets_Marco/data/Gaurav")
p = np.load(G / "platon7_params.npy"); g = np.load(G / "platon7_binned_spec.npy"); valid = np.load(nb / "platon7_valid.npy")
s = np.load(nb / "platon7_spectra.npy", mmap_mode="r"); wl = np.load(nb / "platon7_wavelengths_m.npy") * 1e6
z = np.load(D / "ours.npz"); lam, w = z["lam"], z["width"]; lo, hi = lam - w / 2, lam + w / 2
m = (wl[None] >= lo[:, None]) & (wl[None] < hi[:, None])
avg = np.concatenate([(np.asarray(s[j:j + 5000], float) @ m.T) / m.sum(1) for j in range(0, len(p), 5000)])
r_avg = np.where(valid[:, None], np.abs(avg / g - 1), 0).max(1)
print("R = 1000 averaged vs his file, max |rel| per spectrum: median %.1e, 99 %% %.1e, > 1e-3: %d spectra" % (np.median(r_avg[valid]), np.quantile(r_avg[valid], .99), (r_avg > 1e-3).sum()))
H = 1.380649e-23 * p[:, 3] / (2.3 * 1.6605e-27 * 6.674e-11 * p[:, 2] * M_jup / (p[:, 1] * R_jup) ** 2) / 1e3
print("scale height km, median: those > 1e-3 %.0f, all %.0f" % (np.median(H[r_avg > 1e-3]), np.median(H)))
worst = np.argsort(-r_avg)[:300]; rnd = np.random.default_rng(1).choice(np.where(valid)[0], 2000, replace=False)
calc = TransitDepthCalculator(include_opacities=["H2O", "CH4", "CO", "CO2", "NH3"], ref_pressure=1e6, downsample=1)
calc.change_wavelength_bins(1e-6 * np.column_stack([lo, hi]))
P = np.geomspace(1e-1, 1e6, 100)
def one(k):
    xt = 10.0 ** p[k, 4:]; bg = 1 - xt.sum(); v = np.concatenate([xt, [bg / 1.17, bg * 0.17 / 1.17]])
    return np.asarray(calc.compute_depths(Profile(P, np.full(100, float(p[k, 3]))), float(p[k, 0] * R_sun), float(p[k, 2] * M_jup), float(p[k, 1] * R_jup),
        logZ=None, CO_ratio=None, gases=["H2O", "CH4", "CO", "CO2", "NH3", "H2", "He"], vmrs=v, add_gas_absorption=True,
        add_collisional_absorption=True, add_H_minus_absorption=False, add_scattering=True)[1], float)
for nm, idx in (("300 worst", worst), ("2000 random", rnd)):
    pb = np.array([one(k) for k in idx]); a = np.abs(pb / g[idx] - 1).max(1); b = r_avg[idx]
    print(f"{nm:12s} PLATON's 52 bins vs his file: median {np.median(a):.1e}, max {a.max():.1e}, exact (<1e-5) {(a < 1e-5).mean():.0%}"
          f"  | R=1000 averaged: median {np.median(b):.1e}, max {b.max():.1e}")
