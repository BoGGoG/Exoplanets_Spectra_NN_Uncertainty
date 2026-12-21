"""His R = 1000 notebook output (out/gaurav_nb) averaged over the Ariel bins of the ABC file (centre +- instrument_width / 2) instead of the
spectres bins (edges halfway between the centres). Same spectra, same average: only the 52 output bins change. CPU, ~1 min.
-> out/ariel_bins.npz, read by notebooks/slice_017_gaurav.py. Checks: our average over the spectres bins must give his file."""
from pathlib import Path
import sys
import h5py, numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from source_jax.platon_sim import store
from spectres.spectral_resampling_numba import make_bins
OUT = Path(__file__).parent / "out"; NB = OUT / "gaurav_nb"
his = np.load(ROOT / "data/Gaurav/platon7_binned_spec.npy"); centre = np.load(ROOT / "data/Gaurav/wavelength_binned.npy")

# the Ariel bins, straight from the public ABC file
with h5py.File(ROOT / "data/abc/observations.hdf5") as f:
    first = f["Planet_0"]; order = np.argsort(first["instrument_wlgrid"][:])
    lam, width = first["instrument_wlgrid"][:][order], first["instrument_width"][:][order]
z = np.load(ROOT / "data/abc/abc_level1.npz")
assert np.array_equal(lam, centre) and (z["lam"] == lam).all() and (z["width"] == width).all()   # one grid for all 105,887 planets
ariel = np.stack([lam - width / 2, lam + width / 2])
mid = make_bins(centre)[0]

wl = np.load(NB / "platon7_wavelengths_m.npy") * 1e6; fine = make_bins(wl)[0]      # input cells as spectres sees them
spec = np.load(NB / "platon7_spectra.npy", mmap_mode="r"); valid = np.load(NB / "platon7_valid.npy")
on_ariel, check = np.full(his.shape, np.nan), np.full(his.shape, np.nan)
for j in range(0, len(spec), 5000):
    k = np.arange(j, min(j + 5000, len(spec))); k = k[valid[k]]
    on_ariel[k] = store.rebin(fine, spec[k], *ariel); check[k] = store.rebin(fine, spec[k], mid[:-1], mid[1:])
err = np.abs(check[valid] / his[valid] - 1)
print(f"control, our average over the spectres bins vs his file: max |rel| {err.max():.1e}"); assert err.max() < 1e-6

# example planets by a fixed rule: quantiles of the largest |difference| / feature size
d = np.abs(his[valid] - on_ariel[valid]).max(1) / np.ptp(on_ariel[valid], 1); rows = np.where(valid)[0][np.argsort(d)]
q = np.array([0.5, 0.9, 0.99]); ex = rows[(q * (len(rows) - 1)).round().astype(int)]
# yardstick: noise of the ABC spectra relative to the feature size of the same (noise-free) spectrum, median planet, per bin
noise = np.median(z["noise"] / np.ptp(z["depth"], axis=1)[:, None], 0)
np.savez(OUT / "ariel_bins.npz", lam=lam, width=width, ariel=ariel, mid=mid, on_ariel=on_ariel, noise_over_feature=noise, control_max_rel=err.max(),
         ex_rows=ex, ex_q=q, ex_spec=np.asarray(spec[ex]), wl=wl)

r = (his[valid] - on_ariel[valid]); f_ = np.ptp(on_ariel[valid], 1)[:, None]
s = np.abs(r) / f_ / noise
print("noise / feature per bin", np.round(noise, 3))
for i in range(52): print(i, lam[i].round(3), f"width ratio {np.diff(mid)[i] / width[i]:.2f}  |d|/feature median {np.median(np.abs(r[:, i:i+1]) / f_):.1e} 95% {np.quantile(np.abs(r[:, i:i+1]) / f_, .95):.1e}  in sigma median {np.median(s[:, i]):.3f} 95% {np.quantile(s[:, i], .95):.2f}  max|rel| {np.abs(r[:, i] / on_ariel[valid][:, i]).max():.1e}")
o = np.load(OUT / "ours.npz"); ok = valid & ~o["unbound"]
def summary(a, b): x = np.abs(a / b - 1).max(1); return f"median {np.median(x):.2e}, 99 % {np.quantile(x, .99):.2e}, > 1 %: {(x > .01).sum()} spectra"
print("ours (Ariel bins, top 1e-4 Pa) vs his file          :", summary(o["ours"][ok], his[ok]))
print("ours (Ariel bins, top 1e-4 Pa) vs his on Ariel bins :", summary(o["ours"][ok], on_ariel[ok]))
print("his on Ariel bins vs his file (binning only)        :", summary(on_ariel[ok], his[ok]))
