"""Gaurav's binning step (his message to Marco, 2026-12-20), verbatim except: the typo 'platon&_spectra.npy' -> 'platon7_spectra.npy', and
'./wavelength_binned.npy' from data/Gaurav. Run in out/gaurav_nb/ (output of gaurav_notebook.py). Then compared with his platon7_binned_spec.npy."""
import numpy as np
G = "/home/bigbogo/Documents/Projects/Exoplanets/Exoplanets_Marco/data/Gaurav/"

# ---- his code ----
platon_wv = np.load('./platon7_wavelengths_m.npy')
platon_params = np.load('./platon7_params.npy')
platon_spec = np.load('./platon7_spectra.npy')
binned_wv = np.load(G + 'wavelength_binned.npy')

from spectres import spectres_numba
binned_models = spectres_numba(binned_wv, platon_wv*1e6, platon_spec)
# ---- end of his code ----

np.save("binned_by_spectres.npy", binned_models)
g = np.load(G + "platon7_binned_spec.npy")
print("shapes", binned_models.shape, binned_models.dtype, "| his", g.shape, g.dtype)
print("params identical:", np.array_equal(platon_params, np.load(G + "platon7_params.npy")))
nan_o, nan_g = np.isnan(binned_models).any(1), np.isnan(g).any(1); print("NaN rows: ours", nan_o.sum(), "his", nan_g.sum(), "same rows:", np.array_equal(nan_o, nan_g))
v = ~nan_g; b = binned_models[v]; h = g[v]
print("bitwise equal as stored dtype:", np.array_equal(b.astype(g.dtype), h), f"| equal values {(b.astype(g.dtype) == h).mean():.4%}")
r = np.abs(b.astype(float) / h - 1)
print("max |rel|", r.max(), "| median", np.median(r), "| rows with any difference", (r.max(1) > 0).sum())
