"""
Slice 015, step 1a: convert the ABC Level 1 files (Zenodo 6770103: all_data.csv, observations.hdf5; 52 bins per planet, descending lambda)
into one npz in planet_ID order, bins ascending in lambda. Needs h5py (env `pennylane`, not in exoplanets-jax).

    ~/miniconda3/envs/pennylane/bin/python runs/2026_12_15_abc_noise/convert.py   (from the repo root; data/abc/ = the two files)
Output: data/abc/abc_level1.npz (planet_ID, lam, width, depth, noise [N, 52]; every all_data.csv column as its own array).
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

D = Path("data/abc")
aux = pd.read_csv(D / "all_data.csv").sort_values("planet_ID").reset_index(drop=True)
n = len(aux)
arr = {k: np.zeros((n, 52)) for k in ("lam", "width", "depth", "noise")}
names = {"lam": "instrument_wlgrid", "width": "instrument_width", "depth": "instrument_spectrum", "noise": "instrument_noise"}
with h5py.File(D / "observations.hdf5", "r") as f:
    for i, pid in enumerate(aux["planet_ID"].to_numpy()):
        g = f[f"Planet_{pid}"]
        order = np.argsort(g["instrument_wlgrid"][:])
        for k, h in names.items():
            arr[k][i] = g[h][:][order]
cols = {c: aux[c].to_numpy() for c in aux.columns if aux[c].dtype != object}
np.savez_compressed(D / "abc_level1.npz", **arr, **cols)
print(n, "planets; lambda", arr["lam"][0, :3], "...", arr["lam"][0, -1], "; same grid for all:", bool(np.allclose(arr["lam"], arr["lam"][0])))
