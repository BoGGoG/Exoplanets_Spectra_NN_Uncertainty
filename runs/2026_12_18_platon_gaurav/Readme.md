# Our PLATON generator on Gaurav's parameters (slice 017, 2026-12-18)
Gaurav's 98,725 rows (`data/Gaurav/platon7_params.npy`: R_star, R_p, M_p, T, log X of H2O, CH4, CO, CO2, NH3; uniform priors) computed with our
batched PLATON (`source_jax/platon_sim/forward.py`, R = 2,500 stored, exact average to the 52 ABC bins) and compared with his
`platon7_binned_spec.npy` (his notebook `data/Gaurav/model_gen.ipynb`; his step from R = 1000 to the 52 bins is not in it).
```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false $JPY runs/2026_12_18_platon_gaurav/compute.py       # 32 s on the GPU -> out/ours.npz
XLA_PYTHON_CLIENT_PREALLOCATE=false $JPY runs/2026_12_18_platon_gaurav/top_pressure.py  # same with his top pressure 0.1 Pa
XLA_PYTHON_CLIENT_PREALLOCATE=false $JPY runs/2026_12_18_platon_gaurav/replicate.py     # his notebook exactly, 30 worst planets
```
## Result
- **Same simulator, same conventions:** median |relative difference| per bin 8e-5; offset median 0.9 ppm, shape rms 1.2 ppm (features 146 ppm, median).
  Per spectrum, max |rel| over the bins: median 0.09 %, 99 % 2.8 %.
- **Rejections:** his 982 NaN rows are all among our "unbound" planets (PLATON raises; he wrote NaN). We reject 643 more (1625): our top pressure
  1e-4 Pa vs his 0.1 Pa (with 0.1 Pa none of the 643 is rejected).
- **Outliers** (3,908 spectra with max |rel| > 1 %, up to ×6.7 in the red bins) are puffy planets (median scale height 1,200 km vs 96 km overall).
  For the 30 worst, his settings exactly (public `compute_depths`) reproduce his file to 9 % (median of max |rel|), ours differ by 65 %:
  mostly the top pressure (the atmosphere above 0.1 Pa matters when H is large). The remaining ≈ 9 % is probably his binning to the 52 bins (unknown).
- H⁻ absorption (on in ours, off in his) changes nothing here: free chemistry gives no electrons.

## His notebook unchanged (2026-12-18, second step)
`gaurav_notebook.py` = his code cells 0-2 extracted, only `PARAMS_FILE` changed to `data/Gaurav/platon7_params.npy`. Needs `h5py`
(installed into `exoplanets-jax` with pip, 3.16.0). Output in `out/gaurav_nb/` (R = 1000, 3221 points, 1.3 GB h5 + 1.3 GB npy; delete when done).
```bash
cd runs/2026_12_18_platon_gaurav/out/gaurav_nb && $JPY ../../gaurav_notebook.py    # 240 s on the GPU, 2.4 ms per spectrum
$JPY runs/2026_12_18_platon_gaurav/bin_edges_guess.py                               # which 52-bin edges reproduce his file
```
- Runs as is. 97,743 valid; the 982 invalid rows are exactly his NaN rows; the parameters it saves are identical to his `platon7_params.npy`.
- **His file is reproduced** by averaging this output (exact average of the piecewise-constant R = 1000 spectrum) over bins whose **edges are the
  arithmetic midpoints between the 52 centres** (ends mirrored): median |rel| 2.5e-7, 99 % 1.7e-5, max 1e-3. With the ABC bins
  (centre ± width / 2): 99 % 2e-3, max 15 %. PLATON's own binning to the ABC bins does not reproduce it either (`platon_bins.py`).
- **So his bins are not the ABC bins** in 9 of 52: 0, 1, 2, 3 (photometric bins, overlapping in ABC), 8, 9, 41 (his is 2.6× wider: ABC has a gap
  3.76-3.90 µm), 42, 51. Range 0.475-7.506 µm (ABC 0.500-7.514).
- Correction of the first section: the outliers there come from **both** the top pressure and these bin edges.

## His binning, from Gaurav (2026-12-20): exact reproduction
He binned with `spectres.spectres_numba(binned_wv, platon_wv*1e6, platon_spec)` (pip `spectres` 3.0.0, needs `numba`, here 0.68.1; both
installed into `exoplanets-jax`). `gaurav_binning.py` = his snippet verbatim (typo `platon&_spectra.npy` fixed), run in `out/gaurav_nb/`:
```bash
cd runs/2026_12_18_platon_gaurav/out/gaurav_nb && $JPY ../../gaurav_binning.py     # -> binned_by_spectres.npy
```
- **Bitwise identical to his `platon7_binned_spec.npy`** after casting to float32 (his dtype): all 98,725 × 52 values, same 982 NaN rows.
  (In float64 the values differ by ≤ 6e-8 relative: his float32 rounding.) So the GPU spectra were reproducible here, too.
- spectres builds bin edges from the centres (midpoints) for both grids, which is why the guessed edges in `bin_edges_guess.py` came close.
- **Full recipe for his data:** `gaurav_notebook.py` (one path changed) + `gaurav_binning.py`.

## Ariel bins instead of the spectres bins (2026-12-21)
`ariel_bins.py` (CPU, ~1 min, -> `out/ariel_bins.npz`): his R = 1000 spectra averaged over centre ± `instrument_width` / 2 from the ABC file.
Notebook: `notebooks/slice_017_gaurav.py` (also needs `out/gaurav_nb/{binned_by_spectres,platon7_params}.npy`; the two 1.3 GB files only to rerun `ariel_bins.py`).
- Ariel bins = ABC `observations.hdf5` (`instrument_wlgrid`, `instrument_width`), Ariel Tier 2: R ≈ 10 / 50 / 15 (ArielRad, arXiv:2009.07824). `wavelengths.npy` has centres only.
- Typical change in units of typical ABC noise (noise / feature size): 0.70 µm 1.2, 0.95 µm 0.9, 1.16 µm 1.4, 1.88 µm 0.5; all other bins < 0.2.
- **Correction of "mostly the top pressure" in the first section.** Max |rel| per spectrum, planets accepted by both:

| comparison | median | 99 % | spectra > 1 % |
|---|---|---|---|
| ours vs his file | 9.2e-4 | 2.8 % | 3908 |
| ours vs his spectra on the Ariel bins | 1.7e-4 | 2.5 % | 2318 |
| his spectra, Ariel bins vs his file (bins only) | 8.3e-4 | 2.1 % | 3268 |

  So the **typical** difference to his file is the bins; what remains on the same bins is large only for some spectra. The top pressure dominates the most extreme ones.
