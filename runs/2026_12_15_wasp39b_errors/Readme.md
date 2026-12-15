# The real error bars of our WASP-39b spectrum (slice 015, step 1b)

- `data/observation_wasp39b.npy` = FIREFLy NIRSpec PRISM (Rustamkulov et al. 2023, Zenodo 7388032; 207 points) + Tiberius MIRI LRS
  (Powell et al. 2024, Zenodo 10055845; 26 bins of 0.25 µm). Matched point by point (λ to 5e-6 µm, depth to 5e-8). Both CC-BY-4.0.
- Fetched 2026-12-15 by HTTP range requests (only the spectrum files) into `data/wasp39b_jwst/` (gitignored, main checkout):
  `rustamkulov2023/*_transit_spec.h5`, `powell2024/*-spectrum.h5`, `carter2024/` (Carter et al. 2024 benchmark spectra, Zenodo 10161743, for later).
- `assemble.py` (env `pennylane`, h5py) → `data/wasp39b_jwst/wasp39b_with_errors.npz` (λ, edges, depth, σ, instrument).
  PRISM edges: geometric midpoints (not in the file); MIRI edges: from the bin half widths.
- Results: RESULTS 2026-12-15 (slice 015, WASP-39b error bars).
