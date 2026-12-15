# ABC noise vs the planet, and vs our generator (slice 015, step 1a)

CPU only, no training.
- Data: ABC Level 1 (Zenodo 6770103, CC-BY-4.0; Changeat & Yip 2023): `all_data.csv` and `observations.hdf5` (only these two members of
  `Level1Data.zip`, fetched by HTTP range requests with `remote_zip.py URL MEMBER DEST`, 2026-12-15) in `data/abc/` (gitignored; main checkout).
- `convert.py` (env `pennylane`: needs h5py) → `data/abc/abc_level1.npz` (bins ascending in λ, planet_ID order).
- `analyse.py` (env `exoplanets-jax`) → `out/abc_noise.npz`, `out/summary.txt`: σ at 1.5 µm scaled to a 0.1 µm bin (σ_ref), σ_ref / c,
  σ_ref / δ_H, correlations with T, h, δ_H, the shape over λ; the same for our generator's default noise on the Ariel layout.
- Results: RESULTS 2026-12-15 (slice 015, ABC noise); slice log.
