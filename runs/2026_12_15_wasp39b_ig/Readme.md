# WASP-39b: prediction and integrated gradients of the final Set Transformer (slice 014, last step)

First look at the real spectrum with the 012 model `out_dec200_st_s0` (ensemble of 5, main checkout `runs/2026_12_12_model_improvements/`).
CPU only, no training. Out of the generator's domain: not a retrieval.

- `wasp39b_ig.py` (≈ 3 min): `data/observation_wasp39b.npy` (233 points, no error bars, no bin edges) cut to 0.5–7.8 µm (217 points; MIRI
  point at 5.125 µm dropped); edges = geometric midpoints; layouts "native" (R median 135, max 262) and "pairs" (109 bins, R median 66).
  σ = the generator's formula (`generator.noise_sd`) with WASP-39b's values (Faedi 2011: M_p 0.28 M_J, R_⋆ 0.895 R_☉, T_eq 1116 K; m = 1).
  Predictions at σ × k, k = 0.25 … 4; IG w.r.t. the depths (as `attribution.py`, frozen, 64 steps) at k = 0.5, 1, 2 → `out/wasp39b_ig.npz`.
- `baseline_check.py` (≈ 1 min): member disagreement D at the spectrum and D0 at the flat IG baseline, first 300 spectra of the 012 test
  sets ariel and A → `out/baseline_check.npz`.
- Run from the slice worktree: `JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_15_wasp39b_ig/<script>.py`. Outputs in `out/` (ignored).
- Results: RESULTS 2026-12-15 (WASP-39b); notebook `notebooks/slice_014_lr_training.py`, section 4.
