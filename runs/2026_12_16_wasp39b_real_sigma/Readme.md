# Slice 015, step 5: WASP-39b with its real error bars (2026-12-16)

- `wasp39b_real.py`: old (012 `out_st_s{0,1}`, old noise) and new (015 `st_s{0,1}`, noise = independent) model and the broad run (`runs/2026_12_15_noise_broad/out/st_s{0,1}`, added 2026-12-16 afternoon) on WASP-39b PRISM + MIRI
  with the real σ (`data/wasp39b_jwst/wasp39b_with_errors.npz`; MIRI bins overlapping PRISM dropped; 0.5–7.8 µm: 216 bins "native",
  108 "pairs"); σ × k, k = 0.25 … 4; IG at k = 0.5, 1, 2. GPU with `ATMO_PRED_CHUNK_SCALE=0.25`, ≈ 2 min.
- `shape_check.py`: same depths, σ with the real level at 1.5 µm but another shape (flat, ABC median, 200 random ABC shapes): is the flag
  caused by the noise shape?
- `shape_diag.py`: which feature of the real σ? PRISM only, smoothed σ, MIRI step removed, combinations (k = 1, all models).
- `window_swap.py`: real ↔ ABC median σ shape swapped window by window (0.5 … 7.8 µm, 7 windows), k = 1, all models.
- Outputs (gitignored): `out/wasp39b_real.npz`, `out/wasp39b_real.log`, `out/shape_check.log`, `out/shape_diag.{log,npz}`, `out/window_swap.{log,npz}`. Results: RESULTS 2026-12-16 (slice 015, step 5).
  The first run (old + new only) is kept as `out/*_v1.*`.
