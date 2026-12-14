# Integrated gradients of the final Set Transformer (slice 014, step 4)

Which bins of a spectrum drive each prediction (6 posterior means, 6 log sd) of the 012 model `out_dec200_st_s0` (ensemble of 5, in the main
checkout `runs/2026_12_12_model_improvements/`). Code `source_jax/atmo/attribution.py` (method, baseline, modes in its docstring), test
`tests_jax/test_attribution.py`. CPU only, no training.

- Spectra: the first 1000 of the 012 test sets **ariel** (52 Ariel bins) and **A** (random layouts, R 0.5-100); same seeds as `evaluate.py`.
- IG w.r.t. the depths y; sigma fixed; baseline = the spectrum flat at its mean depth c; mode "frozen" (c and amplitude s of the model's
  normalization held at the spectrum's values), 64 trapezoid steps. Outputs in standardized units z.
- Check before the run (8 ariel spectra): completeness |sum IG - (f(y) - f(b))| <= 1.5e-3 (64 steps); per-bin maps of "frozen" and "free"
  (normalization recomputed along the path, 256 steps) correlate at median 0.98-0.996 per output.
- Run: `bash runs/2026_12_14_integrated_gradients/run.sh` (from the slice worktree). Outputs in `out/` (ignored).
