# PLATON against ABC (TauREx) on the same planets (slice 017, step 4)
500 planets (50 per T decile, T <= 4000 K, seed 0), same 52 bins, ABC conventions (`source_jax/platon_sim/single.py`). GPU, 19 s for 5000 spectra.
Run from the repo root: `compare.py` (PLATON, writes `out/compare.npz`) → `score.py` (reading rules), `plots.py` (`out/figures/`);
`diagnose.py`, `settings_check.py`: where the differences come from. Numbers: log of `docs/slices/017-platon.md`.
