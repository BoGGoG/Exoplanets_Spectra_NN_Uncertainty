# Slice 019: checks for the independent plan review (2026-12-23, CPU, no training)
`JAX_PLATFORMS=cpu NUMBA_NUM_THREADS=2 PYTHONPATH=. nice $JPY checks.py [1 2 3 4 5 7]` -> `out/checks.txt` (ignored by git). About 25 s for the slowest check; run them side by side.
Numbers = points of the review: 1 padding, 2 mean depth <= 0, 3 skipped updates, 4 checkpoint config, 5 head check, 7 density score (6 is a matter of protocol, no code).
Uses synthetic spectra, validation planets, saved slice 012 / 015 runs, and only the three D sets already used for planning (never `D_random_snapped`).
Result and requirements: `docs/slices/019-nine-gas-training.md`, "Independent review". The fixes in here (`signed_norm`, `merge_members` after the update) are prototypes, not the trainer.
`followup_checks.py` -> `out/followup_checks.txt` (seconds): follow-up review, layout shares under three sampling rules, capped against uncapped NLL.
