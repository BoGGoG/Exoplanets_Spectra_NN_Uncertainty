# Slice 019: input scales and layout lengths on PLATON spectra (2026-12-23, CPU)
`PYTHONPATH=. JAX_PLATFORMS=cpu $JPY stats.py` -> `out/stats.txt`. 8,000 validation planets, `mixed_layout` snapped, noise 10-100 ppm (test-set rule). Result: slice 019, "Measured for this plan".
`review_checks.py` -> `out/review_checks.txt` (seconds): plan review with the decided noise recipe (S/N of the training spectra, constants, combined instruments, coverage of the best Gaussian).
`head_floor.py` -> `out/head_floor.txt` (seconds): NLL lost through the lower limit of the head's diagonal, full Gaussian KL (replaces point 5 of `review_checks.py`).
