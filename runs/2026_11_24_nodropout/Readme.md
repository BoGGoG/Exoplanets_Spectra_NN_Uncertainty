# 2026_11_24_nodropout (slice 005)

M = 10 CNNRegressors trained jointly without dropout (`model.dropout = 0.0`), otherwise as `2026_11_11_jax_ensemble`.
Plan and criteria: `docs/slices/005-no-dropout-repulsion.md`. Results: docs/RESULTS.md.

Step 1 (β = 0, seeds 0–2), from the repo root:

    bash runs/2026_11_24_nodropout/queue.sh "beta0_seed0 train.seed=0" "beta0_seed1 train.seed=1" "beta0_seed2 train.seed=2"

The queue skips complete runs; an interrupted run resumes from its checkpoint when the command is repeated.

`checks/`: CPU checks on the slice 002 members that motivated the slice (run with `JAX_PLATFORMS=cpu PYTHONPATH=.`
from the repo root): `dropout_modes.py` (pulls with dropout / BatchNorm on and off), `kernel_spread.py` (member spread
and kernel bandwidth with dropout on and off).
