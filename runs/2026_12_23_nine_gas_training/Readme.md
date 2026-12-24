# Slice 019: training on the nine-gas database
- `config.toml`: Gaussian baseline (Set Transformer, one member). Run 2026-12-23/24: `out/gauss_n300k_s0`, `gauss_n300k_s1`, `gauss_n75k_s0` (`--set train.n_train`, `train.seed`); results in `docs/RESULTS.md`, 2026-12-24.
- `measure.py constants | draws`: normalization constants (training planets) and 1M draws of the noise recipe (validation planets). CPU, < 1 min each. Results: slice file, "Step 1".
- `probe.py classes | speed | resume | all`: GPU probe (step 2) with a memory cap and guard; writes `out_probe/`. `--tiny` tests the script on the CPU. GPU run 2026-12-23 (deterministic ops, 6 GB cap): 123 ms per step, peak 1.75 GB, no rejected update, repeat and resume bit for bit equal; 100k steps ≈ 3.4 h.
- **`report.sh <run>`: all evaluation plots of a finished run** (`evaluate_dev.py`: validation and D sets; `diagnose.py`: S/N, confident misses, twins of the test sets; `notebooks/slice_019_preliminary.py`). CPU, ≈ 2 min.
- `dashboard.py`: live page of the queue, http://localhost:8019.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_23_nine_gas_training/measure.py constants
    $JPY -m source_jax.platon_sim.train --config runs/2026_12_23_nine_gas_training/config.toml      # training: only with Marco's OK
