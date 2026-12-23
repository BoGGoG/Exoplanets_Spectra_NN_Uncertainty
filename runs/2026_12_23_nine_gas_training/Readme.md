# Slice 019: training on the nine-gas database
- `config.toml`: Gaussian baseline (Set Transformer, one member). **Not run yet**; micro-batches from the GPU probe, number of steps provisional.
- `measure.py constants | draws`: normalization constants (training planets) and 1M draws of the noise recipe (validation planets). CPU, < 1 min each. Results: slice file, "Step 1".
- `probe.py classes | speed | resume | all`: GPU probe (step 2) with a memory cap and guard; writes `out_probe/`. `--tiny` tests the script on the CPU. GPU run 2026-12-23 (deterministic ops, 6 GB cap): 123 ms per step, peak 1.75 GB, no rejected update, repeat and resume bit for bit equal; 100k steps ≈ 3.4 h.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_23_nine_gas_training/measure.py constants
    $JPY -m source_jax.platon_sim.train --config runs/2026_12_23_nine_gas_training/config.toml      # training: only with Marco's OK
