# Slice 019: training on the nine-gas database
- `config.toml`: Gaussian baseline (Set Transformer, one member). **Not run yet**; micro-batches and steps are provisional until the GPU probe.
- `measure.py constants | draws`: normalization constants (training planets) and 1M draws of the noise recipe (validation planets). CPU, < 1 min each. Results: slice file, "Step 1".

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_23_nine_gas_training/measure.py constants
    $JPY -m source_jax.platon_sim.train --config runs/2026_12_23_nine_gas_training/config.toml      # training: only with Marco's OK
