# 2026_11_11_jax_single (slice 002, Phase A)

Single CNNRegressor (JAX/Equinox port of CNNTimeSeriesRegressor), trained with the baseline recipe of
`runs/2025_09_10/out/ensemble/ensemble_2` members: AdamW lr 1e-3, wd 0.01, cosine restarts per epoch,
batch 32, 150 epochs, grad clip 1.0, best epoch by validation NLL. Differences: no SWA, schedule over all
150 epochs (PyTorch: over 130, then SWA).

    PY=~/miniconda3/envs/exoplanets-jax/bin/python
    $PY -m source_jax.run --config runs/2026_11_11_jax_single/config.toml --set train.seed=0 --out runs/2026_11_11_jax_single/out/seed0

Outputs (ignored by git) in `out/seed*/`. Results: see docs/RESULTS.md.
