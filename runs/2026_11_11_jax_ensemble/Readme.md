# 2026_11_11_jax_ensemble (slice 002, Phase B)

M = 10 CNNRegressors trained jointly (vmap), same batches, per-member dropout keys, per-member grad clipping,
best epoch per member by validation NLL. Recipe as in `2026_11_11_jax_single`, but 123 epochs
(four complete cosine cycles).

    PY=~/miniconda3/envs/exoplanets-jax/bin/python
    $PY -m source_jax.run --config runs/2026_11_11_jax_ensemble/config.toml --out runs/2026_11_11_jax_ensemble/out/beta0_seed0
    $PY -m source_jax.run --config runs/2026_11_11_jax_ensemble/config.toml --set train.beta=1 --out runs/2026_11_11_jax_ensemble/out/beta1_mu_seed0

Outputs (ignored by git) in `out/<variant>/`. Results: docs/RESULTS.md.

Queue (sequential, retries on CUDA init failure, skips complete runs):

    bash runs/2026_11_11_jax_ensemble/queue.sh "beta100_mu_seed0 train.beta=100" "beta1000_mu_seed0 train.beta=1000" ...

Runs save a resumable checkpoint to `out/<variant>/checkpoint/` every 5 epochs; after a crash, re-running the same
command (or the queue) resumes from it. The checkpoint is deleted once the run's outputs are written.
