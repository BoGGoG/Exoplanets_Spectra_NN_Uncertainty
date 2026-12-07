# Stage 0a of the binning-independent plan (slice 007)

Exact linear toy d(λ) = r + a f(λ) (template of plan Fig. 1), θ = (r, a), Gaussian prior, noise per bin σ_i ∝ 1/√Δλ_i times an exposure factor.
Deep Sets encoder + Gaussian output with full covariance, ensemble of 5 members, trained on the fly with a fresh random layout, θ and noise per
example (R log-uniform in [1, 100], sub-ranges, jitter, merges, dropped bins, gaps). Compared with the exact posterior on test sets A–E.
Protocol and pass thresholds, fixed before the run: `docs/slices/007-binning-independent-plan.md` ("Stage 0a protocol").
Code: `source_jax/binning/` (tests `tests_jax/test_binning_stage0.py`). Notebook: `notebooks/slice_007_binning_plan.py`.

Run (CPU, env exoplanets-jax; the run was started from a snapshot copy of `source_jax/` in /tmp, identical to the worktree code at the time):
```bash
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
JAX_PLATFORMS=cpu $JPY -m source_jax.binning.train0a --config runs/2026_12_03_stage0a/config.toml      # ~1 h, writes out/
JAX_PLATFORMS=cpu $JPY -m source_jax.binning.eval0a --out runs/2026_12_03_stage0a/out                 # writes out/eval/{summary.json,arrays.npz}
```
Outputs (`out/`, gitignored): `ensemble.eqx`, `meta.json`, `history.jsonl`, `train.log`, `eval/`.
