# 002: Repulsive ensembles
Status: planned | Created: 2026-11-11 | Depends on: 001

## Goal
Replace or complement the standard deep ensemble with a **repulsive deep ensemble**, so that the
epistemic uncertainty is more meaningful. It is currently only about 10-30% of the aleatoric part, and the coverage is far
above nominal (RESULTS 2026-11-11).

## Background
- D'Angelo & Fortuin, "Repulsive Deep Ensembles are Bayesian", NeurIPS 2021 (arXiv:2106.11642):
  a kernelized repulsion term turns ensemble training into a Wasserstein gradient flow approximating the posterior;
  there are weight-space and function-space variants.
- Members must be trained jointly (the repulsion couples them), unlike the current sequential `train_ensemble.py`.

## Open design questions (decide before implementing)
- Weight-space vs function-space repulsion; KDE vs SVGD vs SGE gradient estimator.
- What is the "function": mus only, or mus and log sigma^2? Which measurement points (the batch, or extra inputs)?
- Repulsion strength (Bayesian-consistent 1/N vs tuned) and kernel bandwidth (median heuristic?).
- Baseline: joint training with zero repulsion (same batches) vs the existing independent ensembles.
- Evaluation metrics: RMSE, NLL of the ensemble Gaussian, coverage at several levels, epistemic/aleatoric ratio,
  behavior in sparse regions (T > 3000 K), WASP-39b.

## Plan
- [ ] Decide the design questions above
- [ ] Implement (new module, tests) + config-driven training script
- [ ] Baseline run (repulsion 0) and repulsive runs with the current best CNN architecture
- [ ] Compare against 2025_09_10/ensemble_2; record in RESULTS

## Definition of done
- Repulsive ensemble trainable from a config; tests pass.
- Comparison table in `docs/RESULTS.md`, with conclusions in `docs/STATE.md`.

## Log
