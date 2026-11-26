# Project state

_Last updated: 2026-11-26_

## Summary
- **Classical pipeline: done.** CNNTimeSeriesRegressor + NLL loss + 10-15-member deep ensembles,
  hpopt -> continue -> ensemble -> inference, WASP-39b inference. Paper draft describes this.
- **Quantum track: unfinished.** QNN_01..07 explored (Sep/Oct 2025). The QRNN comparison
  (`runs/2025_10_02_QRNNComp`) was trained but never written up, and its QGRU runs are
  invalid because of a bug (see below).
- **Codebase: refactored (slice 001).** Behavior-preserving, 2026-11-11, with a pytest suite and bug fixes.
- **Now:** repulsive ensembles in JAX (slice 002). Phase A done (JAX port validated against PyTorch). Phase B:
  jointly trained M = 10 ensembles reproduce PyTorch; β scan over repulsion spaces mu / mu_logs2 / loglik done
  (RESULTS 2026-11-11 … 13). Best **with dropout** (superseded by slice 005): **loglik repulsion at β = 1e4** (member val NLL −17.88 ± 0.01 over 3 seeds
  vs −17.746) and the **global σ_syst head** with validation scaling (c+d: best per-spectrum calibration).
  mu / mu_logs2 repulsion collapses into outlier predictions at β ≥ 1e4 / 1e5. Training runs are resumable
  (checkpoints every 5 epochs) because of repeated PC power-loss crashes under long GPU load.
  Notebooks: `notebooks/slice_002_jax_runs.py` (all JAX runs), `notebooks/slice_002_repulsive_ensembles.py`.
- **2026-11-24 (slice 005):** dropout was the cause of the over-wide σ and made the slice 002 repulsion act on noise. Trained without dropout
  (β = 0, 3 seeds) the members are calibrated and RMSE is 15–61 % lower; the ensemble needs one variance factor per target (ENCE 0.06–0.15).
  The repulsion scan (loglik β = 1e2 to 1e5, seed 0) is **done** (2026-11-25): no β improves the val NLL, 1e5 breaks members; global head (3 seeds): (c+d) slightly but consistently better than (a+d) (test NLL lower in 18/18, ENCE in 16/18).
  loglik β = 3e4 and μ space 1e3 / 1e4 (seed 0) fail the rules fixed beforehand: repulsion at full N_train is closed. The lr schedule tests (2026-11-25) do not change the picture (3 of 6 targets, the rule needs 4). Notebook `notebooks/slice_005_no_dropout_repulsion.py`, notes `docs/notes/repulsive_ensembles.tex`,
  slides `docs/slides/repulsive_ensembles/`.
- **2026-11-26 (slice 005 step 5, overnight; committed, Marco's review of the choices open):** split by planet (grouped, 3 seeds): the planet overlap makes no measurable difference at full N_train.
  N_train scan (1k–30k, grouped split, constant steps and constant epochs, 3 seeds): members are over-confident below ~10k spectra (pull std 1.1–1.6); the relative ensemble spread
  σ_stat/σ_syst does not grow at small N (an apparent growth came from selecting members at the lr peak); loglik repulsion does not help at N = 1k either. Constant epochs is the
  better protocol at small N. Runs in `runs/2026_11_25_grouped_split`, `runs/2026_11_26_ntrain_scan`; RESULTS 2026-11-26. New option `train.eval_every`.
- From now on: new code in JAX, one marimo notebook per slice, no commits without approval.

## Active / next slices
| Slice | Status |
|---|---|
| [001 refactor v2](slices/001-refactor-v2.md) | done |
| [002 repulsive ensembles (JAX)](slices/002-repulsive-ensembles.md) | in progress: Phase A done; Phase B β × space scan done, superseded by slice 005 (dropout) |
| [003 rerun QRNN comparison](slices/003-rerun-qrnn-comparison.md) | planned |
| [004 paper writeup](slices/004-paper-writeup.md) | planned |
| [005 no-dropout ensembles + repulsion](slices/005-no-dropout-repulsion.md) | in progress: step 1 done (σ calibrated per member, RMSE much better); loglik (to 1e5, incl. 3e4) and μ scan (seed 0) done 2026-11-25: no run passes; head (3 seeds) slightly better; lr schedule tests done: no change of the picture; N_train scan done 2026-11-26 (results above); notebook, notes, slides done; all steps done, committed 2026-11-26; status "done" waits for Marco's review of the choices (HANDOFF) |

## Known issues / caveats
- **The train / val / test split is by spectrum, not by planet** (found 2026-11-25): 99.5 % of the test spectra have their T value in train. Tested 2026-11-26 (3 seeds):
  no measurable effect at full N_train; the N_train scan uses the grouped split (`[data] split = "grouped"`). Also: `bin_00` is dropped by accident (51 instead of 52 bins), 599 T values occur only once. See IDEAS, "Data and split", and RESULTS.
- **QGRU bug (fixed 2026-11-11):** before the fix, the QGRU quantum weights were never trained or saved.
  All QNN_05 / QNN_07 results are therefore "random fixed quantum features", and their
  checkpoints give different predictions on every load.
- Optuna studies before 2026-11-11 selected trials by **test** loss (fixed: validation loss now).
- `get_best_model_from_trials` picks the LARGEST model in the best-q quantile (code always did this;
  old printout said "lowest"). Decide whether that is intended.
- Training is not converged with the inherited cosine-restart schedule (last cycle still gains 0.7–1.05 in val NLL, seed spread 0.04); see IDEAS
  (2026-11-25). The β comparisons share the schedule, so they stay valid for it. Tested 2026-11-25: 198 epochs gain 0.62–0.73 but over-fit (member pulls 1.04–1.11); spread and stat. pull hardly change (RESULTS).
- The PC loses power (Kernel-Power 41, no bugcheck) after ≥ 30 min of full RTX 4090 load (3× on 2026-11-11);
  suspected PSU / power connector. Runs resume from checkpoints; check Windows events after an interruption.
- Ensembles trained **with dropout** are over-conservative: 1-sigma coverage is 93-99.7% vs 68.3% ideal. Cause: dropout (RESULTS 2026-11-24).
  This concerns the paper results and has not been discussed there yet.
- It is unclear which ensemble produced the paper figures (2025_08_27/ensemble_2 vs 2025_09_10/ensemble_2/3).
- CNN padding is `3*dilation` regardless of kernel size (only "same"-like for k=7). Kept for checkpoint compatibility.
- The `*_NoQ` ablations differ from their quantum counterparts in more than the quantum part
  (no tanh*pi input mapping; QNN_07_NoQ has no q-noise). See `source/models/quantum.py` docstring.

## Branches
- `main`: state of Oct 2025.
- `v2-refactor-repulsive`: pending-work commit, cleanup, refactor, docs (not merged yet).
