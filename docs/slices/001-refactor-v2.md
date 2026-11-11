# 001: Refactor v2
Status: done | Created: 2026-11-11 | Depends on: –

## Goal
Clean up the codebase (duplication, dead code, side effects) **without changing behavior**, and fix
real bugs on the way. This prepares the code for new work (repulsive ensembles).

## Scope
- In: `source/` restructuring, merging the T-only duplicate scripts, tests, bug fixes, repo cleanup.
- Out: new methods, retraining.

## Outcome
- New modules: `models/{common,classical,quantum,quantum_layers,lit,registry}.py`, `data.py`,
  `plotting.py`, `training/common.py`. `Model01.py`/`ModelT.py`/`QNN.py` remain as re-export shims
  (checkpoints pickle these paths). `continueT/hpoptT/train_ensembleT` were merged into the main scripts.
- **Equivalence check.** Before refactoring, every model class was constructed with a fixed seed, and its
  `state_dict` and outputs were saved, together with predictions of 4 real checkpoints. Afterwards, everything
  was identical except QNN_05/QNN_07, which changed because of the intended QGRU fix (QNN_07 gives the same outputs and only has the new
  parameters; for QNN_05 the init loop for `ent_weights` now actually runs).
- Smoke-tested `hpopt`, `continue` and `train_ensemble` end-to-end on 300 samples (CPU).
- `tests/`: 25 tests (all models' forward shapes, reset_weights seeding, NLL values, QGRU
  registration and gradients plus legacy loading, scaler restore).

### Bugs fixed
1. **QGRU quantum weights were never trained or saved** (they were only referenced from a plain dict). Old checkpoints
   still load, with a warning; their VQC weights are random on each load.
2. **hpopt optimized the test loss** (model selection on the test set). It now uses the best validation loss;
   the test loss is stored as a trial attribute.
3. `model_history` became `None` (`list.append` return value).
4. Checkpoint filenames used non-existent metrics, so they always showed `val_loss=0.00000`.
5. `self.verbose` was never set in the Lit modules; the external scheduler monitored the non-existent metric `val_loss`;
   `test_step_outputs` was never cleared.
6. The label scaler is now restored from the checkpoint, so `predict_step` and `trainer.test` work on loaded
   checkpoints. `ensemble_inference` prefers stored values over the hard-coded ones, which only matched
   the 2025_08_27 ensemble. Newer ensembles store T mean 1190.8, the hard-coded value was 1222.0.
7. `plot_std_vs_pred_std` plotted the predicted variance labeled as "Predicted Std".
8. `reset_weights` now also resets BatchNorm, so ensemble members no longer inherit BN params from the pretrained model.
9. Batch-size-1 crash in QNN_02/03 (`torch.squeeze`); `train_ensemble` printed empty lists of saved paths.
10. Quantum-layer factories no longer call `plt.show()`, save figures or print specs on construction.
11. Old checkpoints that pickled `__main__.<ModelClass>` load again.

### Deliberately NOT changed (documented in code)
- CNN padding `3*dilation` independent of kernel size.
- Reuse of the same Rot weights twice per layer in the QRNN circuits; `memory_entangles` shape quirk.
- Ablation confounds in the `*_NoQ` models (input mapping, q-noise).
- Best-trial selection picks the largest model in the q-quantile.
- The test set is loaded with `n_load_train` rows.

## Log
- 2026-11-11: pending work committed (10a2936), repo cleanup (ae7eca8), refactor (3b1f93f).
