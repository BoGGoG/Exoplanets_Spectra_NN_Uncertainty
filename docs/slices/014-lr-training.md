# 014: Learning rate and training (warm restarts of the Set Transformer)
Status: in progress | Created: 2026-12-14 | Depends on: 012 (Set Transformer runs), 013 (section 5.1) | Branch: `slice-014-lr-training` (worktree `../Exoplanets_Marco_014`)

## Goal
Does the Set Transformer of 012 still gain from more training if the learning rate goes up again (warm restarts) or stays low for longer?
013, section 5.1: 100k steps (full cosine) is within 0.1–0.9 % of the final 250k model on the test sets, but the 250k curve still falls
when the lr reaches 1e-5 (Marco, 2026-12-14). Further training questions follow in this slice. (The MCMC floor moved to 015.)

## Scope
- In: lr schedules and continued training of the existing Set Transformer; other training settings as Marco adds them.
- Out: new encoders / model variants (each only with Marco's OK), the MCMC floor (015).

## Plan (each run with Marco's OK)
- [x] 1. **Two warm restarts of the 100k model** (Marco, 2026-12-14). Start: final weights of `out_st_s{0,1}` (`ensemble_last.eqx`,
      step 100k; the last full checkpoint is at 90k, so Adam moments are not available → fresh Adam, warmup 500 as the parent).
      Cycle 1: cosine 1e-3 → 1e-5 over 50k steps; cycle 2: 5e-4 → 1e-5 over 50k steps. Snapshots at 50k and 100k (raw + EMA).
      Run `runs/2026_12_14_warm_restart/` (one 100k run per seed holds both cycles). "50 epochs" read as 50k steps (training draws fresh
      spectra, there are no epochs; the parent cycle was 100k steps).
      Compare on the 012 test sets (ariel, A, F, merged) with the 100k parent (`out_st_s*`, same spectra) and the final 250k
      (`out_dec200_st_s*`). Reading rule (fixed before the runs): a gain = test R̄ on A and F better by > 1 % than the parent (seed scatter ≤ 0.7 %).
- [ ] 2. (draft, from the old 015 step 7) R2: constant 1e-4 for 80k, then linear to 1e-5 over 20k, from the final 250k model. Needs a hold phase
      in the schedule (code) and Marco's OK.
- [ ] 2b. **Smaller batches** (Marco, 2026-12-14, for later). Now 512 spectra per step (128 × 4 accumulated). Draft: 128 or 256 per step
      (no accumulation) at the same number of spectra seen or the same number of steps; the lr likely needs scaling with the batch
      (√ or linear). Design and runs with Marco's OK, after step 1.
- [ ] 3. Notebook `notebooks/slice_014_lr_training.py`: lr and validation curves of parent + restarts, test R̄ per set and parameter.
      Step 1's curves and test table are already in the 013 notebook, section 5.1 (Marco, 2026-12-14: add the plots to the previous slice's notebook).

## Code
- `source_jax/atmo/train.py`: `init_from` (start from an ensemble file: fresh optimizer, EMA = the weights, own schedule, training data
  stream on other seeds; layout pool and validation set as the parent) and `snapshot_every`. The resume check now treats config fields
  missing in an older checkpoint as their default (before, any new field broke `--resume` of older checkpoints). Default behaviour unchanged.
  Test `test_warm_restart_from_ensemble`.

## Definition of done
- Restart runs evaluated against the parent and the 250k model on the same test spectra; RESULTS entry; notebook (`marimo check` clean); Outcome.

## Log
- 2026-12-14 afternoon: step 1 done. Runs (≈ 3.0 h each, both seeds in parallel; first launch without PYTHONUNBUFFERED → stopped at
  ≈ 1080 steps by SIGTERM and resumed, no steps lost). **No gain** by the rule: R̄ on ariel / A / F −0.05 to −0.10 % vs the 100k model;
  restart 2 (200k) ≈ the 250k model; C2 −0.8 %. RESULTS 2026-12-14. Test evaluation `evaluate.sh` (4 in parallel on the CPU ≈ 45 min).
  Plots + text added to the 013 notebook, section 5.1 (third curve, two rows in the test table); its MCMC references → slice 015.
- 2026-12-14: Marco: try smaller batches (step 2b); integrated gradients → IDEAS (binning-independent section).
- 2026-12-14: slice created (Marco: MCMC → 015; 014 = lr and training). Code `init_from` / `snapshot_every` + test (atmo train tests pass on CPU).
  Check: `out_st_s0/ensemble_last.eqx` loads into the run config; at step 0 val NLL −1.50990 (CPU) = parent's last record −1.50990 (GPU).
