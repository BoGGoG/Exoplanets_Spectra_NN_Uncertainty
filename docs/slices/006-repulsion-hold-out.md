# 006: Repulsion away from the training data (hold-out test)
Status: planned | Created: 2026-11-26 | Depends on: 005

## Goal
Find out whether function-space repulsion gives a larger and honest spread **where there is no training data**. Slice 005 judged repulsion only on spectra like
the training spectra, where the networks are pinned down and there is little to repel; Marco wants this "natural test" (2026-11-26).

## Scope
- In: hold out a region of parameter space from training (candidates: the hottest planets, e.g. T above some quantile, or the highest abundances of one
  molecule; held out from train and val), ensembles with and without repulsion, evaluation on the held-out spectra (spread σ_stat, pulls, coverage, RMSE)
  and on normal test spectra. First: understand what repulsion should do there (Marco: "I don't understand the problem yet"), e.g. with the toy problem of the notes.
- Out: noise (separate slice), the paper, other ensemble methods.

## Plan (draft, to discuss with Marco before any run)
- [ ] Decide the held-out region(s) and how much to hold out; check how far the held-out spectra are from the training spectra (input space).
- [ ] Learning rate: constant (decision 2026-11-26); choose the value first (IDEAS, constant-lr item).
- [ ] β = 0 reference (3 seeds) with the new defaults (split by planet, 52 bins, constant lr).
- [ ] Repulsion: loglik and μ space, a few β; possibly the kernel evaluated at points away from the training data (notes, Fig. reptoy).
- [ ] Criteria fixed before the runs (in this file).
- [ ] marimo notebook `notebooks/slice_006_repulsion_hold_out.py`; notes section; RESULTS.

## Definition of done
- Answer with numbers (≥ 3 seeds for claims): does repulsion increase σ_stat on the held-out region, and are the error bars there closer to right?
- RESULTS entries, STATE, HANDOFF; notebook (`marimo check` clean); notes updated.

## Log
- 2026-11-26: created when slice 005 was closed (Marco's OK).

## Outcome
(open)
