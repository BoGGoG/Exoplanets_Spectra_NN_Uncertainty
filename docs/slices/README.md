# Slices

A slice is a self-contained unit of work with a clear goal and a definition of done. It should be
small enough to finish in one or a few sessions. Each slice is a file `NNN-short-name.md`, numbered in creation order.

Workflow:
1. Create the slice from the template below (status `planned`) and link it in `docs/STATE.md`.
2. While working: set status `in progress` and keep the **Log** section current (decisions, problems, commits).
3. Every session ends by rewriting `docs/handoff/<NNN>.md` (format in `docs/HANDOFF.md`).
4. When done: fill in **Outcome**, set status `done`, add results to `docs/RESULTS.md`, and update `docs/STATE.md`.

Requirements for every slice:
- At least one **marimo notebook** with the results: `notebooks/slice_<NNN>_<name>.py`.
- New code in **JAX** (`source_jax/`). The PyTorch code in `source/` is legacy.
- No commits without Marco's approval.

Rules decided before the runs (Marco, 2026-12-07, from the slice 006 review):
- **Hold-out and off-the-data tests** compare against an ensemble trained on all data, *on the same spectra* (not against validation spectra, whose difficulty differs).
- **Use median-based, per-spectrum measures** for error bars and their growth (e.g. w = median |pull| / 0.6745 per target, median |error|, median σ_tot).
  Bin averages (RMSE, RMS σ) are set by a few spectra off the data: in slice 006 a rule based on RMSE could not be judged in the band, and RMSE / median σ overstated
  the over-confidence. Report RMSE alongside, but do not judge with it.

Statuses: `planned` · `in progress` · `blocked` · `done` · `dropped`

## Index
| # | Slice | Status |
|---|---|---|
| 001 | [Refactor v2](001-refactor-v2.md) | done |
| 002 | [Repulsive ensembles (JAX)](002-repulsive-ensembles.md) | in progress (Phase A, B done; continued in 005) |
| 003 | [Rerun QRNN comparison](003-rerun-qrnn-comparison.md) | planned (parked) |
| 004 | [Paper writeup](004-paper-writeup.md) | planned (on hold: draft stale) |
| 005 | [Ensembles and repulsion without dropout](005-no-dropout-repulsion.md) | done |
| 006 | [Repulsion away from the training data (hold-out test)](006-repulsion-hold-out.md) | done |
| 007 | [Plan for a binning-independent retrieval model](007-binning-independent-plan.md) | done (2026-12-08) |
| 008 | [Repulsion at unlabeled points off the data](008-repulsion-unlabeled.md) | done (2026-12-08) |
| 009 | [Why Stage 0a learns slowly, and a revised Stage 0a](009-stage0a-followup.md) | done (2026-12-09) |
| 010 | [A closer look at the Stage 0a models (evaluation notebook)](010-stage0a-eval.md) | done (2026-12-09) |
| 011 | [A simple spectrum generator in the right ballpark, for the binning-independent model](011-realistic-generator.md) | done (2026-12-11) |
| 012 | [Improve the binning-independent model (normalization and architecture)](012-model-improvements.md) | done (2026-12-14) |
| 013 | [Evaluation of the binning-independent models (overview for the supervisor)](013-binning-eval.md) | done (2026-12-14) |
| 014 | [Learning rate and training (warm restarts of the Set Transformer)](014-lr-training.md) | done (2026-12-15) |
| 015 | [Noise independent of the planet](015-noise.md) | done (2026-12-16) |
| 016 | [Overview of the project so far](016-overview.md) | done (2026-12-16) |
| 017 | [PLATON 7: test, benchmark, generate data sets](017-platon.md) | done (2026-12-21) |
| 018 | [Nine-gas PLATON database for any binning](018-nine-gas-data.md) | in progress |
| 019 | [Train the binning-independent network on the nine-gas database](019-nine-gas-training.md) | in progress |
| 020 | [More precise answers where the spectrum is informative](020-nine-gas-precision.md) | planned |

## Template
```markdown
# NNN: Title
Status: planned | Created: YYYY-MM-DD | Depends on: –

## Goal
One or two sentences: what and why.

## Scope
- In: ...
- Out: ...

## Plan
- [ ] step

## Definition of done
- ...
- marimo notebook `notebooks/slice_NNN_<name>.py` shows the results

## Log
- YYYY-MM-DD: ...

## Outcome
(filled in when done: what was achieved, links to runs/commits/RESULTS entries)
```
