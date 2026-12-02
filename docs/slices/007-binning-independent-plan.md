# 007: Plan for a binning-independent retrieval model
Status: in progress (planning) | Created: 2026-12-02 | Depends on: – (the pilot runs depend on the noise slice) | Branch: `slice-007-binning-plan` (from `slice-006-hold-out` at `db1deae`)

## Goal
Decide whether and how to build a network that reads a transmission spectrum on the bins it was published with (any layout, with per-bin errors) and
returns the posterior a reference retrieval would give on exactly those bins; and whether its ensemble spread flags unfamiliar layouts.
This slice is the **planning** stage: a reviewed plan, the WASP-39b rebinning diagnostic that motivates it, and the decisions needed before any training.

## Scope
- In: the plan `docs/plans/BinningIndependent.tex` (+ PDF; Codex draft kept as `BinningIndependent_codex_original.tex`), its figures and numbers
  (`docs/plans/make_binning_figures.py`, `docs/plans/figures/`), the regression test `tests_jax/test_binning_diagnostic.py`, the WASP-39b rebinning
  provenance questions, a literature check of the † references.
- Out (later slices, once Marco decides): the exact linear-Gaussian test (Stage 0), the 52-bin pilot (Stage 1, needs the noise slice), a simulator
  (TauREx3) install, cross-simulator transfer (Part II of the plan). Slice 006 stays open and separate.

## Plan
- [x] Review the Codex draft; add project information; restyle (2026-12-02).
- [x] WASP-39b rebinning diagnostic with one operator for average and range check, coverage per bin, regression test (2026-12-02, after review).
- [x] Revise success criteria (native vs coarse; posterior fidelity vs ensemble disagreement), pilot scope, Part II framing (2026-12-02, after review).
- [ ] Marco reviews the plan (PDF).
- [ ] Provenance of the TauREx-binned WASP-39b files (who, which call, units, order, edges).
- [ ] Identify the WASP-39b source data products (Rustamkulov 2023, Powell 2024); bin widths and published uncertainties.
- [ ] Sensitivity control: perturbations like linear-vs-top-hat on held-out simulated spectra, current JAX ensemble.
- [ ] Literature: download and summarize the † references; search for set / transformer encoders on variable-length spectra.
- [ ] Decisions (plan Sec. 6): scope (own paper or part of idea 1/2), simulator yes/no, order relative to the noise slice.
- [ ] marimo notebook `notebooks/slice_007_binning_plan.py` with the rebinning diagnostic (and the Stage 0 toy, if it is done in this slice).

## Definition of done
- Plan reviewed by Marco; decisions recorded here; follow-up slices created (Stage 0 toy, pilot) or the idea parked.
- Rebinning diagnostic reproducible (script, test, outputs with dated names); historical files untouched.
- marimo notebook `notebooks/slice_007_binning_plan.py` shows the diagnostic.

## Log
- 2026-12-02: Codex draft reviewed and extended (Claude). Found: the TauREx-binned WASP-39b files match standard bin averages only in reversed order.
  A review (pasted by Marco) found the first range check flawed (it used the points inside a bin, not the cells of the average); fixed, regression test
  added, claims reduced to what is reproduced (see plan Sec. 1). TauREx could not be installed in the session, so the original binner was not rerun.
- 2026-12-02: Marco: make this planning a separate slice; slice 006 is not to be closed yet (he still has to look at its latest runs). Slice 006 work
  is uncommitted on `slice-006-hold-out`; proposed order: commit 006 on its branch (with Marco's OK), then create `slice-007-binning-plan` from it.
- 2026-12-02: with Marco's OK: slice 006 committed on `slice-006-hold-out` (`db1deae`, incl. the SBI-ideas files); branch
  `slice-007-binning-plan` created from it; plan, script, figures, dated outputs, test and this file committed there.

## Outcome
(filled in when done)
