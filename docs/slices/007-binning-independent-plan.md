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
- [x] Rewrite for Marco's first comments: simulator(s) assumed available, no history of the draft, glossary for non-statisticians, new Figure 1 (2026-12-02).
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

- 2026-12-02 (later): Marco: we will have access to the simulator(s); no mention of how the plan grew; more accessible for a theoretical
  physicist; Figure 1 fancier. Plan rewritten: Sec. 1 glossary (terms + symbols), "In plain words" box per section, summary box instead of the
  verdict; stages now 0 toy → 1 simulator set up and checked against our 105 887 spectra (+ TauREx binner question) → 2 benchmark on many layouts with
  reference retrievals → 3 real data; the 52-bin subset/merge pilot is now only a code shakedown in parallel to Stage 1. New Figure 1
  (`docs/plans/make_concept_figure.py` → `figures/binning_concept.{pdf,png}`): exact linear-Gaussian toy, two tables of one atmosphere, posterior
  ellipses. The draft file `BinningIndependent_codex_original.tex` is still in the folder (not referenced by the plan).
  Then (Marco): panel c with 4 bins instead of 2, and no tuned equal bin heights: band 2 has a fixed height (half of band 1), table 2 = 4 uneven
  bins [0.5, 2.2, 4.0, 6.0, 9.5]; posterior sd 4x larger than table 1, corr(r, a) = -0.97. Bin averages cross-checked with a second quadrature.
  Then (Marco): no "table" for data; figure panels say fine/coarse binning; the plan text says binned spectrum / binning / set of bins.

## Outcome
(filled in when done)
