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
- [x] Review by Claude (10 points) worked into the plan; Stage 0 extended by an own-data prototype (0b) at Marco's request (2026-12-02).
- [ ] Marco reviews the plan (PDF).
- [ ] Provenance of the TauREx-binned WASP-39b files (who, which call, units, order, edges).
- [ ] Identify the WASP-39b source data products (Rustamkulov 2023, Powell 2024); bin widths and published uncertainties.
- [ ] Sensitivity control: perturbations like linear-vs-top-hat on held-out simulated spectra, current JAX ensemble.
- [ ] Literature: download and summarize the † references; search for set / transformer encoders on variable-length spectra.
- [ ] Ariel Big Challenge planet table (R_p, R_star, M_p per spectrum; not in our files) for the Stage 1 reproduction.
- [ ] Decisions (plan Sec. 7): scope (own paper or part of idea 1/2), simulator yes/no, order relative to the noise slice.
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
- 2026-12-02 (evening): review by Claude; Marco: work points 1-10 into the plan, and as a very first prototype generate our own
  (not necessarily exoplanet) spectra until the simulators are available. Plan changes: (1) Stage 1 prerequisite: `labels.csv` has only the six targets,
  no R_p / R_star / M_p -> need the ABC planet table (fallback: fit the nuisances per stored spectrum); (2) Stage 2 uses an explicit prior with a density,
  R_star and M_p as context inputs; (3) R_p (reference pressure) is an output; (4) Stage 0a: exact posterior depends on two sums over bins, so it is
  necessary but weak for a summed encoder; compare with the formula directly (KL, sd ratio, correlation); full-covariance Gaussian head;
  (5) held-out (c) = unseen template inside the covered range (G395H), MIRI-only wavelengths = separate (f); (6) (d) also tests sum pooling with many
  tokens; (7) layouts and noise independent of all inferred parameters, nuisances included; (8) normalization: keep the absolute depth (per-spectrum
  normalization with the numbers passed on, vs fixed); (9) positional encoding of log lambda; (10) Q2 in units of the reference width.
  New Stage 0b: d = r + h ln(kappa_c + sum_k 10^x_k kappa_k) with three synthetic absorbers (saturation, h-x degeneracy, upper limits, blending),
  synthetic instruments, nested-sampling reference (dynesty, not installed yet) checked by SBC. Glossary: context, sufficient statistic, KL, positional
  encoding. Not added: reference-cost caching (review point 11), the page-1 "4.5 dex" wording. PDF 25 pages.
- 2026-12-02 (evening): Marco did not understand Fig. 3 (resolving power). Redrawn (`make_binning_figures.py`, `fig_grid`): panel A with the
  two JWST instruments separated (MIRI LRS points sit on a 0.25 um grid from 5.125 um; the former spike at 5.12 um was a PRISM and a MIRI point 0.0002 um
  apart), log wavelength axis to 11.4 um, shaded "beyond our grid"; new panel B: published points per bin of ours (1-22, median 2). Corrected an
  overstatement in the plan ("2-20 times finer almost everywhere", "throws away most of the resolution below 5.3 um"): at 2-3.7 um our R = 50 bins are
  about as fine as the published points (1-4 per bin); the loss is below 0.8 um (20-22 per bin) and at 3.9-5.3 um (9-16). The jumps in the PRISM
  spacing (0.75, 1.75, 4.57, 5.0 um) are binning changes in the reduction, cause unknown. Numbers JSON/CSV unchanged (byte-identical).
- 2026-12-02 (night, separate worktree `../Exoplanets_Marco_007` because the main checkout is on slice 008): Marco asked for a figure of the network.
  New Fig. 5 in Sec. 5 (`docs/plans/make_network_figure.py` -> `figures/binning_network.{pdf,png}`): the two toy binnings of Fig. 1 -> tokens
  (4 numbers per bin) -> shared phi per token -> codes -> sum (fixed size for any n, any order) -> rho and output q -> posterior (exact one shown).
  Notation fixed on the way: the weights of q were also called phi (glossary, symbol table, loss), clashing with the per-token network; now psi.
  Then (Marco: is summing normal? an RNN or a Transformer would also map a sequence to a fixed size): the encoder is now drawn generically (c: any
  number of tokens in, fixed size out) with three variants below (c1 Deep Sets, c2 Transformer with attention pooling, c3 GRU/LSTM); new paragraph
  "Which encoder" in Sec. 5 (pros and cons; plan unchanged: c1 first, c2 as comparison, c3 not planned); new dagger references Wagstaff 2019,
  Set Transformer, Perceiver (from memory, not in references/). PDF 27 pages.
  Then (Marco: is the Transformer picture right? tokens should be rows as in b): c2 lacked the embedding step (attention acts on embedded
  vectors, not on the 4 raw numbers) and its learned query was labelled "Q" (clash with the output q); both fixed. Tokens in c1-c3 are now rows of
  4 cells with the values of five fine bins; codes, embeddings and the query are rows too.
  Then (Marco: still not what people expect a Transformer to look like): c2 redrawn in the usual BERT / ViT form, bottom to top: tokens ->
  embed + positional encoding -> a learned summary token S joins -> "Transformer encoder block x L" (self-attention + MLP) -> outputs; only
  the output of S is h. Text: summary token as the default, attention pooling (Set Transformer) as the variant; dagger refs BERT, ViT added.
- 2026-12-02 (worktree, next session): Marco's four points. (1) Exact file names wherever the plan names a file (WASP-39b rebinnings in
  `data/wasp_39b_rebinning/`, `wavelengths.npy`, `labels.csv`, prediction files). (2) WASP-39b with the TauREx files in the right (reversed) order:
  new `docs/plans/predict_wasp39b.py` (pennylane env, `PYTHONPATH=.`, CPU), reproduces the stored 2025 predictions to 1e-4 first; output
  `docs/plans/figures/wasp39b_predictions_2026_12_02.json`; Table 1 has two new rows per ensemble. Reversed, both files give nearly the
  Spectres answer, so the 4.5 dex / 900 K jumps were the ordering; linear interpolation vs bin averages still moves CO by 3.7-3.9 dex (noise-free)
  / 1.7-1.8 dex (input noise). Page-1 summary now says "up to 3.9 dex between sensible rebinnings". RESULTS entry added. (3) New paragraph "Can the
  network just recognize the layout?" (Sec. 5): the shortcut is right on training layouts and fails only off them; the network learns the physics of
  one bin, not a fine-to-coarse map; completely random layouts besides the templates; layout-diversity scan (K = 1, 3, 10, 100, fresh per example)
  as a Stage 0b test. Stages 0b and 2 now include random layouts. (4) Output: Gaussian with full covariance first (the NLL-optimal Gaussian has the
  true posterior mean and covariance), a flow only if Stage 0b shows it is needed; new paragraph "Why not plain regression, and why not a flow from
  the start"; flow mentions made consistent (Fig. 5 caption, "How we would build it", 0b, Sec. 7). Also fixed: splitting a bin into k bins with
  sqrt(k) larger errors keeps the wide bin's information and can add more (was: "leaves it unchanged"); table numbering (the glossary longtables
  made Table 1 "Table 5"). PDF 29 pages.
- 2026-12-03 (Marco: do not mention the reversed order so often; say once what happened, then use the correct order only): Sec. 2 rewritten.
  One paragraph "A correction" says the TauREx files are in TauREx's order (descending wavelength), were read ascending in 2025, and those
  predictions are not usable (evidence in one sentence); after that the files are always used in the correct order. Table 1 has four rows per
  ensemble (linear, Spectres, TauREx simple, TauREx flux); Fig. 2 redrawn (`make_binning_figures.py`, `fig_wasp39b`: TauREx flux in the correct
  order, no wrong-order curve; numbers JSON/CSV byte-identical). Script renamed `predict_wasp39b.py`, output `wasp39b_predictions_2026_12_02.json`
  (keys `taurex_simple`, `taurex_flux` = correct order). Corrected on the way: the plain mean (TauREx simple) is 10 ppm (median) from the top hat,
  not 1 ppm. PDF 28 pages.

## Outcome
(filled in when done)
