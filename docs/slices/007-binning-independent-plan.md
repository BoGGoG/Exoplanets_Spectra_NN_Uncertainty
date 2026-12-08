# 007: Plan for a binning-independent retrieval model
Status: done (2026-12-08, Marco's OK; plan review moved to slice 009 / Stage 1) | Created: 2026-12-02 | Depends on: – (the pilot runs depend on the noise slice) | Branch: `slice-007-binning-plan` (from `slice-006-hold-out` at `db1deae`)

## Goal
Decide whether and how to build a network that reads a transmission spectrum on the bins it was published with (any layout, with per-bin errors) and
returns the posterior a reference retrieval would give on exactly those bins; and whether its ensemble spread flags unfamiliar layouts.
This slice is the **planning** stage: a reviewed plan, the WASP-39b rebinning diagnostic that motivates it, and the decisions needed before any training.

## Scope
- In: the plan `docs/plans/BinningIndependent.tex` (+ PDF and the short summary `BinningIndependent_summary.{tex,pdf}`), its figures and numbers
  (`docs/plans/make_binning_figures.py`, `docs/plans/figures/`), the regression test `tests_jax/test_binning_diagnostic.py`, the WASP-39b rebinning
  provenance questions, a literature check of the † references.
- In (added 2026-12-03, Marco): Stage 0a (exact linear toy) code, run and results.
- Out (later slices, once Marco decides): Stage 0b, the 52-bin pilot (Stage 1, needs the noise slice), a simulator
  (TauREx3) install, cross-simulator transfer (Part II of the plan). Slice 006 stays open and separate.

## Plan
- [x] Review the Codex draft; add project information; restyle (2026-12-02).
- [x] WASP-39b rebinning diagnostic with one operator for average and range check, coverage per bin, regression test (2026-12-02, after review).
- [x] Revise success criteria (native vs coarse; posterior fidelity vs ensemble disagreement), pilot scope, Part II framing (2026-12-02, after review).
- [x] Rewrite for Marco's first comments: simulator(s) assumed available, no history of the draft, glossary for non-statisticians, new Figure 1 (2026-12-02).
- [x] Review by Claude (10 points) worked into the plan; Stage 0 extended by an own-data prototype (0b) at Marco's request (2026-12-02).
- [ ] Marco reviews the plan (PDF). → moved to slice 009 / Stage 1 (Marco closed 007 before the review, 2026-12-08).
- [ ] Provenance of the TauREx-binned WASP-39b files (who, which call, units, order, edges). → carried over (Outcome; IDEAS), Stage 1.
- [ ] Identify the WASP-39b source data products (Rustamkulov 2023, Powell 2024); bin widths and published uncertainties. → carried over, Stage 1 / 3.
- [ ] Sensitivity control: perturbations like linear-vs-top-hat on held-out simulated spectra, current JAX ensemble. → carried over, Stage 1.
- [x] Literature: download and summarize the † references; search for set / transformer encoders on variable-length spectra (2026-12-03).
- [ ] Ariel Big Challenge planet table (R_p, R_star, M_p per spectrum; not in our files) for the Stage 1 reproduction. → carried over, Stage 1.
- [x] Decisions (plan Sec. 7): scope = own paper; noise per bin here (noise slice not a prerequisite); simulator open (2026-12-03).
- [x] Stage 0a: code (`source_jax/binning/`), tests, run `runs/2026_12_03_stage0a/`, decision against the thresholds below: **NOT PASSED** (2026-12-07).
- [x] marimo notebook `notebooks/slice_007_binning_plan.py` with the rebinning diagnostic and Stage 0a (2026-12-03, verdict 2026-12-07).
- [x] Explainer notebook `notebooks/slice_007_stage0a_explained.py`: goal, data (every formula, seeds), model layer by layer, training, "good or bad" evaluation, references (2026-12-08).
- [x] Follow-up proposed as slice 009 (`docs/slices/009-stage0a-followup.md`, planned) (2026-12-08).

## Definition of done
- Plan reviewed by Marco; decisions recorded here; follow-up slices created (Stage 0 toy, pilot) or the idea parked.
- Rebinning diagnostic reproducible (script, test, outputs with dated names); historical files untouched.
- marimo notebook `notebooks/slice_007_binning_plan.py` shows the diagnostic.

## Decisions (Marco, 2026-12-03)
1. **Scope: a paper of its own.**
2. Simulator(s): not decided; not needed for Stage 0 (0a, 0b).
3. Noise: model it **per bin** here (σ_i per bin from width and exposure, drawn independently of θ); the separate noise slice on our fixed grid is not a prerequisite.
4. Who made the TauREx-binned WASP-39b files: unknown (Stage 1 can settle it by rerunning the binners; low priority).
5. Who generated our 105,887 spectra / whether per-spectrum R_p, R⋆, M_p exist: unknown.
6. `BinningIndependent_codex_original.tex` deleted.
7. Merging 006/007/008: later.

## Stage 0a protocol (fixed 2026-12-03, before any run)
Model: d(λ) = r + a f(λ) with the template f of plan Fig. 1 (two bands with unresolved lines, λ ∈ [0.5, 9.5], 18,001-point fine grid);
θ = (r, a) with Gaussian prior mean (1, 1), sd (0.35, 0.45). Bin average = exact average of the piecewise-linear fine spectrum over [lo, hi].
Noise per bin: σ_i = 0.075 √(0.3 / Δλ_i) · m, exposure factor m log-uniform in [0.5, 2] per spectrum, independent of θ.
Training layouts: fresh random layout per example (sub-range or full range, log-spaced edges with R log-uniform in [1, 100], jittered edges,
random merges, random dropped bins and gaps); fresh θ and noise per example (no fixed pool: 0a tests the machinery, not data efficiency).
Network: Deep Sets (φ on token = positional encoding of log λ + log(Δλ/λ), y, log σ; sum; signed log1p; ρ) → Gaussian with full covariance
(mean + Cholesky factor) in prior-standardized units; NLL loss; ensemble of M = 5 members (different init, same batches). CPU.
Exact reference: P = (S⁻¹ + Σ h_i h_iᵀ/σ_i²)⁻¹, mean = P(S⁻¹m₀ + Σ h_i y_i/σ_i²), h_i = (1, f̄_i).

Test sets (θ from the prior, fresh noise): **A** 2000 fresh random layouts from the training distribution; **B** the two layouts of Fig. 1
(fine 20 bins, coarse 4 bins), 1000 spectra each; report only: **C** finer than training (R log-uniform in [150, 300]), **D** one bin over the
full range, **E** merge check (merge neighbouring bin pairs of the same noisy spectrum, y' = By, σ' propagated: averaged over spectra, the network's
posterior must not get narrower, as the exact one cannot).

Metrics per spectrum, network = moment-matched ensemble mixture (members reported too): KL(exact ‖ network), sd ratio per parameter,
correlation error, joint coverage of the 68.3 % / 95.4 % regions (χ², 2 d.o.f.).
**Pass (continue to 0b) if on A and on each layout of B:** C1 median KL ≤ 0.05 nats; C2 median |sd_net/sd_exact − 1| ≤ 0.05 for r and a;
C3 median |ρ_net − ρ_exact| ≤ 0.05; C4 (A only, n = 2000) joint coverage within 2 binomial standard errors of 68.3 % (± 2.1 %) and 95.4 % (± 0.9 %).
Failing is decisive for the machinery (plan Sec. 6); a second attempt after a fix is reported as such, with the first one.

**Attempt 1 (2026-12-03, `runs/2026_12_03_stage0a/out`, 30k steps): NOT PASSED** (A: KL 0.054, |σ ratio − 1| 0.058 / 0.061, coverage 68 % = 0.705;
B coarse: σ 46 % too wide). Learning curve still falling at the end; error concentrated on very wide bins (median R < 2: KL 0.14, R < 1: 0.63),
which the training distribution (R ≥ 1, wider bins only by merges) rarely contains; the Fig. 1 coarse layout has a bin with R ≈ 0.8, so set B was
partly outside the training distribution (protocol oversight).
**Attempt 2 (fixed before running, criteria and test sets unchanged):** two runs in parallel, to separate the two suspected causes:
2a = 90k steps, everything else as attempt 1 (`out_90k`); 2b = 90k steps and R log-uniform in [0.5, 100] (`out_90k_rmin05`).
The decision uses 2b if both pass or both fail on the same criteria; both are reported.
**2a (`out_90k`, 90k steps, 2.8 h CPU): NOT PASSED.** A passes all four (KL 0.023, |σ ratio − 1| 0.035 / 0.035, |Δρ| 0.007, coverage 0.696 / 0.956);
B fine fails C2 (σ_r 10 % off; KL 0.038 passes); B coarse fails C1, C2 (KL 0.167, σ 24 / 27 % too wide). C finer: KL 0.70 (worse than attempt 1),
D one bin: KL 0.45 (σ now within 5 %). E: net Δlogdet +0.385 ± 0.017 vs exact +0.342, net narrower after merging in 30 % of spectra (7 % by > 5 % area).
More steps fix the training distribution but not the fixed Fig. 1 layouts.
**2b first start crashed at step 0** (bug in `random_layout`, see log 2026-12-04); restarted with the fix, same settings and seed.
**2b second start died at step ≈ 15k** in the PC hang of 2026-12-04 18:09 (RUNBOOK, "GPU, WSL, power"); no checkpoint (train0a saves only at the end).
Restarted 2026-12-07 from scratch, same settings and seed, **on the GPU** (Marco; deviation: attempts 1 and 2a ran on the CPU, so the numbers are not
bitwise comparable; criteria and test sets unchanged). The dead run's partial history is kept in `out_90k_rmin05_died_2026_12_04/`.
**2b (`out_90k_rmin05`, 90k steps, R ∈ [0.5, 100], GPU 21 min): NOT PASSED** on the same criteria as 2a. A passes all four (KL 0.027,
|σ ratio − 1| 0.036 / 0.035, |Δρ| 0.007, coverage 0.692 / 0.955); B fine fails C2 (σ_r 11.6 % too wide; KL 0.044 passes); B coarse fails C1, C2
(KL 0.081, σ 13 % too wide). Report only: C finer KL 0.91 (σ 64 / 74 % too wide), D one bin KL 0.011, E net Δlogdet +0.329 ± 0.015 vs exact +0.342,
net narrower after merging in 32 % of spectra (11 % by > 5 % area).
**Stage 0a decision (rule above: both failed on the same criteria, so 2b decides): NOT PASSED.** Per the plan (Sec. 6, "After Stage 0a") the
encoder is fixed before Stage 0b; any further attempt is a new protocol, fixed before its run and reported with attempts 1–2.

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

- 2026-12-03 (Marco: decisions 1–7 above; then: literature check, Stage 0a, notebook).
  **Literature check:** all 19 † references exist; 16 PDFs + 5 new ones in `references/papers/{retrieval,ml,sbi}/` (local), one-page summaries in
  `references/summaries/`, index in `references/README.md`. Fernández-Rodríguez 2026 (K2-18b, A&A) has no arXiv version and A&A refuses automated
  downloads: summary from the abstract only, still marked † in the plan. Claims confirmed, made more precise (Davey: widths settle above R ≈ 100,
  correlations above R ≈ 500; Schmidt: DMS hint only at R ≈ 100–200 with one pipeline; PLATON bins stellar-flux-weighted). **Corrected:** Ardévol
  Martínez 2022's "too narrow despite good point predictions" model is an MC-dropout CNN trained with MSE, not a simulation-based model (their main CNN
  is a full-covariance Gaussian + NLL, i.e. our Stage 0 head). **New, important:** NEXONN (arXiv:2611.23818; tokens λ, depth, σ per point, Transformer +
  flow, WASP-39b; one model per data set, no widths, no held-out layouts) = closest exoplanet precedent; Dingo-T1 (Kofler et al., PRL 2026; one GW model
  for many detector / frequency settings by token dropping, realistic masks beat uniform ones, resolution changes are future work) = same idea in
  another field; also Asensio Ramos 2021 (Transformer NPE over arbitrary wavelength samples), Exoformer (fixed 515-point grid). Plan Sec. 3 rewritten
  (precedents, positioning), bibliography completed, Sec. 7 decisions recorded, "planet table" wording aligned with the summary; summary PDF updated.
  Novelty still holds as far as found; a citation search around NEXONN / Dingo-T1 remains before claiming priority.
  **Stage 0a:** protocol and thresholds fixed (section above) before any run; code `source_jax/binning/` (operator, toy, layouts, Deep Sets +
  full-covariance head, train0a, eval0a), 12 tests (`tests_jax/test_binning_stage0.py`); run `runs/2026_12_03_stage0a/` (CPU; GPU busy with slice 008),
  started from a snapshot copy of the code. Notebook `notebooks/slice_007_binning_plan.py` (diagnostic, figures, literature table, Stage 0a).
- 2026-12-04: attempt 2a finished and evaluated (above). **Bug fix:** attempt 2b crashed at step 0 with "every bin needs hi > lo". The edge jitter in
  `layouts.random_layout` shifts an inner edge by up to 30 % of a randomly chosen neighbour's width; for R < 1 the neighbours differ by up to e^(1/R),
  so a leftward shift by a fraction of the wider right neighbour can cross the range start. Fix: only for an edge that would cross a range end, the
  shift is limited to 30 % of the width on its own side; random draws unchanged. Checked: layouts of R ∈ [1, 100] (seed 101 × 2000 = set A, seed 0 ×
  50 000) and of set C are byte-identical before/after (sha256), so attempt 1, 2a and all test sets are unaffected; 0 invalid layouts in 100 000 at
  R ∈ [0.5, 100]. Test `test_random_layouts_valid` now also draws R ∈ [0.5, 100] (3000 layouts). 2b restarted from snapshot `/tmp/stage0a_code3`.
- 2026-12-07: 2b had died in the 2026-12-04 18:09 hang (only 3 history lines, last at step 15k, 18:03); `/tmp/stage0a_code3` gone after the reboot.
  Stage 0a code, tests, run config, notebook and literature summaries committed (with Marco's OK); `.gitignore` now also ignores `runs/**/out_*/`.
  2b restarted on the GPU from a detached worktree `../Exoplanets_Marco_run007` at that commit (Marco: GPU).
- 2026-12-07: **2b finished (GPU, 21 min; max 64 W) and evaluated: NOT PASSED, Stage 0a not passed** (numbers in the protocol section). What it shows:
  (1) Wider bins in training helped where expected: B coarse KL 0.167 → 0.081, σ error 24–27 % → 13 %; one bin (D) KL 0.45 → 0.011. So the coarse
  layout was partly an out-of-range problem, but only partly. (2) B fine is not one: σ_r is 11.6 % too wide (2a: 10.2 %) and too wide in nearly all
  of its 1000 spectra (10th–90th percentile of the ratio 1.09–1.19), i.e. a systematic error for this one layout. On A the same kind of error is
  hidden by the median over 2000 different layouts: median ratio 1.03, but about 12 % of A's spectra are > 10 % off (2a and 2b alike; 90th
  percentile of the ratio 1.11). The pass rule (median over random layouts) measures the average layout; a fixed layout tests one layout, which is
  stricter. B fine sits in A's tail. (3) The network is too wide almost everywhere (median ratio > 1 on every set; conservative, not overconfident),
  much more so on finer bins than in training (C: 64–74 %, worse with more steps). (4) The merge check still fails: merging narrows the network's
  posterior in a third of the spectra. The summed encoder does not add up the information of the bins correctly, at this size and training length.
  Candidates for a revised attempt (not run; Marco decides): longer training or a larger φ / code, fixed realistic layouts mixed into training
  (Dingo-T1: realistic masks beat uniform ones), a criterion per fixed layout instead of a median over random ones, the Transformer encoder (c2).
  Run worktree removed. Notebook section 4 updated (verdict, per-layout spread on A vs the Fig. 1 layouts).
- 2026-12-07 (Marco: add the result to the plan; run diagnostics while he reviews it): one sentence on the 0a result in plan Sec. 6 (0a), status
  lines in Sec. 7 and in the summary; PDFs rebuilt (30 / 5 pages). **Two diagnostic runs (not attempts; they decide nothing)**, to tell training
  length from capacity before a revised 0a protocol is written. Both as 2b (R ∈ [0.5, 100], seed 0, GPU, commit `96beb9b`) except:
  **D1** `out_diag_270k`: 270k steps (3× 2b); **D2** `out_diag_wide`: φ width 256, code 128 (2× 2b), 90k steps. Evaluated with `eval0a` (all sets).
  Reading, fixed now: B fine σ_r error (2b: 11.6 %) clearly lower in D1 only → training length; in D2 only → capacity; in neither → encoder type or
  the layout distribution. **Consequence:** these runs look at set B again, so B (the Fig. 1 layouts) cannot be the pass test of a revised 0a;
  a revised protocol needs fresh fixed layouts (drawn before its run) as its fixed-layout test.
- 2026-12-07 (evening): **diagnostics D1, D2 done** (GPU, in parallel, 63 / 23 min; max 161 W, 63 °C). B fine σ_r error (2b 11.6 %): **D1 7.1 %, D2 8.3 %**;
  B coarse σ error (2b 13 %): **D1 3.6 / 4.0 % (KL 0.035, would pass)**, D2 12.1 / 12.7 %. A: D1 KL 0.014, share of spectra with |σ_r ratio − 1| > 0.1
  11.3 % → 3.5 % (D2 11.1 %). C finer KL 0.91 → 0.61 (D1) / 0.50 (D2). D one bin ≈ 0.006 both. E: net narrower after merging 27 % (D1; > 5 % area 5 %),
  31 % (D2). Both still NOT PASSED by the 0a rule (B fine C2; D2 also B coarse), as diagnostics they decide nothing.
  **Reading (rule fixed before the runs):** training length is the main factor (D1 helps both fixed layouts, fixes the coarse one and shrinks A's tail
  3×); capacity helps a little on the fine layout and on finer bins (C), not on the coarse one. Neither is "clearly only one"; the encoder type is
  not shown to be the limit. Single seed each, so differences of ~1 point (7.1 vs 8.3 %) are within unknown seed noise.
  Observation: D1's validation KL stays at ≈ 0.2 while the cosine lr is high (to ~120k steps) and falls only in the decay phase (0.08 at 150k, 0.0125
  at 270k, still falling): the gain may come from the length of the low-lr phase rather than the step count as such. Not separated.
  Suggestion for a revised 0a protocol (Marco decides): longer training (≥ 270k, both wider and longer, or a longer decay phase), fresh fixed
  test layouts drawn before the run, 3 seeds. Run worktree removed.
- 2026-12-08: PC hang at idle (00:06, connected standby; RUNBOOK on the 008 branch): no run was active; all outputs intact.
  **Explainer notebook** `notebooks/slice_007_stage0a_explained.py` (Marco: "I don't fully understand what we have done"): goal; data with every formula,
  distribution and seed (a standalone NumPy re-implementation reproduced the package's template, layouts, first 60 training batches, validation set and
  test set A bit for bit; not kept in the notebook, Marco: equations are enough); where the toy comes from (f is made up; its form is the weak-band limit
  of z = H ln(opacity), Lecavelier des Etangs 2008) and references; the model layer by layer (no learned embedding: fixed token formulas, the first layer
  of φ plays that role); training settings; evaluation "good or bad" (5.1–5.7) with 14 example posteriors. Fixed on the way: the 1σ / 2σ ellipses of
  the posterior plots looked "off" (in 2-d they hold 39 / 86 %); all plots now show the 68 % / 95 % regions, the posterior mean and the true θ.
  Re-analysis numbers in RESULTS 2026-12-08. `slice_007_binning_plan.py`: tables as plain HTML (mo.ui.table is dropped by the static export).
  References: Lecavelier des Etangs 2008, Carnall 2017 (SpectRes) with summaries; Bishop 2006 listed. Commits `4bf2ce7`, `0c865d5`, `b406a26`, `0bb703f` (Marco's OK each).
  Marco asked how to continue (more complicated data or longer training?): proposed slice 009 (find out why it learns slowly, then a revised 0a,
  then Stage 0b). Closing bookkeeping (this Outcome, handoff, STATE, slice index) prepared and committed (`b34f452`). **Closed** with Marco's OK (plan review moved to 009 / Stage 1); rebased onto `main`, merged, pushed.

## Outcome
Written 2026-12-08; slice closed 2026-12-08 with Marco's OK.

**Delivered.**
- The plan `docs/plans/BinningIndependent.{tex,pdf}` (30 pages) and its summary (5 pages): one network that reads a spectrum on its own bins and returns
  that binning's posterior; glossary, WASP-39b motivation, measurement model, network (Deep Sets / Transformer / RNN variants, Gaussian output first),
  layout shortcut and diversity scan, Stages 0a–3, decisions, literature check († references read and summarized in `references/`).
- The WASP-39b rebinning diagnostic (one operator for averages and range checks, regression test): with the TauREx files in the right order the 2025
  jumps of up to 4.5 dex were the file order; linear interpolation vs bin averages still moves CO by up to 3.9 dex (RESULTS 2026-12-02).
- **Stage 0a, the exact linear toy** (`source_jax/binning/`, tests, `runs/2026_12_03_stage0a/`): **not passed** (protocol fixed 2026-12-03).
  Attempts 1, 2a, 2b and diagnostics D1 (3× longer), D2 (2× wider), RESULTS 2026-12-03/04, 2026-12-07, 2026-12-08.

**What Stage 0a shows.**
- The method works: on random layouts like the training ones the ensemble matches the exact posterior (2b: widths +3 %, mean off by 0.11 error bars,
  coverage 69.2 / 95.5 % for 68.3 / 95.4 %); one bin over everything is nearly exact. It is too cautious, almost never overconfident.
- Not accurate enough on the two fixed Fig. 1 layouts (2b: σ_r 12 % / 13 % too wide; the error is a systematic offset per layout, hidden in A's median).
  Training length is the main factor (D1: 7 % / 3–4 %; the coarse layout passes); capacity helps little (D2).
- Errors grow where the exact posterior is narrowest (low-noise spectra, finer bins); no extrapolation beyond the training R range (C: 64–74 % too wide);
  merging two bins narrows the network's posterior in ~30 % of spectra, the width error seen from another side.
- The cost is the warning: 35 M training spectra (D1) for two parameters and a five-number sufficient statistic.

**Carried over** (not done here): Marco's review of the plan (moved to slice 009 / Stage 1); provenance of the TauREx-binned WASP-39b files; the WASP-39b
source data products; the sensitivity control; the Ariel planet table (R_p, R⋆, M_p) for Stage 1 (IDEAS, "Binning-independent retrieval").

**Next:** slice 009 (planned, `docs/slices/009-stage0a-followup.md`): find out why Stage 0a learns slowly (oracle bin average, larger batch), then a
revised Stage 0a (train to convergence, 3 seeds, ≈ 20 fresh fixed layouts, per-layout criteria), then Stage 0b as its own slice.
