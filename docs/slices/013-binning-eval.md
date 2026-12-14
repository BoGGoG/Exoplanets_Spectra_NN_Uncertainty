# 013: Evaluation of the binning-independent models (overview for the supervisor)
Status: done (2026-12-14, Marco's OK) | Created: 2026-12-14 | Depends on: 007–012 (all merged) | Branch: `slice-013-binning-eval` (worktree `../Exoplanets_Marco_013`, from `main` at `9300d6c`)

## Goal
One marimo notebook `notebooks/slice_013_binning_eval.py` that shows **what we did with the binning-independent models and what came
out**. It is meant for Marco's supervisor: ordered by the argument, not by date. Its figures should also work on slides
(Marco, 2026-12-14: "a pure evaluation slice about the binning independent models ... plots that I can show my supervisor").
Until 2026-12-14 the number 013 was the MCMC floor plan; that plan is now slice 014.

## Decisions (Marco, 2026-12-14)
- **Evaluation only, no training.** Inference on the CPU with saved weights is allowed where stored outputs are missing, e.g. examples.
- Not chronological: what we did, the results, comparisons.
- Stage 0a toy (exact posterior): **short** section, as a check of the method.
- Model comparison: **011 baseline, final model (Set Transformer 200k + 50k), Ariel-only specialist** in the main text; the full 012 variant
  table goes in a collapsed section.
- **No WASP-39b** in this slice (Marco, 2026-12-14: "going too far for this slice"); the 007 rebinning diagnostic stays as motivation.
- Explain set encoders and attention, but with figures and short bullets, not prose. Not polished, but educational and quick to read.
- Each figure is also saved as PNG + PDF (vl-convert) to `notebooks/figures/slice_013/` (gitignored like the HTML exports), for slides.
- Notebook HTML export without code (`marimo-to-html`).

## Outline of the notebook
0. **Summary page:** 3–5 takeaways + headline figure (general model vs Ariel-only specialist, on the Ariel bins and on other binnings).
1. **Motivation:** one spectrum in several binnings; a network trained on one binning cannot read another.
2. **Data:** generator of 011 (parameters and prior, spectrum, bins + σ, random layouts); ballpark check against the ABC spectra; table
   of test sets (ariel, A, F, merged, C2, S500–S1200: what each one tests).
3. **Models:** the normalization as its own figure (raw vs normalized tokens); diagrams of Deep Sets (011) and Set Transformer (final), and of
   the flat MLP (5b); Gaussian head, ensemble, parameter counts.
4. **Training:** loss, lr schedule, train / validation curves (final model, baseline); layout pool; member health.
5. **Check against an exact answer (Stage 0a, short):** network vs exact posterior inside the range, calibration, failure beyond it (2–3 figures).
6. **Results (realistic generator):** 10–20 input → output examples (random, not picked); predicted vs true; RMSE / prior sd per parameter
   and set; model comparison (Δ R̄ bars); error vs number of bins and beyond the training range; merge check; upper limits.
7. **Calibration:** pulls and 68 % coverage per parameter; toy: full calibration curve; member disagreement D as an out-of-range flag.
8. **Limits and open questions:** floor (slice 014), σ information, calibration, generator = toy bands, not yet applied to real data / WASP-39b, TF32 (Stage 0a).
- Shared: one definitions box (R̄, pull, coverage, R), one palette, the same set names everywhere.

## WASP-39b (out of this slice; notes for later)
- `data/observation_wasp39b.npy`: 233 points (λ, depth), 0.53–11.4 µm, median R ≈ 130, no error bars, no bin edges. The final model is trained on
  0.5–7.8 µm, R ≤ 100, and needs σ per bin; the generator has toy bands → a demonstration / out-of-distribution check at most.

## Plan (each step with Marco's feedback)
- [x] 0. Branch + worktree; MCMC plan renumbered to 014; this file.
- [x] 1. Notebook skeleton + sections 0–2 (summary placeholder + headline figure, motivation, data); figure export button.
- [x] 2. Sections 3–4 (models, normalization, training).
- [x] 3. Section 5 (Stage 0a, short).
- [x] 4. Sections 6–7 (results, calibration).
- [x] 5. Summary page, section 8 (limits), figure export, `marimo check`, HTML export; RESULTS entry if any new numbers; Outcome.

## Definition of done
- Notebook with sections 0–8, `marimo check` clean, HTML export, figures as PNG + PDF; Marco's OK.

## Outcome
(2026-12-14; closed with Marco's OK after two review rounds.)
- **Deliverable:** `notebooks/slice_013_binning_eval.py` (sections 0–8, ≈ 32 s on the CPU), its HTML export without code (14 MB, not
  committed) and 22 figures as PNG + PDF via the button at the end (`notebooks/figures/slice_013/`, gitignored; the model diagram also as SVG).
- **Story of the notebook (= the state of the binning-independent work):** one network reads any binning; on the Ariel bins it matches an
  Ariel-only specialist (R̄ 0.417 vs 0.415), which fails on every other binning (R̄ 5–1300); on the toy with an exact posterior the method is
  exact and calibrated inside the training range; the gain came from per-spectrum input normalization and attention; close to a floor;
  the Set Transformer stays sane beyond the training range (C2 0.55 vs Deep Sets 68); error bars roughly honest (molecules' σ 5–20 % small in
  the core, tails too wide); everything on our simplified generator.
- **New numbers** (RESULTS 2026-12-14, slice 013): toy example network = exact (means within 0.02, sds within 3 %); D on the realistic models
  (ST flags 1 % on F, 29 % at 800 bins, 83 % at 1200, 77 % on C2, but also 17 % on the Ariel bins); pull widths per set (A worse than ariel / F).
- **Open (section 8 of the notebook → IDEAS / slice 014):** information floor and σ information (014), calibration (Gaussianized targets,
  flow / mixture head), training on TauREx spectra (Stage 1), wider R / λ range before WASP-39b, a D threshold per layout type.
- **Review (Marco):** notebook split into Part A (toy, section 2) and Part B (realistic, sections 3–7) with a table of the two generators;
  layout pool explained (1M layouts, each seen ≈ 128×, test layouts never in the pool); attention with equations; new 5.1 (100k vs 250k:
  R̄ within 0.1–0.9 %; the lr-schedule test → 014 step 7); D defined, with its distribution per test set; new section 9: table of all 77
  runs of slices 007–012 (read from the run folders, one note each).
- Not done: WASP-39b (taken out, Marco).
- Not in git: HTML export and figures (gitignored; regenerate from the main checkout after the merge).

## Log
- 2026-12-14: created (Marco). Answers: no training; Stage 0a short; comparison = 011 / final / specialist (rest collapsed); figures as files;
  WASP-39b in; explain set encoders and attention with figures and bullets.
- 2026-12-14: notebook sections 0–2 written (headline: specialist vs 011 Deep Sets vs final Set Transformer per test set; WASP-39b rebinning
  sensitivity of 007; one planet in four binnings; training layouts + bins-per-layout histogram; ballpark shape; test-set table). Runs in 12 s
  (CPU); run outputs read from the main checkout (`MAIN` in the setup cell). Figures go to `notebooks/figures/slice_013/` (gitignored) on click.
- 2026-12-14: WASP-39b taken out of the slice (Marco); notes kept under "WASP-39b (out of this slice)".
- 2026-12-14: sections 3–4 written. 3.1 SVG diagram (shared pipeline + Deep Sets / Set Transformer / flat MLP; parameter counts read off
  models built from each run's config); 3.2 normalization (three Ariel planets raw → y/c − 1 → token; per-spectrum token spread 011 vs 012:
  5–95 % 0.054–1.23 vs ≈ 1); 3.3 token table; 3.4 attention maps of the final model (member 1, CPU inference on the section-2 planet):
  self-attention per layer and head, pooling weights per learned query; 4 training curves (lr, train / val NLL, val R̄, members) of the
  final model and 011 Deep Sets (parent run to 200k + decay branch). Model diagram also exported as SVG / PNG / PDF (vl_convert.svg_to_*).
- 2026-12-14: section 5 written (Stage 0a, model L s0). New: one toy atmosphere (r, a) = (1.1, 0.9) on 20 / 4 / 1 bins with the saved
  L s0 weights (CPU inference, `eval0a.run_set`): network = exact ellipse incl. correlations. Summary figure from the slice 010 member file
  (`runs/2026_12_09_stage0a_best/out/..._l_s0.npz`): RMSE vs number of bins (net vs exact), fraction flagged by D (threshold 0.189 = 95 %
  of set A; 89 % at 500 bins, ≥ 97 % from 800, 1–3 % inside: as in 010), calibration curves (A, B coarse, S800, C2).
- 2026-12-14: sections 6–7 written (stored evaluations; test spectra for the examples regenerated as in `evaluate.build_sets`, θ checked).
  6.1 15 random examples (5 Ariel with SP / DS / ST, 5 F, 5 A); 6.2 predicted vs true (ST, ariel); 6.3 RMSE / prior sd per parameter
  (ariel, A, F) + physical-unit table; 6.4 error vs number of bins (S1–S1200) and C / C2 (DS C2 67.7 vs ST 0.55); 6.5 merge check (merged
  +6–7 % error for DS / ST; SP +1000 %); collapsed: all 012 variants (Δ R̄ vs the 100k baseline). 7 pulls (ariel, A), w and cov68 table,
  coverage curves per parameter, D flagged vs number of bins. Calibration numbers (ST, w): T 0.93–0.96; molecules 1.02–1.10 on ariel / F,
  1.14–1.20 on A; cov95 ≈ 0.97 → core too narrow, tails too wide. D (ST): flagged 1 % on F, 17 % ariel, 29 % S800, 83 % S1200, 77 % C2.
- 2026-12-14 (Marco): headline figure got a second panel next to it: linear zoom (0–1.1), specialist only on the Ariel bins, off-scale
  points (Deep Sets on C2, 68) as ▲ at the top edge with their value.
- 2026-12-14: summary takeaways (section 0, six points with section references) and section 8 (limits, open questions) written.
  Figure export tested: 22 figures (21 altair + the SVG model diagram) as PNG + PDF in `notebooks/figures/slice_013/` (22 MB, gitignored).
  HTML export without code (`marimo-to-html`): 14 MB, 21 charts + 1 diagram + 1 image, no code, no errors. Model diagram: arrow label
  between encoder and ρ split ("h" above, "+ln c, s" below; overlapped the boxes). Waiting for Marco's review.
- 2026-12-14 (Marco's review, round 1): (1) Section 2: the 12 layouts are examples only; training uses a pool of 1M layouts (seed 4000,
  each seen ≈ 128× in 250k × 512 spectra), every test set draws its own layouts (own seeds) → no test layout is in the pool. Marco: try more
  layouts → IDEAS. (2) 3.4: attention with equations (q/k/v, softmax, 4 heads, pre-LN, 2 layers; PMA with 4 learned queries s_k); "question"
  renamed "learned query". Checked: head-averaged pooling weights of the 4 queries correlate 0.82–0.95, per head 0.21–0.91 (W_V shared by
  all queries). (3) New 4.1: same Set Transformer at 100k (`out_st_s{0,1}`, full cosine) vs the final 250k (`out_dec200_st_s{0,1}`):
  R̄ ariel 0.417 vs 0.417, A 0.697 vs 0.695, F 0.408 vs 0.407, C2 0.550 vs 0.545 → 2.5× more steps gives < 1.5 %; the drop at the decay is
  the learning rate annealing. No longer stable run exists (the 490k Deep Sets runs of 011 diverged). (4) 7.1: definition of D (rms Mahalanobis
  distance of the member means under the mean member covariance, threshold τ = 95 % quantile on set A, ST τ = 0.33), how to read the
  plot, second panel with the D distribution per test set and τ.
- 2026-12-14 (Marco's review, round 2: toy vs realistic was unclear): notebook restructured. Intro: table of the two generators (spectrum,
  parameters, exact posterior, question, models, training, slices, sections). Part A (toy, Stage 0a) = section 2, the exact-posterior check
  (was section 5, sat between realistic training and results), plus a line on how L was trained. Part B (realistic) = sections 3 data,
  4 models, 5 training (5.1 longer training), 6 results, 7 calibration; headings name the generator. Summary points tagged (toy / realistic /
  both); cross-references and figure export names renumbered (new export `05_train_length`). Figure title of the 12 layouts: "(examples;
  training uses a pool of 1M)".
- 2026-12-14 (Marco): section 9, table of all runs (77: 30 toy, 47 realistic; generator, slice, model, R range, steps, batch, schedule,
  GPU h, last validation metric, test metrics, a note per run; runs without meta.json from their history and name). 5.1 points to 014 step 7
  (warm restart to 1e-3 / 80k at 1e-4, Marco's idea). Slice closed (Marco's OK).
- 2026-12-14: final correctness pass before the merge (every number in the text against the stored data): toy "within 1–3 %" → within ≈ 1 %
  (inside the training range; 4–5 % at 500 bins), set A median 10 bins (not 11), "0.415" named as the Ariel-only Set Transformer, section
  list and the "learned query" wording updated.
