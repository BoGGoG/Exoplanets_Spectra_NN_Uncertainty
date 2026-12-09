# 010: A closer look at the Stage 0a models (evaluation notebook)
Status: done 2026-12-09 (Marco's OK) | Created: 2026-12-09 | Depends on: 009 | Branch: `slice-010-stage0a-eval` (worktree `../Exoplanets_Marco_010`, from `main` at `8a91e3a`)

## Goal
Slice 009 ended with Stage 0a passing at R ≤ 100 (layout pool + precision features, 1M steps of 512) and many runs evaluated only through
medians. Look at those models more closely in one notebook, built in rounds: Claude adds plots, Marco gives feedback, Claude adds more.
No new training runs (Marco, 2026-12-09).

## Scope
- In: plots and tables from the saved evaluations of the slice 007 / 009 runs (`eval/arrays.npz`, `eval/new_sets.npz`, `summary.json`);
  new inference on existing checkpoints if a question needs it (CPU or GPU, no training); small helpers in `source_jax/binning/` if needed (with tests).
- Out: training runs, code changes to the model or the trainer, Stage 0b.

## Plan (first version agreed with Marco, 2026-12-09; then rounds of feedback)
- [x] 1. Single spectra up close: spectrum and binning, network posterior (mixture and members) next to the exact one, passing model vs earlier runs.
- [x] 2. Where errors remain: per-spectrum KL and width errors of the passing models against noise level, number of bins, bin width, θ.
- [x] 3. All runs side by side: every 009 run (and the 007 references) on the same test sets and metrics.
- [x] 4. Beyond the training range: errors against the number of bins (set S) and R 300–1000 (C2), step 0 (R ≤ 300) vs phase 2 (R ≤ 100).
- [x] Rounds of feedback (logged below; ten rounds). Since round 9: the notebook is about L s0; new sections 4 (calibration) and 5 (member disagreement).

## Definition of done
- Marco is satisfied with the notebook `notebooks/slice_010_stage0a_eval.py` (`marimo check` clean, HTML export).
- Findings that are new results go to RESULTS; the slice Outcome lists them.

## Log
- 2026-12-09, **closed** (Marco: "Let's close the slice. Make sure the notebook is also exported as standalone html. Commit and merge the
  branch to main"): HTML re-exported without code (19 charts, checked per section; gitignored); Outcome written; the run outputs
  `runs/2026_12_09_stage0a_{examples,best}/out*` moved to the main checkout (symlinks in this worktree); merged into `main` (fast-forward) and pushed, branch pushed; worktree removed.
  Not done (offered in round 10): the worst spectra one by one, merge check E in detail, the learning curves.
- 2026-12-09, feedback round 10 (Marco: "the calibration section does not say how well the model predicts the mean? The one-bin model looks
  quite good there. Add something that shows how well the model predicts"): section 4 is now **accuracy and calibration**. 4.1 (new): RMSE of
  the estimate against the true θ (prior-sd units) and area of the 68 % region, L vs the exact posterior (best possible) vs the prior, per test
  set and against the number of bins (set S); 4.2 = the calibration curves. Text: calibration alone says nothing about accuracy (a network
  returning the prior is calibrated). Findings: L within 1–3 % of the exact RMSE and area on A, B, D and on S up to 300 bins (+4 % at 500);
  D is calibrated and as good as possible but the data say little (one bin measures r + a f̄ only; ridge with correlation −0.99, RMSE of a 0.97
  prior sd); C: median error near exact but a few spectra far off (RMSE 1.3 / 3.4 prior sd, worse than the prior).
- 2026-12-09, feedback round 9 (Marco: "focus this notebook only on the best model; a small section comparing with the other models;
  do 1. [member spread vs error] and 2. [calibration curve] for the best model"): **notebook restructured around L s0** (chosen by validation
  KL 0.0029 vs 0.0032; s1 light dashed as the chance check). Sections now: 0 data · 1 single spectra (L only, run picker removed) · 2 where the
  errors remain (L only) · 3 beyond the range (L only) · **4 calibration (new)** · **5 member disagreement (new)** · 6 comparison with the
  earlier runs (table, quality vs spectra seen, bullets; cumulative-KL and B-layout charts dropped). New inference-only script
  `runs/2026_12_09_stage0a_best/members.py` (every member's posterior on every test set; KL identical to the stored evaluation on the CPU).
  Findings (RESULTS 2026-12-09): calibrated at every level inside the range; beyond it the curve bends (30 % region holds 39–81 %) while 68 %
  stays ≈ 0.7; member spread ≈ error size (in range 0.05 vs 0.04 exact sd; C2 rank corr. 0.94); disagreement D with a threshold from A flags
  89 % at 500 bins (32 % wrong), ≥ 97 % from 800, 97.5 % of C2, 1–3 % inside the range; weak for single bad spectra in the range (55 %).
  Side finding: GPU inference (TF32) does not reproduce the CPU evaluation; `train0a` trained in TF32 (RUNBOOK, analysis pitfalls).
- 2026-12-09, feedback round 8 (Marco): estimate markers open (○ network, □ exact mean; ◆ true θ stays filled) so overlapping markers
  stay visible; λ and d(λ) defined; all math in the text as LaTeX, Unicode subscripts (σᵣ, σₐ) in chart labels; tables that take long
  to read removed or cut: the 10 worst spectra (dropped, the bullets keep the summary), the KL split (now a dot chart), the run table
  (8 columns instead of 17).
  Legend fix: Vega-Lite hides the legend symbol outline whenever the fill is field-encoded, so a legend cannot show filled ◆ and
  open ○ □ together; the three marker charts now get a hand-made key (`marker_key` in the helper cell), and the run legends use line symbols.
- 2026-12-09, feedback round 7 (Marco: a section at the top on how the data are generated, so that a physicist "more or less understands"
  it; no code): new section 0 from the slice 007 explainer, condensed: the spectrum and template f (formula, envelope, lines, weak-band
  physics, prior), bins and noise (bin average, photon noise, exposure; what the network sees), random layouts (6 steps), test sets
  (A–E, C2, S); charts of f, of bins and noise, of 12 layouts and of 6 training examples.
- 2026-12-09, feedback round 6 (Marco: true θ vs exact posterior mean still unclear; "why does the notebook say 'the network's target is
  the exact posterior'?"; make clear what the training target is): the intro states the training target (the true θ, Gaussian NLL; the
  exact posterior only for evaluation); section 1 explains how the exact posterior is computed, true θ vs posterior mean, why training on
  θ teaches the posterior, and why evaluation uses the exact posterior; new chart: the chosen spectrum's θ and bins with 2000 new noise
  draws (exact means scatter around θ by the posterior width; the network sits on the exact mean). The wrong wording "the network's target
  is the exact posterior" is gone.
- 2026-12-09, feedback round 5 (Marco: too much text; bullet points, not necessarily full sentences; long text only for difficult things,
  then with bold / italic highlights): every text cell of the notebook rewritten as short bullets. Fixed on the way: the KL-vs-spectra-seen
  chart did not draw the 0.05 line its text mentioned.
- 2026-12-09, feedback round 4 (Marco asked why the true θ and the exact posterior mean differ; "yes, add it to section 1"): a paragraph in
  section 1 explains it (noise, prior; the target is the exact posterior; coverage checks the size of the miss).
- 2026-12-09, feedback round 3 (Marco: "What are s0 and s1? Add to the notebook"): intro explains s0 / s1 = training seed 0 / 1 (what the seed
  changes: initial weights, training spectra and pool, validation set; same test spectra).
- 2026-12-09, feedback round 2 (Marco: "Now the true theta is there, but not the predicted one. Please add"): section 1 marks the network's
  estimate (ensemble mean, circle in the run's colour) and the exact posterior mean (black square) next to the true θ (diamond), with one
  legend for the three markers, in the posterior plots and in the 50-spectrum grid.
- 2026-12-09, feedback round 1 (Marco: "In 1., please add some marker for the true value that we want to predict. Also, please store more than
  8 example spectra (30-50)"): the true θ is now a labelled black diamond with a legend entry in all section 1 charts; 50 example spectra per
  test set for all 15 runs, from a new inference-only script `runs/2026_12_09_stage0a_examples/examples.py` (test sets regenerated as in
  eval0a; the first 8 reproduce the stored examples in every run); the overview grid shows all 50 (8 columns, in numerical order).
- 2026-12-09: **first version** of `notebooks/slice_010_stage0a_eval.py` (from the saved evaluations only, no inference; set A regenerated in
  numpy for the exact widths, checked against the stored θ). Sections 1–4 as planned, 10 charts, commentary, questions for Marco at the end.
  Findings: L's remaining error is mostly the mean position (74–85 % of the KL in every run; L 0.04 exact sd vs base 0.10), largest at low
  noise (3.5× the KL of the noisiest tenth); flat in the number of bins and R inside the range (every earlier run worsens with more bins);
  widths +0.3 to +0.9 % everywhere (base +8 % on informative spectra); the seeds fail on the same spectra (rank correlation 0.67). Beyond the
  range: KL 0.03 at 500 bins, 0.4 at 800, useless from 1200; step 0 holds to 1200; coverage stays ≈ 0.7 and hides the failure; C2 spectra
  with < 300 bins but R ≥ 300 fail too (median KL 2.7 / 1.6): the bin width breaks it, not the count. Waiting for Marco's feedback.
- 2026-12-09: slice created after 009 closed (Marco: "a new notebook where you add stuff, I give feedback, you add more plots"; new slice; all four
  proposed sections for the first version). Worktree `../Exoplanets_Marco_010` from `main` at `8a91e3a`; run outputs symlinked from the main checkout.

## Outcome
_Written 2026-12-09; slice closed the same day with Marco's OK. No training runs; two inference-only scripts._
1. **Model L s0 (layout pool + precision features, 1M steps of 512) is as good as the exact posterior inside its training range:** RMSE against
   the true θ and area of the 68 % region within 1–3 % of the exact posterior on A, B, D and on S up to 300 bins (+4 % at 500); calibrated at
   every credible level (curve within ≈ 0.01 of exact; z mean 0.01, sd 1.00). The remaining error is mostly the position of the mean, largest at
   low noise. Calibration alone says nothing about accuracy (a network returning the prior is calibrated): the notebook shows both.
2. **Beyond the range it breaks, and the bin width breaks it, not the number of bins:** KL 0.03 at 500 bins, 0.4 at 800, useless from 1200;
   C2 spectra with < 300 bins but R ≥ 300 fail too. The 68 % coverage stays ≈ 0.7 and hides the failure; the full calibration curve shows it
   (30 % region holds 39–81 %).
3. **The members' disagreement D flags it without the exact posterior:** with the threshold from set A, 89 % flagged at 500 bins, ≥ 97 % from
   800, 97.5 % of C2, 1–3 % inside the range; weak for single bad spectra inside the range (55 %). Candidate out-of-range check for WASP-39b /
   Stage 1 (IDEAS, binning section; Marco to decide).
4. Smaller findings: set D (one bin) is calibrated and optimal but uninformative on r, a separately (ridge, correlation −0.99); set C has a few
   far-off spectra (RMSE 1.3 / 3.4 prior sd). **`train0a` trained in TF32** (no `jax_default_matmul_precision`), and GPU inference does not
   reproduce the CPU evaluation (RUNBOOK, analysis pitfalls; fix → IDEAS).
Notebook `notebooks/slice_010_stage0a_eval.py` (sections 0–6; HTML export gitignored); RESULTS 2026-12-09 (slice 010); scripts
`runs/2026_12_09_stage0a_examples/examples.py`, `runs/2026_12_09_stage0a_best/members.py`; their outputs (gitignored) in the main checkout.
