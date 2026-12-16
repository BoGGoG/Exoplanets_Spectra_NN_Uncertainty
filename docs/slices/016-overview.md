# 016: Overview of the project so far
Status: **done** 2026-12-16 (Marco's OK) | Created: 2026-12-15 | Depends on: 001–015 (results) | Branch: `slice-016-overview` (worktree `../Exoplanets_Marco_016`)

## Goal
One place that shows what we have done and found, before the next phase (the actual simulator) starts: a marimo notebook, then maybe a PPT from the same
figures. Quick to read: plots and short bullets, no blocks of text.

## Scope
- In: summary of slices 001–014; model / run / training-time counts; the best plots of the slice notebooks, redrawn in one style; a place for 015.
- Out: **the 2025 work** (Marco, 2026-12-15); new training, new experiments, new analysis (only counting and re-plotting stored results); changes to the old notebooks; the paper.

## Notebook `notebooks/slice_016_overview.py`
**Part 1: what we did (chronological).** One timeline chart (slices on a date axis, colored by theme), one table (slice · question · answer in one line · networks ·
hours), then 2–4 bullets per phase:

| phase | when | slices | message |
|---|---|---|---|
| refactor, JAX | Nov 2026 | 001, 002 | same results, 10 networks trained at once in < 30 min |
| honest error bars | Nov 2026 | 002, 005 | dropout was the problem; without it calibrated and more accurate |
| away from the training data | Nov–Dec 2026 | 006, 008 | error bars too small there; repulsion at unlabeled spectra helps |
| one network for any binning | Dec 2026 | 007, 009–014 | works on simulated spectra; matches an Ariel-only specialist |
| noise | now | 015 | placeholder, filled when 015 closes |

Parked (003 QRNN rerun, 004 paper) = one line.

**Part 2: results (by topic, not chronological).** Each section: one headline sentence, 1–2 plots, ≤ 4 bullets.

| # | section | plots (source notebook) |
|---|---|---|
| 1 | The task: spectrum in, 6 parameters with error bars out | one spectrum + predicted distributions (notes / deck figure `intro_spectrum`) |
| 2 | Honest error bars: drop the dropout | pull widths and RMSE, with vs without dropout; pull histograms (005) |
| 3 | Away from the training data | T error vs claimed error bar, hot and band (006); repulsion at the spectra we predict: before / after (008) |
| 4 | One network for any binning | one planet in four binnings; headline error per test set; error vs number of bins (013) |
| 5 | Is it correct? Toy with an exact answer | posterior ellipses for 20 / 4 / 1 bins; calibration curves (013, from 010) |
| 6 | What made it better, and what did not | change per variant (012 / 013); one line each: more steps, bigger model, restarts, batch size (014) |
| 7 | How good is the final model | predicted vs true; pulls or coverage per parameter (013) |
| 8 | What the network looks at | integrated gradients on the Ariel bins; T shift vs σ × k (014) → why slice 015 |
| 9 | WASP-39b, first look | prediction vs the assumed σ (014), marked "not a retrieval: error bars and bin edges assumed, simplified simulator" |
| 10 | Noise independent of the planet | placeholder for 015 |
| 11 | Limits and next phase | bullets: our own simplified simulators, no real noise yet, then the actual simulator |

"Tried, did not help" (bullets only, no plots): repulsion on the training batch, bootstrap / random priors, constant learning rate, warm restarts, deeper / bigger models.

**Style.** Altair, one color per model in the whole notebook, large fonts, every axis readable without the old notebooks; jargon (pull, R̄, ensemble) explained once in a
fold-out. Each claim names its data: 005–008 = our 105,887 simulated spectra (no noise); 007–010 = toy; 011–014 = our ballpark generator.

## Numbers (step 1, `docs/overview/extract.py`, 2026-12-15)
- 2026-11-11 to 2026-12-15: 197 completed runs, 1,661 networks; plus 26 crashed / diverged / probe / continued runs.
- 197 h of run time added up; ≈ 115 h with parallel runs counted once (from the file dates of the histories). Per slice: table in the notebook.

## How the data get into the notebook
- The run outputs are gitignored and several GB. Script `docs/overview/extract.py` (reads the main checkout, CPU) writes small tables (target < 5 MB in total) to
  `docs/overview/data/`, **tracked**. The notebook reads only those: it opens in seconds and works in any checkout.
- The same charts are exported as PNG for the PPT (button, as in 013; gitignored).

## Plan
- [x] 0. Marco: start with the counts and Part 1 (2026-12-15).
- [x] 1. Counts and times per slice: `extract.py`, part "runs"; crashed / probe / branch runs separated; cross-check with the 013 run table.
- [x] 2. Part 1 of the notebook (timeline, table, cost, bullets); Marco: go on with Part 2 (2026-12-15).
- [x] 3. Part 2 (extended 2026-12-15, see log; the section table above has the old numbers): plot data (`extract_plots.py`), plots, bullets written 2026-12-15 → Marco: "I like it" (2026-12-16).
- [x] 4. `marimo check --fix`; HTML export (not committed); redo after changes.
- [ ] 5. PPT: not done, postponed by Marco (2026-12-15). If wanted: ≈ 12–15 slides, one message and one plot per slide, from the notebook's figures; pptxgenjs recipe in RUNBOOK, own folder `docs/slides/overview/`.
- [x] 6. When 015 is closed: rebase onto `main`, fill section 13, the 015 row and the WASP-39b section; then close.

## Definition of done
- `notebooks/slice_016_overview.py` runs from the tracked data only, `marimo check` clean; every number traceable to RESULTS or a run folder.
- 015 included. PPT built, or dropped by Marco.

## Questions for Marco
1. Answered: also for the supervisor.
2. PPT: postponed by Marco (2026-12-15).

## Log
- 2026-12-16 (session 3, end): **slice closed** (Marco: "close 016"). Rebased onto `main` (`feb38aa`; only neighbouring table rows in conflict; backup tag
  `backup/slice-016-pre-rebase`). Marco on the general-knowledge numbers: "let's be cautious" → "hours per planet" and "thousands to millions of spectra" removed;
  "overshoots" (section 6) now "no longer too small, but now 2× too wide".
- 2026-12-16 (Marco: "update the 016 notebook with the final 015 results"; 015 is closed and in `main`): section 13 no longer preliminary: network trained on broader noise added
  to the accuracy and WASP-39b charts (`extract_plots.py noise`), cause of the warning (low PRISM noise, 2–5.4 µm), new chart of the predictions for 16 noise shapes (`wasp_swap.csv`,
  from 015's `window_swap.npz`). Summary, slice table, story, 12, 14 adapted; `extract.py` rerun (+2 runs, 10 networks: 201 runs, ≈ 121 h GPU). Nothing trained or predicted.
  H2O spans −5.15 … −5.45 over all shapes (015 writes −5.3 … −5.4; the upper end comes from the training-like noise at 0.5–0.8 µm).
- 2026-12-16 (015 ran WASP-39b with the published σ): added to section 13 (`wasp_real_scan.csv`, `wasp_real_shape.csv`; from `runs/2026_12_16_wasp39b_real_sigma/out` in the
  015 worktree, the shape check parsed from its log): both networks warn at k = 1; abundances of the new one stable, T not; the warning comes from the noise shape.
  The σ × k files of 015 are in the main checkout now. Sections 12, 14 adapted.
- 2026-12-16 (Marco: the σ × k test of 015 has run): its plot in section 13 (`noise_scan.csv`, from `sigma_scan_{old,new}_st_s0.npz` in the 015 worktree, found there or in
  the main checkout). New network passes on the new noise (T ≤ 0.016 z), fails on the old noise with the Ariel bins (T −0.10 z at k = 0.5). Added here: the rule uses the
  *median* shift, which hides shifts of single spectra in both directions; median |shift| of T at k = 0.5 / 2: new network, new noise 0.039 / 0.050 (ariel_n),
  0.022 / 0.030 (A_n); old network, old noise 0.127 / 0.197 (ariel), 0.160 / 0.206 (A). "Test still open" removed from summary, slice table and story.
- 2026-12-16 (Marco: "In short" was too simple): box rewritten (uncertainties and how, binning-independent and what it means, simplified simulator; key words in italics;
  networks *predict*, not "read"); two figures below it, `docs/overview/draw_summary.py`: one planet in three binnings with the stored predictions of section 8, and a sketch of the error bars.
- 2026-12-16 (Marco: training curves etc. look good; put the first results of 015 in): section 13 = **preliminary** results of 015 (noise shapes vs WASP-39b, old / new
  network on old / new noise, open points); 12: published WASP-39b error bars found, ≈ 0.27× the assumed ones (plots still use the assumed ones); summary, slice table,
  story, 2.4, 10.1, 11.4, 14 adapted. Order (Marco): finish 015 → install the new simulator; WASP-39b in 015 = "another first look". `extract_plots.py noise`
  (stored evaluations of 015; `noise_*.csv`), `extract.py` counts the 015 runs (+2 runs, 10 networks; broken broad runs = stopped). No training, no new predictions.
- 2026-12-15 (Marco: more integrated-gradients plots): section 11 rebuilt from 014: 11.1 Ariel bins (prediction and error bar, highest / lowest third, with the mean
  spectrum; correlation table), 11.2 random binnings, 11.3 three single spectra with sign, 11.4 error bars (as before); WASP-39b map in section 12.
  `extract_plots.py attribution` (stored IG arrays of 014, nothing recomputed); `ig.csv` replaced by `ig_*.csv`.
- 2026-12-15 (Marco: "Words used below" larger and technical): eight foldable boxes with equations (spectrum, probability, error bars, error measures, networks, training, special methods, simulators).
- 2026-12-15 (Marco: binnings plot, more examples, Ariel-only models): 2.4 says that the 10 binnings are a sample of 1,000,000; new 8.1 plain network without tokens vs
  Set Transformer Ariel-only vs final (012: `flatnorm`, `dec200_stsp`, `dec200_st`; the Ariel-only Deep Sets of 011 is no longer shown), 4 Ariel spectra with the three
  answers; 10.1 eight spectra with random binnings (indices of slice 013, not picked). `extract_plots.py examples`. No training.
- 2026-12-15 (Marco): short "elevator" summary at the top of the notebook (where we stand, what is open, next: more realistic simulator).
- 2026-12-15 (training curves, Marco: "more training curves for the different learning rate schedules, batch sizes etc."): new 4.1 CNN (schedule, constant rates,
  rates with decay, longer training; 005, 006), 4.2 toy (highest rate, restarts, batch size and length; 007, 009), 4.3 realistic spectra (length and restarts, batch
  size, encoders, the diverged runs of 011; 012, 014). Stored histories, seed 0, raw weights; `extract_plots.py curves` -> `curves.csv`, `curves_diverged.csv`. No training.
- 2026-12-15 (Marco): toy (2 parameters) placed before the realistic model, in section 2 (now 2.1) and in the results (toy = 7, realistic spectra = 8).
- 2026-12-15 (extension, Marco: architecture figures, simulator equations, more detail and plots, "things that a supervisor would ask"; PPT postponed):
  new sections 2 simulators (equations of TauREx-type transfer, our generator, noise, toy + exact answer), 3 networks (CNN, general structure, four encoders, sizes),
  4 training (losses, ensemble, setup, curves); added to the results: accuracy per temperature range, training-set size (005), errors vs error bars with hot
  planets removed (006), repulsion equation, answers for four binnings, warning D, pulls of the final model, IG equation; 15 = questions and answers.
  Old sections 2–11 are now 5–14. Figures `docs/overview/draw_networks.py` (redrawn from 002 / 013, GRU added; weights counted from the built models).
  New evaluations of stored models, no training: errors per temperature range and along T, the four-binnings answers. Whole HTML page checked in a browser.
  Noted in section 4: the 012 variants were compared on the test sets, so a final number needs a fresh test set.
- 2026-12-15 (Part 2): `docs/overview/extract_plots.py` (runs the 013 notebook headless for sections 4–7, so the numbers are identical) and sections 1–9 with
  11 figures, 10 = placeholder for 015, 11 = open points. Numbers cross-checked with RESULTS; page checked in a browser.
  New plot of stored results: histogram of the single networks' pulls with / without dropout, all parameters pooled.
- 2026-12-15 (later): Marco: start with counts and Part 1; 2025 is not of interest (removed everywhere). `docs/overview/extract.py` + `data/runs.csv`,
  notebook Part 1 written; `marimo check` clean, run headless, charts checked as PNG.
- 2026-12-15: created (Marco). Worktree from `main` (`83f9c65`). Read all slice outcomes, the notebook outlines and the exported 013 / deck figures; counted runs. Plan drafted.

## Outcome (2026-12-16)
- **`notebooks/slice_016_overview.py`**: the project so far (slices 001–015) for Marco and the supervisor. Summary with two figures; Part 1 timeline, slice table, cost;
  Part 2 glossary and 15 sections (task, simulators, networks, training, error bars, toy, realistic spectra, attribution, WASP-39b, noise, next steps).
- It reads only small tracked tables (`docs/overview/data/`, 1.4 MB), so it opens without the run folders. They are rebuilt by `docs/overview/extract.py`, `extract_plots.py`,
  `draw_networks.py`, `draw_summary.py`; standalone HTML: `export_html.py` (not committed).
- Counted: 201 completed runs, ≈ 1,680 networks, ≈ 121 h of GPU use (parallel runs counted once).
- Where we stand, in one line each: error bars right for planets like the training data, can be too small elsewhere · one network for any binning, on the Ariel bins as accurate
  as Ariel-only networks · training noise no longer gives the planet away · WASP-39b still out of range (JWST noise shape), only H2O robust.
- No training; few new evaluations of stored models (errors per temperature range and along T, answers for four binnings).
- Found on the way: the 012 variants were compared on the test sets → a final number needs a fresh test set. H2O of WASP-39b spans −5.15 … −5.45 over 015's noise shapes
  (015 writes −5.3 … −5.4).
- Not done: PPT (postponed by Marco). Next: PLATON (slice 017) → JWST-like noise in the training → WASP-39b properly.
