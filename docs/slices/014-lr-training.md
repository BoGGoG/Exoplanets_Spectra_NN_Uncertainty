# 014: Learning rate and training (warm restarts of the Set Transformer)
Status: done (2026-12-15, Marco's OK) | Created: 2026-12-14 | Depends on: 012 (Set Transformer runs), 013 (section 5.1) | Branch: `slice-014-lr-training` (worktree `../Exoplanets_Marco_014`)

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
- [x] 2. **Long constant low lr** (from the old 015 step 7; Marco 2026-12-14: do not skip): constant 1e-4 for 80k, then linear to 1e-5 over
      20k, from the final 250k model (`out_dec200_st_s{0,1}/ensemble_last.eqx`; fresh Adam, warmup 500). **Code and run prepared, not started**
      (`runs/2026_12_14_constant_lr/`: config from the parent's meta.json, launch.sh both seeds ≈ 3 h, evaluate.sh incl. the 80k snapshot).
      Reading rule (before the runs): gain = R̄ on A and F better than the 250k parent by > 1 %.
      **Done 2026-12-15: no gain** (R̄ −0.0 … −0.1 % on ariel / A / F, −0.3 % on C2; NLL −0.01 … −0.04; RESULTS 2026-12-15).
- [x] 2b. **Smaller batches** (Marco, 2026-12-14: 256, 128, 64; lr √-scaled; both comparisons; max 2–3 h per group; start in a later
      session). **Done 2026-12-15 (first pair only, then stopped with Marco's OK): no gain.** b128 100k vs b512 100k: +0.5 % on A, F (equal by the rule, but consistently worse; NLL worse); b128 100k vs b512 25k (same spectra): equal. RESULTS 2026-12-15. Run `runs/2026_12_14_batch_size/` (`bash launch.sh <seed> steps|spectra`). Base: the 100k recipe of `out_st_s*` (batch
      512 = 128 × 4, lr 2e-3, warmup 500, cosine to 1e-5); config checked equal to its meta. lr = 2e-3 · √(B / 512) (square-root rule for
      Adam): 256 1.41e-3, 128 1.0e-3, 64 7.1e-4. Each run: warmup 500, cosine over its own steps.
      - **Group "steps"** (same 100k steps): b256 (128 × 2), b128 (128 × 1), b64 (64 × 1); they see 1/2, 1/4, 1/8 of the spectra of
        `out_st_s*` (b512). Question: does a step with fewer spectra lose accuracy, or gain by more gradient noise?
      - **Group "spectra"** (same 12.8M spectra seen): b512 25k, b256 50k, b128 100k (= the "steps" run, reused), b64 200k. The same
        spectra at 51.2M (= `out_st_s*`) would need 200k / 400k / 800k steps: far over the budget. Question: per spectrum seen, are more
        and smaller steps better? (b512 25k is a new control run of the old batch size.)
      - Time (today's runs: 5k steps of 512 = 20k micro-batches of 128 in ≈ 510 s with two runs on the GPU): each group, one seed, three
        runs in parallel ≈ 1.5–2 h ("spectra" possibly ≈ 2.5 h: b64 200k steps); GPU memory allows ≈ 3 runs at once. Seed 1 of a group
        only if seed 0 shows a difference above the seed scatter (≤ 0.7 %).
      - Evaluation: test sets of 012 (CPU, ≈ 45 min for 3–4 in parallel), same spectra for all.
      - Reading rule (before the runs): within a group, a size is **better** than the reference (group "steps": b512 100k; group
        "spectra": b512 25k) if R̄ on A and F is lower by > 1 % (then repeat with seed 1), **worse** if higher by > 1 %, else equal.
- [x] 4. **Integrated gradients** (Marco, 2026-12-14; moved here from IDEAS): which parts of the spectrum drive each prediction of the
      final Set Transformer (`runs/2026_12_12_model_improvements/out_dec200_st_s0`, ensemble). Draft:
      - IG of each predicted mean (6 parameters, standardized) and each predicted log σ w.r.t. the input depths y per bin; σ input held
        fixed (its level carries T / μ information, slice 015 question; an IG w.r.t. σ as a second pass). Baseline: the same spectrum flat at
        its weighted mean depth (no features, same σ and layout). 64-step Riemann (trapezoid), completeness check: Σ attributions =
        f(x) − f(baseline) within 1 %. JAX code `source_jax/atmo/attribution.py` + test (linear toy: IG = exact).
      - Aggregation: Ariel layout, 1000 test spectra: mean |IG| and mean signed IG per bin and parameter, against λ, with the generator's
        band positions (H2O, CO2 4.3 µm, CH4 3.3 µm, CO 4.6 µm, NH3) marked; split by true abundance (detectable vs not). Random layouts
        (set A): IG per bin divided by bin width, binned in λ. Examples: single spectra with their IG.
      - CPU only (no training). Notebook section in the slice 014 notebook.
      - **Done 2026-12-14** (CPU, `runs/2026_12_14_integrated_gradients/`, RESULTS). Changes to the draft: normalization (c, s) held at
        the spectrum's values along the path ("frozen"; with c, s recomputed, s collapses to its floor near the baseline and the path changes
        only the amplitude; per-bin maps of both modes correlate 0.98–0.996 on 8 spectra, "free" needs 256 steps instead of 64). IG shown
        **per unit ln λ** (Marco: IG / bin width, else the wide photometer bins dominate).
      - **IG w.r.t. σ** (Marco 2026-12-14: wanted; 2026-12-15): `wrt = "log_sigma"`, baselines σ / k and flat σ. **Not usable**: every
        σ-only baseline is out of the training range (member disagreement: σ / 2 flags 926 of 1000 ariel spectra, flat σ 856, real σ 157;
        σ / 4: members predict T at +10 / +22 z). Cause: the generator's σ ∝ δ_H · m (m in [0.5, 2], fixed shape), so the noise level is
        planet information. Direct test `sigma_scan.py`: scaling only σ by 0.5 … 2 shifts T by −0.11 … +0.14–0.17 z, CO by +0.10 … −0.14 z.
        Documented as a finding (RESULTS, IDEAS); the σ attribution maps are not shown. Still open: IG on WASP-39b (Marco: wanted).
      - **WASP-39b** (Marco 2026-12-15: run it, results in this notebook): done 2026-12-15, CPU, `runs/2026_12_15_wasp39b_ig/`, notebook
        section 4, RESULTS. Assumed σ (generator formula, WASP-39b values) × k = 0.25 … 4 and assumed bin edges (the file has neither).
        Abundances stable, T 1200–1800 K with k; IG: T, CO2 from the 4.3 µm CO2 feature. Flat baseline out of range for every spectrum (also simulated).
- [x] 3. Notebook `notebooks/slice_014_lr_training.py`: batch-size results (curves, test R̄ per set and parameter), integrated gradients;
      the restarts are in the 013 notebook, section 5.1 (link or short summary).
      Step 1's curves and test table are already in the 013 notebook, section 5.1 (Marco, 2026-12-14: add the plots to the previous slice's notebook).

## Code
- `source_jax/atmo/train.py`: `init_from` (start from an ensemble file: fresh optimizer, EMA = the weights, own schedule, training data
  stream on other seeds; layout pool and validation set as the parent) and `snapshot_every`. The resume check now treats config fields
  missing in an older checkpoint as their default (before, any new field broke `--resume` of older checkpoints). Default behaviour unchanged.
  Test `test_warm_restart_from_ensemble`.

- `source_jax/atmo/attribution.py` (slice 014, step 4): integrated gradients of the ensemble's mixture mean and log sd w.r.t. y (trapezoid,
  flat baseline, modes "frozen" / "free"; spectra sorted by bin count and chunks trimmed to their own padding, ≈ 6× faster on set A);
  CLI `python -m source_jax.atmo.attribution --out <run> --set ariel|A --dest DIR`. Test `tests_jax/test_attribution.py` (linear and
  quadratic exact, completeness on a small model, padded bins 0, the hook unchanged).
- `source_jax/atmo/train.py` (step 2): `lr_schedule = "hold_decay"` + `decay_steps` (`atmo_schedule`: warmup, constant lr, linear decay over
  the last decay_steps); default "cosine" = `make_schedule` as before (decay branches also go through `atmo_schedule`). Test
  `test_hold_decay_schedule` (values, default unchanged, bad settings refused, the logged lr of a short warm restart).
- `source_jax/binning/model.py`: `spectrum_norm` (c, s factored out of `_tokens_v2`) and an optional `norm = (c, s)` argument of
  `__call__` / `summary` / `_tokens_v2` (default None: same ops as before; parameter pytree unchanged, checkpoints load).

## Definition of done
- Restart runs evaluated against the parent and the 250k model on the same test spectra; RESULTS entry; notebook (`marimo check` clean); Outcome.

## Outcome (2026-12-15)
- **More or different training does not help the Set Transformer of 012:** warm restarts (step 1), a long constant low lr (step 2) and
  smaller batches (step 2b, first pair) all within ±0.5 % R̄ on A and F (rule: > 1 %). It is converged in accuracy; extra steps only sharpen the NLL.
- **Integrated gradients (step 4):** bins drive the predictions at the generator's band positions; IG of the mean and of the log sd look
  alike (0.90–0.99), not because of the spectrum shape. The flat baseline is out of the training range (caveat for every map).
- **Finding: the model reads T (and CO via μ) from the noise level** (generator σ ∝ δ_H · m): σ × 0.5 … 2 shifts T by −75 … +110 K.
- **WASP-39b first look** (assumed σ and bin edges): abundances stable, T 1200–1800 K depending on the assumed σ; T and CO2 read from the 4.3 µm feature.
- Next (Marco, 2026-12-15): **slice 015 = noise independent of the planet**; the MCMC floor is a to-do, not a fixed slice (`docs/plans/mcmc_floor_draft.md`, IDEAS).
- Notebook `notebooks/slice_014_lr_training.py`; RESULTS 2026-12-14 / 2026-12-15 (slice 014 entries).

## Log
- 2026-12-15 (session 6, end): slice closed (Marco's OK); MCMC floor draft moved to `docs/plans/mcmc_floor_draft.md` (to-do, not a slice);
  next slice 015 = noise (Marco).
- 2026-12-15 (session 6): WASP-39b (Marco: run the IG, results in this notebook). `runs/2026_12_15_wasp39b_ig/wasp39b_ig.py`: 217 points in
  0.5–7.8 µm, edges at geometric midpoints, layouts native / pairs; σ from the generator's formula (Faedi 2011 values), predictions at σ × k
  (k = 0.25 … 4), IG at k = 0.5, 1, 2. Abundances stable (H2O −5.4, CO2 −6.7, CO −5.3), T ≈ 1400 ± 350 K at k = 1, 1200–1800 K over k;
  D < flag only for k ≈ 1–2. IG: T and CO2 at 4.3 µm. `baseline_check.py`: the flat IG baseline is flagged for 100 % of ariel and 63 % of A
  spectra (caveat added to section 2). Notebook section 4 (table, prediction vs k, spectrum + IG with layout / k selector, |IG| shares,
  baseline table, reading). marimo check clean; run headless, charts checked as PNG.
- 2026-12-15 (session 5): notebook (Marco): test-set table at the top; 1b explains the three runs (black / blue both b512, 100k vs 25k).
  IG: mean |y_t| (the normalized spectrum, own right axis) added to the ariel and set A plots + profile correlations. IG mean vs IG log sd
  0.90–0.99 for every parameter, each vs |y_t| only ≈ 0.3–0.65 (T, CO2, CH4, CO) and ≈ 0 (H2O, NH3): the similarity is not the spectrum shape.
  Later: spectrum curve in the legends; section 3 explains k (σ × k as input, depths unchanged, k = 0.5 … 2); the IG upper / lower third
  explained (split by the true value; text fixed: cuts are the terciles of the 1000 true values, not of the prior range; plots unchanged).
  Depth bullet in section 2 (Marco: yes). IG with a "without H2O" baseline → IDEAS as a later to-do (Marco).
  Marco: tackle the noise-level problem (model reads T from the error bars) → to do, own slice (IDEAS, handoff Next 3); order open.
- 2026-12-15 (session 4, later): step 2b test evaluation done (CPU, ≈ 45 min). By the rule **equal** in both groups, so **no gain**: b128 100k +0.48 / +0.49 % on A / F vs b512 100k (> 5× seed scatter, NLL −1.35 vs −1.43 on A), b128 100k vs b512 25k −0.01 / −0.00 %. Marco: stop 2b here (b256, b64 and the rest of the spectra group not run). RESULTS entry; notebook section 1b. Run worktree removed. Notebook also: ln λ explanation in the IG section; set A density plot with mean (blue) and log sd (green) in one panel; band rules on the log x-scale (the layered linear scale had widened the axis below 0.5 µm).
- 2026-12-15 (session 4): step 2b, first pair started with Marco's OK (1-h budget): b128 100k and b512 25k, seed 0, in parallel from a
  detached run worktree (`565605c`; `/tmp/s014/launch2.sh` = launch.sh limited to these two, absolute output paths). Done in 2410 s / 2776 s
  (≈ 6 min startup). Trainer selected raw weights (b512 25k: EMA not settled). Validation (seed 0): b128 NLL −1.435, R̄ 0.6937; b512 25k
  −1.449, 0.6944; reference `out_st_s0` (b512 100k) −1.512, 0.6905. Test evaluation started 12:28 (`evaluate.sh`, new). Notebook
  section 1: step-2 plots (learning curves 150k–350k; per-parameter test change vs the 250k model with the ±1 % band; NLL change).
- 2026-12-15: step 2 evaluated: **no gain** (RESULTS). IG w.r.t. σ: first with σ / 4 (64 steps, GPU): completeness off by up to 2.7 z,
  cause = members break down at the baseline (512 steps fix the quadrature, not the baseline). Code: D and D0 (member disagreement at the input
  and the baseline) stored per spectrum. Rerun σ / 2 and flat σ (256 steps): completeness ≤ 7.5e-4 z, but 93 % / 86 % of ariel baselines flagged.
  Direct σ-scaling test (Marco: yes): the model reads T (and CO via μ) from the noise level (RESULTS, IDEAS). Notebook: interactive widgets
  removed (Marco: static, for the HTML export), mean and log sd side by side, every plot titled with model / simulator / spectra; step 2 table;
  σ section = D table + scan plots.
- 2026-12-15: step 2 runs done (started 2026-12-14 19:27 with Marco's OK, ≈ 2.9 h, both seeds in parallel on the shared GPU; from a detached
  run worktree = `a1252d9` + the step-2 code, committed now). Validation NLL (best of raw / EMA): s0 −1.534 → −1.548 (80k) → −1.549 (100k);
  s1 −1.442 → −1.450 → −1.452; validation RMSE / prior sd per parameter unchanged within ±0.002. Test evaluation started (`evaluate.sh`).
- 2026-12-14 night: Marco: step 2 not skipped; IG w.r.t. σ and on WASP-39b wanted (later); batch-size runs not yet. Step 2 code + run
  prepared (not started). Check: config loads into the parent's model config; step-0 validation NLL = the parent's last record (CPU).
- 2026-12-14 late: step 4 (integrated gradients) done on CPU while the GPU was busy (Marco: IG first). 1000 spectra each of ariel and A,
  ≈ 50 min (ariel) / ≈ 35 min (A, after the padding fix; the first A launch with the global padding ran ≈ 6× slower and was stopped).
  Completeness: |Σ IG − (f(y) − f(b))| ≤ 7e-3 z on every output. Notebook `notebooks/slice_014_lr_training.py` (IG section; per ln λ, split by
  true value; set A density; 15 example spectra with the 6 parameter IGs; Marco's layout). Bands found: CH4 3.3, NH3 3.0, CO 4.6 + 2.35,
  CO2 4.3 + 4.0, H2O 1.4 / 1.9 / 2.6–2.7 µm; H2O on the Ariel bins also uses the 0.55 / 0.69 µm photometers (continuum level); T spread out.
- 2026-12-14 evening: step 2b planned (Marco: lr √-scaled; both same steps and same spectra seen; start in a later session);
  integrated gradients added as step 4 (from IDEAS).
- 2026-12-14 afternoon: step 1 done. Runs (≈ 3.0 h each, both seeds in parallel; first launch without PYTHONUNBUFFERED → stopped at
  ≈ 1080 steps by SIGTERM and resumed, no steps lost). **No gain** by the rule: R̄ on ariel / A / F −0.05 to −0.10 % vs the 100k model;
  restart 2 (200k) ≈ the 250k model; C2 −0.8 %. RESULTS 2026-12-14. Test evaluation `evaluate.sh` (4 in parallel on the CPU ≈ 45 min).
  Plots + text added to the 013 notebook, section 5.1 (third curve, two rows in the test table); its MCMC references → slice 015.
- 2026-12-14: Marco: try smaller batches (step 2b); integrated gradients → IDEAS (binning-independent section).
- 2026-12-14: slice created (Marco: MCMC → 015; 014 = lr and training). Code `init_from` / `snapshot_every` + test (atmo train tests pass on CPU).
  Check: `out_st_s0/ensemble_last.eqx` loads into the run config; at step 0 val NLL −1.50990 (CPU) = parent's last record −1.50990 (GPU).
