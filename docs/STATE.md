# Project state

_Last updated: 2026-12-09 (slice 010 closed: the Stage 0a model L is as good as the exact posterior inside its range; member disagreement flags the outside)._

## Summary
- **Classical pipeline: done.** CNNTimeSeriesRegressor + NLL loss + 10-15-member deep ensembles,
  hpopt -> continue -> ensemble -> inference, WASP-39b inference. Paper draft describes this.
- **Quantum track: unfinished.** QNN_01..07 explored (Sep/Oct 2025). The QRNN comparison
  (`runs/2025_10_02_QRNNComp`) was trained but never written up, and its QGRU runs are
  invalid because of a bug (see below).
- **Codebase: refactored (slice 001).** Behavior-preserving, 2026-11-11, with a pytest suite and bug fixes.
- **Now:** repulsive ensembles in JAX (slice 002). Phase A done (JAX port validated against PyTorch). Phase B:
  jointly trained M = 10 ensembles reproduce PyTorch; β scan over repulsion spaces mu / mu_logs2 / loglik done
  (RESULTS 2026-11-11 … 13). Best **with dropout** (superseded by slice 005): **loglik repulsion at β = 1e4** (member val NLL −17.88 ± 0.01 over 3 seeds
  vs −17.746) and the **global σ_syst head** with validation scaling (c+d: best per-spectrum calibration).
  mu / mu_logs2 repulsion collapses into outlier predictions at β ≥ 1e4 / 1e5. Training runs are resumable
  (checkpoints every 5 epochs) because of repeated PC power-loss crashes under long GPU load.
  Notebooks: `notebooks/slice_002_jax_runs.py` (all JAX runs), `notebooks/slice_002_repulsive_ensembles.py`.
- **2026-11-24 (slice 005):** dropout was the cause of the over-wide σ and made the slice 002 repulsion act on noise. Trained without dropout
  (β = 0, 3 seeds) the members are calibrated and RMSE is 15–61 % lower; the ensemble needs one variance factor per target (ENCE 0.06–0.15).
  The repulsion scan (loglik β = 1e2 to 1e5, seed 0) is **done** (2026-11-25): no β improves the val NLL, 1e5 breaks members; global head (3 seeds): (c+d) slightly but consistently better than (a+d) (test NLL lower in 18/18, ENCE in 16/18).
  loglik β = 3e4 and μ space 1e3 / 1e4 (seed 0) fail the rules fixed beforehand: no gain from repulsion at full N_train on spectra like the training spectra (not closed: slice 006). The lr schedule tests (2026-11-25) do not change the picture (3 of 6 targets, the rule needs 4). Notebook `notebooks/slice_005_no_dropout_repulsion.py`, notes `docs/notes/repulsive_ensembles.tex`,
  slides `docs/slides/repulsive_ensembles/`.
- **2026-11-26 (slice 005 step 5, overnight; reviewed and accepted by Marco):** split by planet (grouped, 3 seeds): the planet overlap makes no measurable difference at full N_train.
  N_train scan (1k–30k, grouped split, constant steps and constant epochs, 3 seeds): members are over-confident below ~10k spectra (pull std 1.1–1.6); the relative ensemble spread
  σ_stat/σ_syst does not grow at small N (an apparent growth came from selecting members at the lr peak); loglik repulsion does not help at N = 1k either. Constant epochs is the
  better protocol at small N. Runs in `runs/2026_11_25_grouped_split`, `runs/2026_11_26_ntrain_scan`; RESULTS 2026-11-26. New option `train.eval_every`.
- **2026-11-26 late evening: Marco reviewed slice 005** (slice file, "Review by Marco"): choices and conclusions accepted; **repulsion not closed** (only tested on
  spectra like the training spectra; away from the data untested). Paper draft **stale** (not referred to; new paper later); the notes `docs/notes/repulsive_ensembles.tex`
  are the running document. New runs default to the split by planet and **52 bins** (`bin_00` bug fixed for new runs; old runs pinned to 51 bins / random split).
  **Slice 005 closed** (2026-11-26, Marco's OK); repulsion away from the data continues in slice 006 (hold-out test, planned). From now on experiments use a
  **constant learning rate** (comparability; not yet implemented). Next: Marco decides in the next session (HANDOFF).
- **2026-11-26, slice 006 started** on branch `slice-006-hold-out` (Marco: A, B and probably C on this branch; D, noise, becomes a new slice).
  **A:** `train.lr_schedule = "constant"` implemented; the scan `runs/2026_11_26_constant_lr` (lr 3e-5 … 1e-3, seed 0, split by planet, 52 bins) found **no usable
  constant lr**: without a final decay the member val NLL stays at −22.8 at best vs −27.3 with the cosine schedule, members 10–20 % too wide (RESULTS 2026-11-26).
  Marco agreed to one fixed schedule with a final decay: **`lr_schedule = "constant_decay"`** (warmup 3, constant, linear decay over the last 25 % of the epochs) is the
  default for new configs (`source_jax.run`, `TRAIN_DEFAULTS`); earlier configs pin their schedule, old checkpoints still resume. Second scan running:
  `runs/2026_11_26_lr_decay` (lr 1e-4, 3e-4; plus the cosine schedule with 52 bins as a bins check). Next: choose the lr, seeds 1 and 2 (new β = 0 reference),
  then B (N_train control arm with the fixed schedule), then C (hold-out test).
- **2026-11-26 evening (slice 006):** second scan done: constant_decay at 1e-4 / 3e-4 reaches the cosine member NLL but not its RMSE (T 38 %, CO2 62 % worse);
  the 52nd bin improves the NLL by 0.35 (RESULTS 2026-11-26). Marco approved a **12 h queue** (no questions for 12 h; slice notebook with plots):
  `runs/2026_11_26_hold_out/queue12h.sh` (started 18:32): stage 0 constant_decay at 1e-3 / 6e-4 with an automatic schedule rule (else cosine), then the
  **hold-out test** (regions `hot` T > 2000 K and `band` 1000–1200 K; β = 0, loglik 3e4, μ 1e3; 3 seeds), the new full-data β = 0 reference, and B (N_train) if the
  decay schedule wins. New: `data.holdout` (removes a label region from train/val/test, predicts it as `ood_val` / `ood_test`), `source_jax/eval/holdout.py`,
  notebook `notebooks/slice_006_repulsion_hold_out.py`. Roadmap to WASP-39b and the Butter et al. tests written down in IDEAS ("Towards WASP-39b").
- **2026-11-27 (slice 006, overnight queue done; 25 runs, no crash):** stage 0 kept **cosine with restarts** (one final decay trades NLL against RMSE); new β = 0
  reference with 52 bins (3 seeds, val NLL −27.56). **Hold-out test (3 seeds):** off the training data the ensemble's error bars grow 2–3.5× (T > 2000 K) or 1.8× (gap
  1000–1200 K, T) while the errors grow 7–12×; coverage of ±1σ drops to 0.25–0.48 (hot) and 0.10 (T in the gap, where WASP-39b is); in the gap all networks share a
  bias (T ≈ 10 K too high). **Repulsion (loglik 3e4, μ 1e3) has no effect off the data**; loglik 1e5 widens T but breaks a member (exploratory). An abundance cut (CO2) is
  milder (error bars 1.3–2.1× too small). The T RMSE of ≈ 50 K quoted so far is set by the 2 % of spectra above 3000 K (≈ 2 K below 2000 K). RESULTS 2026-11-26/27,
  notes section "Away from the training data", notebook `notebooks/slice_006_repulsion_hold_out.py`. Slice outcome drafted; open until Marco's OK.
- **2026-12-07 (slice 008, all runs done, write-up done; closed 2026-12-08 with Marco's OK):** repulsion in μ space at *unlabeled* held-out spectra (the inputs we want to
  predict), fixed bandwidth, rules fixed beforehand, 31 runs. **Hot, one kernel per target, β = 5e1 (3 seeds) passes every rule:** w off the data 0.91–1.42 on five
  targets (β = 0: 1.55–1.91), CO 1.90 (2.92), mean |log w| 0.26 vs 0.66, validation unchanged. One kernel over all targets pushes only T and random abundances.
  **Band (gap with WASP-39b), β = 3e3 (3 seeds): passes at the edge** (+0.215 nats, T w 0.52, seeds 0.34–0.75). **The place matters:** the same pushes at the training
  batch do nothing. Bootstrap and random priors: closed. Caveat: β tuned on the judged region; next proposed: a third, untuned region, then WASP-39b.
  RESULTS 2026-12-07, notes section "Repulsion where we predict", report `docs/notes/slice_008_results.pdf`, notebook `notebooks/slice_008_repulsion_unlabeled.py`.
  Queues now have a stall watchdog (GPU resets, RUNBOOK).
- From now on: new code in JAX, one marimo notebook per slice, no commits, pushes or slice closures without approval.
- **2026-12-08 (slice 007 closed):** Stage 0a of the binning-independent plan (exact linear toy) is **not passed** (2026-12-07): one Deep Sets
  network matches the exact posterior on random layouts like the training ones (widths +3 %, coverage right), but is 12–13 % too wide on the two fixed
  Fig. 1 layouts; 3× longer training halves the errors (D1), 2× wider helps little (D2); no extrapolation to finer bins. Re-analysis (RESULTS 2026-12-08):
  the error is largest where the exact posterior is narrowest. Explainer notebook `notebooks/slice_007_stage0a_explained.py` (data, model, training,
  "good or bad"). **Slice 007 closed** (Marco's OK; the plan review moves to 009 / Stage 1). Next: **slice 009** (planned): why it learns slowly, then a revised Stage 0a, then Stage 0b.
- **2026-12-08 (slice 009, step 0):** the Stage 0a model trained 1M steps (128 M spectra, 3.8 h GPU) on bins up to R = 300 is **close to exact inside its
  training range** (A: KL 0.009, widths +1.5 %, coverage nominal; finer bins R 150–300: +4 % instead of D1's +41 %; within 1.5 % up to 300 bins) and degrades
  gradually up to ≈ 1200 bins, then breaks (no generalization in the number of bins). The 0a pass rule is formally missed by one criterion on the
  now diagnostic-only fixed layout B fine (σ_r +6.1 %, limit 5 %). Rare loss spikes in single members (contained by clipping, no trace in the tests) are
  not yet understood. RESULTS 2026-12-08 (slice 009), notebook `notebooks/slice_009_stage0a_long.py`. Next: steps 1–2 (oracle bin average, batch 512).
- **2026-12-08 (slice 009, lr test, restarts, steps 1–2):** at the 2b settings (R ≤ 100, 90k steps) the peak learning rate is not the brake (1e-3 to
  3e-3 equal, base now 2e-3 + clipping) and warm restarts end worse (plain cosine kept, Marco). **The number of training spectra is the main brake:**
  batch 512 (gradient accumulation) gives A 0.0118 at 90k (base 0.025), like D1 at 270k steps; but a spectrum costs the same either way (host +
  GPU), so it is not cheaper per hour. The exact bin average as an extra input (oracle) is part of the brake (A 0.015). Next (Marco to decide):
  cheaper spectra, physics-like token features. RESULTS 2026-12-08 (slice 009, steps 1–2), notebook `notebooks/slice_009_stage0a_followup.py`.
- **2026-12-09 (slice 009, step 3' phase 1):** a pool of layouts kept on the GPU with fresh θ and noise drawn there (`train.pool_size`) is
  **equivalent** to fresh layouts (A 0.0125 / 0.0131 vs 0.0118) and ≈ 5.5× faster for one run alone (with four runs the GPU is the limit: 50 vs 70 min).
  Precision token features w = (σ_ref/σ)², w·ỹ (`model.precision_feats`) give a **small gain** (A 0.0111 / 0.0113; finer bins 0.25–0.33 vs 0.54–0.59).
  **Phase 2 (pool 4M + features, 1M steps of 512, two seeds, 4.5 h): Stage 0a at R ≤ 100 passes** every 007 criterion in both seeds
  (A KL 0.0031 / 0.0032, B fine σ_r +2 %); not levelled off; rare loss spikes contained by clipping. RESULTS 2026-12-09 (two entries).
- **2026-12-09 (slice 009 closed, Marco's OK):** Stage 0a learned slowly mainly for lack of spectra seen; with a layout pool on the GPU and precision
  token features it passes at R ≤ 100 (two seeds). Not done there (IDEAS, binning section): the final R range, a revised 0a protocol, the loss
  spikes; then Stage 0b. Next (Marco): slice 010, an evaluation notebook built step by step with Marco's feedback (no new runs).
- **2026-12-09 (slice 010 closed, Marco's OK):** notebook `notebooks/slice_010_stage0a_eval.py` (ten rounds of feedback) on model L s0: inside the
  training range as accurate and sharp as the exact posterior (RMSE, 68 % area within 1–3 %) and calibrated at every level; beyond it the bin width
  breaks it (68 % coverage hides it, the full calibration curve shows it); the members' disagreement D flags it (89 % at 500 bins, ≥ 97 % from 800,
  1–3 % inside). Stage 0a was trained in TF32. Open (IDEAS): D as the out-of-range check; TF32 fix. RESULTS 2026-12-09 (slice 010).
- **2026-12-14 (slice 012 closed, Marco's OK):** the binning-independent model is now a **Set Transformer on per-spectrum normalized inputs**
  ((y/c − 1)/s, ln c, ln s), 200k + 50k: R̄ ariel −4.4 %, A −1.3 %, F −1.1 %, merged −5.1 % vs 011, every parameter better, sane far outside
  the training range; within 0.6 % of an Ariel-only specialist. The gain is attention (same-size Deep Sets −3 % vs −5 %). **Near a floor**:
  more steps, ensemble members and a 4.6× bigger Set Transformer each ≤ 1 %. On a fixed binning a plain MLP matches it if the inputs are
  normalized the same way (the gain there is the normalization). The planned 2 % bar on set A was not reached (best −1.4 %) and was lowered
  by Marco. Next: slice 013 (MCMC floor; also whether σ carries information). RESULTS 2026-12-12 to 2026-12-14.
- **2026-12-14 (slice 013 started, Marco):** 013 is now a pure evaluation slice of the binning-independent models (overview notebook for the
  supervisor); the MCMC floor plan is renumbered 014 (earlier mentions of "slice 013" for the MCMC floor mean 014).
- **2026-12-14 (slice 013 closed, Marco's OK):** overview notebook `notebooks/slice_013_binning_eval.py` (Part A toy check, Part B realistic
  generator, table of all 77 runs of 007–012). New: the same Set Transformer at 100k is within 0.1–0.9 % of the final 250k on the test sets;
  whether more time at low lr or a warm restart helps → slice 014 step 7. Next: slice 014 (MCMC floor, σ information, lr schedule).
- **2026-12-14 (slice 014 started, Marco):** 014 = learning rate and training (first: warm restarts of the 100k Set Transformer); the MCMC
  floor plan is renumbered 015 (incl. σ information; its lr step 7 moved to 014).
- **2026-12-15 (slice 014 closed, Marco's OK):** the Set Transformer is converged (warm restarts, long constant low lr, smaller batches: no
  gain). Integrated gradients: the model reads T (and CO via μ) from the noise level, because the generator's σ ∝ δ_H · m. WASP-39b first
  look (assumed σ and edges): abundances stable, T 1200–1800 K with the assumed σ. **Next: slice 015 = noise independent of the planet**;
  the MCMC floor becomes a to-do, not a slice (`docs/plans/mcmc_floor_draft.md`; mentions of "slice 015" before 2026-12-15 mean it).
- **2026-12-16 (slice 015 closed, Marco's OK):** generator noise independent of the planet (`noise = "independent"` / `"broad"`); the
  retrained Set Transformer no longer reads θ from σ (σ × k passes) and is as accurate on the new noise as the old model on the old one.
  WASP-39b with its published σ is out of range for every model: its PRISM σ is flat / falling from 1.5 to 5 µm, unlike the ABC-based
  training shapes. Robust: H2O −5.3…−5.4; T, CH4, CO depend on the σ shape. Next slice: open (Marco).
- **2026-12-16 (slice 016 closed, Marco's OK):** overview notebook of slices 001–015, `notebooks/slice_016_overview.py` (reads tracked tables in `docs/overview/data/`).
  Next: PLATON as the new simulator (slice 017), then JWST-like noise in the training, then WASP-39b.

## Active / next slices
| Slice | Status |
|---|---|
| [001 refactor v2](slices/001-refactor-v2.md) | done |
| [002 repulsive ensembles (JAX)](slices/002-repulsive-ensembles.md) | in progress: Phase A done; Phase B β × space scan done, superseded by slice 005 (dropout) |
| [003 rerun QRNN comparison](slices/003-rerun-qrnn-comparison.md) | parked (Marco, 2026-11-26) |
| [004 paper writeup](slices/004-paper-writeup.md) | on hold: draft stale (dropout ensembles); new paper later |
| [005 no-dropout ensembles + repulsion](slices/005-no-dropout-repulsion.md) | **done** 2026-11-26. History: step 1 done (σ calibrated per member, RMSE much better); loglik (to 1e5, incl. 3e4) and μ scan (seed 0) done 2026-11-25: no run passes; head (3 seeds) slightly better; lr schedule tests done: no change of the picture; N_train scan done 2026-11-26 (results above); notebook, notes, slides done; all steps done, committed 2026-11-26; **done** 2026-11-26 (Marco's OK); repulsion away from the data → 006 |
| [006 repulsion hold-out test](slices/006-repulsion-hold-out.md) | **done** 2026-12-07 (reviewed by Marco): A: schedule stays cosine (default for new configs again); B not needed; C: off the data a typical error bar is ≈ 2× too small (hot, every target) and ≈ 4× for T (band); repulsion on the training batch does not help (→ slice 008) |
| [007 binning-independent plan](slices/007-binning-independent-plan.md) | **done** 2026-12-08 (Marco's OK): plan + summary, WASP-39b rebinning diagnostic, Stage 0a **not passed** (2026-12-07; diagnostics D1/D2), explainer notebook, Outcome; plan review moved to 009 |
| [008 repulsion at unlabeled points](slices/008-repulsion-unlabeled.md) | **done** 2026-12-08 (Marco's OK). Runs and write-up 2026-12-07, waiting for Marco's OK to close** (main checkout): hot per-target β 5e1 and band β 3e3 help (3 seeds); the place matters (A0 controls); B closed |
| [009 Stage 0a follow-up](slices/009-stage0a-followup.md) | **done** 2026-12-09 (Marco's OK): number of spectra seen = main brake; layout pool + precision features → Stage 0a at R ≤ 100 passes (two seeds); R range, revised protocol, loss spikes → IDEAS |
| [010 Stage 0a evaluation notebook](slices/010-stage0a-eval.md) | **done** 2026-12-09 (Marco's OK): notebook on model L s0 (ten feedback rounds); as good as exact inside the range, calibrated; member disagreement D flags the out-of-range failure; D as a check and the TF32 fix → IDEAS |
| [011 realistic generator](slices/011-realistic-generator.md) | **done** 2026-12-11 (Marco's OK): ballpark JAX generator (bands-v1); Deep Sets model L on it (250k steps): binning independent (merged Ariel bins fine), but miscalibrated (flat-topped log X posteriors), G − SP 0.68 nats on the Ariel bins; next: improve the model (slice 012) |
| [012 model improvements](slices/012-model-improvements.md) | **done** 2026-12-14 (Marco's OK; A bar lowered post hoc, model accepted): final model Set Transformer on normalized inputs, 200k + 50k (R̄ ariel −4.4 %, A −1.3 %, F −1.1 %, merged −5.1 % vs 011); attention, not parameters; near a floor (steps, members, 4.6× capacity ≤ 1 %); flat MLP on normalized Ariel bins ≈ Set Transformer (gain = normalization); σ question → 013 |
| [013 binning-independent evaluation](slices/013-binning-eval.md) | **done** 2026-12-14 (Marco's OK): evaluation only (no training); one notebook with the overview for Marco's supervisor (Part A toy check, Part B realistic: data, models, normalization, training, results, calibration; all-runs table; no WASP-39b); figures also as PNG / PDF |
| [014 lr and training](slices/014-lr-training.md) | **done** 2026-12-15 (Marco's OK): no training change helps (restarts, constant low lr, smaller batches); IG; the model reads T from the noise level; WASP-39b first look |
| [015 noise](slices/015-noise.md) | **done** 2026-12-16 (Marco's OK): noise independent of the planet (`independent`, `broad`); retrained model passes σ × k; WASP-39b out of range because of its σ shape (flat red PRISM σ); H2O robust, T / CH4 / CO not |
| [016 overview](slices/016-overview.md) | **done** 2026-12-16 (Marco's OK): overview notebook of the project so far; PPT postponed |
| [017 PLATON 7](slices/017-platon.md) | **done** 2026-12-21 (Marco's OK): agrees with ABC (0.41 σ; CH4 near 0.95 µm weaker), 0.17 ms per spectrum batched, generator with all settings in the config, pilot of 10,000 spectra; no training. Gaurav's PLATON data reproduced bit for bit, but his 52 bins are not the Ariel bins. Nine gases prepared; next: slice 018 (nine-gas pilot) |
| [018 nine-gas database](slices/018-nine-gas-data.md) | **in progress** since 2026-12-21: noise-free PLATON spectra, 0.2–29 µm, one fine spectrum per planet, bins and noise drawn during training, fixed test sets for retrievals. 2026-12-22: settings final (1e-9 bar, 143 layers, puffy planets kept, depth > 1 cut), pilot regenerated; retrieval timing done (9–14 min per planet with dynesty, 250 live points; seeds agree); next: large set (after a leaner `generate.load`) |
| [019 nine-gas training](slices/019-nine-gas-training.md) | **in progress** since 2026-12-23: plan decided (T + nine gases, Gaussian head first, noise half plain rule / half curve + scatter); design notebook `notebooks/slice_019_design.py`; step 1 done (trainer `source_jax/platon_sim/train.py`, tests P1–P6, CPU); no training yet |
| [020 nine-gas precision](slices/020-nine-gas-precision.md) | **planned** (draft 2026-12-24, Marco reviews): close the gap to the retrieval for well-measured parameters, S/N 10–1000 |
| MCMC floor | **to-do, not a fixed slice** (Marco, 2026-12-15): draft `docs/plans/mcmc_floor_draft.md` (was slice 015) |

## Known issues / caveats
- **The train / val / test split is by spectrum, not by planet** (found 2026-11-25): 99.5 % of the test spectra have their T value in train. Tested 2026-11-26 (3 seeds):
  no measurable effect at full N_train; the N_train scan uses the grouped split (`[data] split = "grouped"`). Since 2026-11-26 the split by planet is the default for new runs. Also: `bin_00` was dropped by accident (51 instead of 52 bins; fixed for new runs 2026-11-26, old models keep 51), 599 T values occur only once. See IDEAS, "Data and split", and RESULTS.
- **QGRU bug (fixed 2026-11-11):** before the fix, the QGRU quantum weights were never trained or saved.
  All QNN_05 / QNN_07 results are therefore "random fixed quantum features", and their
  checkpoints give different predictions on every load.
- Optuna studies before 2026-11-11 selected trials by **test** loss (fixed: validation loss now).
- `get_best_model_from_trials` picks the LARGEST model in the best-q quantile (code always did this;
  old printout said "lowest"). Marco: from playing around; not rerun now, next time select by validation loss.
- (Old runs) Training is not converged with the inherited cosine-restart schedule (last cycle still gains 0.7–1.05 in val NLL, seed spread 0.04); see IDEAS
  (2026-11-25). The β comparisons share the schedule, so they stay valid for it. Tested 2026-11-25: 198 epochs gain 0.62–0.73 but over-fit (member pulls 1.04–1.11); spread and stat. pull hardly change (RESULTS).
- The PC loses power (Kernel-Power 41, no bugcheck) after ≥ 30 min of full RTX 4090 load (3× on 2026-11-11);
  suspected PSU / power connector. Runs resume from checkpoints; check Windows events after an interruption.
- Ensembles trained **with dropout** are over-conservative: 1-sigma coverage is 93-99.7% vs 68.3% ideal. Cause: dropout (RESULTS 2026-11-24).
  The paper draft uses them and is therefore stale (Marco, 2026-11-26).
- It is unclear which ensemble produced the paper figures (2025_08_27/ensemble_2 vs 2025_09_10/ensemble_2/3); Marco does not remember.
- CNN padding is `3*dilation` regardless of kernel size (only "same"-like for k=7). Kept for checkpoint compatibility.
- The `*_NoQ` ablations differ from their quantum counterparts in more than the quantum part
  (no tanh*pi input mapping; QNN_07_NoQ has no q-noise). See `source/models/quantum.py` docstring.

## Branches
- `main` (= `origin/main`): up to slice 005 (`7f89d1a`); fast-forwarded from `v2-refactor-repulsive` and pushed 2026-11-26.
- `v2-refactor-repulsive`: equal to `main` (no upstream); done, no new work on it.
- `slice-006-hold-out`: slice 006 (A schedule, B N_train control arm, C hold-out test). Created 2026-11-26 from `main`; committed 2026-12-02 (`db1deae`, incl. the SBI-ideas files); not merged, not pushed; slice open.
- `slice-007-binning-plan`: slice 007 (plan for a binning-independent model). Created 2026-12-02 from `db1deae`; `bc221ce` + plan rewrite (2026-12-02); network figure `4d07ecc`, `fc85690` (2026-12-03, in the worktree `../Exoplanets_Marco_007`); plan revision after Marco's four points (2026-12-03); not pushed. Summary `9c8c88b`, worktree rules `914283a` (2026-12-02 evening).
- `slice-008-repulsion-unlabeled`: slice 008, main checkout. Created 2026-12-02 from `6105e2b`; `37f067e` (code, runs), `8c5a681`, `01c2d23` (slides); rebased onto the tip of 007 (`1db9efb`) on 2026-12-03 (its copy of the worktree rules, `dfa8f09`, dropped as already in 007 as `914283a`); not pushed.

## 2026-12-24: nine-gas network (slice 019)
- First binning-independent networks for T and nine gases on the PLATON database (one Gaussian, one member). On Ariel and PRISM the median planet meets the targets against the PLATON retrievals for all parameters; T on SOSS + G395H + LRS does not.
- Weak: T on planets with a visible atmosphere, error bars ≈ 1.4 × too wide where the retrieval detects, too many confident misses, overconfident on MIRI and single NIRSpec gratings. Development data only; the final test sets are still sealed. Numbers: RESULTS.
