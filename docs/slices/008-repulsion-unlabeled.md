# 008: Repulsion at unlabeled points off the data (and diversity controls)
Status: done (2026-12-08, Marco's OK) | Created: 2026-12-02 | Depends on: 006 (hold-out code and β = 0 references) | Branch: `slice-008-repulsion-unlabeled` (from `slice-007-binning-plan` at `6105e2b`, which contains all of slice 006 incl. `f2fb135` and this plan)

## Goal
Slice 006 found that repulsion does not widen the error bars off the training data. Re-analysis (RESULTS 2026-12-02) showed that at the β used it barely acts at all
(σ_stat on validation ×0.99–1.04). The possible reasons:
1. the repulsion acts only on training spectra, where the labels pin the networks down;
2. β had to stay so small that validation was not hurt;
3. the kernel sees the whole batch as one vector with an adaptive bandwidth, so it never asks for disagreement on a single spectrum.

This slice tests these reasons directly, in the hold-out setup of slice 006.
- **A:** repulsion at *unlabeled* held-out spectra (inputs only), with a kernel per spectrum and a fixed bandwidth.
- **A0:** the same repulsion at the training batch, as the control.
- **B:** two diversity methods without repulsion (bootstrap, random prior networks), which test whether the networks extrapolate alike because they are trained alike.

**Marco, 2026-12-02: β may slightly hurt validation** (rules V below; slice 005/006 allowed ≤ 0.04–0.1 in member val NLL).

## Scope
- In: code (unlabeled repulsion points, per-spectrum kernel, fixed bandwidth, bootstrap, random prior; tests), runs in the regions `hot` and `band` of slice 006,
  evaluation per spectrum (typical factor w, see below), notebook, RESULTS, notes section.
- Out: other regions (co2 cut, two-label cuts), noise (separate slice), WASP-39b itself (A would later repel at the observation; not here), the loglik space
  (it needs labels, so it cannot run at unlabeled points).

## Design
**Repulsion points (A).** The `ood_val` inputs of the region: held-out rows of the train + val parts, *spectra only*. Each step draws an unlabeled batch of the same size
(32) from them, with its own RNG stream, so that the β = 0 path stays bitwise unchanged. This is legitimate: for WASP-39b the spectrum is known and only the labels are not.
**All rules below are judged on `ood_test`** (held-out rows of the test part: 2,175 spectra in hot, 2,638 in band). Those are other planets than the repulsion points,
because the split is by planet.

**Kernel.** μ space (standardized units), per spectrum, with a fixed bandwidth h:
R = (β / N_train) Σ_x Σ_i logsumexp_j(−|μ_i(x) − sg μ_j(x)|² / h), summed over the spectra x of the batch (like the NLL), with μ_i(x) ∈ R⁶.
The bandwidth sets the spread the force aims for: the push fades once |μ_i − μ_j|² ≫ h. So h is chosen as a multiple of the β = 0 spread on *validation* spectra:
h₀ = median over val spectra of the mean pairwise |μ_i − μ_j|² (β = 0, slice 006 runs). Grid: h ∈ {h₀, 10 h₀, 100 h₀}, i.e. a target spread about 1×, 3× or 10× the
validation spread; the errors grow 7–12× off the data.

**β values** (set in stage 1, before any judged run): in a short run (5 epochs, seed 0, hot), measure the gradient norm of the repulsion term against that of the NLL;
β₁, β₂, β₃ give a ratio of about 1 %, 10 % and 100 % at the start of training. This is scale-free, so we don't guess β across kernel changes.

**A0 (control).** The same kernel, h and β, but at the training batch. If A helps and A0 does not, the *place* of the repulsion is what matters.

**B (diversity without repulsion, β = 0).**
- B1 *bootstrap:* each member weights each training spectrum by a fixed Poisson(1) count, drawn once per seed.
- B2 *random prior* (Osband et al. 2018, to be added to `references/`): μ_i(x) = g_i(x) + s · p_i(x), where p_i is a frozen, randomly initialised copy of the network
  (μ output only, no gradient), s ∈ {1, 3} (standardized units).

If B raises σ_stat off the data, "the networks extrapolate alike" is confirmed as the cause.

**References (no new runs needed):** slice 006 `{hot,band}_b0_seed{0,1,2}`, and `_mu1e3_` (old kernel). Before using them, a test must show that the new code with
defaults reproduces the β = 0 path bitwise.

## Measures
- **Typical factor w** per target = median over spectra of |pull| / 0.6745, where pull = (μ − truth) / σ_tot and the ensemble is combined by moment matching.
  w = 1 means honest error bars; w = 2 means error bars half the right size. β = 0 on held-out spectra (slice 006): hot 1.8–3.2 for all targets; band 3.8 for T,
  0.53–0.68 for the abundances.
- **Hard targets** (fixed now, from slice 006 β = 0 on `ood_val`, w ≥ 1.3): hot = all six targets; band = T.
- Also reported: σ_stat (median) on `ood_test`, mean pull (shared bias), 68 % coverage, RMSE, the curves along T of the slice 006 notebook, member val NLL.

## Rules (fixed 2026-12-02, before any run)
**V, validation may be slightly hurt** (normal val of the region; mean of the seeds present; against β = 0 of the same region):
- V1 member val NLL at most 0.3 above the β = 0 mean (β = 0 seed range 0.07–0.12; loglik 3e4 cost 0.1–0.15);
- V2 ensemble-mean val RMSE ≤ 1.15 × β = 0 on every target;
- V3 no broken member: every member's val RMSE ≤ 2 × the median β = 0 member, per target.

The val pull width is reported but not judged: the error bars are already too wide there, so repulsion makes them wider still.

**P, helps off the data** (`ood_test`, 3 seeds, against β = 0 of the same region):
- P1 *spread:* median σ_stat larger than β = 0 by more than the β = 0 seed range, on more than half of the hard targets (band: T);
- P2 *honesty:* |log w| ≤ 0.7 × |log w(β = 0)| on more than half of the hard targets (e.g. hot T: w 1.8 → ≤ 1.5; band T: 3.8 → ≤ 2.5). Over-correcting to w < 1 counts the same way;
- P3 *accuracy:* RMSE on `ood_test` ≤ 1.2 × β = 0 on every hard target;
- P4 V1–V3 hold.

A setting **helps** if P1–P4 hold. **"The place matters"** if A helps and A0 (same β, h) does not, or A's reduction of |log w| is at least twice A0's on the hard targets.

**Choice at seed 0 (stage 2, before seeds 1, 2):** per arm, the setting with the smallest mean |log w| over the hard targets among those passing V1–V3 and P3 at seed 0.
If no A setting passes V, the result is "A cannot be tuned within the tolerance", and that is reported.

## Plan
- [x] **Stage 0: code** (JAX, tests on CPU). Done 2026-12-02, see log.
  - `train.repulsion_points ∈ {"batch", "unlabeled"}` (unlabeled = `ood_val` inputs of the hold-out region);
  - `train.repulsion_kernel ∈ {"batch", "per_spectrum"}`;
  - `train.bandwidth ∈ {"median", <float>}`;
  - `train.bootstrap` (Poisson weights per member);
  - `model.prior_scale` (frozen random prior network);
  - w and hard targets in `source_jax/eval/holdout.py`, and an evaluation script with V and P.
  - Tests: defaults reproduce the β = 0 path bitwise; kernel gradient against finite differences; unlabeled batches come only from `ood_val` inputs; bootstrap weights
    have mean ≈ 1 and are fixed per seed; the prior gets no gradient; old checkpoints / configs still load.
- [x] **Stage 1: calibration, no judged runs.** Done 2026-12-02 (no training; deviation in the log). h₀ from the slice 006 β = 0 predictions (val, standardized); β₁…β₃ from the gradient-ratio runs (5 epochs, hot,
  seed 0). Write h₀ and the β values into this file before stage 2.
- [x] **Stage 2a: hot, seed 0** (done 2026-12-03, revised in the log; per-target kernel added 2026-12-03, night2 2026-12-07) (≈ 10 runs, ≈ 35 min each with the extra batch, ≈ 6 h):
  - A at β₁, β₂, β₃ (h = 10 h₀);
  - A at the best β with h₀ and 100 h₀;
  - A0 at β₂ and β₃ (10 h₀);
  - B1; B2 with s = 1 and s = 3.
- [x] **Stage 2b: band, seed 0** (done 2026-12-03 and 2026-12-07) (≈ 4 runs): the chosen A setting, A0 at the same setting, the better B, and A at the neighbouring β.
- [x] **Stage 3: seeds 1, 2** (done 2026-12-07 for hot A 3e4 / h₀, hot Apt 5e1, band A 3e3; A0, B: no setting passed V at seed 0) for the chosen A, A0 and B settings in both regions (≈ 12 runs, ≈ 7 h). Judge P with 3 seeds.
- [ ] **Stage 4 (optional, reported only; not run):** fewer training spectra (N_train = 10k) in hot, with β = 0 and the chosen A. Here the networks are less pinned down.
- [x] Notebook `notebooks/slice_008_repulsion_unlabeled.py` (sections 1–12, 2026-12-07):
  - w along T for all targets and arms, in the style of slice 006 sections 3–3d;
  - σ_stat against the actual error per spectrum;
  - the V numbers.
- [x] RESULTS entries, notes section (after "Away from the training data"), STATE, HANDOFF (2026-12-07).

Runs in `runs/2026_12_XX_repulsion_unlabeled/` (config, queue with retries, Readme, `checks/evaluate.py`). GPU shared: the queue runs one job at a time.

## Definition of done
- Answer with numbers (3 seeds): does repulsion at unlabeled held-out spectra make the error bars there more honest (P), at an acceptable price on validation (V)?
  Does the place matter (A vs A0)? Do bootstrap or random priors do the same without repulsion (B)?
- marimo notebook `notebooks/slice_008_repulsion_unlabeled.py` (`marimo check` clean); RESULTS, STATE, HANDOFF; notes updated.

## Log
- 2026-12-02: created after the slice 006 re-analysis (Marco: write up slice 008; β may slightly hurt validation). Status planned; waiting for Marco's OK on the plan,
  the rules and the branch.

- 2026-12-02 (session 2): Marco: create the branch, start with the code, ask before training, ≤ 1–2 h of training this session (longer runs at night).
  Branch `slice-008-repulsion-unlabeled` from `slice-007-binning-plan` (`6105e2b`): `slice-006-hold-out` lacks `f2fb135` (this plan, the per-spectrum analysis);
  007 adds only planning documents, so merging 006 → 007 → 008 stays linear.
  **Stage 0 (code), done:**
  - `source_jax/repulsion.py`: `per_spectrum_repulsion(mus, h)` (kernel per spectrum in μ space; fixed h or per-spectrum median; **mean** over the spectra of the
    batch, like the batch-mean NLL; the plan said "summed": only a factor B = 32 in β, which is calibrated anyway).
  - `source_jax/train.py`: `TrainConfig.repulsion_kernel` (batch | per_spectrum), `repulsion_points` (batch | unlabeled), `bandwidth` ("median" | float), `bootstrap`.
    With a slice 008 repulsion option the features come from a separate **inference-mode** forward pass (BatchNorm running statistics, not updated by these spectra),
    on the unlabeled batch (A) or on the same training batch (A0), so A and A0 differ only in the place. Unlabeled batches: one index per training spectrum per epoch,
    from `fold_in(seed, 8008, epoch)` (own stream; resume-safe). Bootstrap: Poisson(1) weights [M, N_train] from `fold_in(seed, 9009)`, NLL_i = (1/B) Σ_b w_ib l_ib;
    BatchNorm still sees the whole batch. `gradient_norms` for the calibration. `_ckpt_cfg` leaves the new keys out at their defaults (old checkpoints resume).
  - `source_jax/models/cnn.py`: `CNNConfig.prior_scale`, `PriorNet` (net + frozen prior, prior always in inference mode, standardized per target on the first 4096
    training spectra, under stop-gradient), `make_model`, `trainable_filter` (prior excluded from the optimizer, so weight decay does not touch it).
    The net of a PriorNet has the same init as without prior.
  - `source_jax/eval/holdout.py`: `typical_factor` (w; also in `ensemble_stats` as `w`), `HARD_TARGETS`, `validation_rules` (V1–V3), `help_rules` (P1–P4).
  - Tests: `tests_jax/test_slice008.py` (19) + 2 in `test_eval_holdout.py`; all 79 JAX tests pass on CPU. **Bitwise check against the code before this session**
    (tiny ensemble, CPU, β = 0, μ 1e2 and loglik 1e2 with the batch kernel, 4 epochs; script `/tmp/s008/ref.py`, not kept): all 138 arrays equal. A test keeps that the
    slice 008 options are inert at β = 0 (same training bitwise), and the slice 006 `hot_b0_seed0` ensemble still loads.
  - CPU smoke test of `source_jax.run` for A, A0, B1, B2 (tiny model, 256 spectra, 2 epochs): all outputs written.
  **Stage 1 (no training), done:** `runs/2026_12_02_repulsion_unlabeled/checks/reference.py` → `out/checks/reference.json`;
  `checks/calibrate_beta.py` → `out/checks/calibration_{hot,band}.json`.
  - **h₀** (median over val spectra of the mean pairwise |μ_i − μ_j|², standardized, 6 targets; slice 006 β = 0, 3 seeds): **hot 6.94e-4** (seeds 6.9–7.0e-4),
    **band 9.88e-4** (9.6–10.2e-4). I.e. members differ by ≈ 0.01 label standard deviations per target on validation spectra.
  - β = 0 reference on `ood_test` (mean of 3 seeds): hot w = 1.72, 1.85, 1.55, 1.91, 2.92, 1.90 (mean |log w| 0.659); band w(T) = 3.82. Validation w reproduces RESULTS 2026-12-02.
  - **Deviation from the plan (β calibration):** the plan said "gradient ratio at the start of training (5 epochs)". With a fixed bandwidth the force is
    ∝ exp(−d²/h): at init the members are far apart and the repulsion gradient is **exactly 0** for h ≤ 10 h₀ (1e-5 at 100 h₀), so that calibration gives β = ∞.
    Measured instead on the **trained slice 006 β = 0 ensemble** (seed 0; the spread at which the force acts), 20 batches, no training:
    q = |∇R| / (N_train |∇NLL|) (global norm per member, before clipping; median), β = target / q.

    | hot, β for 1 / 10 / 100 % | h₀ | 10 h₀ | 100 h₀ |
    |---|---|---|---|
    | A (unlabeled) | 2.5e4 / 2.5e5 / 2.5e6 | 2.9e4 / 2.9e5 / 2.9e6 | 5.6e4 / 5.6e5 / 5.6e6 |
    | A0 (batch) | 1.0e4 / 1.0e5 / 1.0e6 | 2.4e4 / 2.4e5 / 2.4e6 | 1.1e5 / 1.1e6 / 1.1e7 |

    Band: A 1.1e4 / 2.4e4 / 1.0e5 (1 %, h₀ / 10 h₀ / 100 h₀), A0 9.4e3 / 2.3e4 / 1.1e5. |∇NLL| per member ≈ 3–4e3 (clipping to 1 is always active).
    **Chosen: β₁, β₂, β₃ = 3e4, 3e5, 3e6** (hot, A, h = 10 h₀; A0 uses the same β as the plan says). Since the force is off early in training, the ratio during
    training is below these values until the members have converged.
  - Smoke test: after 2 epochs `rep` = 0 for A and A0 (members still far apart compared with h), consistent with the above.

- 2026-12-02 14:24: Marco OK'd three hot seed-0 runs in parallel (`queue.sh today`, PARALLEL=3): A β = 3e5 and 3e6 (h = 10 h₀), B2 s = 3. With three jobs plus a foreign
  process on the GPU, A took ≈ 82 s/epoch (B2 ≈ 26 s); on CPU an A step costs 1.5× a β = 0 step, so the slowdown is contention. Marco: let all three run.
- 2026-12-02 15:24: **hot_B2_s3_seed0** done (58 min). Fails V and P3: member val NLL +15.4 over β = 0; val RMSE ×5.35 (T), ×1.4–3.4 (abundances); ood_test w =
  2.08, 0.47, 0.54, 0.63, 1.07, 0.63 (β = 0: 1.72, 1.85, 1.55, 1.91, 2.92, 1.90); σ_stat ×2.9–11; ood RMSE ×0.77–1.37. The networks cannot cancel a prior of 3 label
  standard deviations; off the data the abundances become too wide, T is not helped. Marco OK'd adding **B2 s = 0.3** to the overnight queue (stage 2a), beyond the plan's {1, 3}.

- 2026-12-02 16:12: **hot_A_b3e5_h10_seed0** (98 min) and **hot_A_b3e6_h10_seed0** (107 min) done (`checks/evaluate.py`, one seed, vs β = 0 3 seeds).
  **Repulsion at unlabeled spectra acts, and far too strongly:** on ood_test σ_stat ×1.7–60 (3e5) and ×21–77 (3e6); T σ_stat 580 / 1380 K (β = 0: 20 K; ood RMSE ≈ 370 K).
  w = 0.13, 1.36, 0.17, 0.05, 0.09, 1.36 (3e5) and 0.06–0.36 (3e6): now far too wide, 68 % coverage ≈ 1. On validation spectra the spread barely moves
  (σ_stat ×1.02–1.08, coverage unchanged), so the push stays where it was applied; it also transfers from the ood_val planets to the ood_test planets.
  Price: member val NLL +0.47 / +0.49 (V1 allows 0.3), val RMSE ×1.08–1.63 (V2 fails: CO2 ×1.63 at 3e5), ood RMSE up to ×4–7 for some abundances (P3 fails).
  Reading (not tested yet): at unlabeled points nothing pulls the members back (no labels), so the spread ratchets up during training while the kernel fades
  (rep at the last epoch 0.009 / 0.0003). The 1 % β (3e4, in stage 2a) and a smaller bandwidth are the relevant next settings.
- Gotcha: `queue.sh` was edited while it ran (adding B2 s = 0.3); bash reads scripts incrementally and ran garbled lines after the last job (harmless here: all
  three runs were complete). Never edit a running queue script; copy it or add a new stage file.

- 2026-12-02 16:22: Marco: one more run now with a weaker push, and plan the evening. Started **hot_A_b3e4_h1_seed0** (β = 3e4 ≈ 1 % gradient ratio, h = h₀: the push
  fades once members differ by more than about the validation spread). `queue.sh` stages revised: `now` (this run) and `night` (stage 2a revised: A 3e4 and 3e3 at 10 h₀;
  A0 at 3e5 / 10 h₀ and 3e4 / h₀ as controls of the A runs; B1; B2 s = 1, 0.3; the plan's A at 100 h₀ dropped). The running copy is `/tmp/s008/queue_running.sh`
  (the tracked script may be edited while it runs).

- 2026-12-02 16:59: **hot_A_b3e4_h1_seed0** done (37 min alone on the GPU). **First setting that passes V and P3:** member val NLL +0.066, val RMSE ×0.97–1.00;
  ood RMSE ×0.90–1.13. P1 passes (5 of 6), **P2 fails (1 of 6)**; mean |log w| 0.579 (β = 0: 0.659). The push lands unevenly across targets:
  σ_stat ×13 (T), ×3.5 (CO), ×7.8 (NH3), but ×1.0–1.17 for H2O, CO2, CH4. w = 0.41, 1.73, 1.44, 1.60, 0.79, 0.38: T and NH3 now too wide, CO near honest (2.92 → 0.79),
  H2O / CO2 / CH4 almost unchanged. Shared bias stays (mean pull −0.6 to −1.1 for H2O, CO2, CH4). The repulsion term grows all through training (rep 0.01 → 0.10,
  σ_stat at the repulsion points 0.10 → 0.34 standardized), with no plateau: consistent with "nothing pulls the members back at unlabeled points".
  Reading: the kernel sums |μ_i − μ_j|² over the six targets, so the members spread along the cheapest directions (T, NH3, CO) and not where the data pin them
  (H2O, CO2, CH4 have strong features). Idea (not planned): a kernel per target, so every target gets its share of the push.

- 2026-12-02 17:10: Marco OK'd swapping A 3e3 / 10 h₀ in the `night` stage for **A 1e4 / h₀** (neighbour of the 16:59 run).

- 2026-12-03 00:56: **night queue started** (Marco's OK), one lane, from the detached worktree `../Exoplanets_Marco_run008` at `0deb99f` (`data/` and `out/` symlinked
  to the main checkout), running the copy `/tmp/s008/queue_night.sh`. Same 7 jobs as the tracked `night` stage, **reordered (Marco's OK) so the most informative run first**
  in case of an interruption: A 1e4 / h₀, A0 3e4 / h₀, B2 s = 0.3, B1, A 3e4 / 10 h₀, B2 s = 1, A0 3e5 / 10 h₀ (the tracked script keeps the old order; the set is identical).
  Expected before the runs (from the P2 windows): A 1e4 / h₀ at best about 3 of 6 targets in P2 (T, CO, NH3), because H2O / CO2 / CH4 hardly moved at 3e4. A single kernel
  over all six targets cannot fix that, so the per-target kernel is the likely next step.

- 2026-12-03 04:45: **night queue done**, all 7 runs exit 0 (00:56–04:45, 25–38 min each). `checks/evaluate.py` (CPU) over all 11 hot seed-0 settings; one seed,
  so P is not judged yet. β = 0 ood_test w = 1.72, 1.85, 1.55, 1.91, 2.92, 1.90 (T, H2O, CO2, CH4, CO, NH3), mean |log w| 0.659.

  | setting | V1 dNLL | V | P1 (n) | P2 (n) | P3 | ood_test w | mean \|log w\| |
  |---|---|---|---|---|---|---|---|
  | A 3e4 / h₀ | +0.066 | ✓ | ✓ 5 | ✗ 1 | ✓ | 0.41, 1.73, 1.44, 1.60, 0.79, 0.38 | 0.579 |
  | A 1e4 / h₀ | +0.005 | ✓ | ✓ 4 | ✗ 2 | ✗ | 0.38, 1.83, 1.67, 1.32, 2.52, 1.29 | 0.590 |
  | A 3e4 / 10 h₀ | +0.356 | ✗ | ✓ 5 | ✗ 0 | ✗ | 0.30, 1.86, 1.47, 0.33, 0.29, 0.34 | 0.942 |
  | A 3e5 / 10 h₀ | +0.474 | ✗ | ✓ 6 | ✗ 2 | ✗ | 0.13, 1.36, 0.17, 0.05, 0.09, 1.36 | 1.639 |
  | A 3e6 / 10 h₀ | +0.491 | ✗ | ✓ 6 | ✗ 0 | ✗ | 0.06, 0.26, 0.32, 0.04, 0.22, 0.36 | 1.858 |
  | A0 3e4 / h₀ | +1.149 | ✗ | ✓ 5 | ✗ 0 | ✗ | 1.80, 1.63, 1.39, 1.65, 2.30, 1.70 | 0.545 |
  | A0 3e5 / 10 h₀ | +2.731 | ✗ | ✓ 5 | ✗ 2 | ✗ | 3.29, 0.76, 1.53, 1.72, 0.58, 1.59 | 0.574 |
  | B1 bootstrap | +1.336 | ✗ (V1, V2) | ✗ 2 | ✗ 0 | ✓ | 1.65, 1.84, 1.82, 2.89, 2.57, 2.18 | 0.749 |
  | B2 s = 0.3 | +4.986 | ✗ | ✓ 5 | ✓ 5 | ✓ | 1.34, 1.16, 1.09, 1.42, 2.34, 1.36 | 0.339 |
  | B2 s = 1 | +9.909 | ✗ | ✓ 6 | ✓ 4 | ✓ | 2.04, 0.67, 0.73, 0.92, 1.79, 0.95 | 0.357 |
  | B2 s = 3 | +15.376 | ✗ | ✓ 6 | ✗ 1 | ✗ | 2.08, 0.47, 0.54, 0.63, 1.07, 0.63 | 0.514 |

  **Choice rule at seed 0:** A → `hot_A_b3e4_h1` (the only A setting passing V and P3); A0, B1, B2 → none (no setting passes V).
  Readings (one seed):
  1. **The place matters** (in the sense of the rule, pending 3 seeds): A 3e4 / h₀ passes V and lowers |log w| 0.659 → 0.579; A0 at the same β, h fails V (+1.15,
     val RMSE ×1.12–1.69, three members selected at epoch 72) and its |log w| reduction comes from slightly wider bars on all targets, without passing P3.
     Repulsion at labeled points fights the NLL; at unlabeled points it does not.
  2. **A is stuck with one kernel over six targets:** the weaker 1e4 did not bring T into range (w 0.41 → 0.38) and lost CO (0.79 → 2.52); only CH4, NH3 moved into the
     P2 window. The pre-run guess (T, CO, NH3) was wrong in its details, right in the conclusion: no A setting passes P2. A longer range (10 h₀) at 3e4 overshoots
     like the strong runs (w ≈ 0.3 on four targets) and fails V. Next for A: the per-target kernel.
  3. **B1 (bootstrap) does nothing off the data** (σ_stat ×0.7–1.2) and costs +1.3 nats on val (each member sees ≈ 63 % of the distinct spectra).
  4. **B2 (random priors) has the best ood w but widens everywhere, more on validation than off the data.** Diagnostic (seed 0, medians, standardized ratios to β = 0):
     no broken members (all ten at val NLL −22.1 … −23.4 for s = 0.3; member pull width 1.12–1.17, so the members' σ is roughly right for their errors), but the
     members learn a larger σ_syst (val ×1.5–3.7 at s = 0.3, ×2.9–9.5 at s = 1): the part of the prior the network cannot cancel looks like noise to it. σ_stat on val grows
     ×2–5 (s = 0.3), on ood_test only ×1.1–1.9. So val w drops to 0.33–0.46 (β = 0: 0.54–0.78, already too wide) and the better ood w is mostly "wider error bars
     everywhere", not "wider where the data are missing". The V1 cost is real, not an artefact of V1 being strict. A (3e4 / h₀) leaves val unchanged
     (σ_syst, σ_stat, w on val within 5 %) and widens only off the data, which is the behaviour we want, but unevenly across targets.
  Next (with Marco's OK): per-target kernel for A; possibly B2 at s = 0.1 / 0.03 to see whether the val cost falls faster than the ood gain.

- 2026-12-03 14:00: Marco: 5–6 h of runs, the most useful ones. Plan (one lane, run worktree `../Exoplanets_Marco_run008` at `0deb99f`, copy `/tmp/s008/queue_day.sh`):
  stage `day` = **stage 2b (band, seed 0)** with the hot choices: A 3e4 / h₀, A0 3e4 / h₀, A 1e4 / h₀, B2 s = 0.3 (h₀ band = 9.88e-4; β reused from the hot
  calibration, N_train differs by 3 %), then **seeds 1, 2 of `hot_A_b3e4_h1`** (is the uneven push reproducible?). ≈ 3.5 h, started 14:01.
  Not run (time): B2 s = 0.1 / 0.03 (expected: little gain, B2 widens everywhere).
- 2026-12-03 15:00: **per-target kernel** (`train.repulsion_kernel = "per_target"`, `source_jax.repulsion.per_target_repulsion`):
  R = Σ_d Σ_i logsumexp_j(−(μ_id − sg μ_jd)² / h_d), one 1-D kernel per target with its own fixed bandwidth (`train.bandwidth` a float or a list of one per target),
  so the push cannot go only into the cheap targets. Tests (5 new; 84 JAX tests pass on CPU): one target = per-spectrum kernel; sum of 1-D kernels; scale-free per
  target (μ_d × c, h_d × c² → same value); gradient vs finite differences; config checks; tiny run. Smoke run of `source_jax.run` with the list bandwidth (CPU, 1 epoch) ok.
  Calibration (`checks/calibrate_per_target.py`, no training, CPU): h₀,d (hot) = 8.5e-6, 1.4e-5, 1.3e-5, 5.7e-6, 8.7e-5, 1.7e-5 (T, H2O, CO2, CH4, CO, NH3;
  sum 1.5e-4, vs h₀ = 6.9e-4 for the per-spectrum kernel: median of a sum ≠ sum of medians). Gradient ratio per unit β: q = 5.6e-6 (h₀,d), 2.6e-6 (10 h₀,d);
  per-spectrum at h₀ 4.0e-7 (so `hot_A_b3e4_h1` ran at a ratio of 1.2 %). Runs (stage `pt`, hot, seed 0, h = h₀,d): β = 5e2, 2e3, 5e3 (ratio ≈ 0.3 / 1 / 3 %).
  **Rule (fixed now, before the runs):** the per-target kernel fixes the uneven push if a setting passes V and P3 and P2 holds on ≥ 4 of 6 targets (at seed 0);
  it is an A setting for the choice rule (smallest mean |log w| among A settings passing V and P3).

- 2026-12-03 19:08: day queues done (stage `day` 14:01–17:24, stage `pt` 17:25–19:08), all 9 runs exit 0, 33–37 min each.
- 2026-12-04: `checks/evaluate.py` (CPU) over all 20 runs; `out/checks/evaluate.json`. Per-seed numbers: new `checks/per_seed.py` (same functions as evaluate.py, one run at a time).
  **Seeds of `hot_A_b3e4_h1`** (the seed-0 choice):

  | seed | V1 dNLL | P1 (n) | P2 (n) | P3 | ood_test w (T, H2O, CO2, CH4, CO, NH3) | σ_stat ratio to β = 0 |
  |---|---|---|---|---|---|---|
  | 0 | +0.066 | 5 | 1 | ✓ | 0.41, 1.73, 1.44, 1.60, 0.79, 0.38 | 13.1, 1.0, 1.1, 1.2, 3.5, 7.8 |
  | 1 | +0.191 | 4 | 2 | ✓ | 0.41, 1.75, 1.53, 0.59, 1.73, 0.75 | 14.2, 1.0, 1.1, 3.8, 2.1, 3.0 |
  | 2 | +0.048 | 3 | 2 | ✗ (T RMSE ×1.30) | 0.38, 1.83, 1.45, 1.93, 1.34, 1.38 | 15.2, 1.0, 1.0, 1.0, 2.3, 1.6 |
  | mean (rules) | +0.102 ✓ V | 4 ✓ | **3 ✗** | ✓ | 0.40, 1.77, 1.47, 1.37, 1.28, 0.84 | |

  **Judged with 3 seeds (the slice's P): `hot_A_b3e4_h1` passes V, P1, P3 and fails P2 (3 of 6, needs more than half). Mean |log w| 0.437 (β = 0: 0.659).**
  Reproducible: T is always pushed ×13–15 (w ≈ 0.4, too wide); H2O and CO2 never move. Which of CH4 / CO / NH3 gets the rest of the push changes from seed to seed
  (seed 0 NH3 and CO, seed 1 CH4, seed 2 a little CO), so the mean looks better than any single ensemble. Confirms the reading of 2026-12-03: one kernel over
  six targets puts the push into T and one or two cheap directions picked at random.

  **Per-target kernel (stage `pt`, hot, seed 0; rule of 2026-12-03 15:00: V, P3 and P2 ≥ 4 of 6): not met by any of the three.**

  | setting | V1 dNLL | V | P1 (n) | P2 (n) | P3 | ood_test w | σ_stat ratio | ood RMSE ratio |
  |---|---|---|---|---|---|---|---|---|
  | Apt 5e2 | +0.007 | ✓ | 6 | 2 | ✗ | 0.89, 0.53, 0.24, 0.55, 0.54, 0.31 | 4.5, 13, 16, 7.2, 17, 9.1 | 1.27, 2.52, 1.82, 2.45, 2.10, 0.85 |
  | Apt 2e3 | +0.281 | ✓ | 6 | 0 | ✗ | 0.52, 0.50, 0.28, 0.34, 0.45, 0.24 | 10, 24, 38, 13, 40, 11 | 1.17, 7.1, 6.9, 3.1, 8.5, 0.94 |
  | Apt 5e3 | +0.527 | ✗ | 6 | 1 | ✗ | 0.72, 0.18, 0.30, 0.41, 0.28, 0.54 | 8.2, 49, 204, 22, 27, 15 | 1.8, 4.4, 24, 5.5, 4.6, 5.0 |

  The per-target kernel does what it was built for: **every target is pushed** (H2O and CO2 too, which the per-spectrum kernel never moved), and validation stays
  untouched at 5e2 (dNLL +0.007, val RMSE ×0.94–1.00, val w unchanged). But even the weakest β overshoots on five of six targets (w 0.24–0.55; only T at 0.89 is in its
  P2 window), and the spread is large enough to move the ensemble mean (ood RMSE ×1.8–2.5 for the abundances, P3 fails). The gradient-ratio calibration underestimates
  the per-target push: at 5e2 ("0.3 %") the spread at the repulsion points ends at 0.96 (standardized), at 5e3 at 3.4; the per-spectrum kernel at 3e4 ("1.2 %")
  ends at 0.34. Unlike the per-spectrum kernel the spread **saturates** (plateau from about epoch 40; the per-spectrum run still grows at epoch 122).
  From 5e2 to 5e3 (×10) the end spread grows ×3.5, so β ≈ 5e1–1.5e2 should bring it to the 0.3–0.5 range: next runs.

  **Band (stage 2b, seed 0, hard target T, β = 0 T w = 3.82): every setting fails V.**

  | setting | V1 dNLL | V | P1 | P2 | P3 | T w | T σ_stat ratio | T ood RMSE ratio |
  |---|---|---|---|---|---|---|---|---|
  | A 3e4 / h₀ | +1.547 | ✗ | ✓ | ✓ | ✗ | 0.59 | 99 | 14.5 |
  | A 1e4 / h₀ | +1.025 | ✗ (V1, V2) | ✓ | ✗ | ✗ | 0.26 | 17 | 1.37 |
  | A0 3e4 / h₀ | +1.078 | ✗ | ✗ | ✗ | ✓ | 2.71 | 1.19 | 0.85 |
  | B2 s = 0.3 | +4.849 | ✗ (V1) | ✓ | ✗ | ✓ | 0.34 | 2.36 | 0.35 |

  In the band the unlabeled points lie between labeled training spectra (1000–1200 K, a gap inside the T range), and A behaves like A0 does in hot: it costs about
  one nat of validation NLL (hot A at the same β, h: +0.07) and val RMSE ×1.03–1.69 (CO2 worst), and the spread at the repulsion points stays small (0.02–0.07
  standardized vs 0.35 in hot), with several members selected at an earlier cycle (best epochs 39 / 72). The T widening off the data is still large (σ_stat ×17 at
  1e4, ×99 at 3e4 with a broken T mean: RMSE ×14). Reading (one seed): where the held-out spectra are surrounded by labeled ones, pushing the members apart there
  fights the fit nearby; repulsion at unlabeled points only comes for free when they are away from the data. The band needs a much weaker β (T w 0.26 at 1e4 is
  already too wide), if any β passes V there at all.
  B2 at s = 0.3 in the band has the same price as in hot (+4.85) and widens T to w 0.34 (too wide) while lowering the T RMSE ×0.35 (the ensemble mean is better).

  **Choice rule (seed 0):** hot A → `hot_A_b3e4_h1` (unchanged; the per-target runs fail P3); band: none in any arm.
  Interim report `docs/notes/slice_008_results.pdf` (20 runs, proposed night runs, questions for Marco).

- 2026-12-04 18:04: Marco OK'd the proposed night runs (report, "Proposed next runs"). Stage `night2` (hot, seed 0): per-target kernel weaker, Apt β = 1.5e2 and 5e1
  (end spread ∝ β^0.55 from the `pt` runs); band A β = 3e3 and 1e3 (h₀ band: does the validation cost fall faster than T widens?); B2 s = 0.1. Then stage `night2s`.
  **Seed rule (fixed before the runs, `checks/select_seeds.py`):** seeds 1, 2 for at most two `night2` settings that pass V1–V3 and P1–P4 at seed 0; order hot Apt,
  band A, hot B2, within an arm the smallest mean |log w|; none passes → the stage is empty. Tested on the 20 old runs: none passes (as in the report). Commit `6633a37`.
- 2026-12-04 18:09: **the PC froze** 5 min into the first run (picture frozen, Marco forced it off; a slice 007 job loaded the CPU at the same time). Windows logs
  Kernel-Power 41 with Bugcheck 0, which looks the same for a hang and a power cut: the earlier "PSU" reading of the November crashes is a guess (RUNBOOK).
  Marco installed driver 621.47. Restart 22:59 with a logger (`checks/sysmon.sh`, nvidia-smi + load + RAM every 10 s, fsynced) and no power cap.
- 2026-12-04 ≈ 23:02: a **GPU reset** (Windows `nvlddmkm` Event 153) at 230 W / 61 °C, far from the power and thermal limits; the PC survived, but the CUDA process
  spun on one core with the GPU idle (logger: 30 W, util ≈ 10 %) and `train.log` stuck at epoch 10, for 47 h until noticed on 2026-12-06. Marco: stop all runs.
  Fix: a **stall watchdog** in `queue.sh` (`train.log` unchanged for `STALL_MIN` = 10 min → kill, resume from the checkpoint, at most `MAX_STALLS` = 3 per job; the
  stalled log is kept as `train.log.stall<n>`), tested with fake hanging and finishing trainers. Commit `6769ca5` (watchdog, logger, RUNBOOK notes). Cause of the GPU
  resets still open (Event 13 also seen often since 2026-11-23).
- 2026-12-06 23:50 – 2026-12-07 04:56: **night queue rerun** (Marco's OK) from the detached worktree at `6769ca5`, with logger: 9 runs, exit 0, **no stall**.
  `select_seeds.py` (in `queue.log`): Apt 5e1 and band A 3e3 pass at seed 0 → seeds 1, 2 of both. `checks/evaluate.py` and `checks/per_seed.py` over all 29 runs.

  **Stage `night2` (seed 0):**

  | setting | V1 dNLL | V | P1 (n) | P2 (n) | P3 | ood_test w (hot: T, H2O, CO2, CH4, CO, NH3; band: T) | mean \|log w\| |
  |---|---|---|---|---|---|---|---|
  | hot Apt 5e1 | −0.009 | ✓ | ✓ 6 | ✓ 6 | ✓ | 1.41, 1.04, 1.24, 1.02, 1.65, 0.97 | 0.193 |
  | hot Apt 1.5e2 | +0.009 | ✓ | ✓ 6 | ✗ 3 | ✗ (H2O RMSE ×1.80) | 0.95, 0.55, 0.40, 0.58, 0.94, 0.99 | 0.364 |
  | band A 3e3 / h₀ | +0.215 | ✓ | ✓ | ✓ | ✓ | T 0.75 | – |
  | band A 1e3 / h₀ | −0.011 | ✓ | ✓ | ✗ | ✓ | T 2.96 (β = 0: 3.82) | – |
  | hot B2 s = 0.1 | +2.052 | ✗ | ✗ 3 | ✗ 1 | ✓ | 1.48, 1.54, 1.42, 1.48, 2.77, 1.62 | 0.513 |

  **Judged with 3 seeds (the slice's P):**
  - **`hot_Apt_b5e1_h1` passes V and P1–P4**: dNLL +0.018 (seeds −0.009, +0.100, −0.039); w = 1.42, 1.36, 0.93, 1.12, 1.90, 0.91 (β = 0: 1.72, 1.85, 1.55, 1.91, 2.92,
    1.90); P2 on 6 of 6; mean |log w| 0.262 (β = 0: 0.659; one kernel `hot_A_b3e4_h1`: 0.437). σ_stat off the data ×1.5–2.4, ood RMSE ×0.90–1.12; on validation
    RMSE ×0.98–1.01 and w unchanged: the bars widen only off the data. Per seed: P2 6 / 4 / 5; seed 1 alone fails P3 (CH4 RMSE ×1.21). CO stays too narrow (1.65–2.35).
    The spread at the repulsion points ends at 0.12–0.15 (standardized), not 0.3–0.5 as predicted (Apt 1.5e2 ends at 0.28 and already overshoots).
  - **`band_A_b3e3_h1` passes V and P1–P4, at the edge**: dNLL +0.215 (seeds +0.215, +0.237, +0.195; V1 allows 0.3); T w 0.52 (seeds 0.75, 0.47, 0.34; seed 2 is
    below the P2 window [0.39, 2.56]); T σ_stat ×5.0, T RMSE ×0.57 (the mean gets better); val RMSE ×1.00–1.07; abundances unchanged.
  - Choice rule: hot A → `hot_Apt_b5e1_h1` (replaces `hot_A_b3e4_h1`), band A → `band_A_b3e3_h1`; A0, B1, B2: none (no setting passes V).

  Readings:
  1. **The per-target kernel fixes the uneven push** once β is about 10× below the first per-target round: every target moves towards w = 1 together, and T is the
     same in every seed. The gradient-ratio calibration was off by ≈ ×100 for this kernel (5e1 corresponds to "0.03 %").
  2. **Band:** repulsion at unlabeled points between labeled spectra is not free (the cost grows with β from the start), but at 3e3 it stays within V1 and fixes the
     T bars on average. The response is steep (×3 in β takes T w from 2.96 to 0.52) and the seeds spread by ×2 in w at one β.
  3. **B2 is closed:** at s = 0.1 the cost is still +2 nats and the ood gain is gone (P1 3 of 6). B1 and B2 do not give honest bars off the data at an acceptable price.
  4. **Caveat:** β was chosen on `ood_test` at seed 0 (as the plan's choice rule says) and seeds 1, 2 are judged on the same spectra. The seeds rule out a lucky network,
     not tuning to these planets; only a region nobody tuned on can test that.
  5. **Not tested: "the place matters" for the passing kernels.** The A0 runs used the per-spectrum kernel (3e4 / h₀, 3e5 / 10 h₀) and failed V; no A0 run has the
     per-target kernel at β = 5e1, or the band setting.

- 2026-12-07: report `docs/notes/slice_008_results.pdf` updated (9 pages, 29 runs: new section "Night runs", figures `s008_beta_scan`, `s008_seeds_w`; take-away,
  possible next steps and questions rewritten). Notebook sections 8–12 (per-target β scan, seeds, band β scan, band along T, all rules from `evaluate.json`,
  conclusions); `marimo check` clean, HTML export (not committed).

- 2026-12-07 15:09–16:24: **A0 controls at the two passing settings** (Marco's OK; stage `a0` in `queue.sh`, detached worktree at `fed7dac`, logger, no stalls):
  `hot_A0pt_b5e1_h1_seed0` (per-target kernel, β = 5e1, h₀,d, at the training batch) and `band_A0_b3e3_h1_seed0` (β = 3e3, h₀ band, at the training batch). Seed 0 only.
  `checks/evaluate.py` re-run (31 runs, 25 settings).

  | setting (seed 0) | V1 dNLL | V | P1 (n) | P2 (n) | P3 | ood_test σ_stat ratio | ood_test w | mean \|log w\| (β = 0) |
  |---|---|---|---|---|---|---|---|---|
  | hot A0pt 5e1 | +0.016 | ✓ | ✗ 0 | ✗ 0 | ✓ | 0.95–1.08 | 1.72, 1.90, 1.67, 2.02, 2.73, 1.95 | 0.678 (0.659) |
  | hot Apt 5e1 (A, 3 seeds) | +0.018 | ✓ | ✓ 6 | ✓ 6 | ✓ | 1.5–2.4 | 1.42, 1.36, 0.93, 1.12, 1.90, 0.91 | 0.262 |
  | band A0 3e3 | −0.021 | ✓ | ✗ | ✗ | ✓ | T 0.86 | T 3.50 | 1.252 (1.340) |
  | band A 3e3 (A, 3 seeds) | +0.215 | ✓ | ✓ | ✓ | ✓ | T 5.0 | T 0.52 | 0.656 |

  **The place matters, for both passing settings** (rule of 2026-12-02: A helps and A0 at the same β, h does not; also A's reduction of |log w| is ≥ 2× A0's:
  hot 0.397 vs −0.019, band 0.684 vs 0.088). At the training batch the same kernel and β cost nothing and change nothing off the data (σ_stat within ±15 % of β = 0,
  w as at β = 0); the labels hold the members together there. Unlike the first-round A0 runs (per-spectrum kernel, 3e4 / 3e5: +1.1 / +2.7 nats), these controls
  are cheap, so A0 now fails for lack of effect, not for its cost. In the band the validation cost of A (+0.215) therefore comes from the push at the unlabeled
  spectra between the labeled ones, not from the kernel as such.
  **Deviation from the plan:** stage 3 asks for seeds 1, 2 of the chosen A0 setting too (the choice rule now picks both controls: they pass V and P3). Not run: P1 needs
  σ_stat above the β = 0 seed range on the hard targets, and the controls stay at ×0.86–1.08, so two more seeds cannot change the verdict (≈ 70 min each pair; Marco to decide).
- 2026-12-08: **closed** with Marco's OK, after 007: 007 rebased onto `main` and merged; this branch rebased onto it
  (`git rebase --onto main 1db9efb`, its own 20 commits; conflicts only in docs: STATE, RESULTS, slice index, the notes intro bullet, the notes PDF);
  JAX tests 96 passed (CPU); notes PDF rebuilt from the merged source; `main` fast-forwarded and pushed. Open report questions stay in `handoff/008.md`.

## Outcome
_Written 2026-12-07; slice closed 2026-12-08 with Marco's OK._ Answers to the definition of done (3 seeds, `ood_test`, rules fixed beforehand; 31 runs):
1. **Does repulsion at unlabeled held-out spectra make the error bars there more honest, at an acceptable price on validation? Yes, with one kernel per target.**
   Hot, per target, β = 5e1, h₀,d: V and P1–P4 pass; w = 1.42, 1.36, 0.93, 1.12, 1.90, 0.91 (β = 0: 1.72, 1.85, 1.55, 1.91, 2.92, 1.90), mean |log w| 0.262 (0.659),
   val NLL +0.018, validation RMSE and w unchanged, ood RMSE ×0.90–1.12. CO stays too narrow. Band (T), β = 3e3, h₀: passes at the edge (+0.215 nats, T w 0.52,
   seeds 0.34–0.75, T RMSE ×0.57). The per-spectrum kernel over all six targets (β 3e4, h₀) fails P2: it pushes T and one or two random abundances.
2. **Does the place matter? Yes, in both regions:** A0 at the same kernel, β, h costs nothing and changes nothing off the data (seed 0; A0 seeds 1, 2 not run,
   they cannot change P1). With the per-spectrum kernel A0 also fails V (+1.1 / +2.7 nats).
3. **Do bootstrap or random priors do the same? No.** B1 does nothing off the data (+1.34 nats); B2 widens everywhere, more on validation, at +2 to +15 nats (s 0.1–3).

Caveats: β was chosen on `ood_test` (the plan's choice rule) and all seeds are judged there; the band window is narrow and noisy across seeds; stage 4 (N_train = 10k,
optional) not run. Next (proposed, new slice): both settings unchanged in a third held-out region nobody tuned on; then repulsion at the WASP-39b spectrum (with noise
draws), which needs the noise slice first.
Write-up: RESULTS 2026-12-07; notes `docs/notes/repulsive_ensembles.tex` section "Repulsion where we predict"; report `docs/notes/slice_008_results.pdf`;
notebook `notebooks/slice_008_repulsion_unlabeled.py`; STATE 2026-12-07.
