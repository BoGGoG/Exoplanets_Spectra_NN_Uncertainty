# 008: Repulsion at unlabeled points off the data (and diversity controls)
Status: planned | Created: 2026-12-02 | Depends on: 006 (hold-out code and β = 0 references) | Branch: to be created from `slice-006-hold-out` (with Marco's OK)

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
- [ ] **Stage 0: code** (JAX, tests on CPU).
  - `train.repulsion_points ∈ {"batch", "unlabeled"}` (unlabeled = `ood_val` inputs of the hold-out region);
  - `train.repulsion_kernel ∈ {"batch", "per_spectrum"}`;
  - `train.bandwidth ∈ {"median", <float>}`;
  - `train.bootstrap` (Poisson weights per member);
  - `model.prior_scale` (frozen random prior network);
  - w and hard targets in `source_jax/eval/holdout.py`, and an evaluation script with V and P.
  - Tests: defaults reproduce the β = 0 path bitwise; kernel gradient against finite differences; unlabeled batches come only from `ood_val` inputs; bootstrap weights
    have mean ≈ 1 and are fixed per seed; the prior gets no gradient; old checkpoints / configs still load.
- [ ] **Stage 1: calibration, no judged runs.** h₀ from the slice 006 β = 0 predictions (val, standardized); β₁…β₃ from the gradient-ratio runs (5 epochs, hot,
  seed 0). Write h₀ and the β values into this file before stage 2.
- [ ] **Stage 2a: hot, seed 0** (≈ 10 runs, ≈ 35 min each with the extra batch, ≈ 6 h):
  - A at β₁, β₂, β₃ (h = 10 h₀);
  - A at the best β with h₀ and 100 h₀;
  - A0 at β₂ and β₃ (10 h₀);
  - B1; B2 with s = 1 and s = 3.
- [ ] **Stage 2b: band, seed 0** (≈ 4 runs): the chosen A setting, A0 at the same setting, the better B, and A at the neighbouring β.
- [ ] **Stage 3: seeds 1, 2** for the chosen A, A0 and B settings in both regions (≈ 12 runs, ≈ 7 h). Judge P with 3 seeds.
- [ ] **Stage 4 (optional, reported only):** fewer training spectra (N_train = 10k) in hot, with β = 0 and the chosen A. Here the networks are less pinned down.
- [ ] Notebook `notebooks/slice_008_repulsion_unlabeled.py`:
  - w along T for all targets and arms, in the style of slice 006 sections 3–3d;
  - σ_stat against the actual error per spectrum;
  - the V numbers.
- [ ] RESULTS entries, notes section (after "Away from the training data"), STATE, HANDOFF.

Runs in `runs/2026_12_XX_repulsion_unlabeled/` (config, queue with retries, Readme, `checks/evaluate.py`). GPU shared: the queue runs one job at a time.

## Definition of done
- Answer with numbers (3 seeds): does repulsion at unlabeled held-out spectra make the error bars there more honest (P), at an acceptable price on validation (V)?
  Does the place matter (A vs A0)? Do bootstrap or random priors do the same without repulsion (B)?
- marimo notebook `notebooks/slice_008_repulsion_unlabeled.py` (`marimo check` clean); RESULTS, STATE, HANDOFF; notes updated.

## Log
- 2026-12-02: created after the slice 006 re-analysis (Marco: write up slice 008; β may slightly hurt validation). Status planned; waiting for Marco's OK on the plan,
  the rules and the branch.

## Outcome
(filled in when done)
