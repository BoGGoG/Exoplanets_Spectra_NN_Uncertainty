# 006: Repulsion away from the training data (hold-out test)
Status: done (2026-12-07, Marco's OK) | Created: 2026-11-26 | Depends on: 005 | Branch: `slice-006-hold-out`

> **2026-12-02:** Marco has not yet looked at the latest runs (hold-out, lr decay, constant lr). To do before the review / closing.

## Goal
Find out whether function-space repulsion gives a larger and honest spread **where there is no training data**. Slice 005 judged repulsion only on spectra like
the training spectra, where the networks are pinned down and there is little to repel; Marco wants this "natural test" (2026-11-26).

## Scope
- In: hold out a region of parameter space from training (candidates: the hottest planets, e.g. T above some quantile, or the highest abundances of one
  molecule; held out from train and val), ensembles with and without repulsion, evaluation on the held-out spectra (spread σ_stat, pulls, coverage, RMSE)
  and on normal test spectra. First: understand what repulsion should do there (Marco: "I don't understand the problem yet"), e.g. with the toy problem of the notes.
- Also in (Marco, 2026-11-26, same branch): **A** the constant learning rate (implement, choose the value; gives the new β = 0 reference) and
  **B** the constant-lr control arm of the N_train scan (IDEAS). Both are prerequisites / references for the hold-out test.
- Out: noise (a separate, new slice after this one), the paper, other ensemble methods.

## Step A: constant learning rate
- [x] `train.lr_schedule = "constant"` (linear warmup as before, then constant), default for new configs in `source_jax.run`; configs of all earlier runs
  pin `lr_schedule = "cosine_restarts"`; tests (46 JAX tests pass on CPU); 5-epoch CPU smoke test of a new config.
- [x] Scan: `runs/2026_11_26_constant_lr`, lr = 3e-4, 1e-4, 1e-3, 3e-5 (seed 0), M = 10, β = 0, no dropout, 150 epochs, new defaults.
  **No value passes** (RESULTS 2026-11-26): members too wide (pull std 0.78–0.91), val NLL −22.8 at best vs −27.3 with the cosine schedule; the gap is the missing decay.
  The spike rule (R1) does not separate the values (constant lr: hundreds of epoch-to-epoch jumps > 1). Decision on the schedule: Marco.
- [x] `lr_schedule = "constant_decay"` (warmup, constant, linear decay over the last `decay_frac` = 25 % of the epochs to lr/(D+1)); the default for new configs
  (Marco agreed 2026-11-26 after the constant-lr scan); `runs/2026_11_26_constant_lr` pins "constant"; 47 JAX tests pass on CPU.
- [x] Second scan: `runs/2026_11_26_lr_decay`, constant_decay at lr 1e-4 and 3e-4 (seed 0, 150 epochs), plus `cos52_seed0` (cosine reference schedule with 52 bins).
  Done 16:11–17:49, no crash (RESULTS 2026-11-26). Both lrs pass W1, W2; W3 picks **3e-4** (1e-4 is > 10 % worse in RMSE on 3 targets); W4 passes (+0.18 vs `cos52`).
  Bins check fails: `cos52` is 0.35 better than the 51-bin seeds (RMSE unchanged), so from now on compare with `cos52`, not the 51-bin runs.
  **Open (Marco):** W4 only looks at the NLL; the ensemble-mean val RMSE of 3e-4 is 38 % (T) and 62 % (CO2) worse than `cos52` and > 10 % worse on 3 of 6 targets.
- [x] Chosen schedule (stage 0: **cosine_restarts**, 52 bins) with seeds 1, 2 → new β = 0 reference (stage 4 of the queue; seed 0 = `cos52_seed0`): member val NLL −27.63 / −27.48 / −27.59 (RESULTS 2026-11-27).

**Rules of the second scan (fixed 2026-11-26 15:30, before the runs; validation set, one seed each):**
- W1 *Stable:* every member's best val NLL is within 1.0 of the median member (the constant-lr spike rule did not separate anything and is dropped).
- W2 *Calibrated members:* member pull std (val) within 0.9–1.15 for every target.
- W3 *Choice:* among the lrs passing W1 and W2 the lower member val NLL, unless the two are within 0.05: then the better val RMSE on more targets.
  RMSE guard: the choice may not be worse than the other lr by more than 10 % on more than 2 targets (else take the other).
- W4 *Good enough (reported, decides whether the decay needs to be longer):* member val NLL of the choice within 0.5 of `cos52_seed0`.
- Bins check: the 52nd bin is not part of the gap if `cos52_seed0` is within 0.3 of the mean of `grouped_seed{0,1,2}` (51 bins) in member val NLL.


**Selection rules (fixed 2026-11-26, before the runs; validation set only, one seed each):**
1. *Stable:* no member diverges; no member has a val NLL spike after epoch 30 that has not recovered within 5 epochs.
2. *Calibrated members:* member pull std (val, standardized) within 0.9–1.15 for every target.
3. *Primary:* lowest mean member val NLL (at the selected epochs) among the lrs passing 1 and 2.
4. *RMSE guard:* the ensemble-mean val RMSE may not be worse than the best lr of the scan by more than 10 % on more than 2 of the 6 targets;
   if it is, take the next lr by rule 3.
5. *Ties:* two lrs within 0.05 in member val NLL (≈ the seed spread seen so far) → the one with the better RMSE on more targets.
6. *Converged:* if the best epochs of the winner sit in the last 10 epochs for most members, run it longer before using it as the reference.
Reported, not used for the choice: best epochs, test metrics, and the √η test of Butter et al. (0.1 quantile of σ_syst per target against η).

## Plan for the hold-out test and the 12 h queue (Marco's OK 2026-11-26 18:20; queue started 18:32)
Labels are sampled independently (correlations < 0.01; log X uniform in their ranges, T broad), so a region cut on one label is clean. T identifies the planet,
so a cut on T holds out whole planets (consistent with the split by planet).

**Regions** (held out from train *and* val; the label scaler is fitted on the remaining train + val):
- `hot`: T > 2000 K (10.2 % of the rows, 585 planets): extrapolation; the hardest part of the data already.
- `band`: 1000 K < T ≤ 1200 K (12.8 %, 828 planets): a gap to interpolate across, and the T range of WASP-39b (T_eq ≈ 1100–1200 K).
- Later (not in the 12 h): a high-abundance cut (e.g. log X_CO2 > −4.5), and a cut in two labels at once.
Evaluation sets per region: `ood_val` = held-out rows from the train + val parts (used by the rules), `ood_test` = held-out rows from the test part (reported only),
plus the normal val / test of the in-region split.

**Code needed first** (tests on CPU): `data.holdout = {label, low, high}` in `source_jax.data` / `run.py`, predictions saved for `ood_val` and `ood_test`;
input-space distance of the held-out spectra to the training spectra (nearest neighbours, normalized spectra) as a reported number; `queue.sh` with retries;
a decision script for stage 0.

**Queue** (times from the runs so far: 150 epochs ≈ 35 min, repulsion + 10 %, 90 % of the data − 10 %):
| stage | runs | time | why |
|---|---|---|---|
| 0 schedule | `constant_decay` lr 1e-3 and 6e-4, seed 0, full data | 70 min | RMSE grew with the lr in both scans; 1e-3 is the cosine peak |
| 1 hold-out seed 0 | `hot`, `band` × {β = 0, loglik β = 3e4, μ β = 1e3} | 3.3 h | first look at both regions after ≈ 4.5 h |
| 2 hold-out seed 1 | same | 3.3 h | |
| 3 hold-out seed 2 | same | 3.3 h | claims need 3 seeds |
| 4 reference | chosen schedule, full data, seeds 1, 2 | 70 min | new β = 0 reference (seed 0 from stage 0 / `cos52`) |
| 5 B | N_train = 1k, 3k, 10k, 30k × 3 seeds, chosen schedule (only if it is not cosine: cosine was done in slice 005) | ≈ 1 h | σ_stat ∝ 1/√N (Butter Sec. 3.3) |
About 11.2 h to the end of stage 3, ≈ 13.5 h for all; with cosine (123 epochs) about 15 % less. Seeds interleaved so a crash or early stop leaves complete seeds.
β values: the strongest settings of slice 005 that did not collapse (loglik 3e4: nearest miss; μ 1e3: safe; μ needs no labels).

**Stage 6 (added 2026-11-26 21:15, exploratory, reported only, seed 0; uses the ≈ 1.5 h freed because stage 5 was skipped):** `queue_extra.sh` starts when the
12 h queue ends. (i) `hot_loglik1e5`: is there any β at which repulsion keeps pace off the data (slice 005: 1e5 breaks members in distribution)?
(ii) region `co2`: log X_CO2 > −4.5 (10.0 %), β = 0 and loglik 3e4: does extrapolation in an abundance behave like extrapolation in T? O0 uses the held-out label.

**Rule of stage 0 (fixed before the runs; validation; applied by the decision script, the queue goes on with its choice):**
a candidate passes if W1 and W2 hold, its member val NLL is within 0.5 of `cos52_seed0`, and its val RMSE is at most 1.10 × `cos52_seed0` on ≥ 4 of 6 targets.
Among passing candidates the lower member val NLL wins. If none passes, everything after stage 0 uses `cosine_restarts` (123 epochs, lr 1e-3, 52 bins), and B is skipped.

**Rules of the hold-out test (fixed before the runs; `ood_val` and normal val; mean over 3 seeds):**
- O0 *The test means something:* at β = 0 the ensemble-mean RMSE on `ood_val` is ≥ 1.5 × the val RMSE for T, the held-out label (else the region is not hard
  and is reported, not judged). The targets with ratio ≥ 1.5 are the *hard targets* of the region.
  *(Corrected 2026-11-26 18:44, before any hold-out run had finished: the first version asked for ≥ 4 of 6 targets. A dry run with tiny networks showed that a cut on T
  makes mainly T harder, so that version could never pass. Abundances are sampled independently of T.)*
- O1 *Does β = 0 notice?* growth ratio r = (RMSE_ood / RMSE_val) / (median σ_tot,ood / median σ_tot,val) per target; r ≈ 1: error bars grow as much as the errors;
  r > 1: over-confident off the data. Reported with σ_stat,ood / σ_stat,val, pull widths and 68 / 95 % coverage. (r factors out that σ_tot is already too wide on val.)
- O2 *Does repulsion help off the data?* β > 0 passes if, against β = 0: (a) median σ_stat on `ood_val` larger by more than the β = 0 seed range, and
  (b) |log r| smaller, both on more than half of the hard targets (on T if T is the only one); (b') on the other targets |log r| not larger by more than 0.1;
  (c) on normal val, member val NLL within 0.1 of β = 0 and RMSE not > 5 % worse on more than 2 targets.
  *(Corrected 2026-11-26 18:44 with O0: (a), (b) asked for ≥ 4 of 6 targets.)*
- Reported, not judged: spread–error rank correlation (σ_stat vs |error|) on `ood_val`; whether a per-target σ factor fitted on val still holds on `ood_val`;
  pulls in slices of the held-out region (distance to the cut); `ood_test` numbers.

**Plan ahead (after the 12 h; details in IDEAS):** transductive repulsion (repel also on unlabeled spectra: held-out inputs here, later the WASP-39b observation);
Butter-style evaluation module (pulls in slices, coverage curves) for all runs; the noise slice starts with label noise of known size (Butter Sec. 3.1);
then the path to WASP-39b (noise like the observation, OOD check, local calibration around the prediction).

- [x] Code (`data.holdout`, predictions for ood sets, 50 JAX tests pass) · [x] stage 0 (→ cosine, RESULTS) · [x] stages 1–3 · [x] stage 4 · [x] stage 5 skipped (cosine) · [x] evaluation script with the rules above · [x] stage 6 (RESULTS 2026-11-27)
- [x] marimo notebook `notebooks/slice_006_repulsion_hold_out.py` (`marimo check` clean); notes section "Away from the training data" (Fig. `res_holdout`); RESULTS 2026-11-26/27.

## Definition of done
- Answer with numbers (≥ 3 seeds for claims): does repulsion increase σ_stat on the held-out region, and are the error bars there closer to right?
- RESULTS entries, STATE, HANDOFF; notebook (`marimo check` clean); notes updated.

## Log
- 2026-11-26: created when slice 005 was closed (Marco's OK).
- 2026-11-26: branch `slice-006-hold-out` (Marco): A and B are done here too. Constant lr implemented; selection rules for the lr scan fixed (step A).
- 2026-11-26 15:00: lr scan done (4 runs, 12:31–14:50, no crash). No value passes; the networks need the lr decay (RESULTS). Asked Marco how to go on.
- 2026-11-26 15:30: Marco agreed: one fixed schedule with a final decay (`constant_decay`, now the default); second scan started (rules W1–W4 above).
- 2026-11-26 18:25: second scan done. Rules choose constant_decay 3e-4 (W4 passes on NLL), but the RMSE is far behind cosine; the 52nd bin improves the NLL by 0.35. Asked Marco before seeds 1, 2.
- 2026-11-26 18:20: Marco: go ahead with the 12 h plan, no further questions for 12 h; a marimo notebook with plots and explanations for this slice.
- 2026-11-26 18:32: `data.holdout` implemented and tested; queue `runs/2026_11_26_hold_out/queue12h.sh` started (stage 0 first).
- 2026-11-26 18:44: rules O0 and O2 corrected before any hold-out result (dry run with tiny networks on CPU: a cut on T makes mainly T harder, so "≥ 4 of 6 targets" could not pass). Evaluation script `runs/2026_11_26_hold_out/checks/evaluate.py` and `source_jax/eval/holdout.py` (+ tests) written.
- 2026-11-26 19:41: stage 0 done: neither constant_decay 6e-4 (RMSE) nor 1e-3 (unstable, NLL) passes → the queue uses cosine with restarts (RESULTS). Hold-out runs started.
- 2026-11-26 21:15: hot seed 0 done (first look in the slice notebook): β = 0 over-confident off the data, repulsion changes little. Found: the T RMSE of all runs is set by the 2 % of spectra above 3000 K (RESULTS). Added a robust growth ratio (reported) and stage 6.
- 2026-11-27 00:50: seeds 0, 1 done (12 runs, no crash). Reported analyses added: held-out model vs full-data model on the same test spectra (`against_full_data`), pull mean / bias (in the band gap all members put T ≈ 10 K too high, pull mean +2.2…+2.6: a shared bias the spread cannot see), spread factor fitted on a held-out region (`checks/spread_factor.py`). The RMSE-based rule O0 marks `band` as not hard because the val RMSE is set by T > 3000 K (kept as fixed; per-spectrum measures show the band is hard for T).
- 2026-11-27 04:03: main queue done (22 runs, no crash). Evaluation with 3 seeds, RESULTS, notes section + figure, notebook conclusions. Stage 6 started 04:04.
- 2026-11-27 05:20: stage 6 done (3 runs, no crash): loglik 1e5 widens T off the data but breaks a member and is still 2.6–4.9× too narrow; co2 cut milder (error bars 1.3–2.1× too small); repulsion no effect (RESULTS).
- 2026-12-02: Marco's review started. Notebook: larger lr plots; section 3 redrawn (error black, error bar purple, full-data reference) and new sections 3a–3d (all ensembles, all six targets, single spectra, pull bands). Bin averages mislead off the data (σ very uneven), so the over-confidence is now measured per spectrum (median |pull| / 0.674); re-analysis in RESULTS 2026-12-02 and the outcome below. Five slides + three backup slides in the deck (`make_holdout_figures.py`). Next: slice 008 (planned).
- 2026-12-07: **Marco's review, decisions.** (1) The 2026-12-02 re-analysis `f2fb135` (from the 007 branch) cherry-picked onto this branch (`a841918`; STATE conflict
  resolved with the newer text), so 006 can close without 007. (2) The "error bars 2–7× too small" wording replaced by the per-spectrum numbers (≈ 2× hot, every target;
  ≈ 4× T in the band) in the RESULTS 2026-11-27 heading (with a correction note), STATE, IDEAS item 3 and notes Section 12 (take-away, intro bullet; new bullet and figure
  `ho_factor_hot` with w per target along T). (3) **Default schedule back to `cosine_restarts`** in `source_jax.run` (TRAIN_DEFAULTS), docs and test; the two configs
  that relied on the constant_decay default (`runs/2026_11_26_hold_out`, `runs/2026_11_26_ntrain_wsd`) pin it, so they resolve as before; JAX tests pass (CPU).
  (4) Standing rule for hold-out tests in `docs/slices/README.md`: compare with the full-data ensemble on the same spectra, judge with median-based per-spectrum measures.
- 2026-12-07: **closed** (Marco's OK); `main` fast-forwarded to this branch and pushed. Follow-up: slice 008 (repulsion at unlabeled points).

## Outcome
(Draft 2026-11-27 04:15; reviewed and accepted by Marco 2026-12-07, slice closed with the decisions in the log.)
- **A, schedule:** constant lr does not converge; one final decay trades NLL against RMSE; the rule kept **cosine with restarts** (123 epochs, 1e-3, 52 bins). New β = 0
  reference: 3 seeds, member val NLL −27.56 (52nd bin: −0.29). The code default for new configs is `cosine_restarts` again (Marco, 2026-12-07; it was `constant_decay` from 2026-11-26).
- **B:** not needed (the schedule stayed cosine, scanned in slice 005).
- **C, hold-out (3 seeds):** answer to the definition of done: **no**, repulsion (loglik 3e4, μ 1e3) does not increase σ_stat on the held-out regions and does not bring
  the error bars closer to right (rules: O2 fails in hot; band not judged by O0, which the RMSE artefact defeated, but O2 (a) fails there too).
  The bigger finding: off the data the ensemble's error bars grow 2–3.5× (hot) or 1.8× (band, T) while the errors grow 7–12×; in the gap all networks share a bias
  (T ≈ 10 K too high), coverage of ±1σ for T 0.10. σ_stat ranks the errors well but is too small; a σ_stat weight fitted on one held-out region transfers for T only.
- **Why repulsion did not help (a reading, not tested; added 2026-12-02):** median σ_stat of T on the held-out spectra stays within the seed scatter of β = 0
  (hot: 21.6–26.6 K for β = 0, 23.4–25.8 K loglik 3e4, 22.9–25.2 K μ 1e3; band: 2.2–2.9, 2.2–2.5, 1.8–3.0 K; `out/checks/hold_out.json`).
  (1) The repulsion term acts only on the training batch, where the noise-free labels pin every member down; the β used are the strongest that did not hurt
  validation (slice 005), so the data term wins there. (2) It never sees the held-out inputs: what the members do there is set by the shared architecture,
  initialisation and training, so they extrapolate alike (the shared +10 K bias in the band); spreading at training points carries over only weakly.
  (3) Stronger repulsion pays at the wrong place: loglik 1e5 (hot, seed 0) made σ_stat 2.4× larger (59 vs 24 K, coverage 0.42 → 0.61; RESULTS 2026-11-27) but broke a member
  (CO val RMSE 2 dex), because it fights the data term at the training points. Hence next step (a): repulsion at *unlabeled* points (held-out inputs,
  later WASP-39b), where no data term opposes it.
- **Per spectrum (re-analysis 2026-12-02, RESULTS same date; notebook sections 3–3d):** a typical error bar (median |pull| / 0.674) is on held-out spectra ~2× too small
  for *every* target in hot (T 1.8, H2O 2.1, CO2 1.8, CH4 2.0, CO 3.1, NH3 2.1; validation 0.54–0.78, i.e. too wide), and 3.8–4.3× for T in the band, where the abundances
  are unaffected. Off the data σ_tot becomes very uneven (hot T: median 33 K, 1 % above 1,800 K), so bin averages mislead (RMSE / median σ overstates,
  RMSE / RMS σ can understate). Repulsion spreads the members little even on validation spectra (σ_stat ×1.02–1.04 loglik 3e4, ×0.99–1.02 μ 1e3): at the β that keep validation intact it
  barely acts at all.
- Stage 6 (exploratory, seed 0): strong repulsion (1e5) is no fix; an abundance cut (co2) gives the same picture, milder.
- Open for the next steps (IDEAS "Towards WASP-39b"): repulsion at unlabeled points; noise slice; WASP-39b OOD check.
