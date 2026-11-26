# 005: Ensembles and repulsion without dropout
Status: done (2026-11-26, Marco's OK) | Created: 2026-11-24 | Depends on: 002

## Goal
Train the JAX ensembles without dropout, and repeat the repulsion scan there. Two checks on the trained slice 002 members
showed that dropout makes every σ_i too wide and that the repulsion kernel mostly saw dropout noise. Questions:
1. Are the members' σ calibrated if they are trained without dropout, and what does it cost in accuracy?
2. Does function-space repulsion do anything useful when the kernel sees the functions and not dropout noise?

## Motivation: the two checks (2026-11-24, CPU, no training)
Scripts: `runs/2026_11_24_nodropout/checks/{dropout_modes,kernel_spread}.py`.

**Dropout explains the over-wide σ.** `beta0_seed0` (M = 10), 8,192 random validation spectra, standardized units, range
over the 6 targets:

| mode | member pull std | 68% coverage | NLL |
|---|---|---|---|
| dropout off, running BN (evaluation) | 0.30–0.52 | 0.93–0.995 | −17.74 |
| dropout off, batch BN | 0.32–0.53 | 0.92–0.99 | −17.70 |
| dropout on, running BN | 0.99–1.00 | 0.69–0.70 | −15.24 |
| dropout on, batch BN (training) | 1.00–1.01 | 0.68–0.70 | −15.18 |

Training spectra give nearly the same numbers (RMSE within ~10%), except CO2 (0.027 vs 0.033). BatchNorm is not the cause.
Not shown by this: that a network *trained* without dropout is calibrated.

**The kernel saw dropout noise.** First 2,048 validation spectra, batches of 32. `beta0_seed0`: median member std of μ
0.002–0.008 (evaluation) vs 0.02–0.05 (training mode), ratio 7–9; median bandwidth h: μ 0.019 vs 0.80, loglik 0.55 vs 86.
So the slice 002 β scan tested repulsion between dropout-noisy outputs, and its β values do not carry over.

## Scope
- In: dropout-free training at β = 0 (3 seeds), β scan in loglik space, global head, N_train scan.
- Out: noise studies, M scan, WASP-39b, off-data repulsion, robust bandwidth, weight-space methods (stay in slice 002 / IDEAS).

## Runs
`runs/2026_11_24_nodropout/`: as `runs/2026_11_11_jax_ensemble` (M = 10, 123 epochs, batch 32, same split, same seeds
and thus the same initial weights) with `model.dropout = 0.0` as the only change. Reference: the dropout runs of slice 002
(`beta0_seed0`: member val NLL −17.746). About 25–30 min per run at full N_train. Outputs in `out/<name>/` (ignored).

## Plan
- [x] **Step 1: baseline.** β = 0, no dropout, seeds 0–2.
      Then look at: member val NLL, best epoch, val pull widths and coverage, train − val NLL, RMSE, σ_stat/σ_syst.
- [x] (not needed, see Log) **Step 2 (only if step 1 overfits, see criteria): milder dropout.** Dropout only in the trunk (new config
      option, with test), or dropout off for the last LR cycle. Choose by validation NLL.
- [x] **Step 3: β scan** in loglik space: β = 1e2, 1e3, 1e4, 1e5 (seed 0), then refine and add seeds 1, 2 for the best β.
      μ space only if loglik shows an effect.
- [x] **Step 4: global head** (`train.global_sigma=true`) without dropout, β = 0: is it still needed, and still 1.1–1.5× too wide?
- [x] **Step 5: N_train scan** 1k, 3k, 10k, 30k at β = 0 and the best β (done 2026-11-26, RESULTS; choices and rules under Criteria). To settle before: constant epochs or
      constant gradient steps (β/N_train also changes with N), and the split: random subsets also change the planet overlap
      between train and test (15 % at 1k, 99 % at 30k; IDEAS, "Data and split").
- [x] Notebook, RESULTS, STATE, HANDOFF; correct slide 10 of `docs/slides/repulsive_ensembles` (dropout is no longer only a hypothesis; checked 2026-11-26:
      no slide calls it a hypothesis; `marimo check` of the notebook clean).

## Criteria (fixed before seeing the results; validation set only)
- **Overfits → step 2** if any of: the mean member val NLL is worse than −17.746 in 2 of 3 seeds; the best epoch is before
  the last LR cycle (epoch < 73) for most members; the member val pull std is > 1.2 for 3 or more targets.
- **A β > 0 helps** if its member val NLL gain exceeds the spread of the 3 β = 0 seeds, for 3 seeds at that β.
- Selection uses validation only; the test set is for the final table.
- **Added 2026-11-25, before the β = 3e4 run (loglik, seed 0; Marco agreed to the run), after 1e4 and 1e5 were known:** judged by spread, not by NLL gain. 3e4 is a candidate
  (then 2e4, 5e4 and more seeds) only if both hold on validation: (i) member val NLL within 0.04 of the β = 0 mean, i.e. ≤ −27.165; (ii) stat. pull width
  (`pull_stat_std`) below (mean − range of the 3 β = 0 seeds) for at least 4 of 6 targets, thresholds T 2.355, H2O 1.653, CO2 1.475, CH4 1.598, CO 1.495, NH3 1.992.
  For reference: 1e4 is below in 1 of 6, 1e5 in 3 of 6 (and fails (i)). Otherwise the β scan is closed.
- **Added 2026-11-25, before the μ-space runs (β = 1e3, 1e4, seed 0; Marco agreed, deviating from "μ only if loglik shows an effect": loglik depends on σ too,
  so it is no stand-in for μ):** same conditions (i) and (ii), plus (iii) no collapse: largest member RMSE per target on validation below 2 × the largest over
  the 3 β = 0 seeds, limits T 121.1 K, H2O 0.218, CO2 0.062, CH4 0.206, CO 0.043, NH3 0.358 dex. If neither run passes, repulsion at full N_train is closed
  (next: N_train scan).
- **Added 2026-11-25, before the learning rate schedule tests (`runs/2026_11_25_lr_schedule`, β = 0, Marco agreed):**
  Test 1 (`lr3e-4_seed0`, `warmup10_seed0`): a spike = any member with train NLL > 0 after epoch 0 (seed 0 reference: epoch 7). Reported: spikes yes/no, and the
  val NLL against `beta0_seed0` (a setting that removes the spikes but is worse in val NLL by > 0.04 is not adopted).
  Test 2 (`cyc5_seed{0,1,2}`: 198 epochs; `onecos198_seed0`: one cosine, 198 epochs): report the member val NLL gain over the 123-epoch runs, member and ensemble
  (a) pull widths, σ_stat/σ_syst, stat. pull width. The schedule "changes the picture" (then repeat loglik and μ at β = 1e4 with it) if, in 3 seeds of `cyc5`,
  the validation stat. pull width or σ_stat/σ_syst leaves the range of the 3 β = 0 (123 epochs) seeds for at least 4 of 6 targets, all in the same direction.
  A better NLL alone does not count (it is expected).
- **Added 2026-11-25 19:59, before the grouped split run (seed 0, β = 0, no dropout; Marco agreed to the run).** `runs/2026_11_25_grouped_split`: train / val / test hold different T values
  (= planets, inferred), same sizes as the default split, otherwise identical to `beta0_seed0`. Compared on the **same spectra**: rows that are in the grouped test *and* in the original test
  (about 4,200); the 3 reference seeds saw the planets of these rows, the new run did not. Not used for any selection. Planet recognition **matters** if one of:
  (A) RMSE ratio (grouped run / mean RMSE of the 3 references) > 1.10 for T or for 2 of the 5 abundances, with the lower end of the 95 % planet bootstrap interval above 1;
  (B) member pull std on these rows > 1.2 for 3 or more of 6 targets (references on the default validation set: 0.96–1.04).
  Otherwise: no evidence that the planet overlap matters at full N_train. One seed, so "matters" needs seeds 1 and 2 before it goes into the paper. Reported too, not in the rule: median
  |error| ratio, spread, coverage, full grouped test set.
- **Added 2026-11-26 00:40, before step 5 (`runs/2026_11_26_ntrain_scan`) and before the grouped seed 0 result.** Marco asked for ~8 h of runs chosen by Claude; the open
  choices of step 5 were made as follows (not discussed with Marco, revisit if he disagrees):
  - *Split:* grouped (by planet). Test and val share no planet with train at every N, so only the number of spectra (and of training planets) changes; with the random split the
    planet overlap would go from 15 % to 99.5 %. Full-N point: `runs/2026_11_25_grouped_split/out/grouped_seed{0,1,2}` (seeds 1, 2 queued first, also for the rule above).
  - *Constant gradient steps* (260k, within 2 %): epochs, warmup and cycle scaled by k = 2117 / (steps per epoch at N), validation every round(k/2) epochs (~250 per run, new
    option `train.eval_every`, default 1 = unchanged). Constant epochs would give 4k steps at N = 1k, mixing data size with under-training. Per-member best-validation selection as before.
  - *β = 0* at N = 1k, 3k, 10k, 30k, seeds 0 and 1 (`subset_seed` = seed: other subset and other init). *Repulsion* only at N = 1k, seed 0, loglik β = 1e2, 3e2, 1e3,
    i.e. β/N_train = 0.1, 0.3, 1 (full N: 3e4 = 0.44 was the nearest miss, 1e5 = 1.5 broke members).
  
  Criteria (validation unless stated; the test set only for the final table; nothing is selected on the scan):
  - (S1) *The epistemic part grows as data shrink* if the val σ_stat/σ_syst (rms-based, as in the earlier tables) at N = 1k is ≥ 1.5 × the mean of the 3 full-N grouped seeds
    for at least 4 of 6 targets, in both seeds.
  - (S2) *Members are over-confident at N* if the member val pull std is > 1.2 for at least 3 of 6 targets, in both seeds at that N.
  - (R) *Repulsion helps at N = 1k* (then seeds 1, 2 of that β and N = 3k) if, against `n1k_seed0`: (i) the ensemble (a) val NLL (Gaussian, σ² = mean σ_i² + var μ_i, mean over
    targets and spectra) is lower by more than |n1k_seed0 − n1k_seed1|, and (ii) no collapse: the largest member val RMSE per target stays below 2 × the largest over the two β = 0 seeds
    at N = 1k. The member val NLL is reported, not part of the rule (repulsion is expected to cost member NLL).
  - Reported, not in the rules: test RMSE per target vs N (original units), member and ensemble (a) pulls, coverage and ENCE after one factor per target (a+d, fitted on val),
    best epochs in steps, spikes.
  - *Appended 01:40, before any scan result* (runs take ~22 min, not 30–35): seed 2 at every N (`JOBS2` in `jobs.sh`). S1 and S2 stay as written (seeds 0 and 1); seed 2 is reported
    next to them, and a statement that holds in 0 and 1 but not in 2 is reported as not robust.
  - *Appended 01:55, after seeing `n1k_seed0`* (so not blind to that run): its members are selected at epochs 164–362 of 8,258 (steps 5k–12k of 264k), i.e. at the lr peak of the
    inherited schedule; afterwards the val NLL rises to +2e4 (train −35). The constant-steps arm thus mixes "less data" with "selected un-annealed". Control arm
    `e123_*` (`JOBS3`): the inherited **123-epoch** schedule at every N (seeds 0–2, plus loglik β = 1e2, 3e2, 1e3 at N = 1k seed 0). S1, S2 and R are applied to both arms
    separately; a statement counts as found only if it holds in both arms; the arms are compared by member val NLL at each N (descriptive).
  - *Added 04:40, after β = 1e2, 3e2, 1e3 at N = 1k (steps arm) and before any follow-up run:* 1e2 passes R narrowly (ens val NLL gain 0.0049, spread 0.0043; 3e2 and 1e3 are worse
    by 0.027 and 0.059). Per target its gain is all in T, where the two β = 0 seeds differ by 0.10; it is worse than seed 0 in all 5 abundances. Follow-up as fixed in R (`JOBS4`):
    seeds 1, 2 and N = 3k at β = 1e2, in both arms. Judged as: **β = 1e2 helps at N = 1k** only if, in each arm, the mean ens (a) val NLL of its seeds 0–2 is lower than the
    mean of the β = 0 seeds 0–2 by more than the β = 0 range (max − min over seeds 0–2), **and** it is lower for T and for at least 3 of the 5 abundances (per-target means).
    N = 3k (one seed) reported only.

## Risks
- Noise-free data and no dropout: σ may shrink without limit on training spectra (no variance floor), giving over-confidence.
- The seed-0 runs share weights with slice 002 at initialization only; batch order is the same, dropout keys are unused.
- The PC loses power under long GPU load (slice 002); runs resume from checkpoints every 5 epochs.

## Definition of done
- Both questions answered with numbers, ≥ 3 seeds for the claims.
- RESULTS entries with run path, n_train, seeds, metric definitions; STATE and HANDOFF updated.
- marimo notebook `notebooks/slice_005_no_dropout_repulsion.py` shows the results (`marimo check --fix` clean).

## Log
- 2026-11-24: slice created after the two checks; step 1 started.

  Step 1 done 19:15 (queue 17:50–19:15, no interruption). Evaluated with `checks/evaluate.py` (RESULTS): val NLL −27.19 / −27.22 /
  −27.20, best epochs 119–122, member val pull std 0.96–1.04: all criteria pass, step 2 skipped.
  Members are calibrated; the ensemble (a) is still over-wide (pull 0.57–0.78), now because of the combination.
- 2026-11-24 19:15: steps 3 and 4 queued (see HANDOFF): loglik β = 1e2, 1e3, 1e4, 1e5 and the head (β = 0), seed 0.
- 2026-11-24 (evening): notebook `notebooks/slice_005_no_dropout_repulsion.py` (discovers runs; sections 7 and 8 fill when the scan and head runs
  finish) and slides 10–13 of `docs/slides/repulsive_ensembles` (dropout confirmed, kernel noise, no-dropout ensembles, combination); the checks
  now write `out/checks/*.json`. Findings cell of `notebooks/slice_002_jax_runs.py` corrected. Still to do after the runs: RESULTS entry,
  slide for the scan and the head, notebook findings.
- 2026-11-24 19:50: notes `docs/notes/repulsive_ensembles.tex`; loglik β = 1e2 finished (val NLL −27.21, inside the β = 0 range, not evaluated further). Handoff written.
- 2026-11-24 20:27: queue **stopped on purpose** (Marco needs the GPU). loglik β = 1e3 finished 20:15 (val NLL −27.18, not evaluated);
  β = 1e4 interrupted at epoch 44 (checkpoint on disk); β = 1e5 and the head not started. To be continued: command in HANDOFF.

- 2026-11-25: queue continued 09:03 at Marco's request, finished 10:24 (all exit 0; β = 1e4 resumed after epoch 44). Evaluated (RESULTS 2026-11-25):
  no β in loglik helps at seed 0 (β = 1e5 breaks members); head (c+d) slightly better than (a+d), one seed. Open: whether to add seeds, notebook
  findings, slides, notes (Section 5).

- 2026-11-25 (later): Marco: β scan stopped, head seeds 1, 2 requested (started 10:30); then one extra run β = 3e4 (loglik, seed 0) chained behind them,
  criterion above. Then two μ-space runs (β = 1e3, 1e4, seed 0) chained behind that one.

- 2026-11-25: learning rate schedule noted as a possible influence (training not converged, spikes after the first lr peak), tests in IDEAS.
  Tests 1 and 2 queued (`runs/2026_11_25_lr_schedule`) behind the μ runs; criteria above.
- 2026-11-25 11:34: head seeds 1, 2 finished (RESULTS). Step 4 answered: (c+d) better than (a+d), small but in all 3 seeds; (c) alone still 1.1–1.4× too wide.
- 2026-11-25 13:02: loglik 3e4, μ 1e3, μ 1e4 done (RESULTS): none passes. 3e4 fails (i) by 0.042, though its typical spread is 7–11 % larger than β = 0;
  μ 1e3 fails (ii); μ 1e4 collapses. Step 3 closed at full N_train. Open: fixed / robust bandwidth, repulsion at small N_train.
- 2026-11-25 17:05: schedule tests done (RESULTS). Test 1: no spikes with lr 3e-4 or warmup 10 (one seed each, weak: spikes are not reproducible), NLL not worse, but RMSE worse.
  Test 2: `cyc5` leaves the β = 0 range in 3 of 6 targets (H2O, CO, NH3), the rule needs 4: the schedule does not change the picture, β = 1e4 is not repeated.
- 2026-11-25, evening: the split shares planets between train, val and test (RESULTS, IDEAS "Data and split"). Not acted on yet; to be decided before step 5.
- 2026-11-25 19:59: grouped split run (seed 0) started; **the PC lost power after epoch 35** (~8 min at full load, GPU limit 409 W; Windows Kernel-Power 41). Resumed 2026-11-26
  00:11 from the checkpoint (Marco: no lower power cap). Then ~8 h queued at Marco's request: grouped seeds 1, 2, then step 5 (`runs/2026_11_26_ntrain_scan`, criteria above).
  New option `train.eval_every` (test in `tests_jax/test_train.py`; default 1 leaves runs and old checkpoints unchanged).
- 2026-11-26 09:53: queue finished, no interruption after the restart (00:11–09:53, 39 runs: 3 grouped + 36 scan). Evaluated with `runs/2026_11_25_grouped_split/checks/evaluate.py [seed]`
  and `runs/2026_11_26_ntrain_scan/checks/evaluate.py` (RESULTS, four entries of 2026-11-26). Grouped split: (A), (B) fail in 3 seeds, the planet overlap does not matter at full N.
  S1 holds only in the constant-steps arm (artifact of selection at the lr peak) → not found. S2 holds at N ≤ 10k in both arms (members over-confident). R: no β helps at N = 1k
  (β = 1e2 passed narrowly in one arm, the follow-up fails in both). Constant epochs is the better protocol for N ≤ 3k.
  Open: notebook section, STATE / HANDOFF (done), slides / notes.
- 2026-11-26 afternoon: notebook sections 10, 11, 11b; notes Section 11; slides 47 and 61 (backup), 44 and 48 updated.
- 2026-11-26 evening (Marco's request): explanations and figures for the extra σ network. Notebook: short explanations of coverage (section 5) and ENCE (section 6);
  new 8.0 (schematic of the two workflows, `head_workflow`), 8a (one spectrum, before vs. head, with controls), 8b (size of the parts; actual / claimed error from easy to hard).
  Notes Figs. 22–24, slides 45, 46 (main) and 62 (backup). Re-analysis of the existing head runs only (RESULTS 2026-11-26, last entry). Then committed with Marco's OK.
- 2026-11-26 late evening: **Marco's review** (below). Afterwards, at his request (not part of the slice results): defaults for new runs changed to
  the split by planet and 52 bins (**bug fix:** `bin_00`, 0.55 µm, was dropped by `index_col=0` in `source/IO.py`; the JAX loader now takes it from
  `spectra.csv` for `data.n_bins = 52`; old runs and checkpoints keep 51 bins and the random split, pinned in their configs); notes and slides no longer
  refer to the paper draft; notes: why the loss explodes with the long schedule (Section 11), what "repulsion did not help" means (Section 9).

## Review by Marco (2026-11-26, late evening)
- Rules fixed before the runs: fair (no strong opinion).
- Split by planet for the scan: agreed ("probably the best idea").
- Two training arms, the second added after one run: accepted. Marco: "constant learning rate is probably not the best for finding the best network,
  but it is the best for finding the effects we are interested in". Neither arm used a constant learning rate (both: warmup + cosine restarts; see the
  clarification of 2026-11-26 in HANDOFF). **Decided after the clarification:** from now on experiments use a **constant learning rate**, for comparability
  between runs; a decaying schedule (cosine or similar) only later, when the goal is the best model. A constant-lr control arm of the N_train scan is wanted
  (IDEAS). Later: check how the loss scales with the learning rate, as in Butter et al. 2026 (IDEAS).
- Repulsion: **not closed.** Marco does not understand the problem yet; to be worked on later. Note: all rules judged spectra like the training spectra;
  the test away from the training data is missing (IDEAS).
- `train.eval_every`: keep. Conclusions of step 5: accepted.
- Question on Fig. 26 A (notes) "why does the loss explode?": answered in the notes, Section 11 (all seeds at 1k and 3k, weakly at 10k: σ over-fits).

## Outcome
Closed 2026-11-26 with Marco's OK. Both questions are answered within the scope of the slice (simulated, noise-free spectra; all judged on spectra like the
training spectra):
1. **Without dropout the single networks are calibrated** (member pull widths 0.97–1.04, 3 seeds) and **more accurate** (RMSE −15 % for T to −62 % for CO).
   The plain ensemble (a) is too wide (pull 0.57–0.78) because the members' errors are only partly correlated; one factor per target (a+d) fixes the size
   (ENCE 0.06–0.15), the extra σ network (c+d) is slightly better still (test NLL lower in 18/18 pairs).
2. **Repulsion brought no gain on spectra like the training spectra**: loglik β = 1e2 … 1e5 and μ β = 1e3, 1e4 at full N_train (one seed per β; no β looked
   good enough to need more), loglik β = 1e2, 3e2, 1e3 at N_train = 1k (β = 1e2 with 3 seeds, both training arms). **Repulsion is not closed:** its main promise,
   a larger spread away from the data, was out of scope here and moves to [slice 006](006-repulsion-hold-out.md) (hold-out test).
Also found: dropout made σ 2–3× too wide (the reason for the slice); the planet overlap of the old split does not matter at full N_train; with fewer than
~10k training spectra single networks become over-confident and the ensemble spread grows only in proportion to σ_syst; comparisons across N need networks
selected at a comparable point of the learning rate schedule (hence the constant-lr decision above).
Results: RESULTS 2026-11-24 … 26. Notebook `notebooks/slice_005_no_dropout_repulsion.py`; notes `docs/notes/repulsive_ensembles.pdf` (Sections 8–12).
