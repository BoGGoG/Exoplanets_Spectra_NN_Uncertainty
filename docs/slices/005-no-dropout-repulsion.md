# 005: Ensembles and repulsion without dropout
Status: in progress | Created: 2026-11-24 | Depends on: 002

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
- [ ] **Step 5: N_train scan** 1k, 3k, 10k, 30k at β = 0 and the best β. To settle before: constant epochs or
      constant gradient steps (β/N_train also changes with N), and the split: random subsets also change the planet overlap
      between train and test (15 % at 1k, 99 % at 30k; IDEAS, "Data and split").
- [ ] Notebook, RESULTS, STATE, HANDOFF; correct slide 10 of `docs/slides/repulsive_ensembles` (dropout is no longer only a hypothesis).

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

## Outcome
(open)
