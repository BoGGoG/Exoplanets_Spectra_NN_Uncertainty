# Ideas and open questions

Backlog. When an idea becomes concrete work, create a slice in `docs/slices/` and link it here.

## Uncertainty
- **Repulsion away from the training data (not closed, Marco 2026-11-26).** Every rule so far judged validation spectra, which are like the training spectra.
  Repulsion should matter most where the networks are not pinned down. **To do (Marco, 2026-11-26): the hold-out test.** Hold out a region of parameter space
  (e.g. the hottest planets, or the highest abundances) from training, train with and without repulsion, and check on the held-out spectra whether σ_stat grows
  there and whether the error bars there are right (pulls, coverage). Criteria fixed beforehand. -> [slice 006](slices/006-repulsion-hold-out.md) Also: compare the networks at points away from the
  training spectra (Fig. reptoy of the notes), fixed or robust bandwidth. First understand the problem better (Marco).
- **Noise (next slice after the current work, Marco 2026-11-26):** first one fixed noise level, then a scan of noise levels (how do σ_syst, σ_stat, calibration,
  "no dropout" scale with noise?), then realistic per-bin noise (e.g. from the WASP-39b error bars).
- **Repulsive deep ensembles** (D'Angelo & Fortuin 2021): function-space repulsion should increase the
  epistemic part, which is small now. -> [slice 002](slices/002-repulsive-ensembles.md)
- Calibration: coverage is far above nominal. Try post-hoc variance scaling (fit on val), and report
  calibration curves / PIT histograms / interval coverage at several levels.
- Likely explanation (Bahl et al. 2026, 2509.00155): with noise-free simulated data, model error dominates, and averaging
  member sigma^2 over-estimates the uncertainty of the ensemble MEAN. Fix: a globally learned sigma_syst head (slice 002 item 6c).
- Investigate why sigma is overestimated. Possible causes: heavy-tailed errors (outliers at T > 3000 K),
  NLL alpha, SWA.
- Compare to the Forestano et al. 2025 uncertainty numbers on the same metrics.
- More calibration plots for the slice 002 notebook (sections 6-9 already have the reliability diagram,
  binned bias/pull/coverage profiles, PIT + Q-Q, calibration vs sharpness):
  - Grid of pull widths: rows = target whose pulls are shown, columns = variable binned on (6x6 small multiples,
    or a heatmap bins x targets coloured by log(pull std)), to see every slice on one screen.
  - Spread vs error for the epistemic part: reliability diagram with sigma_stat instead of sigma_tot against
    |mu_bar - y| (or the member errors). The direct test of whether repulsion makes the spread informative;
    overlay the beta values.
  - Correlations between targets: the model predicts independent sigmas per target. Check the 6x6 correlation
    matrix of the pulls (e.g. H2O vs CH4, T vs abundances), and the joint calibration via the sum of squared
    pulls against chi^2 with 6 dof. Strong correlations -> consider a full-covariance (Cholesky) head.
  - Members vs ensemble: calibration curves of each member alone (thin lines) next to the combined ensemble,
    to show how averaging the member sigma^2 makes the ensemble too wide.

## Data and split
Found 2026-11-25, numbers in RESULTS (last entry of that day). The first point was tested on 2026-11-26 (below); the others are open.
- **The split is by spectrum, not by planet.** 99.5 % of the test spectra have their T value (most likely: their planet) in train. Test metrics describe new compositions on known planets;
  a network could partly recognize the planet, mainly for T. The size of the effect on our networks is not known. Applies to all results so far (PyTorch, JAX, quantum) and to the paper.
  - Test: second split grouped by T (whole T values held out, for val and test), one β = 0 ensemble without dropout (about 25–30 min), compare RMSE, pulls, σ_stat and σ_stat/σ_syst
    with `2026_11_24_nodropout/out/beta0_seed*`. Keep the current split for comparability. Fix the criteria beforehand.
  - N_train scan: a random subset also changes the planet overlap (15 % of the test spectra have their T in train at N = 1k, 39 % at 3k, 82 % at 10k, 99 % at 30k), so it mixes "fewer spectra" with "fewer planets".
    Do this test, or decide against it, before the scan. Options: grouped test set for all N, or subsets that keep the planets.
  - *Done 2026-11-26* (RESULTS): grouped split, 3 seeds: no measurable effect at full N_train (RMSE ratio 0.91–1.08, pulls unchanged). The N_train scan used the grouped split.
    *Default for new runs since 2026-11-26* (Marco): `source_jax.run` uses `split = "grouped"` unless the config says otherwise; older configs pin `"random"`.
  - Forestano et al. 2025 use a "random subset" of 60,000 with 80/20; whether grouped by planet is not stated in the parts read.
  - WASP-39b: could the simulated set contain a planet like it (similar T, size)? Marco (2026-11-26): it could, but probably does not. Not checked; low priority.
- **`bin_00` is dropped by accident** (`index_col=0` in `source/IO.py`; 0.55 µm, if the bins follow `wavelengths.npy`). Consistent with the WASP-39b inference.
  *Fixed for new runs 2026-11-26* (Marco: fix it, keep the old models): `data.n_bins = 52` (default of `source_jax.run`) takes it from `spectra.csv`; old configs pin 51.
  The PyTorch code and its WASP-39b inference stay at 51 bins. A future JAX WASP-39b inference must use all 52 bins of the observation (not `x_obs[:, 1:]`).
- **599 T values occur only once** (the others mostly 17–19 times; 598 of the 599 are in the first 6,170 rows of `labels.csv`). Reason unknown; they could be single planets or a different T for a known planet.
- Label scaler is fitted on train + val (as in PyTorch): a small leak of validation, not of test.
- New paper (later): describe the planet structure of the data and the split by planet.

## Models / training
- **Learning rate schedule (noted 2026-11-25; tests 1 and 2 done 2026-11-25, see RESULTS: 3 of 6 targets, the rule needs 4, so closed).** All JAX ensembles use the PyTorch schedule: AdamW (wd 0.01), lr 1e-3, 3 warmup epochs
  (lr 0 in epoch 0), cosine restarts after epochs 17, 39, 72, peaks × 0.6 each (1e-3, 6e-4, 3.6e-4, 2.2e-4), 123 epochs. From the `history.jsonl`
  of slices 002 and 005 (β = 0, mean of 10 members):
  - *Not converged.* Val NLL at the cycle ends (epochs 17 / 39 / 72 / 122): dropout −15.62 / −16.55 / −17.23 / −17.75; no dropout (seeds 0–2) −23.2 / −25.1 /
    −26.1…−26.4 / −27.0…−27.2. The last cycle still gains 0.7–1.05 (dropout 0.52), about 17–26 × the 0.04 seed spread used to judge β. So the NLL level, and
    possibly the remaining spread and calibration, depend on the schedule length. The members' best epochs are the last ones (119–122).
  - *Comparisons within slice 005 are fair* (same schedule, epochs, seeds), but "no β helps" is a statement about this schedule. Open: does repulsion have time to act,
    or does the decay freeze the members before it can? In the loglik runs at β = 1e3, 1e4 the bandwidth h doubles to triples after the restart at epoch 73
    (65 → 206, 74 → 141) and falls back by the end (67, 76): part of what the kernel sees at high lr is optimizer noise, as with dropout but weaker. Not tested.
  - *Spikes follow the first lr peak.* In runs with β ≤ 1e4 and the head runs all loss spikes (one member, train NLL up to 3e5) are at epochs 7–8 (lr ≈ 8e-4),
    and only in seed 0 runs; at β = 1e5 at epochs 4–7 plus a few at restarts (20, 22, 87). Suspect: lr 1e-3 is at the edge of stability here.
    *Corrected 2026-11-25 (schedule tests):* spikes occur in seeds 0–2, at epochs 5 and 7 and after the restart (epoch 19), and at nine epochs of `onecos198`;
    the same seed and early schedule spikes at different epochs, so they are not reproducible. 3e-4 and warmup 10 did not spike (one seed each).
  - Tests, in this order: (1) same 123 epochs, but a lower peak (3e-4) or a longer warmup: do the spikes vanish? (2) about twice the epochs, or one long cosine:
    how much NLL, pull width and σ_stat/σ_syst change, 3 seeds at β = 0; (3) only if (2) changes the picture, repeat β = 1e4 in loglik and μ (it did not).
  - Open: a lower peak lr gives a better NLL but a worse RMSE (3e-4: T 83 vs 59 K); 198 epochs over-fit (member pulls 1.04–1.11).
  - For the N_train scan (slice 005 step 5): cycle lengths and warmup are in epochs, so with fewer spectra the number of gradient steps per cycle shrinks too.
    Decide "constant epochs or constant steps" together with the schedule.
    *Done 2026-11-26:* both were run. Constant steps selects members at the lr peak for N ≤ 3k and fakes a growing σ_stat/σ_syst; the 123-epoch schedule is better there.
- **Constant learning rate from now on** (Marco, 2026-11-26): for comparability between runs; a decaying schedule (cosine or similar) only later, when the
  goal is the best model. Needs: a `train.lr_schedule = "constant"` option in `source_jax/train.py` (today only cosine with restarts) and a choice of the value
  (1e-3 showed loss spikes early on; 3e-4 had no spikes and a better NLL but a worse RMSE with the cosine schedule, one seed each: RESULTS 2026-11-25).
  Older configs must then pin the cosine schedule if the default changes.
  - **Constant-lr control arm of the N_train scan** (Marco's choice (b)): e.g. N = 1k, 3k, 30k (and all) at one or two learning rates, 3 seeds; does
    σ_stat/σ_syst stay flat in N, are members still over-confident at small N? Could be combined with the next item.
- **Loss against learning rate** (Marco, 2026-11-26): check how the loss scales with the learning rate, as in Butter et al. 2026 (*Know What You Don't Flow*,
  `references/`), as a test of the training.
- **Members over-confident with fewer training spectra** (2026-11-26, N ≤ 10k: member pull width 1.1–1.6). Untested remedies: a variance floor, a per-target factor on the member σ
  fitted on validation, early stopping on the validation pull width. **Very low priority** (Marco, 2026-11-26).
- Hpopt: old studies selected on the test set, and `get_best_model_from_trials` picks the largest model in the best-q quantile (Marco: from playing around).
  **Not rerun now** (Marco, 2026-11-26). If hpopt is done again: select the best trial by validation loss.
- CNN padding `3*dilation` is independent of kernel size; for a new model version, use proper "same" padding.
- More data at T > 3000 K, or reweighting, since performance there is worst.
- Per-spectrum normalization is ill-conditioned in float32 for nearly flat spectra (std/mean down to ~1e-4,
  ~0.5% of test spectra with < 1e-3): rounding changes outputs by up to ~3e-3 (standardized). Option: compute
  the normalization in float64 on the host, or normalize by a robust scale. Would change model behavior (new version).
- The legacy inference script loads ensemble members in `os.listdir` order, so member i in
  `ensemble_predictions.npz` is not checkpoint i (ensemble statistics unaffected).

## Quantum track
**Parked** (Marco, 2026-11-26).
- Rerun the QGRU vs own QRNN vs GRU comparison with the fixed QGRU. -> [slice 003](slices/003-rerun-qrnn-comparison.md)
- Make the ablations fair (same input mapping and noise in the quantum and NoQ variants).
- Parameter-matched classical baselines.

## Paper
- **The paper draft (`Writeup/LaTeX/`) is stale** (Marco, 2026-11-26): its ensembles use dropout. Do not refer to it in notes or slides. A new paper is written
  once there are enough good results. Until then `docs/notes/repulsive_ensembles.tex` is the running document, updated with new findings.
  -> [slice 004](slices/004-paper-writeup.md)
