# Ideas and open questions

Backlog. When an idea becomes concrete work, create a slice in `docs/slices/` and link it here.

## Uncertainty
- **Repulsion away from the training data (hold-out test done 2026-11-27, slice 006: repulsion on the training batch has no effect off the data; a typical error bar there ≈ 2× too small (hot, every target) and ≈ 4× for T in the band; next: repulsion at unlabeled points, item 3 of "Towards WASP-39b").** Every rule so far judged validation spectra, which are like the training spectra.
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

## Towards WASP-39b with good error bars (written 2026-11-26, slice 006 planning; order = proposed priority)
What we still need between "calibrated on simulated validation spectra" and "honest numbers for WASP-39b":
1. **Training schedule settled** (slice 006 A, stage 0 of the 12 h queue).
2. **Error bars off the training data** (slice 006 C, hold-out test). Includes: does a σ factor fitted on val still hold off the data?
3. **Transductive repulsion.** Repulsion now acts only on the training batch, where the members are pinned down by the data. Add a second set of *unlabeled*
   repulsion points: in the hold-out test the held-out spectra (inputs only), for the real application the WASP-39b observation and noise draws of it. Then the
   members are pushed apart exactly where we predict. Needs μ space (loglik space needs labels) and probably a fixed or robust bandwidth (μ 1e4 with the median
   heuristic collapsed in slice 005). A legitimate use of the target: its spectrum is known, its labels are not. Test inside the hold-out setup first.
4. **Butter et al. tests, done properly** (*Know What You Don't Flow*):
   - Evaluation module for all runs: pulls globally and in slices (each label's quantiles, the 1 % / 5 % extremes), coverage c_γ and calibration curves.
   - Injected *label* noise of known size (Sec. 3.1 analogue): add Gaussian noise σ_inj ∈ {0.02, 0.05, 0.1, 0.2, 0.5} (standardized) to the training labels; expect
     σ_syst² ≈ σ_syst,0² + σ_inj² and unit pulls against noisy test labels. A calibration test of the NLL head with a known answer. Cheap (one option in the loader).
     First step of the noise slice.
   - Learning rate (Sec. 3.2 / Eq. 33): start every η from the same converged ensemble, continue at constant η ∈ {1e-6 … 1e-3} for ~20 epochs, 0.1 quantile of
     σ_syst against √η with the η → 0 baseline subtracted. Our first attempt trained from scratch at constant lr and was not converged at small η. Needs an "init from" option.
   - N_train (Sec. 3.3): σ_stat ∝ 1/√N and σ_syst flat (done with cosine in slice 005; slice 006 B repeats it with the fixed schedule).
5. **Noise like the observation** (noise slice): spectral noise resampled every epoch with the per-bin error bars of WASP-39b; check calibration on noisy test
   spectra with the same noise. Without it, the noise-free networks see WASP-39b as out of distribution.
6. **Is WASP-39b in distribution?** Distance of the observation to the nearest training spectra (normalized), compared with the distances of test spectra;
   σ_stat of the observation compared with the test distribution. Features the simulator lacks: SO₂ at 4.05 µm (bin at 4.03 µm), clouds/hazes.
   Sensitivity test: mask the 4.03 µm bin (or retrain without it) and see whether the predictions move.
7. **Local calibration around the answer:** pulls and coverage on test spectra whose labels lie near the WASP-39b prediction, with the observation's noise added.
   The global calibration says little about this one corner.
8. **Which error bar we report:** σ_tot is too wide in distribution (pull 0.57–0.80), the global head or a val-fitted factor fixes that there; the choice should be the one that
   also holds off the data (point 2) and in the neighbourhood of the answer (point 7). Joint calibration of the 6 targets (χ² of the pulls) before reporting intervals.
9. JAX WASP-39b inference with all 52 bins; compare with Forestano et al. 2025 and published retrievals.
   **Rebinning (2026-12-02):** the historical TauREx-binned WASP-39b files match standard bin averages only in reversed (wavenumber) order, but the notebooks
   paired them with ascending wavelengths (`docs/plans/BinningIndependent.pdf`, Sec. 1; provenance unknown, files kept). For a new inference record bin order,
   edges and operator with the array; recover the published uncertainties and bin widths of the source spectra (Rustamkulov 2023, Powell 2024).
10. **Calibrate the spread on a simulated hold-out** (from the first hold-out runs, 2026-11-26): off the data σ_stat ranks the errors well (rank correlation
    with |error| ≈ 0.8) but is 2–8× too small. Fit one factor c per target in σ_tot² = σ_syst² + c σ_stat² on one held-out region (ood_val) and test on another
    region's ood_test (hot → band, band → hot, → co2). If c transfers, it is a cheap fix for the epistemic part; if not, the scale of the spread depends on the shift.
    Post-hoc on existing predictions, no new runs. Note: a factor fitted on normal validation spectra makes it worse off the data (it shrinks σ).
11. **Report errors in T ranges** (2026-11-26): the T RMSE over all spectra is set by the 2 % above 3000 K (RESULTS); use per-range numbers or the median |error|.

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
  *Implemented 2026-11-26 (slice 006 A):* `train.lr_schedule = "constant"`, default for new configs, old configs pinned; value scan in `runs/2026_11_26_constant_lr`.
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

## Binning-independent retrieval (carried over from slice 007, 2026-12-08)
- Slice 009 (done 2026-12-09): Stage 0a at R ≤ 100 passes with the layout pool and precision features (1M steps of 512). Left from it, each needs runs:
  - The final training R range (009 step 4; Marco to decide; JWST native resolution goes well above 100): the network does not generalize in the
    number of bins (fine up to ≈ 300), so the range must cover the application. R = 1000 means ≈ 3000 bins: GPU memory, maybe bin subsampling or a
    Perceiver-style encoder.
  - A revised Stage 0a protocol (009 step 5), fixed before its runs: train until the validation KL levels off (rule to write), 3 seeds, a new set F
    of ≈ 20 fixed layouts drawn before the run (some instrument-like), criteria per layout; A, C, D, E as before; 007 thresholds.
  - Loss spikes in long runs (gradient norms up to 1e18 in single members, contained by clipping at 100): find the cause before larger runs.
  - A schedule with more time at low lr (most of the gain comes as the cosine anneals); the oracle bin average together with the precision features (never run).
  - Then Stage 0b (nonlinear spectra), own slice.
- From slice 010 (done 2026-12-09):
  - The members' disagreement D (rms Mahalanobis distance of the member means, threshold = 95 % quantile on set A) as the out-of-range check for
    WASP-39b / Stage 1: flags 89 % at 500 bins, ≥ 97 % from 800, 1–3 % inside the range; weak for single bad spectra inside (55 %). Marco to decide.
  - TF32: `train0a` never sets `jax_default_matmul_precision`, so Stage 0a was trained in TF32 (`source_jax.run` uses "highest"). Set it (and retrain?)
    before the next Stage 0a runs; GPU inference must match the CPU evaluation.
  - Not done in 010 (offered): the worst spectra one by one, merge check E in detail, the learning curves of L.
- Stage 1 prerequisites, not done in 007: provenance of the TauREx-binned WASP-39b files (who, which call, units, order, edges); the Ariel Big Challenge
  planet table (R_p, R⋆, M_p per spectrum; who generated our 105,887 spectra); a sensitivity control (perturbations like linear vs top-hat rebinning on
  held-out simulated spectra, current JAX ensemble).
  **Found 2026-12-09 (slice 011 planning, web search):** our 105,887 spectra are the public ABC database (Changeat & Yip 2023, RASTI 2, 45; Zenodo 6770103,
  CC-BY-4.0, Level 1 3.8 GB + Level 2 3.2 GB); labels match its priors exactly. Forward model: TauREx 3, isothermal at T_eq, 100 layers 10–1e-10 bar,
  H2/He (He/H2 = 0.17), CIA, Rayleigh, clear, R = 10,000, ArielRad noise. Planet parameters and noise per spectrum in `all_data.csv` / `AuxillaryTable.csv`,
  `SpectralData.hdf5` (not opened yet). TauREx 3 and the ExoMolOP cross sections are public.
- Stage 3: identify the WASP-39b source data products (Rustamkulov 2023, Powell 2024), their bin widths and published uncertainties.
- Encoder for long spectra (native JWST resolution, thousands of bins): Perceiver-style latent cross-attention (plan Sec. 5), if Deep Sets is too slow or too coarse.

- **More training layouts (Marco, 2026-12-14, slice 013 review).** The realistic models (011, 012) train on a pool of 1M random layouts drawn once
  (seed 4000); 250k steps × 512 = 128M spectra → each layout seen ≈ 128×. Try more layouts: a larger pool (memory on the GPU) or fresh layouts
  drawn on the device. In the Stage 0a toy a 1M pool was about as good as fresh layouts (RESULTS 2026-12-09, KL 0.0125–0.0131 vs 0.0118, 90k steps,
  ≈ 46 reuses), so the gain may be small; check on set A / F and on layout types the pool never contained (Ariel, regular bins).
- **Calibration of the binning-independent model (postponed from slice 012, Marco 2026-12-12: accuracy first).** Gaussianized-prior targets
  u = Φ⁻¹(F_prior(θ)) per parameter (bounded posteriors in θ, NLL_θ with the Jacobian); 011 found log X 68 % coverage 0.62–0.65 on set A.
  Plan text in the 012 slice file at `5751d40`.
- **Again: compare with a model trained on one binning alone (Marco, 2026-12-12; for later).** Is the binning-independent model as good
  as a specialist on the specialist's binning? Existing reference: 011's SP (Ariel 52 bins only; old inputs, Deep Sets, 100k,
  `runs/2026_12_09_atmo_deepsets/out_first_sp_s0`): R̄ ariel 0.4155 vs the 012 Set Transformer 0.4174 / 0.4177 (−0.5 %; T 262 vs 259 K).
  For a fair comparison: specialists with the same encoder and the new inputs (Set Transformer on Ariel only), plus a plain fixed-input model
  (MLP / CNN on the 52 bins, as in the PyTorch models), at the same steps; possibly a second fixed binning.

- **Integrated gradients** (Marco, 2026-12-14; **moved to slice 014, step 4**): which parts of the spectrum (bins / wavelengths) drive each predicted parameter
  (mean and σ) of the Set Transformer. Attributions per input bin w.r.t. a baseline (flat spectrum at the mean depth?), averaged over test
  spectra per parameter; check against the known molecular bands of the generator (H2O, CO2 at 4.3 µm, CH4 3.3 µm, CO 4.6 µm, NH3).
  Works on any binning (attribution per bin, then mapped to λ). Own slice or part of an evaluation slice.

- **Slice 015, next (Marco 2026-12-15: "we should tackle this"; before the MCMC floor).** **The noise level carries planet information in our generator (slice 014, 2026-12-15).** In `source_jax/atmo/generator.py` the noise is
  σ_i = NOISE_C · δ_H · m · (photon, bin-width shape), δ_H ∝ the scale height, m in [0.5, 2] only, the shape fixed (5500 K star). So σ / c
  tells h = H / R0 up to a factor 4, and the network uses it: scaling only σ by 0.5 … 2 moves the predicted T by −0.11 … +0.14–0.17 z
  (≈ −75 … +110 K) and log X CO by +0.10 … −0.14 z (via μ); σ / 2 or a flat σ are out of range for most spectra (member disagreement).
  Real error bars (WASP-39b, ABC/ArielRad) do not follow this: the model may read a wrong T from them. Ideas: draw the noise level independently
  of the planet (wide log-uniform exposure, e.g. 0.1–10, or σ / c directly), randomize the noise shape over λ; check on the ABC noise
  (`AuxillaryTable.csv`) how σ relates to the planet there; repeat the σ-scaling test (`runs/2026_12_14_integrated_gradients/sigma_scan.py`)
  on the retrained model. Until then IG w.r.t. σ is not meaningful (every σ-only baseline is out of range). RESULTS 2026-12-15.

- **IG with a "same spectrum without H2O" baseline (to do later, Marco 2026-12-15).** In slice 014 the IG of log X H2O on the Ariel bins
  also sits on the 0.55 / 0.69 µm photometers (continuum level), not only on the H2O bands. Test: baseline = the same spectrum (same planet,
  θ, layout, σ) simulated with H2O removed (log X H2O at the prior minimum); IG then attributes only the H2O signal. Script base:
  `source_jax/atmo/attribution.py`, `runs/2026_12_14_integrated_gradients/`.

## Nine-gas PLATON database: address later (noticed in slice 018, steps 4 and 5, 2026-12-21; Marco)
Numbers and method: `docs/slices/018-nine-gas-data.md`, results of steps 3 to 5. All of it cancels when PLATON does the retrieval; it matters for **real data**.
- **Artificial jumps where opacities start:** C2H2 1.00, SO2 1.25, CS2 1.32 µm (≈ 1,000 ppm in one example with log C2H2 = -3). A network can recognise the gases by them.
  Options: leave out the bins around these wavelengths for real data; other line lists. Tell the supervisor.
- **Hot opacities too weak:** CS2 keeps 38 % of its band strength at 2000 K, 12 % at 3000 K; CH4, SO2, C2H2 35-46 % at 3000 K (rough test). Abundances of hot real planets
  would be overestimated. Options: other line lists, or no answer for these gases above some T.
- **Flat spectra:** 24 % of the planets have features < 30 ppm (Ariel bins), mostly those denser than 25 g/cm³ (20 % of all). Option: drop them (stored M_p, R_p); report results
  also for planets with a visible atmosphere only.
- **Extremely puffy planets:** for 1.7 % the largest depth is > 2 (R_p / R_s)², up to 6 R_p. Option: drop them by scale height / radius. A retrieval must use the same cut.
- **Top pressure:** 1e-6 bar for now; 1e-9 bar is better for real data (step 3). Waiting for the supervisor.

## Random layouts for the nine-gas database: to-do and choices to revisit (slice 018, 2026-12-21; Marco)
- [ ] **To-do for the trainer of the nine-gas network: draw the layouts beforehand** (a pool, already padded and with moved edges, as `runs/2026_12_21_nine_gas_loader/bench.py` does),
  not new for every batch: 48 ms per batch of 512 with `mixed_layout`, against 1.4 ms for the binning itself. To decide then: pool size, grouping by length (up to ≈ 1,500 bins).
- **The settings of `mixed_layout` are choices, not tuned; maybe revisit them** once a network is trained: 25 % real instruments (each equally likely), 20 % full range,
  shortest piece last / first wavelength = 1.4, R 0.5-300, R cap of instruments from 10. Things to look at: results per instrument against random layouts, 13 % of the
  layouts have at most 3 bins, gratings above R = 300.

## The Set Transformer of slices 011-015 before training on PLATON (Claude's review, 2026-12-22, slice 018)
Review of `source_jax/binning/model.py` and the 011-015 docs; no bugs found (attention masks, bounded Cholesky head and normalization are correct). The model choice
(Set Transformer on per-spectrum normalized inputs) is sound. Open before (or while) training it on the nine-gas database:
- [ ] **Gaussian head vs upper limits and degeneracies (most important).** 011 failed the upper-limit test (Q3: cov68 0.59-0.65, flat-topped log X posteriors cut at the
  prior bounds); 012-015 postponed calibration and kept "no mixture or flow head" (Marco, 2026-12-12). With PLATON it gets worse: nine gases from -9, 24 % of the planets
  with features < 30 ppm, the R_p / M_p / R_s ridge. The step 9 retrievals show it directly: undetected gases give broad one-sided posteriors ending at the prior bound,
  and R_p, M_p, R_s lie on a ridge (R_p ∝ R_s, M_p ∝ R_s) cut by the prior (`runs/2026_12_21_nine_gas_retrieval_timing/Readme.md`). One 10-13-d Gaussian (and the
  moment-matched ensemble, again one Gaussian) cannot represent this. Proposal: a flow or mixture head, or at least test the Gaussian head against these retrievals first.
- [ ] **Constants measured on the old generator** (0.5-7.8 µm, R ≤ 100, narrower depths): `LOGC_*`, `LOGS_*`, `SNR_SIGMA_REF`, `REL_W_CAP`, `LOGN_*` in `model.py`, and
  the position-encoding range (`lam_min`, `lam_max`, default the toy's 0.5-9.5 µm). For PLATON measure them again and set 0.2-29 µm; otherwise inputs leave their scaled
  range (PLATON depths reach 0.17, the old ln c had mean -6, sd 1.35).
- [ ] **Outputs and inputs:** 6 → 10 targets (+ 3 if R_p, M_p, R_s are predicted). Whether M_p, R_s become network inputs (018, open question 3) also decides how bad the
  degeneracy for the head is.
- [ ] **Revisit: M_p, R_s as network inputs** (Marco, 2026-12-22: not in the first PLATON network; probably added later, he asks the supervisor). Easy improvement:
  removes the R_p ∝ R_s, M_p ∝ R_s ridge of the 018 step 9 retrievals; the database stores both.
- [ ] **Revisit: MIRI MRS and NIRSpec gratings at full resolution** (Marco, 2026-12-22: for now inputs at R ≤ 300, high-R data binned down). Needs exact-edge test sets,
  high-R training layouts and an encoder that scales beyond a few hundred bins.
- [ ] **Instrument-realistic σ for the PLATON test sets** (018 step 8 uses σ = L × sqrt(R_bin / 100), flat over 0.2-29 µm, L = 10 / 30 / 100 ppm): σ per instrument
  and star (e.g. PandExo), larger in the mid-infrared. Also decides the training noise of the PLATON network.
- [ ] **Keep in mind for Ariel retrievals:** CO is close to the prior with the 52 Ariel bins (≈ 0 % of the planets visible); the model stays general (Marco, 2026-12-22).
- **Cost:** self-attention is quadratic in the number of bins: fine for a few hundred, not for the 15,000-bin layouts (R ≈ 3,000) without changes.
- **TF32** still open (Stage 0a was trained in TF32; slice 010): probably harmless with the normalized inputs, but unchecked.
- **Fixed test sets vs training range:** `mixed_layout` caps R at 300, the stored R = 5,000 was chosen for gratings (R ≈ 3,700). Fixed test sets with exact grating
  edges would be far outside the training layouts: test at R ≤ 300, or decide whether high-resolution training is a goal.

## Repulsive ensemble for the nine-gas network (Marco 2026-12-24; own slice, after 019)
- The nine-gas trainer has no repulsion. Repulsion needs joint training: five networks at once ≈ 13–14 h per 100k steps, plus the cost of the repulsion.
- Known: on the training batch no benefit (005, 006); at unlabeled spectra off the training data it helps (008; β was tuned on the judged region). So: repel at unlabeled spectra, e.g. like WASP-39b's.
- Reference: the plain five-network ensemble of slice 019 (single runs, seeds 0–4). Open: strength β, which unlabeled spectra, an off-data test for this network.

## Nine-gas training noise: measure the effect of curve and scatter (slice 019; Marco 2026-12-23)
- [ ] **If there is time.** Half of the training spectra get σ × smooth curve × scatter per bin (recipe: slice 019). The 50 % split and the sizes are guesses, the effect is unknown.
  Test: two one-member networks, equal except for the noise (plain rule only / half and half), on validation planets with (1) plain-rule noise = the cost,
  (2) curve + scatter noise = the gain, (3) WASP-39b's published σ on simulated planets = does it help on real error bars. Compare NLL and calibration. Training runs: ask first.

## Combined instruments in the training layouts: try later (slice 019; Marco 2026-12-23)
- [ ] The training layouts (`mixed_layout`) hold one instrument or one random grid each, never several instruments together. But the test set SOSS + G395H + LRS and WASP-39b (PRISM + LRS)
  are combinations. To try: half of the instrument layouts = random combinations of 2–3 instruments, as an option (set A was made with the default), **never exactly SOSS + G395H + LRS** (stays an unseen test).
  Question: does it help on the combined set and on real data, and does it cost anything on single instruments? Look first at how the 019 network does on `soss_g395h_lrs`.

## Later: autoregressive mixture head (slice 019; Marco 2026-12-23)
- [ ] After the Gaussian results. Needed for upper limits, flat posteriors and the prior limits. Explained in `notebooks/slice_019_design.py` (Appendix; longer version: 1.2-1.9 at commit `b0398a8`), prototype `runs/2026_12_23_nine_gas_head_check/ar_head.py`.
  Test: one member, same encoder, data and noise as the Gaussian; kept if validation NLL is ≥ 0.5 nats better.

## To-do: MCMC floor (not a fixed slice; Marco 2026-12-15)
- Reference posteriors by MCMC on the generator → the RMSE floor per parameter and the Set Transformer's gap to it (is the remaining
  error the floor or a shared bias?). Draft plan `docs/plans/mcmc_floor_draft.md` (written for slice 015, 2026-12-12). Best after the
  noise slice (a retrained model with planet-independent noise changes the floor).

## Paper
- **The paper draft (`Writeup/LaTeX/`) is stale** (Marco, 2026-11-26): its ensembles use dropout. Do not refer to it in notes or slides. A new paper is written
  once there are enough good results. Until then `docs/notes/repulsive_ensembles.tex` is the running document, updated with new findings.
  -> [slice 004](slices/004-paper-writeup.md)

- **Member disagreement D on the realistic models (slice 013, 2026-12-14):** with the threshold from set A (95 %), the final Set Transformer
  flags 17 % of the Ariel spectra and 23 % of the merged ones although their errors are small, while it flags 29 % at 800 bins and 77 % on C2.
  A threshold per layout type (or D relative to its value on in-range spectra of the same layout) might separate "unfamiliar binning" from
  "fixed layout the members treat a bit differently". Numbers: RESULTS 2026-12-14 (slice 013).

- **Noise follow-ups (slice 015, 2026-12-16):**
  - Training σ shapes with a flat / falling red σ (JWST PRISM-like): WASP-39b's σ is 4–5× below the ABC shapes from 2 to 5.4 µm (relative
    to 1.5 µm), and this puts every model out of range (`runs/2026_12_16_wasp39b_real_sigma/window_swap.py`). Options: shapes from real
    JWST σ curves (PRISM, NIRSpec G395H, NIRISS SOSS, MIRI LRS), or ABC shapes × a stronger negative tilt. Needed before WASP-39b's T,
    CH4 or CO can be read.
  - R̄ vs SNR (binned by σ_ref): where does the model stop being useful? (015 plan step 4, not done.)
  - Long D tail on the new noise (D_flag ≈ 1.0 vs 0.36 on the old noise; 21–25 % of ariel_n flagged): SNR, shape, or layout?
  - The new models' T shift on the old noise (ariel, k = 0.5: −0.10 z) while A is unaffected.
  - IG w.r.t. σ; the 250k recipe on the new noise.
