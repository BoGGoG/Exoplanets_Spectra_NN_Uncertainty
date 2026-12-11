# 011: A simple spectrum generator in the right ballpark, for the binning-independent model
Status: **done** 2026-12-11 (Marco: "let's close this slice") | Created: 2026-12-09 | Depends on: 009, 010 | Branch: `slice-011-realistic-generator` (worktree `../Exoplanets_Marco_011`, from `main` at `1de3e61`)

## Goal
A cheap generator of transmission spectra with **the same parameters and ranges as the simulator data** (T, log X of H2O, CO2, CH4, CO, NH3)
on **any binning** in Ariel's range (0.5–7.8 µm), whose spectra are only roughly right (band positions, feature sizes, depth levels). No real
simulator, no opacity data (Marco, 2026-12-09: "something that generates data that is kind of in the correct ballpark … until we get access to the
correct simulators"). With it, continue the binning-independent Deep Sets model of slices 007–010 on data with the real problem's structure:
six targets instead of the toy's (r, a), many binnings as in 009.

## Decisions (Marco, 2026-12-09)
- Network: the **Deep Sets model** (binning line), not the 52-bin CNN.
- Targets: the **six** (T, five log X); R_p is a nuisance, not an output.
- Wavelength range: **Ariel, 0.5–7.8 µm**, with different binnings (random layouts as in 009; the Ariel 52 bins as one test layout).
- No TauREx or other simulator, no opacity downloads in this slice.

## The model
One formula per spectrum: the isothermal, isobaric transit radius (Heng & Kitzmann 2017, MNRAS 470, 2972; within ≈ 10 ppm of full
calculations for real opacities), with **made-up but physically placed cross sections**:
- R(λ) = R₀ + H [γ + ln(P₀ κ(λ) / g · √(2π R₀ / H))],  depth = (R(λ) / R⋆)²,  H = k T / (μ m_u g),  g = G M_p / R₀²,  μ = 2.3, γ = 0.577.
- κ(λ) = Σ_k X_k σ_k(λ, T) / (μ m_u) + Rayleigh (H2, ∝ λ⁻⁴) + a smooth H2–H2 / H2–He continuum (stand-in for CIA).
- σ_k: a few Gaussian bands per molecule (in log λ) at the real band centres, with rough peak cross sections and a line ripple (as the 0a template);
  bands widen and weaken a little with T. Centres (µm): H2O 0.94, 1.14, 1.38, 1.87, 2.7, 6.3 · CO2 2.0, 2.7, 4.3 · CH4 1.7, 2.3, 3.3, 7.7 ·
  CO 2.35, 4.6 · NH3 1.5, 2.0, 3.0, 6.1. Peak strengths tuned once (step 2), then frozen (version tag in the code).
- What makes the real problem hard is in it: saturation (radius–abundance degeneracy), feature size ∝ H (T vs abundance), upper limits for small X,
  overlapping bands (H2O / CO2 / CH4 near 2.7 and 3.3 µm, CO / CO2 near 4.5 µm).
- **Parameters, as in ABC** (our data): log X_H2O ∈ (−9, −3), CO2 (−9, −4), CH4 (−9, −3), CO (−6, −3), NH3 (−9, −4), uniform in log X;
  T from the empirical T distribution of our 105,887 labels (100–5500 K). Nuisance per spectrum (not outputs; the network averages over them, as
  with our data): R_p, M_p, R⋆ from simple distributions around hot Jupiters to sub-Neptunes.
- **Fine grid and binning:** log λ, 0.5–7.8 µm, a few thousand points (fixed by the convergence test of step 1); bin averages by the existing
  operator (`source_jax/binning/operator.py`), so every layout of 009 works.
- **Noise:** σ_i = σ_ref √(Δλ_ref / Δλ_i) · m · s(λ), with a slow rise to the red s(λ) (fewer stellar photons) and the exposure factor m of 0a;
  ppm level like Ariel Tier 2. Optional switch: grey cloud deck (R ≥ R₀ + H ln(P₀/P_c)), off by default (our data are clear).
- **Speed:** one log of a weighted sum and one binning per spectrum: microseconds; fresh spectra every batch on the GPU (no pool needed, to check).
- Not in it: real opacities, line shapes, pressure dependence, CIA ∝ P², T–P profiles, chemistry, stellar contamination.

## Plan (each step with Marco's OK)
- [x] 1. **Generator** `source_jax/atmo/` (band table, formula, nuisance and noise draws, batched on the GPU) with tests: grey opacity gives a flat
  spectrum; Rayleigh slope dR/d ln λ = −4H; in a saturated band ×10 in X lifts R by H ln 10; a constant spectrum stays constant when binned;
  fine-grid convergence. Timing: making a batch of 512 spectra on random layouts must cost well below one training step (≈ 16 ms now).
- [x] 2. **Ballpark check against our data** (on the Ariel 52 bins, no download; our 105,887 spectra): per-bin quantiles of the depth, feature
  sizes (max − min per spectrum), and mean spectra of label slices (high vs low H2O, hot vs cool) side by side. Tune the band strengths once so the
  orders of magnitude agree, then freeze them. Compares distributions, not single spectra (our data's R⋆, M_p are not available locally).
- [ ] 3. **Deep Sets model on it:** model L of slice 009 (layout pool, precision features; TF32 off, matmul precision "highest"), d_out = 6,
  full-covariance Gaussian head, trained on random layouts with R ≤ 100 in 0.5–7.8 µm. Test sets: random layouts, the Ariel 52 bins, merged bins,
  layouts beyond the training range. No exact posterior any more: read accuracy (RMSE vs true θ, against the prior) and the calibration curves
  against the true θ, upper limits (small X), and the member disagreement D. The reading rule is written down before the run.
- [ ] 4. Notebook `notebooks/slice_011_toy_generator.py`, **built like the slice 010 notebook** (Marco, 2026-12-09: "quite good, orient
  ourselves there"): a short section 0 on how the data are generated (formula, bands, prior, noise, layouts; bullets, LaTeX, no code), then
  sections with one chart and a few bullets each: example spectra next to our data, the ballpark check, timing, accuracy and calibration, member
  disagreement, summary and questions. Open estimate markers, chart checks by rendered SVGs, HTML export.
- Optional, later: a reference posterior by nested sampling for a few spectra (the likelihood is cheap), if exact comparisons are needed;
  then a new network structure (flow head, attention encoder) in its own slice, depending on what step 3 shows.

## Reading rules for step 3 (fixed 2026-12-09, 14:15, before the runs; Marco: "commit and start runs, but first runs so that we have first plots in 1–2 hours")
Code: `source_jax/atmo/train.py` (model L machinery of `train0a`; model option `y_mode = "relative"`: tokens see y / c − 1 and σ / c with c the
spectrum's mean depth, log c goes into ρ; d_out = 6; matmul precision "highest"), `source_jax/atmo/evaluate.py` (test sets and metrics, CPU).
Run `runs/2026_12_09_atmo_deepsets/`: model L settings (precision features, 2 × 256, cosine 2e-3 → 1e-5, clip 100, EMA 0.9999, keep_best by
validation NLL, checkpoints), pool of 1M layouts (4M does not fit next to the other job; each layout reused ≈ 500×, model L ≈ 128×;
validation and test layouts are fresh, so overfitting to the pool would show), θ / planet / noise fresh every batch. Three runs in parallel:
**G s0, G s1** (general: random layouts, R ∈ [0.5, 100], 0.5–7.8 µm) and **SP s0** (specialist: the same network trained only on the Ariel
52 bins; the reference "what this network gets when it does not have to be binning independent"). Steps: 1M each (≈ 8 h: three runs in parallel take ≈ 28 ms per step each, measured 2026-12-09; one alone 22 ms; peak GPU memory
21.4 of 24.5 GB with the other job's 7 GB).
Test sets (`evaluate.py`, fixed seeds): A (5000, training distribution), ariel (5000, Ariel 52 bins), merged (the ariel spectra, pairs merged),
C (R 150–300), C2 (R 300–1000), S (bin scan 1–1200 bins, same 500 θ). Metrics in prior-standardized units; ensemble = moment-matched mixture.
- **Q1 calibration (A and ariel, G both seeds).** 1D coverage of every parameter within ±3 pp of 68.3 % and ±2 pp of 95 %, joint χ² (6 d.o.f.)
  68.3 % within ±3 pp → *calibrated*. Otherwise *miscalibrated* (name the parameters and the direction: too narrow / too wide).
- **Q2 cost of binning independence (ariel set, G vs SP).** ΔNLL = NLL(G) − NLL(SP) per spectrum, RMSE ratio G / SP per parameter.
  Both seeds ΔNLL ≤ 0.1 and every ratio ≤ 1.05 → *no cost* at this budget; ΔNLL ≤ 0.3 and every ratio ≤ 1.15 → *small cost*; otherwise
  *large cost* → longer training or the encoder (attention) before Stage 1. If SP's validation NLL still drops by > 0.05 over the last 20 %
  of the steps, both are undertrained: the comparison holds at equal budget only (said so in the verdict).
- **Q3 upper limits (A, lowest third of each log X range by the *predicted* value; G both seeds).** 68 % coverage within ±5 pp and
  |mean pull| ≤ 0.2 for every molecule → the Gaussian head is good enough for upper limits; otherwise → a non-Gaussian head (mixture or flow)
  is the next network change. *Amended 2026-12-09 (Marco's OK): grouped by the predicted value (`strata_pred`), not the true value; the
  true-value grouping is information only (an exact posterior fails it, see the log).*
- **Information (no verdict):** RMSE / prior sd per parameter on ariel (what the model extracts at this noise); merged vs ariel (NLL should
  be worse, calibration as Q1); C, C2 and the scan S beyond ≈ 275 bins (the training maximum over the full range); D: flagged fraction
  beyond the range (threshold = 95 % quantile on A) and on ariel; Spearman(D, error); training curves and loss spikes.
- Seeds on different sides of a threshold → *unclear*; a third seed before any conclusion.
- **First look first (Marco):** the same three runs with 150k steps (≈ 70 min + compile + evaluation; cosine over 150k, eval every 5k), tag
  `first` (`out_first_*`). Read by the rules above, but the verdict is *preliminary*; the 1M runs (tag `step3`) give the verdict.

## Scope
- In: the generator, the ballpark check, the Deep Sets training on it, the notebook.
- Out: real simulators and opacities, the 52-bin CNN, R_p as an output, new network structures (after step 3), WASP-39b.

## Definition of done
- Generator with tests and a frozen version; ballpark check shown; model L trained on it and evaluated; RESULTS entries; Outcome.
- marimo notebook `notebooks/slice_011_toy_generator.py` (`marimo check` clean, HTML export).

## Log
- 2026-12-09, afternoon, **step 3 prepared, not started** (Marco: "the notebook looks good and is close enough. Start with step 3"):
  - `binning/model.py`: options `y_mode = "relative"` and `lam_min` / `lam_max` (defaults = the toy, so Stage 0a checkpoints compute exactly
    as before; full JAX suite passes). Scales measured on 4000 generator spectra: y / c − 1 sd 0.068, σ / c median 0.014, ln c −6.0 ± 1.35.
  - `atmo/train.py` (training on the generator, specialist option), `atmo/evaluate.py` (test sets, metrics), `tests_jax/test_atmo_train.py`
    (8 tests: depth level enters only through log c, padding ignored, pools, merge = binning on the merged layout, metrics, tiny run).
  - Smoke runs (scratch, not kept): 6000 steps alone, val NLL 2.76 → −0.36, RMSE / prior sd 0.65–0.85 after 6k steps; loss spikes
    as with model L (clipped 0.02–0.08 % of steps). Small evaluation runs end to end (≈ 30 s on the CPU).
  - Reading rules drafted above; run `runs/2026_12_09_atmo_deepsets/` ready (config, `run_batch.sh`, Readme).
- 2026-12-09, 14:15 (Marco: "Yes, commit and start runs, but let's make the first runs so that we can have some first plots in 1-2 hours"):
  rules fixed, step 3 code committed; first-look batch (150k steps, G s0, G s1, SP s0) started.
- 2026-12-09, 14:00–14:40, **first look restarted twice (training instability of G; SP always clean):**
  - v0 (13:55, `out_v0_first_*`, stopped 14:02): G s0 NaN before step 5k, G s1 batch losses up to 1e28 (gradient norms inf). Causes: (1) the
    relative precision weight w has a long tail (max per spectrum: median 2.5, 99.9 % 1.6e4, max 1.5e6; toy < 11) → **w squashed** in relative
    mode, w / (1 + w / 100); (2) **bug** in the shared per-member clipping (`train0a`): a non-finite norm gave scale 0 and inf × 0 = NaN in the
    weights → `clip_members` skips that member's update instead (finite gradients: bit for bit as before; Stage 0a unchanged).
  - v1 (14:09, `out_v1_first_*`, stopped 14:34 at 40k, Marco: "stop them, fix it and restart"): G s0 batch losses up to 4e15; in G s1 one
    member degenerate (all diag L at the floor 1e-3, off-diagonals 134–849, |μ| up to 1800; NLL = inf on every spectrum, every update skipped).
    Cause: the free 6 × 6 Cholesky factor. Fix: **bounded head** (`SetConfig.head = "bounded"`, forced for the generator): L = D U, unit
    lower-triangular U with |U_ij| < 10 (2-d correlation up to ≈ 0.995).
  - v2 (14:39, 100k steps so that the first plots come in ≈ 1 h): G s0, G s1, SP s0 with both fixes.
  - **Q3 as fixed is flawed (amendment approved by Marco, 2026-12-09, 16:00):** grouped by the *true* value, an exact posterior also fails (shrinkage to the
    prior mean; Bayesian intervals have nominal coverage on average over θ, not at fixed θ; `test_strata_by_prediction_are_calibrated_for_an_exact_posterior`
    shows it on a conjugate Gaussian). Proposal: group by the *predicted* value (`strata_pred` in `evaluate.py`; same thresholds), the
    true-value grouping as information.
- 2026-12-09, 16:00–16:45, **Q3 amendment approved** (Marco: "Q3 amendment OK"; rule text above, `read_rules.py` labels, `rules_first.txt`
  rewritten; verdicts unchanged). **Notebook 4.5 / 4.6** (Marco: examples as in slice 009 section 10; pulls against a Gaussian as in the
  papers): test spectra regenerated exactly as in `evaluate.build_sets` (θ identical to the saved arrays) with the predicted marginals over
  the prior range; pull histograms against N(0, 1) (Bahl 2025 / 2026, Butter 2026), globally and per predicted third. Readings (first look):
  log X pulls flat-topped with cut-off tails (posteriors end at the prior bounds); T with a long tail to hot planets (worst spectra of A:
  T 4200 / 5100 K predicted ≈ 1400 ± 450 K, and a false CO2 detection). marimo caps the output per cell: chart data rounded, ≤ 3 examples per cell.
  Then (Marco): 15 typical examples of set A (three cells of five); committed with Marco's OK.
- 2026-12-11, 23:30: notebook dropdown shows the 250k branches (default; training curve joins the parent's stable phase), readings and
  summary updated; HTML export. Marco: "I think we need to improve the model in the future" → candidates in the handoff (non-Gaussian
  head, capacity for the G − SP gap, hot planets / range). Committed with Marco's OK.
- 2026-12-11, **200k test healthy, then decay branches instead of the blind 1M run** (Marco: "why don't we decrease the lr faster ...";
  "implement the branch option and run the decay branches"): 200k test: no rescue, member spread ≤ 0.35, EMA −1.11 / −1.00 / −5.27.
  Fix committed (`7bcbb9e`). Branch option (`train.branch_from`, `branch_steps`: start from another run's checkpoint, linear decay from its
  lr; parent untouched; 1 test). Branches 200k → 250k (23 min): validation −1.295 / −1.194 / −5.334 vs first look −1.240 / −1.159 / −5.338;
  Ariel gap G − SP 0.77 → 0.68; calibration unchanged; C2 much worse (RESULTS 2026-12-11). Notebook section 4.0 (training stability:
  member NLL, clipping, gradient norms, diverged vs fixed).
- 2026-12-10, 09:00–10:40, **fix A + B implemented, 200k test started** (Marco: "implement A + B and run"):
  - A: `SetConfig.min_diag` 1e-3 → 1e-2 (config); robust tail of the training loss, `gaussian_nll(..., q_cap)`: the squared Mahalanobis
    distance q enters as q_cap (1 + ln(q / q_cap)) above q_cap = 50 (value and slope continuous; gradient of the q term × q_cap / q);
    validation / selection / evaluation keep the exact NLL. Off by default (`q_cap=None`: bit for bit as before; Stage 0a unchanged).
  - B: member rescue in `atmo/train.py` (`rescue_margin` 1.0, `max_rescues` 5): at each evaluation a member with non-finite val NLL or
    more than the margin above the members' median is rolled back to its last healthy state (weights, Adam moments, EMA; snapshot in the
    checkpoint); logged as `rescue` in history.jsonl. `--stop-at STEP`: checkpoint and exit 3 at that step.
  - 4 new tests (cap exact below / log above / gradient scale / off = old formula; sick rule and per-member merge; rescue + crash-resume =
    uninterrupted; stop-at). Full JAX suite passes.
  - Old outputs renamed `out_diverged_*` (+ `out_diverged_code_step3`, `batch_diverged_step3.log`). Test: tag `step3`, the 1M config
    with `--stop-at 200000` (10:28, ≈ 1.6 h). First evaluation (10k): train NLL +0.22 / +0.23 / −3.98 (diverged runs: +74 / +5.2 / −3.9),
    largest gradient norm 306 / 72 / 146 (1e9 / 7e7 / 1.5e3); val NLL −0.55 / −0.46 / −4.77 (as before).
- 2026-12-10, 07:15–08:30, **1M runs (tag `step3`) stopped by a Windows Update restart at 02:29, and diverged before that** (diagnosis,
  Marco: "do the diagnosis first, then propose a fix"; scripts `runs/2026_12_09_atmo_deepsets/diag/`):
  - Stop worked as built: SIGTERM at the shutdown, all three checkpointed (G s0 494k, G s1 492k, SP 484k steps). Restart = Windows Update
    (`MoUsoCoreWorker` / `TrustedInstaller`, event 1074), not a crash.
  - **Members die one by one from ≈ 80k steps** (lr still ≈ 2e-3; cosine over 1M): G s0 1 of 5, G s1 2, SP 3. Best validation NLL in the
    run (G −0.94 / −0.87 at 80–110k, SP −5.09 at 70k) is worse than the first look (−1.24 / −1.16 / −5.34); at 480k the ensembles are at
    +0.47 / +1.0 / +41.7. Resuming cannot heal the dead members.
  - Not the data: 51,200 training-like spectra scored with the healthy best checkpoint have no extreme NLL (max ≈ 100), no c ≤ 0, y/c in
    0.7–1.5. The explosions come from the *training-time* network: batch-mean train NLL 1e4–1e15 from ≈ 60k on while validation is fine.
  - Weights grow: hidden / output layer norms 2–3× / 5–10× from the best checkpoint to now (weight decay 1e-4 × lr is negligible).
    The network gets sharper → more overconfident outliers (σ at the floor 1e-3, |U| up to 10 → NLL up to 1e19+) → clipped spikes, each a
    full Adam step in one outlier's direction → feedback. The first look never got there: its lr was ≤ 2e-4 by 80k.
  - Two terminal states, both permanent: (a) |μ| up to 4e4 with every σ at the floor → float32 gradient inf → every update skipped
    (the skip rule of 2026-12-09) → frozen, Adam ν decays to 0 (SP m0, m4); (b) collapse to the prior: μ = 0, L = I for every input, NLL
    exactly 3.0, gradient ≈ 0 (G s0 m3; G s1 m1, m3).
- 2026-12-09, 17:45, **GPU memory before the 1M runs:** ≈ 9.8 GB in use after Marco closed the marimo kernel; no Linux process holds
  the GPU, so it is Windows: Firefox 5.0 GB, dwm 4.9, NVIDIA Overlay 2.9, Explorer, Chrome, PowerPoint (per-process counters; recipe in
  RUNBOOK). Marco starts the runs later.
- 2026-12-09, 16:30–17:30, **notebook 4.4 / 4.5 and the 1M runs prepared** (Marco: "25 typical spectra, at least 35 bins; RMSE of the
  different targets vs the number of bins in 4.4; start preparing the 1M runs; make sure we can resume them"):
  - 4.5: the typical examples are now the first 25 spectra of set A with ≥ 35 bins (index order; 28 % of A), five cells of five;
    `test_spectra` caches the simulated chunks.
  - 4.4: RMSE of the ensemble mean in θ units (T in K, log X in dex) vs number of bins: S scan (regular layouts), set A grouped by bin number,
    every run on the Ariel bins, prior sd as reference. First look: RMSE falls until ≈ 20–30 bins, then flat (T ≈ 250 K, H2O ≈ 0.7 dex,
    CO2 ≈ 0.45, CH4 ≈ 0.55, CO ≈ 0.45, NH3 ≈ 0.8) up to the training edge (≈ 275 bins); beyond it worse again (C2 effect). Set A at the same bin
    number is worse than S (half of the random layouts cover only part of the range; merged / dropped bins).
  - Resume made safe (`atmo/train.py`): the checkpoint file is step-tagged and `state.json` (replaced last) names it, so a crash during a save
    leaves the previous checkpoint (before: `state.eqx` and `state.json` replaced one after the other, a crash between them mixed two steps);
    SIGTERM / SIGINT checkpoint the current step and exit 3; a truncated history line no longer breaks the resume; resume refuses another train
    config. `run_batch.sh`: reuses the code snapshot on resume (before: re-copied the current `source_jax` over it), skips finished runs,
    evaluates only unevaluated ones, stop flag (`stop_batch.sh`), stall watchdog and crash retries (RUNBOOK). 2 new tests (resume after a
    crash and after a stop = uninterrupted, bit for bit; config mismatch refused); end-to-end smoke test on a tiny config (stall → kill →
    resume, stop → resume → evaluation); full JAX suite passes. Training behaviour unchanged (same batches, same steps).
- 2026-12-09, 15:28, **first look done** (v2, 100k steps; RESULTS 2026-12-09, `rules_first.txt`; preliminary): Q1 miscalibrated (log X
  posteriors flatter than a Gaussian: 68 % 0.62–0.65, 95 % 0.97–0.98 on A; T too wide), Q2 large cost (ΔNLL +0.77; RMSE G / SP 1.17 for T,
  1.03–1.05 for the molecules), Q3 fail either way (by predicted value: no bias, coverage 0.59–0.67). Merged bins: G fine, SP fails.
  Notebook section 4 (+ summary) and HTML export. Loss spikes until ≈ 40k steps, contained.
- 2026-12-09, **step 2 done** (Marco: "commit and go on with step 2"): script `runs/2026_12_09_atmo_generator/ballpark.py` (20,000 draws vs our
  105,887 spectra on the Ariel bins, noise-free; mean depth, feature size / depth, shape s, signature per parameter = mean s of the top fifth
  minus the bottom fifth of its range). Tuned in four rounds by eye, then **frozen as bands-v1**:
  - planet: the radius ratio k is now drawn from **our data's √(mean depth) given T** (quantile tables per T decile, `k_given_t.npz`, tracked);
    R⋆ log-uniform 0.4–1.8 R☉ within R_p 0.13–2 R_J; R0 = 0.9 k R⋆ (k includes the atmosphere); mass scatter 0.3 dex, Jovians 0.3–6 M_J
    (13 M_J made too many flat spectra). `sample_nuisance` takes the generator as a third argument.
  - bands: per-molecule floors (H2O, CH4, NH3 1e-2, CO2 3e-3, CO 1e-4 of the largest peak: an abundant CO with a high floor lifted the whole
    spectrum), weaker H2O / CO / CH4 / CO2 peaks, NH3 bands at 1.3 / 1.5 / 2.0 / 2.25 / 3.0 / 6.1 µm, BETA_W 0.3 (T effect), CIA stand-in
    stronger and rising ∝ λ³ to the red.
  - Result (RESULTS 2026-12-09, slice 011 step 2): depth distribution matches (bimodal, as ours); feature size / depth median 0.13 vs 0.16,
    too few > 0.5 (3 % vs 10 %); signatures at the right wavelengths (correlation 0.70–0.91, T 0.55) but ≈ 1.4× too strong (CO 2×; lowering
    peaks hardly helps: logarithmic growth); red end lower (shape median 0.46 vs 0.86 at 7.3 µm). Verdict: in the ballpark.
  - Notebook `notebooks/slice_011_toy_generator.py` started, built like the 010 notebook: 0 how the data are generated (prior table,
    T and size distributions, cross sections, H2O from 1e-9 to 1e-3, bins and noise, random layouts) · 1 example spectra next to ours ·
    2 ballpark check · 3 generator checks · summary. `marimo check` clean, HTML export (8 charts, checked as rendered PNGs).
  - 10 tests (new: radius ratio follows its T-decile table).
- 2026-12-09, **step 1 done** (Marco: "push main and start step 1"): `source_jax/atmo/` (`bands.py`: band table "bands-v0", untuned;
  `generator.py`: prior, nuisance, formula, noise, batched binning `bin_rows`, `ariel_layout`, `t_quantiles.npy`), 9 tests in
  `tests_jax/test_atmo.py` (grey opacity = flat and = the formula by hand; Rayleigh slope −4H; ×10 in a saturated band = +ln 10 H; `bin_rows` =
  the numpy operator; grid convergence; float32; prior ranges; H ≤ 0.08 R0; noise and mask), full JAX suite passes. `random_layout` got an
  optional `lam_range` (default draws unchanged). Results (RESULTS 2026-12-09, slice 011): fine grid Δln λ = 4e-4 (6870 points) converged
  (≤ 0.011 σ at R = 100, 0.020 σ at R = 300 vs 8× finer); float32 within 0.002 σ of float64 **after a fix**: in SI units the CIA coefficient
  (~1e-56 m⁵) underflowed float32 to zero (3.7 σ errors), now all cross sections are stored divided by m_u. GPU ≈ 2 ms per batch of 512
  (`runs/2026_12_09_atmo_generator/`). First look on the Ariel bins (5000 spectra vs our 105,887): feature size / depth matches (median 0.14
  vs 0.16; 5–95 % 0.025–0.49 vs 0.026–0.66); the depth itself is too large at the deep end (median 0.0047 vs 0.0018, 95 % 0.083 vs 0.019:
  too many big planets around small stars) → step 2. The Ariel edges are rebuilt from the centres (the R ≈ 50 channel ends at 3.76 µm).
- 2026-12-09: plan agreed (Marco: Deep Sets model, six targets, Ariel range with different binnings; commit). Before that: a first draft (TauREx-like
  layer integral with ExoMol cross sections, validated against the ABC spectra) dropped on Marco's answer (no simulator, no opacity data, only the
  right ballpark). Found while planning (IDEAS, Stage 1 prerequisites): our spectra are the public Ariel Big Challenge database (Changeat & Yip
  2023; Zenodo 6770103; labels match its priors exactly), with the per-spectrum planet parameters and noise in its public files.

## Outcome
Done 2026-12-11 (Marco's OK). Results of record: `runs/2026_12_09_atmo_deepsets/out_dec200_*` (200k stable + 50k decay; G seeds 0, 1; SP seed 0);
reading rules `rules_dec200.txt` (`read_rules.py dec200`), RESULTS 2026-12-09 to 2026-12-11.
- **Generator** (`source_jax/atmo/`, bands-v1, 10 tests): in the ballpark of our 105,887 Ariel spectra (depth distribution, feature sizes,
  signatures at the right wavelengths, ≈ 1.4× too strong; red end too low).
- **Q1 calibration: miscalibrated** (both seeds). log X 68 % coverage 0.62–0.65 on set A, 0.69–0.71 on Ariel; T 0.73; joint 68 % 0.75 (A), 0.80 (Ariel).
- **Q2 cost of binning independence: large.** Ariel bins: ΔNLL G − SP +0.68 / +0.67, RMSE ratio T 1.13–1.15, log X 1.03–1.04.
  Merged Ariel bins: G −4.07, SP +17.9 (the specialist breaks, G does not).
- **Q3 upper limits: fail** (by predicted value: cov68 0.59–0.65, pulls ≈ 0): flat-topped log X posteriors → non-Gaussian head next.
- More steps buy little (250k vs 100k: +0.05–0.1 nats, calibration unchanged). D flags 33 % of the Ariel spectra (threshold from set A).
- Next (Marco, 2026-12-11): improve the model, in a new slice (012).
