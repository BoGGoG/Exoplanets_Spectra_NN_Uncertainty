# 012: Improve the binning-independent model (normalization and architecture)
Status: **done** 2026-12-14 (Marco's OK; A bar lowered, Set Transformer accepted) | Created: 2026-12-12 | Depends on: 011 | Branch: `slice-012-model-improvements` (worktree `../Exoplanets_Marco_012`, from `main` at `5f7253f`)

## Goal
Make the predictions of the Deep Sets model of slice 011 (model L on the ballpark generator, bands-v1) **more accurate**
(Marco, 2026-12-12: "let's not care too much about the calibration for now; I want the model to give better predictions").
Levers: **input normalization** and **the encoder** (better Deep Sets, self-attention between bins, GRU). Same generator, test sets and
evaluation as 011; same Gaussian NLL loss and head. Calibration and NLL are logged, not used to decide.

## Baseline
- **Ranking (steps 1–3):** 100k steps, cosine (as the 011 first look), against a **fresh 100k baseline** with today's config
  (`runs/2026_12_09_atmo_deepsets/config.toml`: 5 members, batch 2 × 256, pool 1M, min_diag 1e-2, q cap 50, rescue).
- **Confirmation (step 4):** the winner at 200k + 50k decay against `runs/2026_12_09_atmo_deepsets/out_dec200_*` (G s0, s1; SP s0;
  main checkout). 011 G at 250k, RMSE / prior sd on ariel: s0 [0.447, 0.426, 0.322, 0.331, 0.527, 0.567]; SP [0.388, 0.41, 0.309, 0.321, 0.514, 0.55].

## Decisions (Marco, 2026-12-12)
- **Accuracy first**, calibration later. Probit ("Gaussianized prior") targets postponed (IDEAS). No mixture head.
- Order: input normalization (step 1), then encoders. Steps 2 (Deep Sets / attention) and 3 (GRU) both build on the step 1 winner and
  are **independent** of each other.
- Self-attention between bins: **in**. Recurrent: **GRU only**; an LSTM only if the GRU wins.
- Rank at 100k against a fresh 100k baseline; confirm only the winner at 200k + 50k. **Budget: 10 h of training.**

## Reading rules (fixed 2026-12-12, before the runs)
- Metric **R̄** = mean over the 6 parameters of RMSE of the ensemble mean / prior sd (`rmse_rel_prior`, original units), on **ariel** and **A**.
  Seed noise (011 G s0 vs s1): ≈ 1 % relative.
- A variant **helps** if on **both seeds** R̄ improves by **≥ 2 % relative on ariel and on A** and no single parameter gets worse by > 2 %.
  Seeds on different sides of the baseline → **unclear**; otherwise **no gain**.
- Among variants that help: the larger R̄ gain wins; within 1 % of each other the cheaper one (ms/step) wins.
- Logged, not decisive: NLL_θ, coverage (Q1 of 011), G − SP gap (Q2), R̄ on merged and S500–S1200, ms/step, parameter count.

## Plan (each step with Marco's OK)
- [x] 0. **Code + tests** (defaults reproduce today's model bitwise; old checkpoints keep loading):
  - `SetConfig` options for the input normalization (step 1) and `encoder = "deepsets" | "settransformer" | "gru"` (+ `"lstm"` later);
    pooling and residual options for Deep Sets. The Gaussian head is unchanged and shared by all encoders.
  - Tests: default unchanged, permutation invariance (Deep Sets, attention), masking (padding does not change the output) for all
    encoders, GRU output independent of the input order (bins are sorted by λ inside the model), shapes, one training step.
  - **Speed probes** (2k steps each, 3 in parallel): ms/step of each encoder, to fix the widths so the runs fit the budget.
- [x] 1. **Input normalization** (today: c = plain mean depth over the bins, tokens y / c − 1 and log(σ / c), log c into ρ). One run a + b + c:
  a. c = mean weighted by bin width in log λ (no dependence on how densely a region is binned);
  b. amplitude s = spread (sd) of y / c over the bins; tokens (y / c − 1) / s, log s into ρ next to log c (feature sizes span ≈ 20×);
  c. noise relative to the amplitude: log(σ / (c s)) (per-bin SNR) instead of log(σ / c); precision features adapted the same way.
  Leave-one-out only if a + b + c helps and budget remains.
- [x] 2. **Better Deep Sets** (on the step 1 winner):
  a+b. **Residual φ / ρ** (pre-LayerNorm residual MLP blocks) **and richer pooling** ([slog(sum), masked mean, masked max, log n_bins])
     in one variant.
  c. **Set Transformer:** token embedding (d = 128), 2 self-attention blocks (4 heads, pre-LN, masked), pooling by attention
     (PMA, 4 learned queries), then ρ. Abundances depend on band *ratios*; attention lets bins compare directly.
  d. **Capacity control** (only if a+b or c wins): plain Deep Sets widened to the winner's parameter count.
- [x] 3. **GRU** (on the step 1 winner): bins sorted by λ (padding at the end), token embedding, **bidirectional GRU** (hidden 128, masked:
  padded steps leave the state unchanged), summary = [last forward state, first backward state, masked mean of the outputs] (+ log c,
  log s) → ρ. If it wins: an LSTM with the same design.
- [x] 4. **Winner at 200k + 50k** (done 2026-12-13, Set Transformer): G s0, s1 and SP s0 of the same design, against 011's `out_dec200_*`. If the winner is too slow for the
  remaining budget: shorter schedule or a later session (ask Marco).
- [x] 5b. **Bin values only** (Marco, 2026-12-13): an Ariel-only model whose input is just the 52 binned depths y (fixed order; no σ,
  no wavelengths, no c / amplitude normalization, no set embedding), plain MLP → the same Gaussian head and loss; to see whether the set
  embedding costs accuracy. Compared with the Set Transformer SP (0.4147) and 011's SP (0.4153) on the Ariel bins. Design in the log.
- [x] 5. Notebook `notebooks/slice_012_model_improvements.py`: R̄ and RMSE per parameter vs baseline (ariel, A, merged), RMSE vs number of
  bins (S500–S1200), predicted vs true, ms/step and parameter count; NLL and coverage as side info; summary.

## Schedule (10 h; 3 runs in parallel; Deep Sets 100k ≈ 45 min at 3 in parallel, 011)
| wave | runs | est. |
|---|---|---|
| probes | 2k steps each: Deep Sets, Set Transformer, GRU | 0.2 h |
| W1 | baseline s0, s1; norm s0 | 0.8 h |
| W2 | norm s1; 2ab s0, s1 (on the provisional step 1 winner by s0; rerun on the other inputs if s1 reverses it) | 0.8 h |
| W3 | 2c s0, s1; GRU s0 | ≈ 1.5–2 h (by the probes) |
| W4 | GRU s1; 2d s0, s1 or LSTM s0, s1 | ≈ 1.5–2 h |
| W5 | step 4: winner G s0, s1, SP s0 at 250k | ≈ 2–4 h |
Runs from a detached worktree at a committed code version (RUNBOOK); outputs in `runs/2026_12_12_model_improvements/` of this worktree.

## Scope
- In: input normalization, encoder changes (Deep Sets, Set Transformer, GRU / LSTM), training on the 011 generator.
- Out: calibration work and probit targets (postponed), mixture or flow heads (Marco, 2026-12-12), new generator, real data (ABC spectra), WASP-39b, reference posteriors by MCMC, training-distribution changes (coverage mix).

## Definition of done
- Variants trained and evaluated against the baseline by the rules; RESULTS entries; Outcome; notebook (`marimo check` clean, HTML export).

## Log
- 2026-12-12: slice created (Marco: "start planning the next slice with the ideas for improving the model … improve the model itself and maybe
  some normalization on the data"). Draft plan committed (`271aab2`).
- 2026-12-12: Marco: normalization first, then attention; 200k + 50k OK (100k may suffice for ranking); no mixture head.
- 2026-12-12: Marco: rank at 100k (fresh 100k baseline with today's config), confirm the winner at 200k + 50k.

- 2026-12-12: Marco: accuracy first, calibration later; input normalization, better Deep Sets, GRU. Self-attention in; GRU only
  (LSTM if the GRU wins); steps 2 and 3 independent; 10 h of training. Plan and reading rules rewritten (probit step postponed).

- 2026-12-12 night: step 0 done (`9d3278a`, `9eb0d79`). Defaults bitwise as before (the 011 checkpoint `out_dec200_g_s0` reproduces
  its stored ariel predictions exactly); full JAX suite passes. Normalization constants measured on 4000 generator spectra (model.py).
  Speed probes (1.5k steps, 100k pool, new inputs; val at 1.5k: NLL / RMSE of T): Deep Sets +0.38 / 0.79; GRU −0.69 / 0.72;
  Set Transformer −0.67 / 0.72. GRU and Set Transformer ≈ 70–85 ms/step alone (Deep Sets ≈ 20–30). Both ran out of GPU memory at
  first (≈ 7 GB of the GPU held by another process): remat in the attention blocks and the GRU step, micro-batches 128 × 4 (same
  effective batch 512) for these encoders, smaller prediction chunks (Deep Sets unchanged). W1 started 01:05 (base s0, s1; norm s0).

- 2026-12-12 01:52: W1 done (100k, 28 ms/step with three in parallel; eval 1 min). R̄ ariel / A (NLL ariel): base s0 0.4395 / 0.7063
  (−4.61), base s1 0.4410 / 0.7064 (−4.61), **norm s0 0.4292 / 0.7050 (−4.93)**: ariel −2.3 % (T 0.419 vs 0.451), A −0.2 %, no parameter
  worse. Seed noise on A only 0.01 %: A (mostly noisy low-R layouts) looks close to an information floor; its 2 % bar may be out of reach
  for any variant (rules kept as fixed; to discuss). Provisional step 1 winner: norm (better or equal everywhere).
- 2026-12-12 01:53: schedule changed from waves to three GPU slots (`chain.sh`, from the detached worktree `../Exoplanets_Marco_run012`
  at `9eb0d79`): A norm s1 → 2ab s0 → 2ab s1; B Set Transformer s0 → s1; C GRU s0 → s1 (all on the norm inputs).

- 2026-12-12 03:11: **step 1 verdict.** norm s1: ariel −2.55 %, A −0.18 %, merged −2.19 %, worst parameter −0.10 % (s0: −2.51 / −0.19 /
  −2.23 / −0.10 %); NLL ariel −4.93 vs −4.61. By the rules **no gain** (A below 2 %), but consistent (seeds within 0.04 %) and better on
  every parameter: kept as the input of steps 2 and 3 (already running on it). Speeds with three in parallel: Deep Sets 44 ms/step,
  GRU 105, Set Transformer 127. Set Transformer s1 moved to after slot A (budget).

- 2026-12-12 05:04: GRU s0 done: R̄ ariel −4.48 %, A −0.79 %, merged −3.70 %, worst parameter −0.41 %, NLL ariel −5.16 (base −4.61).
  Set Transformer s0 at 85k: val NLL −1.50 (GRU at 100k −1.40). 2ab slower than expected (79 ms/step). Parameters: Deep Sets 200k,
  2ab 566k, GRU 471k, Set Transformer 604k. Slot B after Set Transformer s0: capacity control 2d (plain Deep Sets φ 320, ρ 384,
  code 128 = 612k, new inputs) s0, s1, though no variant passes the A bar formally; LSTM deferred (the GRU is not the leader).

- 2026-12-12 05:42: **Set Transformer s0**: R̄ ariel −5.18 %, A −1.39 %, merged −5.49 %, every parameter ≥ 1.0 % better, NLL ariel −5.29,
  A −1.43 (base −1.19): the leader. **2ab s0** (residual + multi pooling): ariel −1.85 %, A −0.47 %, merged −2.34 %, NLL ariel −4.74:
  no better than plain Deep Sets on the new inputs. Queue reordered: Set Transformer s1 in slot B now (05:42, the leader's second seed
  first); capacity control 2d s0, s1 after 2ab s1 in slot A.

- 2026-12-12 07:50: **2ab s1**: ariel −2.11 %, A −0.52 %, merged −2.23 % (s0 −1.85 / −0.47 / −2.34 %): residual MLPs and multi pooling add
  nothing over plain Deep Sets on the new inputs (ariel), a little on A. Control 2d s0 started in slot A (07:50); 2d s1 moved to slot C
  after GRU s1 (budget).

- 2026-12-12 08:27: **GRU s1**: ariel −4.29 %, A −0.80 %, merged −3.84 %, worst parameter −0.37 %, NLL ariel −5.16 (s0 −4.48 / −0.79 /
  −3.70 %). Consistent; behind the Set Transformer s0, so no LSTM. Control 2d s0 had crashed out of GPU memory three times at batch
  256 (wide φ over ≤ 288 bins next to two other runs; outputs moved to /tmp); restarted 08:00 with 128 × 4 (same effective batch, like
  GRU / Set Transformer); 2d s1 started 08:27 in slot C.

- 2026-12-12 10:12: **Set Transformer s1**: ariel −5.12 %, A −1.44 %, merged −5.42 %, worst parameter −0.99 %, NLL ariel −5.29 (s0 −5.18 /
  −1.39 / −5.49 %). Seeds agree to 0.1 %. Stalled once (no log output for 20 min at ≈ 79k, 08:30; the watchdog killed it at 08:50, resumed
  from the checkpoint at 79199, finished normally).
- 2026-12-12 10:50: **capacity control 2d** (plain Deep Sets, 612k parameters ≈ Set Transformer 604k, new inputs): s0 ariel −3.02 %, A −0.37 %,
  merged −2.75 %; s1 −3.06 / −0.42 / −2.89 %; NLL ariel −5.01. More width helps Deep Sets a little (norm −2.5 %), but the Set Transformer
  is 2 points better on ariel and 1 point on A at the same size: **the gain comes from attention, not from parameters.** Queue done.
- Beyond the training range (seed means of R̄): S1200 base 0.515, norm 0.541, 2d 0.535, GRU 0.419, Set Transformer 0.420; C2 (R 300–1000)
  base 9.3, norm 1.7, 2d 54.5, GRU 0.56, Set Transformer 0.55. The encoders that see the bins in context (attention, GRU) stay sane far
  outside the training bin counts / resolutions; the Deep Sets sums do not.

- 2026-12-12 12:30: notebook after Marco's feedback: learning rate in the training curves; absolute errors (θ units) with the prior sd and
  the Ariel-only specialist SP of 011 as references; predicted vs true for all 6 parameters (binned median, 16–84 %); example spectra with
  predicted marginals (15 random of set A, 10 random with ≥ 35 bins, Ariel with SP, worst three, C2). Readings: **on the Ariel bins the Set
  Transformer (all binnings) is as good as 011's Ariel-only SP** (R̄ 0.4174 vs 0.4155; T 262 vs 259 K; SP: old inputs, Deep Sets, 100k);
  molecules accurate above ≈ −6 dex and flat (upper limits) below. Marco: compare again with a single-binning model later (→ IDEAS).

- 2026-12-12 11:40: **new test set F** (Marco): set A's layouts conditioned on covering the whole 0.5–7.8 µm range without holes (no dropped
  bins, no gap) and ≥ 35 bins (`layouts.full_layout`, rejection; seed 206; 5000 spectra, 35–275 bins, median 92). `evaluate.py --sets F`
  adds sets to an existing evaluation (other sets and the D threshold kept; old files backed up as `eval/*_before_F.*`); A, ariel, C2
  rebuilt bitwise identical; tests `tests_jax/test_slice012_eval.py`. Evaluated for all 12 runs and 011's SP (CPU, 2 min).
  R̄ F (Δ vs base): base 0.4125, norm −0.2 %, 2ab +0.6 %, 2d −0.3 %, GRU −1.1 %, **Set Transformer −1.1 %** (T −2.8 %, molecules
  −0.5 to −1.2 %); NLL −5.39 → −5.55; cov68 0.66–0.72 for all. SP (Ariel only) on F: R̄ 1.45, NLL +13 (fails off its binning).
  Reading: on informative full-range layouts all models are close (≈ floor); the big ariel gain is specific to the Ariel binning, where the
  baseline is weak (0.440 vs 0.413 on F) and the Set Transformer reaches the Ariel specialist.

- 2026-12-12 afternoon: Marco: example spectra missing in the notebook → restored the set A ≥ 35-bin examples (replaced by set F before);
  both now shown. Handoff rewritten.

- 2026-12-12 midday: notebook: example marginals packed tighter, "true value" in the legend; new section **error histograms** (prediction −
  truth per parameter, runs and set selectable, RMSE / bias table). H₂O and NH₃ have broad flat tails (the undetectable abundances).
- 2026-12-12 midday, **how much is left to gain? (Marco: "train longer? different lr schedule? bigger model?")** Checks on existing outputs:
  - **Ensemble size buys nothing**: Set Transformer R̄ (ariel / A / F) 1 member 0.4191 / 0.6978 / 0.4084, 5 members 0.4174 / 0.6965 / 0.4081,
    both seeds (10) 0.4174 / 0.6962 / 0.4078, + both GRU seeds (20) 0.4178 / 0.6973 / 0.4075. The member variance of the mean is negligible:
    the remaining error is shared by all models (information floor or a common bias).
  - **Longer training**: 011 G 100k → 250k (decay branch) ariel 0.4407 → 0.4366 (−0.9 %), A 0.7076 → 0.7046 (−0.4 %). Set Transformer validation
    R̄ 0.6922 → 0.6905 over its last 40k steps; the NLL keeps improving (−1.46 → −1.51), the mean hardly: more steps sharpen σ.
  - **Bigger model**: the same-size wide Deep Sets (612k) gains 0.5 points over the 200k one; the Set Transformer already matches the Ariel-only
    SP on the Ariel bins. **Data** are fresh every batch; train NLL ≈ validation NLL (no overfitting).
  - **lr**: the Set Transformer ran without a clipped or skipped step; a higher peak lr or a longer decay: at most ≈ 1 % expected.
  - Reading: the models are close to a floor set by the data; the floor itself is unknown. → **next slice (013): measure the floor** with
    reference posteriors by MCMC on the generator (plan `docs/slices/013-mcmc-floor.md`). Only if a parameter shows real room: β-NLL / MSE term,
    larger Set Transformer, lr.
- 2026-12-12 12:05, **step 4 started** (Marco's OK): Set Transformer (norm inputs, micro-batches 128 × 4) as 011's results of record:
  cosine over 1M, stop at 200k (`out_long_st_s0`, `out_long_st_s1`, `out_long_stsp_s0` = SP on the Ariel bins), then 50k linear decay
  branches (`out_dec200_st_s0`, `_s1`, `out_dec200_stsp_s0`); eval every 10k. Three GPU slots (`chain.sh`, tags f1a/f1b, f2a/f2b, f3a/f3b) from
  the detached worktree `../Exoplanets_Marco_run012` at `7d02a59` (its run dir is a symlink to this worktree's). Expected ≈ 9–10 h.
  Compared against 011's `out_dec200_*` (G s0 ariel R̄ 0.4366, A 0.7046; SP 0.4153).
- 2026-12-12 12:15: step 4 stopped and resumed (checkpoints at 1314 / 1266 / 4077, nothing lost): with eval every 10k there is one log line
  per ≥ 21 min, the watchdog (20 min) would have killed healthy runs. Now eval every 5k, `STALL_MIN=60`. New `step4.sh start|stop`
  (start skips a finished 200k phase: a resume with `--stop-at` would train one step more) and `progress.py` in the run dir.
- 2026-12-12 20:30: step 4 200k phases done (20:04–20:20, ≈ 140 ms/step, no crash / rescue / clipped step); decay branches running.
  011's `out_dec200_*` evaluated on set F (main checkout; `--sets F`, old files backed up): R̄ F G s0 0.4120, s1 0.4121 (Set Transformer 100k:
  0.4081); SP 179.7 (off its binning). Notebook: new section "Step 4" (table vs 011's runs of record, filled in as runs are evaluated;
  training curves G / SP with the 011 runs). Before the decay the Set Transformer at 200k (val R̄ 0.6925 / 0.6978) is already below 011 G
  after its decay (0.6995 / 0.7045), but above its own 100k run (0.6905), which had decayed to 1e-5: the decay is where the gain shows.

- 2026-12-13: **step 4 done** (all three runs finished 22:11–22:44, evaluated; no crash / rescue / clipped step; run worktree removed).
  ST 200k+50k: R̄ ariel 0.4172 / 0.4172, A 0.6953 / 0.6950, F 0.4074 / 0.4073, merged 0.4422 / 0.4420 → vs 011's runs of record −4.4 / −1.3 /
  −1.1 / −5.1 %; vs the ST 100k only −0.1 to −0.2 % (longer training buys nothing, as expected from the ensemble-size check). ST SP 0.4147
  (011 SP 0.4153); G − SP 0.6 %. RESULTS 2026-12-13.
- 2026-12-13: notebook: pull plots (pull histograms vs N(0, 1) per parameter, table with w = median |pull| / 0.6745, mean pull, share
  |pull| > 3); the error-histogram pickers now also offer the step 4 runs and 011's runs of record (default: baseline vs ST 200k+50k).
  Pulls on ariel: ST w T 0.93, molecules 1.04–1.10 (slightly over-confident at the median), 011 G 0.90–1.05.
- 2026-12-13: Marco: test an Ariel-only model that gets **only the bin values** (no σ, no wavelengths, no normalization / embedding), to
  see whether the set embedding costs accuracy. Planned as step 5 (below).
- 2026-12-13 17:04, **step 5b started** (bin values only). Design: `SetConfig.encoder = "flat"` (`source_jax/binning/model.py`): input = the
  first 52 depths of the (fixed, λ-sorted) Ariel layout as (ln y − LOGC_CENTRE) / LOGC_SCALE, a fixed elementwise map; no wavelengths,
  widths, σ, per-spectrum normalization or set embedding. MLP 52 → 256 ×3 → 128, then the same ρ (256 ×3) and bounded Gaussian head
  (350k parameters; 363k with σ). Variant `flat_sigma`: also the 52 ln σ (to tell "embedding costs" apart from "σ carries information": σ ∝ the
  depth of one scale height, i.e. T / μ). Guards: training needs `layout_set = "ariel"`; `evaluate.py` evaluates a flat model on the Ariel
  set only. Tests `tests_jax/test_slice012_flat.py` (6); full JAX suite passes. Runs (100k, config.toml, batch 256 × 2, 5 members):
  `out_flat_s0`, `out_flat_s1` (y only), `out_flatsig_s0` (y + σ); tag `flat`, from this worktree (code snapshot `out_code_flat`; code not
  committed yet). References on the Ariel bins: ST SP 200k+50k 0.4147, 011 SP 100k 0.4155 (250k: 0.4153), ST G 0.4172.
- 2026-12-13 18:15, **step 5b done** (all three exit 0, evaluated on ariel). R̄ ariel: flat s0 0.4271, s1 0.4258 (+3.0 / +2.7 % vs ST SP;
  T +7–8 %, molecules +1.0–2.5 %); flat + σ 0.5894. Reading: **the set embedding does not cost accuracy** on the fixed binning, it gains ≈ 3 %.
  Caveat: the flat runs clip on 76–96 % of the steps from 50k on (median gradient norm 120–190, grad_clip 100); the Set Transformer never.
  Possible cause (not checked): the depth inputs vary mostly by their common level (sd 0.95), the spectral shape only by 0.04 per spectrum.
- 2026-12-13 21:45, **σ scaling checked** (Marco asked; 500 ariel test spectra, no training): the flat σ input used the *depth* constants
  (LOGC_CENTRE −6, LOGC_SCALE 1.35), but ln σ has mean −10.4, sd 1.5 → inputs mean −3.3, sd 1.1 (1–99 % −5.8 to −0.8). **Bug in the 5b code.**
  Consequence: members 2 and 3 died before step 5k (gradient norm max 6239 at 5k, then ≈ 0; they predict the prior, R̄ 1.002, NLL 3.0); the
  rescue (margin 1) fired 5 times for both, but rolled back to their 5k state, already dead. The 3 live members: R̄ 0.463–0.465 (flat members
  0.427–0.433), so σ is worse even where alive, but the scaling also differs; **the run does not answer "does σ carry information"**.
  Also found: σ's shape over the 52 bins is the same in every Ariel spectrum (sd of the scaled ln σ over the bins 0.39 in all spectra): σ
  adds **one number per spectrum** (its level; per-bin correlation with ln y 0.77). Fix, if wanted: own constants for ln σ (centre −10.4,
  scale 1.5), or only the σ level as one extra input. Not run (needs Marco's OK). Notebook: section "Step 5b" (table, curves); RESULTS 2026-12-13.

- 2026-12-13 evening (Marco): notebook section "Architecture of the bin-values-only model" (rebuilt from `out_flat_s0/meta.json`: fixed
  normalization (ln y + 6.0) / 1.35, layer table, 349,595 parameters). Night plan (Marco: "implement both and also a bigger set transformer";
  runs approved, 10 h): code `flat_sigma_scale = "own"` (LOGSIG_CENTRE −10.4, LOGSIG_SCALE 1.5; default "depth" keeps `out_flatsig_s0`
  reproducible) and `flat_norm` (flat MLP on (y / c − 1) / s with c width-weighted, plus ln c, ln s; = the Set Transformer's normalization, to
  separate normalization from embedding); 3 new tests in `tests_jax/test_slice012_flat.py`, full JAX suite passes. Input scales on 1000 ariel test
  spectra: σ block mean −0.06, sd 1.01; r / s block mean 0.31, sd 1.05 (weighted mean 0 by construction); ln c −0.05 / 0.96; ln s 0.48 / 0.67.
  Bigger Set Transformer, probes (600 steps, alone): d 192 / 4 layers at 128 × 4 out of GPU memory on the longest layouts (three at once: all
  out of memory); **d 256, 4 layers, 8 heads at 64 × 8**: ≈ 0.2 s/step alone, ≈ 6 GB → chosen (2.78M parameters vs 604k). Started 22:38:
  `flatsig2_s0`, `_s1`, `flatnorm_s0`, `_s1` (tag flat2) and `stbig_s0` (tag stbig, 100k cosine, compare with `out_st_s0`, `_s1`).

- 2026-12-13 23:48, **flat2 done** (RESULTS 2026-12-14): flat norm s0 / s1 R̄ ariel 0.4163 / 0.4160 (+0.4 / +0.3 % vs ST SP 0.4147, no
  clipping, all members alive); flat + σ fixed 0.4387 / 0.4365 (clips 90 %; s0 member 1 dead 5k–15k, recovered). Reading: **the 5b gap was the
  input normalization**, not the set embedding; on the fixed binning a plain MLP on normalized bins ≈ Set Transformer. σ on raw depths: worse,
  not interpretable (badly conditioned base). Also: the old `flat_s0` had a dead member at 5k–15k that recovered.
- 2026-12-13 23:59, **stbig at 10k**: member 4 dead before 5k (NLL 3.0, gradient max 7e3 → 2.6e4; rescue cannot revive it); the 4 live members
  on par with / slightly ahead of the 604k Set Transformer at 10k (member val NLL −0.91 to −1.00 vs −0.77 to −0.91). Kept running (ensemble
  size ≤ 0.4 %, so the 4 live members are a fair comparison; a restart would cost ≈ 1 h and could lose a member again). 0–10k took 63 min
  sharing the GPU with the four flat runs.

- 2026-12-14 05:22, **stbig done** (06:05 evaluated; RESULTS 2026-12-14). Selection by ensemble NLL picked step 25k (the dead member spoils
  the ensemble NLL), so the final weights were evaluated separately (`--which ensemble_last.eqx`, CPU, 40 min) and the 4 live members combined
  (`eval/ensemble_last_live4.json`): R̄ ariel 0.4160, A 0.6950, F 0.4078, merged 0.4409 → −0.4 / −0.2 / −0.0 / −0.5 % vs the 604k ST at 100k.
  4.6× the parameters buys nothing: capacity is not the limit. Notebook: own cell "Bigger Set Transformer" (not in `VARIANTS`: the generic
  tables would read the 25k-selected `summary.json`).

- 2026-12-14 (Marco): commit; close the slice, **lower the A bar and accept** the Set Transformer; the σ test goes to slice 013. Notebook
  summary rewritten as "Outcome".

## Outcome
(2026-12-14, slice closed with Marco's OK. **The A bar of 2 % was lowered and the Set Transformer accepted** (Marco, 2026-12-14): no variant
reached it (best −1.4 % at 100k, −1.3 % at 250k), and A looks close to an information floor. Final model = step 4.)
- **Final model: Set Transformer on the normalized inputs, 200k + 50k decay** (`runs/2026_12_12_model_improvements/out_dec200_st_s{0,1}`).
  Against 011's runs of record (same recipe): R̄ ariel −4.4 %, A −1.3 / −1.4 %, F −1.1 %, merged −5.1 %; every parameter better (ariel T −12 %,
  molecules −1.6 to −3.7 %); NLL ariel −5.30 vs −4.69; sane beyond the training range (C2 R̄ 0.55 vs 57–68). Seeds agree to 0.05 %.
- On the Ariel bins the general model is within 0.6 % of the Ariel-only specialist (0.4172 vs 0.4147); the specialist fails on any other binning.
- 100k ranking: Set Transformer best (ariel −5.2 %, A −1.4 % vs the 100k baseline), GRU second (−4.4 / −0.8 %), input normalization alone
  −2.5 / −0.2 %, residual Deep Sets + multi pooling nothing extra, same-size wide Deep Sets −3.0 / −0.4 % → the gain is attention, not parameters.
- **The models are near a floor**: 250k vs 100k −0.1 to −0.2 %; ensemble size 1 → 20 members ≤ 0.4 %; on set F all models within 0.408–0.415.
  Whether that is the information floor: slice 013 (MCMC reference posteriors).
- **Formally no variant passed the reading rule as fixed** (A bar ≥ 2 %); A looks close to an information floor (seed noise 0.01 %); bar lowered
  after the fact by Marco (2026-12-14), documented here as a post-hoc decision.
- **Bigger Set Transformer** (d 256, 4 layers, 2.78M vs 604k parameters, 100k, 4 live members): −0.4 % ariel, −0.2 % A, 0.0 % F → no gain;
  capacity is not the limit.
- Calibration (side info): cov68 0.66–0.71; median pull width 1.04–1.10 on the molecules (σ ≈ 5–10 % small at the median).
- Step 5b: an Ariel-only MLP on the raw bin values is ≈ 3 % worse than the Set Transformer SP (0.427 vs 0.415); **the same MLP on the Set
  Transformer's normalization reaches 0.416** (+0.3 %): the gap was the input normalization; on a fixed binning the set embedding neither costs
  nor gains. σ (fixed scaling) on the raw depths: 0.437–0.439, worse; not interpretable (badly conditioned base, 90 % clipping).
- Moved to slice 013 (Marco, 2026-12-14): **does σ carry information?** Test: σ / (c s) as an extra block on the flat-norm inputs (or σ's level
  as one scalar), two seeds, 100k ≈ 70 min. The 013 MCMC conditions on σ's level anyway.
- Lessons (RUNBOOK): check every new input block's scale before training; dead members at the first evaluation cannot be rescued, and they
  spoil the selection by ensemble NLL (evaluate `ensemble_last.eqx` and the live members); big attention models need micro-batch 64.
- Not done: LSTM (the GRU did not lead), probit targets and calibration work (postponed, IDEAS), the Deep Sets capacity control beyond 612k.
