# 012: Improve the binning-independent model (normalization and architecture)
Status: planned (plan updated 2026-12-12, accuracy first) | Created: 2026-12-12 | Depends on: 011 | Branch: `slice-012-model-improvements` (worktree `../Exoplanets_Marco_012`, from `main` at `5f7253f`)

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
- [ ] 0. **Code + tests** (defaults reproduce today's model bitwise; old checkpoints keep loading):
  - `SetConfig` options for the input normalization (step 1) and `encoder = "deepsets" | "settransformer" | "gru"` (+ `"lstm"` later);
    pooling and residual options for Deep Sets. The Gaussian head is unchanged and shared by all encoders.
  - Tests: default unchanged, permutation invariance (Deep Sets, attention), masking (padding does not change the output) for all
    encoders, GRU output independent of the input order (bins are sorted by λ inside the model), shapes, one training step.
  - **Speed probes** (2k steps each, 3 in parallel): ms/step of each encoder, to fix the widths so the runs fit the budget.
- [ ] 1. **Input normalization** (today: c = plain mean depth over the bins, tokens y / c − 1 and log(σ / c), log c into ρ). One run a + b + c:
  a. c = mean weighted by bin width in log λ (no dependence on how densely a region is binned);
  b. amplitude s = spread (sd) of y / c over the bins; tokens (y / c − 1) / s, log s into ρ next to log c (feature sizes span ≈ 20×);
  c. noise relative to the amplitude: log(σ / (c s)) (per-bin SNR) instead of log(σ / c); precision features adapted the same way.
  Leave-one-out only if a + b + c helps and budget remains.
- [ ] 2. **Better Deep Sets** (on the step 1 winner):
  a+b. **Residual φ / ρ** (pre-LayerNorm residual MLP blocks) **and richer pooling** ([slog(sum), masked mean, masked max, log n_bins])
     in one variant.
  c. **Set Transformer:** token embedding (d = 128), 2 self-attention blocks (4 heads, pre-LN, masked), pooling by attention
     (PMA, 4 learned queries), then ρ. Abundances depend on band *ratios*; attention lets bins compare directly.
  d. **Capacity control** (only if a+b or c wins): plain Deep Sets widened to the winner's parameter count.
- [ ] 3. **GRU** (on the step 1 winner): bins sorted by λ (padding at the end), token embedding, **bidirectional GRU** (hidden 128, masked:
  padded steps leave the state unchanged), summary = [last forward state, first backward state, masked mean of the outputs] (+ log c,
  log s) → ρ. If it wins: an LSTM with the same design.
- [ ] 4. **Winner at 200k + 50k**: G s0, s1 and SP s0 of the same design, against 011's `out_dec200_*`. If the winner is too slow for the
  remaining budget: shorter schedule or a later session (ask Marco).
- [ ] 5. Notebook `notebooks/slice_012_model_improvements.py`: R̄ and RMSE per parameter vs baseline (ariel, A, merged), RMSE vs number of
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

## Outcome
(filled in when done)
