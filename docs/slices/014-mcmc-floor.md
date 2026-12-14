# 014: How good can a prediction be? The information floor by MCMC on the generator
Status: planned (draft 2026-12-12, from slice 012; renumbered 013 → 014 on 2026-12-14, Marco: 013 = evaluation slice) | Created: 2026-12-12 | Depends on: 012 (Set Transformer runs, test sets, generator of 011) | Branch: not created yet (`slice-014-mcmc-floor`, from `main`)

## Goal
Measure, per parameter and test set, the **lowest RMSE any model can reach** on our generator (the RMSE of the exact posterior mean,
the Bayes floor) and how far the Set Transformer of 012 is above it. Decides whether more model work (longer, bigger, other loss) is
worth it, and for which parameters (Marco, 2026-12-12: "plan the MCMC floor check for the next slice").

Why (012 log, 2026-12-12 midday): 1 → 5 → 20 ensemble members change R̄ by ≤ 0.4 %; 100k → 250k steps by ≈ 1 %; all models on set F lie within
0.408–0.415; the Set Transformer matches the Ariel-only specialist. The remaining error is shared by all models, so it is either the floor
or a common bias. Only reference posteriors tell which.

## Method
- **Observation = what the network sees**: the binned y and σ of each bin. σ is not free information-less noise: σ_i = A · s(λ_i) · √(W / Δλ_i)
  with the known layout shape and one scalar A = NOISE_C · δ_H(θ, ν) · m (δ_H = depth of one scale height). So the network learns A, and with it
  T / μ. The reference posterior must condition on A as well, or its floor is too high and the network could "beat" it.
  **Trick:** m (exposure) is log-uniform and enters only through A, so condition on A by a change of variables: m = A / (NOISE_C δ_H(θ, ν)),
  likelihood × p_m(m) / (NOISE_C δ_H). The remaining unknowns: θ (6) + nuisance k, R_⋆, M_p scatter (+ cloud off) ≈ 9 dimensions.
- **Parametrize by the generator's own random inputs** (uniform / normal variates u that `sample_theta` / `sample_nuisance` turn into θ, ν):
  the prior over u is trivial (no densities of the empirical T and k | T tables to write); posterior over u, θ = transform(u). Logit-transform
  the uniform ones for the sampler (no hard walls). Needs the transforms refactored out of `generator.py` (behaviour bitwise the same; test).
- **Sampler**: NUTS with BlackJAX (JAX-native: vmap over spectra and chains on the GPU), 4 chains per spectrum, R̂ < 1.01 and ESS > 400 per
  parameter, else more steps or drop with a note. Cross-check on ≈ 20 spectra with nested sampling (dynesty) for flat / multimodal posteriors
  (upper limits, T–abundance degeneracies). Neither is installed in `exoplanets-jax`: install with Marco's OK.
- **Sampler check before reading anything**: simulation-based calibration on the reference posteriors (rank of the true θ among the posterior
  draws, ≈ 500 spectra from the prior): ranks uniform per parameter. Fails → fix the sampler (or the A conditioning) first.
- **Spectra**: the first N of the 012 test sets, regenerated as `evaluate.py` does (same seeds, so the network predictions in `eval/arrays.npz`
  belong to them; check θ agree bitwise): **ariel** 300, **F** 300, **A** 300 (A has many near-empty layouts: cheap posteriors, wide).
  Forward model cost ≈ 7k fine-grid points × 5 molecules per evaluation: affordable; first a timing probe on 10 spectra.

## Measures (decided before the runs)
- Per parameter j and set: floor_j = RMSE of the posterior means; net_j = RMSE of the Set Transformer ensemble mean (012 step 4 runs, both seeds,
  and the 100k ones) **on the same spectra**; **gap_j = net_j / floor_j − 1**, 95 % CI by a paired bootstrap over spectra.
- Also: R̄ of both; the gap per decile of the true value (where is the excess error: detectable or undetectable abundances?);
  median |net mean − posterior mean| / posterior sd (bias in units of the true uncertainty); network σ vs posterior sd (calibration, side info).
- Median-based measures alongside RMSE (slices README rules).

## Reading rules (draft, fix with Marco before the runs)
- A parameter has **room** if gap_j > 3 % with the CI above 0. Room on a parameter → model work there (in that order: β-NLL / added MSE term,
  larger Set Transformer, lr schedule). No room anywhere → model accuracy is done for this generator; next levers are the observation (bins,
  noise), the metric (RMSE above the detection limit) or calibration.
- If the network is **below** the floor on a parameter beyond its CI: the reference posterior misses information (A conditioning, sampler) → fix first.

## Plan (each step with Marco's OK)
- [ ] 0. Branch + worktree; install BlackJAX (+ dynesty); refactor the u → (θ, ν) transforms out of the generator (bitwise test).
- [ ] 1. Log-posterior over u given (y, A, layout); tests: gradient finite, maximum near the truth on noise-free high-R spectra, the A
      change of variables against brute force on a 1-D toy.
- [ ] 2. Timing probe (10 spectra) and SBC (≈ 500 prior spectra, ariel layout + random layouts).
- [ ] 3. Reference posteriors for ariel / F / A (300 each), diagnostics, dynesty cross-check on 20.
- [ ] 4. Gaps against the Set Transformer (100k and 012 step 4) and the 011 baseline; RESULTS entry.
- [ ] 5. Notebook `notebooks/slice_014_mcmc_floor.py`: gap per parameter and set, gap vs true value, example posteriors (MCMC histogram vs the
      network's Gaussian), SBC ranks.
- [ ] 6. **Does σ carry information?** (moved from 012, Marco 2026-12-14). In 012 an Ariel-only MLP on the raw bin values got *worse* with the
      52 ln σ added (R̄ ariel 0.437–0.439 vs 0.427; `runs/2026_12_12_model_improvements/out_flatsig2_s*`), but that base is badly conditioned
      (90 % gradient clipping), so the question is open. σ's shape over the Ariel bins is fixed: σ adds **one number per spectrum** (its level
      A ∝ δ_H, i.e. T / μ). Clean test: the flat-norm model (`model.flat_norm`, R̄ 0.416, no clipping) plus σ as σ / (c s) per bin or only its
      level as one scalar (new option, check its scale first), two seeds, 100k ≈ 70 min (four flat runs fit in parallel). Compare with
      `out_flatnorm_s*`. Cross-check with the MCMC: reference posteriors with and without conditioning on A (step 1) give the floor with and
      without σ's information. Needs Marco's OK for the variant and the runs.

- [ ] 7. **More time at low learning rate / a warm restart** (Marco, 2026-12-14, from the 013 review of section 5.1). The final Set Transformer
      spent 200k steps near lr 2e-3 and gained almost everything in its 50k-step decay; the 100k run (full cosine) is within 0.1–0.9 % of it on
      the test sets, but the 250k curve still falls when the lr reaches 1e-5. Two branches from the final model (`out_dec200_st_s0`, step 250k):
      **R1** warm restart, short warmup to 1e-3, cosine to 1e-5 over 100k; **R2** constant 1e-4 for 80k, then linear to 1e-5 over 20k.
      Code: the decay branch of `source_jax/atmo/train.py` only decays linearly from the parent's lr; add a start lr and a hold phase (+ test).
      ≈ 4 h per run alone, 5–6 h both in parallel. Reading rule (fix before the runs): gain = test R̄ on A and F better by > 1 % (above the
      seed scatter, ≤ 0.7 %) than the final model; a gain → repeat with seed 1. Read together with the floor (steps 3–4): little room → skip.
      Needs Marco's OK for the code change and the runs.

## Open questions for Marco
- Sizes (300 per set) and the 3 % room threshold.
- Install BlackJAX / dynesty into `exoplanets-jax`?
- Include C2 / S sets (outside the training range)? Default no: the floor question is about the training distribution.

## Scope
- In: reference posteriors on the 011 generator, floor and gap per parameter, sampler checks.
- Out: real data / ABC spectra, model changes (follow-up slice depending on the result), calibration fixes.

## Definition of done
- SBC passed; floor and gap per parameter and set with CIs; RESULTS entry; notebook (`marimo check` clean, HTML export); Outcome.

## Log
- 2026-12-14: step 7 (lr schedule: warm restart / long low-lr phase) added (Marco: "put this in slice 014").
- 2026-12-14: renumbered 013 → 014 (Marco): slice 013 is now the evaluation notebook of the binning-independent models. References to
  "slice 013" in the 012 log and RESULTS (before this date) mean this slice.
- 2026-12-14: step 6 (σ information) added (Marco: "put this in slice 013"). 012 closed: final model = Set Transformer 200k + 50k
  (`out_dec200_st_s*`); a 4.6× bigger Set Transformer gains ≤ 0.5 %; a flat MLP on normalized Ariel bins ≈ Set Transformer SP.
- 2026-12-12: planned from the 012 findings (ensemble size, steps, capacity buy ≤ 1 %); Marco: "plan the MCMC floor check for the next slice".
