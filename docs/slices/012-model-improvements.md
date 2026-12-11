# 012: Improve the binning-independent model (normalization and architecture)
Status: planned (plan agreed 2026-12-12) | Created: 2026-12-12 | Depends on: 011 | Branch: `slice-012-model-improvements` (worktree `../Exoplanets_Marco_012`, from `main` at `5f7253f`)

## Goal
Make the Deep Sets model of slice 011 (model L on the ballpark generator, bands-v1) better where 011 found it lacking:
- **calibration:** log X posteriors flatter than a Gaussian (68 % coverage 0.62–0.65 on set A), T too wide on average, overconfident for hot planets;
- **cost of binning independence:** G is 0.68 nats worse than the specialist SP on the Ariel bins (RMSE of T 1.13–1.15×).
Levers (Marco, 2026-12-12): **the model itself and the normalization of the data**. Same generator, same test sets, same evaluation as 011.

## Baseline
- **Ranking (steps 1–3):** 100k steps, cosine (as the 011 first look), against a **fresh 100k baseline** with today's config (the 011
  `out_first_*` predate the stability fixes: min_diag 1e-3, no loss cap, no rescue). Compared on A, ariel, merged.
- **Confirmation (step 4):** the winner at 200k stable + 50k decay against `runs/2026_12_09_atmo_deepsets/out_dec200_*` (G s0, s1; SP s0;
  in the main checkout).

## Decisions (Marco, 2026-12-12)
- Order: **normalization first** (steps 1, 2), **then attention** (step 3).
- **Rank variants at 100k** against a fresh 100k baseline; confirm only the winner at 200k + 50k.
- **No mixture head** in this slice.

## Plan (each step with Marco's OK)
- [ ] 1. **Target normalization ("Gaussianized prior").** Train on u = Φ⁻¹(F_prior(θ)) per parameter instead of z = (θ − m0) / s0
  (log X: F = position in the uniform range; T: the existing quantile table). The prior is then exactly N(0, 1) in u, and a Gaussian in u
  maps back to a *bounded* posterior in θ: flat top and cut-off tails at the prior bounds come for free. No change to the network.
  Evaluation in θ: NLL with the Jacobian (NLL_θ = NLL_u − Σ log |du/dθ|), so it is comparable with the baseline; central intervals map
  monotonically, so coverage is read the same way.
- [ ] 2. **Input normalization.** Today: c = plain mean depth over the bins, tokens y / c − 1 and log(σ / c), log c into ρ.
  a. c as the mean weighted by bin width in log λ (independent of how densely a region is binned; partial coverage still changes c).
  b. amplitude: s = spread of y / c over the bins; tokens (y / c − 1) / s, log s into ρ next to log c (feature sizes span ≈ 20×).
  c. noise relative to the amplitude: log(σ / (c s)) (per-bin signal-to-noise) instead of log(σ / c).
  One run with a + b + c first; leave-one-out only if it helps.
- [ ] 3. **Architecture.**
  a. **Attention between bins:** 2–4 self-attention layers on the bin tokens before pooling (Set Transformer), pooling by attention.
     Abundances depend on band *ratios*; with sum pooling φ must encode them bin by bin. Main candidate for the G − SP gap.
  b. **Capacity control:** wider φ / ρ with about the parameter count of (a), to tell "attention helps" from "more parameters help".
- [ ] 4. **Best combination** at 200k + 50k, with a retrained SP of the same design (the gap is then measured fairly), two G seeds.
- [ ] 5. Notebook `notebooks/slice_012_model_improvements.py`: one section per step (baseline vs variant: coverage curves, NLL, RMSE,
  G − SP gap, examples of posteriors), summary.

## Reading rules (to be fixed before the runs of each step)
Draft: a variant **helps** if, on both seeds, NLL_θ on ariel and on A improves by ≥ 0.05 nats and no 68 % coverage gets further from 68.3 %;
calibration as Q1 of 011 (±3 pp / ±2 pp); gap as Q2 of 011. Seeds on different sides → unclear.

## Scope
- In: target and input normalization, encoder and head changes, training on the 011 generator.
- Out: mixture or flow heads (Marco, 2026-12-12), new generator, real data (ABC spectra), WASP-39b, reference posteriors by MCMC, training-distribution changes (coverage mix).

## Definition of done
- Variants trained and evaluated against the baseline by the rules; RESULTS entries; Outcome; notebook (`marimo check` clean, HTML export).

## Log
- 2026-12-12: slice created (Marco: "start planning the next slice with the ideas for improving the model … improve the model itself and maybe
  some normalization on the data"). Draft plan committed (`271aab2`).
- 2026-12-12: Marco: normalization first, then attention; 200k + 50k OK (100k may suffice for ranking); no mixture head.
- 2026-12-12: Marco: rank at 100k (fresh 100k baseline with today's config), confirm the winner at 200k + 50k.

## Outcome
(filled in when done)
