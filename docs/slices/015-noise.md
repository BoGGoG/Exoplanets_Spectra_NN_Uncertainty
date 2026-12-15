# 015: Noise independent of the planet
Status: planned (draft 2026-12-15, waiting for Marco's review) | Created: 2026-12-15 | Depends on: 014 (σ × k finding, IG, WASP-39b first look), 012 (final model recipe), 011 (generator) | Branch: `slice-015-noise` (worktree `../Exoplanets_Marco_015`)

## Goal
In the slice 011 generator the error bars carry planet information: σ_i = NOISE_C · δ_H · m · s(λ_i) · √(WIDTH_REF / Δλ_i), δ_H ∝ scale height, m only
0.5–2, fixed shape. The final Set Transformer uses it: σ × 0.5 … 2 alone shifts T by −75 … +110 K (slice 014). Real error bars (WASP-39b) come from the
star, the instrument and the number of transits, not from the planet. Goal: **a generator whose noise level and shape are independent of the planet,
a model retrained on it, and a check that it no longer reads θ from σ** — the condition for any WASP-39b number we trust.

## Scope
- In: noise model of `source_jax/atmo/generator.py` (new option, old default kept); retraining the final recipe on it; σ × k test, accuracy and
  calibration vs the 012 model; WASP-39b again; real noise references (ABC `AuxillaryTable.csv`, published WASP-39b error bars) if Marco agrees to the downloads.
- Out: new encoders or heads, changes to the bands / physics of the generator, the MCMC floor (to-do, `docs/plans/mcmc_floor_draft.md`), a real
  WASP-39b retrieval (needs Stage 1: TauREx spectra).

## Background (numbers from 014)
- Model input per bin: σ_i / (c · s) (`snr_sigma`), plus ln c and ln s in ρ (c = mean depth, s = feature amplitude ∝ scale height).
- Generator: σ / c = 2 h m × (fixed shape); h = H / R0 → the noise level tells h (∝ T / μ g) up to the factor m (4× range).
- σ × k test (`runs/2026_12_14_integrated_gradients/sigma_scan.py`): T +0.14–0.17 z at k = 2, CO −0.10 … −0.14 z; σ / 2 out of range for most spectra.

## Plan (each step with Marco's OK; training runs: ask first)
- [ ] 1. **Real noise, what does it look like?** (CPU, downloads only with OK)
      a. ABC (`AuxillaryTable.csv`, Zenodo 6770103; Changeat & Yip 2023): per-spectrum noise vs planet (T, R_p, scale height, star). ABC chose the
         number of transits per planet to reach an SNR threshold, so its noise is probably *also* tied to the planet: how strongly (R² of T on ln σ / c)?
      b. WASP-39b: published error bars and bin edges (Rustamkulov 2023 PRISM, Powell 2024 MIRI; or the JTEC combined spectrum behind our file).
         Gives the real σ level and shape over λ (σ / δ_H, k relative to our generator's formula).
      Output: the σ range and shapes the new generator must cover. If the downloads are not wanted: skip, choose wide ranges in 2.
- [ ] 2. **Generator option `noise = "independent"`** (default stays `"scale_height"`: old runs and test sets reproduce exactly).
      - Level: σ_ref (ppm at λ_ref = 1.5 µm, Δλ = WIDTH_REF) **log-uniform, independent of θ and of the planet**; range from step 1
        (placeholder 20–2000 ppm, i.e. SNR from far above to far below today's).
      - Shape over λ: photon shape of a random star (T_⋆ 3000–7000 K, instead of the fixed 5500 K) × a smooth random tilt (λ^a, a ∈ [−1, 1])
        × per-bin log-normal jitter (0.1 dex); keeps the √(1 / Δλ) bin-width scaling.
      - Model-free check (no training): R² of T (and h) on ln(median σ / c) ≈ 0 (today 0.075 ariel / 0.084 A by `sigma_scan.py`: small linearly, yet the model uses it), SNR distribution vs today's.
      - Tests: default unchanged (bitwise on a fixed key), independence (correlation of σ_ref with θ ≈ 0), shapes and bin-width scaling.
      - Alternative to discuss (Marco): keep σ ∝ δ_H but widen m to 0.1–10 (weaker, not removed: h spans ≈ 27× between its 5 % and 95 % quantiles).
- [ ] 3. **Retrain** the final recipe on the new noise (**ask first**): Set Transformer as `out_st_s{0,1}` (100k steps, b512; ≈ 2.8 h for both
      seeds in parallel), the 100k recipe because 013 showed it within 0.1–0.9 % of 250k. If it is good: the 200k + 50k recipe for the final model
      (≈ 7 h, two seeds). Test sets: the 012 sets (old noise) + the same layouts and θ with the new noise (`ariel_n`, `A_n`, `F_n`; new seeds).
- [ ] 4. **Evaluate** (CPU). Reading rules fixed before the runs:
      - **Fixed:** σ × k (k = 0.5 … 2) moves the median T and CO by < 0.03 z (today 0.10–0.17), and D flags ≤ 2× the k = 1 count at every k.
      - Accuracy: cross table old / new model × old / new noise (R̄ per set and parameter, NLL, calibration). Expected: the new model is worse on
        the old-noise sets (it lost the σ shortcut) — that cost is the size of the shortcut, reported, not a failure.
      - R̄ vs SNR (binned by σ_ref): where does the model stop being useful?
- [ ] 5. **WASP-39b again** (`runs/2026_12_15_wasp39b_ig/wasp39b_ig.py` on the new model): σ × k scan; with the real error bars if step 1b has them.
      Expected: T no longer follows k; D in range over a wider k.
- [ ] 6. Optional: IG w.r.t. σ (now with in-range baselines?), D at σ / 2.
- [ ] 7. Notebook `notebooks/slice_015_noise.py`: real vs generator noise, σ × k before / after, cross table, R̄ vs SNR, WASP-39b; `marimo check`.

## Definition of done
- Generator option + tests; model-free independence check; retrained model (≥ 2 seeds) evaluated with the rules of step 4; RESULTS entries.
- marimo notebook `notebooks/slice_015_noise.py` shows the results; Outcome.

## Questions for Marco
1. Downloads for step 1: ABC `AuxillaryTable.csv` (Zenodo; its archive size still to check) and the WASP-39b data products? Or skip step 1?
2. Noise model: fully independent level (step 2, Claude's proposal) or a wider m with σ ∝ δ_H kept?
3. Training budget: 100k first (≈ 2.8 h, two seeds), then the 250k recipe only if the 100k looks good?

## Log
- 2026-12-15: slice created (Marco: next slice = noise, the MCMC floor becomes a to-do). Worktree `../Exoplanets_Marco_015` from `main` (`83f9c65`). Plan drafted.

## Outcome
(filled in when done)
