# 015: Noise independent of the planet
Status: **done** 2026-12-16 (Marco's OK) | Created: 2026-12-15 | Depends on: 014 (σ × k finding, IG, WASP-39b first look), 012 (final model recipe), 011 (generator) | Branch: `slice-015-noise` (worktree `../Exoplanets_Marco_015`)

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
- [x] 1. **Real noise, what does it look like?** (CPU, downloads only with OK)
      a. ABC (`AuxillaryTable.csv`, Zenodo 6770103; Changeat & Yip 2023): per-spectrum noise vs planet (T, R_p, scale height, star). ABC chose the
         number of transits per planet to reach an SNR threshold, so its noise is probably *also* tied to the planet: how strongly (R² of T on ln σ / c)?
      b. WASP-39b: published error bars and bin edges (Rustamkulov 2023 PRISM, Powell 2024 MIRI; or the JTEC combined spectrum behind our file).
         Gives the real σ level and shape over λ (σ / δ_H, k relative to our generator's formula).
      Output: the σ range and shapes the new generator must cover. If the downloads are not wanted: skip, choose wide ranges in 2.
- [x] 2. **Generator option `noise = "independent"`** (default stays `"scale_height"`: old runs and test sets reproduce exactly).
      - Level: σ_ref (ppm at λ_ref = 1.5 µm, Δλ = WIDTH_REF) **log-uniform, independent of θ and of the planet**; range from step 1
        (placeholder 20–2000 ppm, i.e. SNR from far above to far below today's).
      - Shape over λ: photon shape of a random star (T_⋆ 3000–7000 K, instead of the fixed 5500 K) × a smooth random tilt (λ^a, a ∈ [−1, 1])
        × per-bin log-normal jitter (0.1 dex); keeps the √(1 / Δλ) bin-width scaling.
      - Model-free check (no training): R² of T (and h) on ln(median σ / c) ≈ 0 (today 0.075 ariel / 0.084 A by `sigma_scan.py`: small linearly, yet the model uses it), SNR distribution vs today's.
      - Tests: default unchanged (bitwise on a fixed key), independence (correlation of σ_ref with θ ≈ 0), shapes and bin-width scaling.
      - Alternative to discuss (Marco): keep σ ∝ δ_H but widen m to 0.1–10 (weaker, not removed: h spans ≈ 27× between its 5 % and 95 % quantiles).
- [x] 3. **Retrain** the final recipe on the new noise (**ask first**): Set Transformer as `out_st_s{0,1}` (100k steps, b512; ≈ 2.8 h for both
      seeds in parallel), the 100k recipe because 013 showed it within 0.1–0.9 % of 250k. If it is good: the 200k + 50k recipe for the final model
      (≈ 7 h, two seeds). Test sets: the 012 sets (old noise) + the same layouts and θ with the new noise (`ariel_n`, `A_n`, `F_n`; new seeds).
      Done 2026-12-15 (100k, `runs/2026_12_15_noise_independent`); the 250k recipe not yet decided.
- [x] 3b. **Broad run** (Marco 2026-12-15: broader noise shapes): `noise = "broad"`, `runs/2026_12_15_noise_broad`; first try failed (NaN, fixed
      in `c931cd5`); rerun 2026-12-16 done, evaluated (RESULTS step 3b). WASP-39b still flagged.
- [x] 4. **Evaluate** (GPU in the end). Reading rules fixed before the runs:
      - **Fixed:** σ × k (k = 0.5 … 2) moves the median T and CO by < 0.03 z (today 0.10–0.17), and D flags ≤ 2× the k = 1 count at every k.
      - Accuracy: cross table old / new model × old / new noise (R̄ per set and parameter, NLL, calibration). Expected: the new model is worse on
        the old-noise sets (it lost the σ shortcut) — that cost is the size of the shortcut, reported, not a failure.
      - R̄ vs SNR (binned by σ_ref): where does the model stop being useful?
      - Done 2026-12-16: cross table (+ `_b` sets) and σ × k (seed 0): **new model passes on its own noise**, old model fails. R̄ vs SNR not done (→ IDEAS).
- [x] 5. **WASP-39b again** (`runs/2026_12_15_wasp39b_ig/wasp39b_ig.py` on the new model): σ × k scan; with the real error bars if step 1b has them.
      Expected: T no longer follows k; D in range over a wider k.
- [ ] 6. Optional: IG w.r.t. σ (now with in-range baselines?), D at σ / 2. Not done (→ IDEAS).
- [x] 7. Notebook `notebooks/slice_015_noise.py`: real vs generator noise, σ × k before / after, cross table, WASP-39b (R̄ vs SNR not in it); `marimo check`.

## Definition of done
- Generator option + tests; model-free independence check; retrained model (≥ 2 seeds) evaluated with the rules of step 4; RESULTS entries.
- marimo notebook `notebooks/slice_015_noise.py` shows the results; Outcome.

## Questions for Marco
1. Downloads for step 1: ABC `AuxillaryTable.csv` (Zenodo; its archive size still to check) and the WASP-39b data products? Or skip step 1?
2. Noise model: fully independent level (step 2, Claude's proposal) or a wider m with σ ∝ δ_H kept?
3. Training budget: 100k first (≈ 2.8 h, two seeds), then the 250k recipe only if the 100k looks good?

## Log
- 2026-12-16 (session 1, end): **slice closed** (Marco: "close the slice now"; no third run). Outcome written; STATE, IDEAS, HANDOFF, handoff;
  worktree outputs (`runs/2026_12_16_wasp39b_real_sigma/out`, `runs/2026_12_15_noise_independent/logs`) moved to the main checkout.
  Merge into `main` and push: waiting for Marco's OK.
- 2026-12-16 (session 1, evening): commit `85cacba` (Marco's OK). Window-wise swap real ↔ ABC median σ shape (`window_swap.py`, GPU):
  **no single window; the 2–5.4 µm range together** (real σ 4–5× below ABC's relative to 1.5 µm) puts WASP-39b out of range. Missing
  training feature: σ flat / falling from 1.5 to 5 µm. CH4 and CO also shift with the σ shape (ABC shape: CH4 −7.2 vs −6.6); H2O stable.
  RESULTS entry (step 5c).
- 2026-12-16 (session 1, late afternoon): commit `62d490f` (Marco's OK). Shape diagnostics (Marco: on the GPU), `shape_diag.py`: PRISM only,
  smoothed σ, MIRI step removed, combinations → **all still flagged** (D / D_flag 0.98–1.82 for new + broad). Cause: the large-scale shape of
  the PRISM σ, not roughness or the MIRI step. T follows the MIRI σ level (no step: +300 K). RESULTS entry (step 5b).
- 2026-12-16 (session 1, afternoon): **broad run done** (14:22; 100k, NaN steps 0.03 %, no rescue; val NLL −2.80 / −2.82; run worktree
  removed). Eval (GPU): equal to the independent model on `_n` and old noise, better on `_b` (F_b flagged 4 % vs 18 %); D_flag 1.02 / 1.03.
  σ × k (`sigma_scan.py` now takes `_b` sets): as the independent model (signed ≈ 0, |shift| T 0.04 / 0.05 on ariel_b / ariel_n).
  **WASP-39b still flagged** (broad D 1.53 / 1.22 vs 1.02–1.03); flat shape now in range but T 2000–2300 K vs ≈ 1300 K (ABC shapes) vs
  1440–1560 K (real shape): T still hangs on the σ shape. Abundances agree across new + broad models within 0.1 dex. Real σ: 0.11 dex
  roughness, +0.3 dex step PRISM → MIRI. RESULTS entry (step 3b).
- 2026-12-16 (slice 016's remark): the σ × k rule uses the median *signed* shift; median |shift| added to RESULTS: new model on ariel_n
  T 0.039 / 0.050 at k = 0.5 / 2 (CO 0.044 / 0.070), above 0.03, but 6–8× below the old model (0.30–0.36). `sigma_scan_*.npz` moved to the
  main checkout (`runs/2026_12_15_noise_independent/out/`).
- 2026-12-16 (session 1, later): step 5, WASP-39b with the real σ (Marco: on the GPU), `runs/2026_12_16_wasp39b_real_sigma/`: **both models
  flag WASP-39b** (new D 1.22 / 1.72 vs flag ≈ 1.0; old 1.63 vs 0.36). New model: abundances stable over σ × 0.25 … 4 (H2O −5.4, CO2 −6.9,
  CH4 −6.6, CO −5.4), T 1480 K at k = 1 but still moving with k (out of range). Shape check: same depths and σ level, ABC shapes → new model
  in range (1–4 % flagged), T 1250–1360 K; real shape → flagged, T 1480 K; flat → 2300 K. **The flag comes from the noise shape** → argues
  for the broad run. RESULTS entry.
- 2026-12-16 (session 1, morning): σ × k on the GPU (Marco), seed 0, old (`out_st_s0`) and new (`st_s0`) model, sets ariel, A, ariel_n, A_n
  (`runs/2026_12_15_noise_independent/out/sigma_scan_{old,new}_st_s0.npz`, 015 worktree; old CPU scan kept as `_cpu`, same to 3 decimals).
  **New model on its own noise passes the rule** (T shift ≤ 0.016 z, CO ≤ 0.001 z; flags 422 / 272 / 166 at k = 0.5 / 1 / 2 on ariel_n).
  Old model fails on every set (T up to +0.17 z). New model on the old noise, ariel: T −0.10 z at k = 0.5 (49 flagged; not yet understood;
  old shape bluer than ABC's). RESULTS entries (steps 3–4, σ × k); notebook section 5; section 4 softened (old model also out of range on the new noise).
- 2026-12-16 (session 1, night, later): fix committed (`c931cd5`); broken broad outputs moved to `runs/2026_12_15_noise_broad/out_broken`,
  run worktree removed; **broad run not restarted** (Marco: not yet). Notebook `notebooks/slice_015_noise.py` started: noise shapes and
  levels (generator / ABC / WASP-39b), independence table, training curves, old vs new model cross table, D distribution; `marimo check` OK,
  HTML export 5 charts.
- 2026-12-16 (session 1, night): Eval of `noise_independent/out/st_s{0,1}` on the GPU (12 min; the default prediction chunk ran out of memory
  with ≈ 10 GB of the GPU taken by another process → env `ATMO_PRED_CHUNK_SCALE` in `train.pred_chunk`, default unchanged; run with 0.25).
  New model on new noise ≈ old model on old noise (T RMSE/prior A_n 0.62, ariel_n 0.36; old model on A_n 1.35–1.46); on old noise almost
  unchanged (A 0.64 → 0.67). D_flag 0.99 (on A_n; old 0.36), D–error ρ −0.73…−0.79. Broad run started 03:00 and **stopped at step 5093**:
  11–12 % NaN steps, seed 1 all members rescued. Cause: the tilt pushed red bins to many × the depth, c ≤ 0 in 0.02–0.08 % of spectra.
  Fix: smooth σ capped at BROAD_BIN_MAX_C = 1.0 × c0 per bin (independent mode reaches 0.9); 0 of 50k training-like spectra with c ≤ 0;
  binds in 0.9 % of bins (4.9 % of spectra). Test added. Independent model on the fixed _b sets: RMSE +0.01–0.04 vs _n, flagged ariel_b
  0.31–0.33 (ariel_n 0.23–0.25), F_b 0.18 (F_n 0.03).
- 2026-12-15 (session 1, 19:10): training `runs/2026_12_15_noise_independent/out/st_s{0,1}` done (100k; val NLL ens −2.72 / −2.82).
  CPU evaluation started 18:55, **stopped by Marco at 19:10** (he needs the PC); no eval output written. **Next: evaluate on the GPU**
  (`$JPY -m source_jax.atmo.evaluate --out <main>/runs/2026_12_15_noise_independent/out/st_s<seed>`, minutes on the GPU; on the CPU
  ≈ 30–40 min per seed, C2 / C / S1200 dominate). Broad run prepared (`4229fda`), **not started** (ask first).
- 2026-12-15 (session 1, evening): Marco: prepare the second run with broader noise shapes. Generator `noise = "broad"`: ABC shape × random
  smooth Legendre tilt in ln λ (deg 1–4, coefficient sd τ ~ U(0, 2.0), clipped ×/÷ 20) × per-spectrum jitter 0.02–0.15 dex. τ_max from
  `runs/2026_12_15_noise_broad/calibrate.py`: WASP-39b PRISM bins inside the 5–95 % band 0.76 (ABC only: 0.06), 6 / 7 real JWST local
  slopes inside. Model-free check: R² of T from σ features + ln c 0.164 / 0.161 = ln c alone. "scale_height" and "independent" bitwise
  unchanged vs `7a08df3`; 2 new tests; atmo tests pass; CPU smoke test OK. Evaluate: sets A_b, ariel_b, F_b. Config + launch ready, **not started**.
- 2026-12-15 (session 1, later 3): Marco: commit and start both runs. Commit `7a08df3`; detached worktree `../Exoplanets_Marco_run015`
  (outputs → main checkout `runs/2026_12_15_noise_independent/out`), seeds 0, 1 started ≈ 15:55 (pids 568913, 568915), 100k steps each.
  Step 1b during training: our WASP-39b file = FIREFLy PRISM (Rustamkulov 2023) + Tiberius MIRI (Powell 2024); real σ fetched
  (`runs/2026_12_15_wasp39b_errors/`, RESULTS). Real σ ≈ 0.27 × the 014 assumption; real shape outside the ABC shapes (6 % of bins inside 5–95 %).
- 2026-12-15 (session 1, later 2): Marco: level 0.3–300 ppm log-uniform, shapes from ABC (as proposed); look for the WASP-39b data during
  training. Code: `noise_shapes_abc.npz` (2000 random ABC shapes, `make_noise_shapes`), `noise_sd_independent` draws a random shape, per-bin
  jitter 0.05 dex. **Smoke test: NaN** (70–80 % of steps skipped): 0.1 % of spectra had mean depth c ≤ 0 (small planets, 300 ppm × red shape ×
  narrow bins). **Fix: σ_ref ≤ 0.03 c0** (c0 = noise-free mean depth; old generator's 99 % of σ_ref / c = 0.031): depends on the planet only via
  c, which the model sees, so no information on θ beyond c. Binds for ≈ 80 % of spectra (only deep transits reach 300 ppm).
  Model-free check `runs/2026_12_15_noise_independent/check_independence.py` (20k spectra): R² of T from the σ features + ln c (gradient
  boosting, 5-fold) **0.159 / 0.164** (ariel / random) = ln c alone 0.165 / 0.167; old noise 0.324 / 0.258. Typical rms feature / σ: median
  2.8 (ariel; old 1.7), 5–95 % 0.15–101. Smoke test OK after the fix. Default noise bitwise unchanged vs `main`; atmo tests pass.
- 2026-12-15 (session 1, later): Marco: commit and start. Step 1a done: ABC Level 1 `all_data.csv` + `observations.hdf5` fetched by HTTP range
  requests (113 MB of the 3.8 GB zip) into `data/abc/`; `runs/2026_12_15_abc_noise/` (RESULTS). ABC noise ∝ δ_H too (SNR-targeted transits), but
  σ / c has no linear T information there (R² 0.000 vs 0.10 ours); ABC's shape varies and is much redder (×30 at 7.3 µm vs ×6.9 ours).
  Today's generator σ_ref: 1.2–151 ppm (5–95 %), ABC 1.2–38 ppm: the placeholder 20–2000 ppm was too high → SIGMA_REF_RANGE in code 1–1000 ppm (provisional).
  Step 2 code: `noise = "independent"` in `generator.simulate` / `AtmoTrainConfig.noise` (default bitwise unchanged vs `main`, checked on 350
  spectra; 3 new tests in `tests_jax/test_atmo.py`; atmo tests pass). Ranges still to fix with Marco.
- 2026-12-15: slice created (Marco: next slice = noise, the MCMC floor becomes a to-do). Worktree `../Exoplanets_Marco_015` from `main` (`83f9c65`). Plan drafted.

## Outcome (2026-12-16)
- **Generator options** `noise = "independent"` (level 0.3–300 ppm log-uniform, cap σ_ref ≤ 0.03 c0, random ABC shape, jitter) and `"broad"`
  (+ smooth Legendre tilt, per-spectrum jitter, per-bin cap σ ≤ c0); default `"scale_height"` bitwise unchanged; tests. Model-free check:
  the σ features tell T no more than ln c alone (R² 0.16 vs old 0.26–0.32).
- **Retrained Set Transformer** (100k recipe, 2 seeds each): on its own noise as accurate as the old model on the old noise (T RMSE/prior
  ariel_n 0.36, A_n 0.62); the old model fails on the new noise (1.15–1.46, out of range). Broad = independent on old and `_n` noise, better
  on broad shapes. **σ × k: the predictions no longer follow σ** (signed median ≤ 0.016 z; median |shift| 0.02–0.05 z vs old 0.30–0.36).
- **WASP-39b with its published σ (PRISM + MIRI): out of range for every model.** Cause: the large-scale PRISM σ shape, flat / falling from
  1.5 to 5 µm (4–5× below the ABC shapes there), not the roughness or the MIRI step. **H2O −5.3…−5.4 in every variant**; T (1250–2300 K),
  CH4 (−6.6 … −7.3) and CO depend on the assumed σ shape → not reported as results.
- Not done (→ IDEAS): training shapes with JWST-like red σ, R̄ vs SNR, the long D tail, the T shift on the old noise, IG w.r.t. σ, 250k recipe.
- Notebook `notebooks/slice_015_noise.py`; RESULTS 2026-12-15 / 2026-12-16 (slice 015, steps 1a–5c).
