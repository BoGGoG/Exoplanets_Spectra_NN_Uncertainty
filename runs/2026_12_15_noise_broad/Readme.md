# Slice 015, second run: training on noise = "broad" (prepared 2026-12-15, not started)

Why: the real WASP-39b error-bar shape lies inside the ABC 5-95 % band in only 6 % of the PRISM bins (bluer / flatter, more bin-to-bin
structure); real JWST instruments (Carter et al. 2024) have local log-slopes from -0 to +2.6, ABC 0.5-5. A model trained on ABC shapes only
may misread such shapes.

- Generator `noise = "broad"` (`source_jax/atmo/generator.py`): as "independent" (level 0.3-300 ppm log-uniform, cap 0.03 c0, ABC shape j),
  times a random smooth tilt exp(D(λ) - D(1.5 µm)), D = Σ_{k=1..4} a_k P_k(u) (Legendre in ln λ over 0.5-12 µm), a_k ~ N(0, τ²),
  τ ~ U(0, 2.0), tilt clipped to ×/÷ 20; per-spectrum jitter level log-uniform 0.02-0.15 dex (independent: 0.05 fixed).
- `shape_survey.py`: local log-slopes of the real JWST spectra vs ABC. `calibrate.py`: τ_max choice. Result (4000 shapes):

  | τ_max | real slopes inside 5-95 % | WASP-39b PRISM bins in 5-95 % band |
  |---|---|---|
  | 0 (= independent) | 4 / 7 | 0.06 |
  | 1.0 | 5 / 7 | 0.26 |
  | 1.5 | 6 / 7 | 0.58 |
  | **2.0** (chosen) | 6 / 7 | 0.76 |
  | 3.0 | 6 / 7 | 0.93 |

  The one slope outside (G395H NRS1, -1.8) comes from a single noisy edge bin.
- Model-free check (`../2026_12_15_noise_independent/check_independence.py`): R² of T from the σ features + ln c 0.164 / 0.161
  (Ariel / random layouts) = ln c alone 0.166 / 0.167: the noise tells nothing about T beyond c.
- `config.toml`: the 100k recipe of `../2026_12_15_noise_independent` with `noise = "broad"`; `launch.sh 0 1` → `out/st_s{0,1}`
  (≈ 3 h on the GPU for both in parallel). Run from a detached worktree (RUNBOOK).
- Evaluation: `source_jax.atmo.evaluate` has sets A_b, ariel_b, F_b (same theta / planets as A, ariel, F); D flag reference A_b for this model.
