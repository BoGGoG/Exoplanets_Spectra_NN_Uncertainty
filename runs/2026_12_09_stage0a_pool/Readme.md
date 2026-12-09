# Slice 009, step 3': cheaper spectra (layout pool) and precision features (2026-12-09)

**Question.** Steps 1–2 showed that the number of spectra seen is the main brake of Stage 0a (O2, batch 512: A 0.0118 vs 0.025), and the bin
physics part of it (O1). A spectrum cost 4.4 ms of host time per 128 (layouts 3.5, simulation 0.9), more than the training step. Marco (2026-12-09):
do both (a) cheaper spectra and (b) physics-like token features.
- **(a) Layout pool** (`train.pool_size`, `source_jax/binning/pool.py`): N layouts drawn once from `random_layout`, grouped by padded length and kept
  on the device with their exact bin averages; every batch takes random layouts of one group and draws fresh θ, exposure and noise on the device.
  Only the layouts are reused. Benchmark (one run alone, 3k steps): fresh batch 128 ≈ 11 ms per step, pool batch 128 ≈ 4 ms, pool batch 512 ≈ 7.5 ms.
- **(b) Precision features** (`model.precision_feats`): w = (σ_ref/σ)² and w (y − 1.5)/0.5 as token features 25–26 (a real spectrum has its
  error bars; the exact posterior is made of sums of w h hᵀ and w h y).

**Phase 1** (`config.toml`): O2 settings (R ∈ [0.5, 100], 90k steps, effective batch 512 = 2 × 256 with gradient accumulation, cosine 2e-3 → 1e-5,
clip 100, the same 512 validation spectra per seed), pool of 1M layouts.

| run | change | seed |
|---|---|---|
| `out_p_s0`, `out_p_s1` | — | 0, 1 |
| `out_f_s0`, `out_f_s1` | `--set model.precision_feats=true` | 0, 1 |

```bash
cp runs/2026_12_09_stage0a_pool/run_batch.sh /tmp/s3p1.sh && nohup bash /tmp/s3p1.sh "$PWD" runs/2026_12_09_stage0a_pool p1 \
  "p_s0|" "p_s1|--set train.seed=1" "f_s0|--set model.precision_feats=true" "f_s1|--set model.precision_feats=true --set train.seed=1" > /dev/null 2>&1 &
```
Metrics: `$JPY runs/2026_12_08_stage0a_steps12/rule_metrics.py label=runs/2026_12_09_stage0a_pool/out_x ...`.

**Reading rules:** fixed before the runs in `docs/slices/009-stage0a-followup.md` ("Reading rules for step 3'"). P vs O2 (0.0118): both ≤ 0.0135 →
pool equivalent; both ≥ 0.015 → reuse costs accuracy (phase 2 with 4M layouts). F vs P̄: ≤ 0.8 → help clearly, (0.8, 0.9] → small gain,
(0.9, 1.1) → no effect, ≥ 1.1 → hurt.

**Result of phase 1 (2026-12-09, 01:01–01:52, code `6423f8c` + `out_code_p1/uncommitted.diff`): P = pool equivalent, F = small gain.**

| run | A KL | val KL | B fine σ_r | B coarse σ_r | A: σ_r off > 10 % | B fine KL | B coarse KL | C KL | D KL | time |
|---|---|---|---|---|---|---|---|---|---|---|
| O2 (fresh layouts) s0 / s1 | 0.0118 / 0.0118 | 0.0106 / 0.0096 | +6.2 / +5.8 % | +7.4 / +2.5 % | 3.8 / 3.0 % | 0.021 / 0.023 | 0.027 / 0.022 | 0.56 / 0.58 | 0.005 / 0.001 | 70 min |
| P (pool) s0 / s1 | **0.0125 / 0.0131** | 0.0110 / 0.0117 | +7.2 / +6.9 % | +4.8 / +7.9 % | 3.4 / 3.6 % | 0.023 / 0.027 | 0.024 / 0.032 | 0.54 / 0.59 | 0.002 / 0.002 | 50 min |
| F (pool + precision) s0 / s1 | **0.0111 / 0.0113** | 0.0110 / 0.0098 | +4.8 / +5.1 % | +2.4 / +4.9 % | 3.6 / 3.8 % | 0.020 / 0.021 | 0.023 / 0.029 | 0.25 / 0.33 | 0.003 / 0.005 | 50 min |

(Four runs in parallel on the shared GPU; O2 ran next to the two O1 runs. Coverage on A 0.68 / 0.96 in all runs.)
- P: both seeds ≤ 0.0135 → the pool is equivalent to fresh layouts (about 6–11 % above O2, within the rule).
- F: 0.87 / 0.88 of the P mean (0.0128) → small gain; also better on finer bins (C) and on the B fine width.
- 007 pass rule (C1–C3 on A, B fine, B coarse; C4 on A): F seed 0 is the first run to meet every criterion (B fine median |σ_r ratio − 1|
  4.8 %); F seed 1 misses only B fine (5.1 %). Every earlier run fails on B fine, including the 1M-step run (6.1 %), O2 (6.2 / 5.8 %) and P (7.2 / 6.9 %).
- Speed under load: 46 M spectra in 50 min instead of 70 (one run alone: ≈ 5.5× the spectra per second; with four runs the GPU is the limit).

**Phase 2** (`config_phase2.toml`, started 01:59): pool of 4M, precision features, 1M steps of 2 × 256 (512 M spectra), EMA 0.9999, keep_best,
checkpoints every 10k, seeds 0 and 1 in parallel (≈ 17 ms per step → ≈ 4.7 h). A real batch of 512 was ≈ 3× slower with two runs (GPU memory).
```bash
cp runs/2026_12_09_stage0a_pool/run_batch.sh /tmp/s3p2.sh && CONFIG=config_phase2.toml nohup bash /tmp/s3p2.sh "$PWD" runs/2026_12_09_stage0a_pool p2 \
  "l_s0|--resume" "l_s1|--set train.seed=1 --resume" > /dev/null 2>&1 &
```

**Result of phase 2 (2026-12-09, 01:59–06:35, code `6423f8c` + `out_code_p2/uncommitted.diff`): both seeds pass every criterion of the 007
rule → Stage 0a at R ≤ 100 passes with the cheap pipeline.**

| run | A KL | val KL | B fine σ_r | B coarse σ_r | A: σ_r off > 10 % | B fine KL | B coarse KL | C KL | D KL | coverage A | weights | time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L s0 | **0.0031** | 0.0031 | +2.0 % | −0.3 % | 0.8 % | 0.0028 | 0.0067 | 0.12 | 0.0021 | 0.686 / 0.958 | raw @ 990k | 4.56 h |
| L s1 | **0.0032** | 0.0036 | +2.1 % | +0.5 % | 0.9 % | 0.0032 | 0.0054 | 0.13 | 0.0020 | 0.686 / 0.960 | EMA @ 1M | 4.54 h |
| 1M-step run (R ≤ 300, batch 128) | 0.0094 | | +6.1 % | +1.3 % | 2.0 % | 0.018 | 0.015 | 0.021 | 0.0014 | 0.683 / 0.960 | EMA @ 990k | 3.8 h |

- Not levelled off: the raw validation KL falls by 74 / 60 % over the last 20 % of the steps (most of the gain comes as the cosine anneals).
- New sets (`eval0a --only-new`, information): bin-number scan KL ≤ 0.006 up to 300 bins, 0.03 at 500, 0.37 / 0.43 at 800, > 2 beyond;
  C2 (R 300–1000) 7.4 / 3.2 (the 1M run, trained to R 300: 0.18).
- Loss spikes: rare batches with enormous loss (10k-step window means of a member's training NLL up to 1e9, gradient norms up to overflow) in
  284 / 272 of 500 member windows (1M run: 65 of 500; the 90k runs: none). Clipping at 100 held them (0.04 % of steps clipped). Cause not examined.
