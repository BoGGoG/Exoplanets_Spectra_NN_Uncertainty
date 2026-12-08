# Slice 009: cosine with warm restarts and exponentially decaying peaks (2026-12-08)

**Asked by Marco (2026-12-08):** a schedule with a short linear warmup, then cosine decay with restarts; each restart jumps to a lower peak than
the one before, the peaks decaying exponentially; the number of restarts and the decay are hyperparameters.

**Schedule** (`source_jax/binning/train0a.make_schedule`, options `restarts` R and `restart_decay` g, off by default): the 90k steps are split
into R + 1 cycles of equal length; the first begins with the 500-step linear warmup; cycle k starts at 2e-3 · g^k and decays (cosine) to 1e-5.

| run | R | g | cycles start at | peaks | mean lr |
|---|---|---|---|---|---|
| `out_r2_g0.5` | 2 | 0.5 | 0, 30k, 60k | 2e-3, 1e-3, 5e-4 | 5.9e-4 |
| `out_r4_g0.5` | 4 | 0.5 | 0, 18k, 36k, 54k, 72k | 2e-3 … 1.25e-4 | 3.9e-4 |
| `out_r4_g0.7` | 4 | 0.7 | 0, 18k, 36k, 54k, 72k | 2e-3, 1.4e-3, 9.8e-4, 6.9e-4, 4.8e-4 | 5.6e-4 |

Everything else is the base of steps 1–2 (`config.toml`: 2b settings, peak 2e-3, clipping at 100, seed 0, same 512 validation spectra).
Baseline (one cosine, `runs/2026_12_08_stage0a_lr/out_lr2e-3_clip`, seeds 0 / 1, mean lr 1.0e-3): validation KL 0.0248 / 0.0231, test set A
0.0253 / 0.0245, B coarse 0.058 / 0.053. Spread of A over the eight cosine runs at peak 1e-3 to 3e-3: 0.0245–0.0270.

Run (≈ 17 min, 3 runs in parallel from a code snapshot, then `eval0a --no-new`):
```bash
cp runs/2026_12_08_stage0a_restarts/run_batch.sh /tmp/rs.sh && nohup bash /tmp/rs.sh "$PWD" runs/2026_12_08_stage0a_restarts r1 \
  "r2_g0.5|--set train.restarts=2 --set train.restart_decay=0.5" "r4_g0.5|--set train.restarts=4 --set train.restart_decay=0.5" \
  "r4_g0.7|--set train.restarts=4 --set train.restart_decay=0.7" > /dev/null 2>&1 &
```

**Reading rule (fixed before the run).** Primary: median KL on test set A at 90k (and validation KL).
- A < 0.023 (below all eight cosine runs by more than their spread): restarts help at a fixed budget; confirm with a second seed before using them.
- A in 0.023–0.028: no gain at the end of training.
- A > 0.028: worse (the short last cycles cost more than the restarts give).
Also reported, as information: the validation KL at the end of each cycle against the cosine baseline at the same step (what an early stop or a
snapshot ensemble would get), and B coarse / C (diagnostic only).

**Result (2026-12-08, batch 17:11–17:28, code `07fa623`): restarts are worse at the end of training (rule: A > 0.028 for all three, r2_g0.5 at the border).**

| run | A median KL | A mean of members | val KL 90k | B fine | B coarse | C | D |
|---|---|---|---|---|---|---|---|
| cosine 2e-3 + clip, seed 0 / 1 | 0.0253 / 0.0245 | 0.036 / 0.036 | 0.0248 / 0.0231 | 0.038 / 0.034 | 0.058 / 0.053 | 0.51 / 0.56 | 0.009 / 0.009 |
| `out_r2_g0.5` | **0.0285** | 0.037 | 0.0268 | 0.043 | 0.088 | 0.86 | 0.016 |
| `out_r4_g0.5` | **0.0303** | 0.038 | 0.0308 | 0.047 | 0.150 | 0.77 | 0.021 |
| `out_r4_g0.7` | **0.0301** | 0.040 | 0.0286 | 0.051 | 0.090 | 0.92 | 0.017 |

Validation KL at the cycle ends (baseline seed 0 / 1 at the nearest logged step):

| step | cosine | r2_g0.5 | r4_g0.5 | r4_g0.7 |
|---|---|---|---|---|
| 18k (base 20k) | 0.55 / 0.71 | | 0.090 | 0.087 |
| 30k | 0.30 / 0.34 | 0.054 | | |
| 36k (base 35k) | 0.29 / 0.27 | | 0.056 | 0.054 |
| 54k (base 55k) | 0.13 / 0.093 | | 0.046 | 0.038 |
| 60k | 0.11 / 0.097 | 0.034 | | |
| 72k (base 70k) | 0.056 / 0.062 | | 0.036 | 0.035 |
| 90k | 0.025 / 0.023 | 0.027 | 0.031 | 0.029 |

- At 90k all three are above the eight cosine runs (A 0.0245–0.0270); B coarse, C and D are worse too (B coarse 1.5–2.8×, D ≈ 2×).
  Calibration on A is unchanged (σ ratios +3 %, coverage 0.70 / 0.96 in all runs).
- Before the end, every cycle end is far better than the cosine at the same step (2–6× lower val KL up to 60k): a restart schedule gives a good
  model at any time, but does not reach a better one at a fixed budget. The total time at low lr matters more than the number of low-lr phases.
- One seed each; the differences to the cosine at 90k (0.003–0.006) are about two cosine seed spreads, so "worse" is weak for r2_g0.5, clear for R = 4.
