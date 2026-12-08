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

**Result:** (filled in after the run)
