# Slice 009: does the peak learning rate keep Stage 0a slow? (lr test, 2026-12-08)

**Question (Marco, 2026-12-08):** was the learning rate what kept Stage 0a learning slowly? In 2b, D1 and the 1M-step run the validation KL
stays at 0.15–0.3 while the cosine lr is near 1e-3 and falls only as the lr falls; the EMA of the weights is 2–3× better than the raw weights
in the high-lr phase. Both point to an lr-noise floor, but in a cosine schedule lr and step count move together.

**Test:** 2b exactly (`config.toml`: R ∈ [0.5, 100], 90k steps, batch 128, seed 0, cosine to 1e-5, no clipping / EMA, the same 512 validation
spectra), only the peak lr changed: 3e-4 (`out_lr3e-4`) and 1e-4 (`out_lr1e-4`), run in parallel on the GPU (≈ 15 min).
```bash
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
PYTHONUNBUFFERED=1 nohup $JPY -m source_jax.binning.train0a --config runs/2026_12_08_stage0a_lr/config.toml --set train.lr=3e-4 \
  --out runs/2026_12_08_stage0a_lr/out_lr3e-4 > runs/2026_12_08_stage0a_lr/out_lr3e-4.log 2>&1 &
```

**Reading rule (fixed before the run).** Metric: median validation KL of the ensemble at step 90k, same validation set as 2b
(2b: 0.0247 at 90k; D1, 270k steps, same set: 0.0125). Also the curves at equal steps.
- Best arm ≤ 0.0125 (D1 level with 1/3 of the steps): the long high-lr phase was the brake. Lower the peak lr for steps 1–2 and later runs.
- Best arm in 0.019–0.031 (2b ± 25 %): the peak lr in this range is not the brake; go on with steps 1–2.
- In between: partly. One seed only, seed noise unknown: anything decisive gets 2 more seeds.

**Result (2026-12-08, 15:31–15:47, both runs together ≈ 16 min, code at `2db0124`):** a lower peak lr is **worse**, not better.

| step | 2b, peak 1e-3 | peak 3e-4 | peak 1e-4 |
|---|---|---|---|
| 30k | 0.254 | 0.231 | 0.837 |
| 60k | 0.094 | 0.116 | 0.262 |
| 90k (end) | **0.0247** | **0.0528** | **0.1835** |

(median validation KL of the ensemble, same 512 spectra; D1 at 270k: 0.0125). Members at 90k: 2b 0.032–0.036, 3e-4 0.058–0.068,
1e-4 0.19–0.22 (no overlap). σ ratios at 90k: 2b +3 %, 3e-4 +5 %, 1e-4 +14–16 %.
Reading: outside both bands of the rule, on the side it did not foresee. The high-lr phase is not wasted: it is where the progress is made,
and the low-lr phase only makes it visible (it removes the lr noise). Too high a peak lr is not why Stage 0a is slow. Open: would a
*higher* peak lr (2e-3, 3e-3) be faster? One seed.

## Batch 1 (2026-12-08, ≈ 15:55, Marco away for 1 h: "start one or more runs")
Same config, 4 runs in parallel (`run_batch.sh`, then `eval0a --no-new` on each for the common test sets A–E):
- `out_lr2e-3_clip`, `out_lr3e-3_clip`: peak lr 2e-3 / 3e-3, gradient clipping at norm 100 (a higher lr risks the loss spikes of the 1M run);
- `out_lr1e-3_clip`: 2b + clipping at 100, the control for the clipping;
- `out_lr1e-3_seed1`: 2b with seed 1 (init, data and validation set differ): the seed noise of 2b. Its validation KL is on another
  set; compare it on test set A.

**Reading rule (fixed before the run):** compare at 90k against the control `lr1e-3_clip`, validation KL and A median KL; the seed spread
|seed 1 − seed 0| on A sets the noise level.
- Best higher-lr arm ≤ 0.6 × control and the gap > 2 × the seed spread: a higher peak lr is a cheap speed-up; batch 2 tries a still higher lr.
- Within 2 × the seed spread: the peak lr is near its best at 1e-3; the lr is not the brake in either direction.
- Worse: 1e-3 is already at or above the best peak lr.

**Result batch 1 (15:56–16:13, all 4 runs ok):** at 90k steps

| run | val KL | A KL | A \|σ ratio − 1\| (r, a) | B fine KL | B coarse KL | B coarse \|σ−1\| | C KL |
|---|---|---|---|---|---|---|---|
| 2b (1e-3, seed 0) | 0.0247 | 0.0267 | 3.6, 3.5 % | 0.044 | 0.081 | 13 % | 0.91 |
| 1e-3 + clip | 0.0257 | 0.0249 | 3.5, 3.4 % | 0.041 | 0.088 | 14 % | 1.00 |
| 1e-3, seed 1 | (other set) 0.0235 | 0.0254 | 3.7, 3.5 % | 0.039 | 0.084 | 16 % | 0.59 |
| 2e-3 + clip | 0.0248 | 0.0253 | 3.9, 3.7 % | 0.038 | 0.058 | 8 % | 0.51 |
| 3e-3 + clip | 0.0258 | 0.0259 | 4.4, 4.6 % | 0.034 | 0.048 | 8 % | 0.48 |
| (D1, 1e-3, 270k) | 0.0125 | 0.0137 | 2.3, 2.9 % | 0.022 | 0.035 | 4 % | 0.61 |

Seed spread on A: 0.0254 vs 0.0249 (≈ 2 %). Clipping changes nothing (clipped fraction < 0.1 %), but 3e-3 met non-finite gradient norms
(clipped) and 2e-3 norms up to 1e8. **Reading (rule above): within the seed spread on the primary metrics (validation KL, A): the peak lr is
flat from 1e-3 to 3e-3 and worse below; the lr is not the brake in either direction.** Hint only: the higher lr is better on the fixed
coarse layout B coarse (0.048–0.058 vs 0.081–0.088 for three 1e-3 runs) and on C (but C varies 0.59–1.00 between seeds of 1e-3). B is
diagnostic only.

## Batch 2 (16:14): is the B coarse gain of a higher lr real, and where does the lr break?
`out_lr2e-3_clip_seed1`, `out_lr3e-3_clip_seed1` (the seed-1 copies of the two higher-lr arms), `out_lr5e-3_clip` (seed 0), `out_lr1e-3_seed2`
(third seed of 2b, for the spread).
**Reading rule (fixed before the run):** the B coarse gain is real if both seed-1 higher-lr runs have B coarse KL below all three 1e-3 runs
(lowest so far 0.081, and seed 2's); otherwise seed noise. 5e-3: A KL ≤ 0.027 and B coarse ≤ 0.058 → the plateau extends further;
worse or non-finite losses → 3e-3 is at the edge. Either way B stays diagnostic: at most it picks the lr for steps 1–2 and the revised 0a.

**Result batch 2 (16:14–16:31, all 4 runs ok):** at 90k steps (with batch 1 for comparison)

| run | val KL | A KL | A \|σ−1\| | B fine KL | B coarse KL | B coarse \|σ−1\| | C KL |
|---|---|---|---|---|---|---|---|
| 1e-3, seeds 0 / 0 + clip / 1 / 2 | 0.023–0.026 | 0.025–0.027 | 3.3–3.7 % | 0.039–0.044 | **0.081–0.088** | 13–16 % | 0.59–1.00 |
| 2e-3 + clip, seed 0 / 1 | 0.025 / 0.023 | 0.025 / 0.025 | 3.7–4.1 % | 0.038 / 0.034 | **0.058 / 0.053** | 7–8 % | 0.51 / 0.56 |
| 3e-3 + clip, seed 0 / 1 | 0.026 / 0.027 | 0.026 / 0.027 | 4.4–4.7 % | 0.034 / 0.037 | **0.048 / 0.045** | 7–8 % | 0.48 / 0.55 |
| 5e-3 + clip, seed 0 | 1.10 | 1.11 | 85–173 % | 1.28 | 1.02 | 44–80 % | 1.72 |

**Reading (rules above):** the B coarse gain is real (both seed-1 runs below all four 1e-3 runs; σ error on B coarse halves, 13–16 % → 7–8 %).
5e-3 fails (non-finite gradient norms in 13 of 18 windows; KL ≈ 1): 3e-3 is near the edge (non-finite norms in 6 and 2 windows, clipped).
On the training distribution (A, validation) the peak lr is flat from 1e-3 to 3e-3; 3e-3 is slightly wider on A (4.5 vs 3.5 %).
**Overall: the peak lr is not why Stage 0a learns slowly** (A is the same at 1e-3–3e-3, worse below). A higher peak lr (2e-3) does help the
hard fixed layouts and set C, at no cost on A; 2e-3 is the best value tested. Whether to use it for steps 1–2 (and lose the direct comparison with
2b / D1) is Marco's call.
