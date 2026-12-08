# Slice 009, steps 1–2: why does Stage 0a learn slowly? (2026-12-08)

**Question.** Attempt 2b (90k steps) reaches a median KL of 0.025 on test set A; the same model needs 270k steps for 0.014 (D1) and 1M steps for
0.009. The peak learning rate is not the brake (lr test) and warm restarts do not help (restart test). Two diagnostics (Marco: R ≤ 100, two seeds):
- **O1, oracle bin average:** the token gets the exact bin average f̄ᵢ of the toy template as a 25th feature (`SetConfig.oracle_fbar`, computed in
  the model from the bin edges). If learning the bin physics f̄(λ, Δλ) is the slow part, O1 learns much faster.
- **O2, batch 512:** 4× the spectra per step, the same 90k steps and lr; as 4 micro-batches of 128 with gradient accumulation
  (`train.grad_accum = 4`, the same update as one batch of 512; a real batch of 512 needs > 4 GB at 320 bins and ran out of GPU memory).
  If gradient noise / the number of spectra is the slow part, O2 learns faster.

**Settings** (`config.toml`): the base of steps 1–2 (2b settings, R ∈ [0.5, 100], 90k steps, batch 128, plain cosine from peak 2e-3 to 1e-5,
per-member clipping at 100, validation every 5k on the same 512 spectra). Baseline = `runs/2026_12_08_stage0a_lr/out_lr2e-3_clip{,_seed1}`.

| run | change | seed |
|---|---|---|
| `out_o1_s0`, `out_o1_s1` | `--set model.oracle_fbar=true` | 0, 1 |
| `out_o2_s0`, `out_o2_s1` | `--set train.grad_accum=4` | 0, 1 |

Run (4 in parallel from a code snapshot, then `eval0a --no-new`):
```bash
cp runs/2026_12_08_stage0a_steps12/run_batch.sh /tmp/s12.sh && nohup bash /tmp/s12.sh "$PWD" runs/2026_12_08_stage0a_steps12 r1 \
  "o1_s0|--set model.oracle_fbar=true" "o1_s1|--set model.oracle_fbar=true --set train.seed=1" \
  "o2_s0|--set train.grad_accum=4" "o2_s1|--set train.grad_accum=4 --set train.seed=1" > /dev/null 2>&1 &
```
Metrics of the rule: `$JPY runs/2026_12_08_stage0a_steps12/rule_metrics.py label=runs/.../out_x ...` (from the repo root).

**Reading rule:** fixed before the run in `docs/slices/009-stage0a-followup.md` ("Reading rules for steps 1–2"). In short, on the median KL
on A at 90k, both seeds: ≤ 0.014 → that factor is the main brake; 0.014–0.022 → part of it; ≥ 0.022 → not the brake; seeds on both sides of a
threshold → unclear (third seed). Secondary for O1: B fine σ_r error ≤ 5 % (baseline +10.5 to +11 %).

**Result (2026-12-08, batch 18:17–19:28, code: `07fa623` + the uncommitted diff in `out_code_r1/uncommitted.diff`):
O1 = part of the brake (A 0.0154 / 0.0152), O2 = the main brake (A 0.0118 / 0.0118).** Notebook `notebooks/slice_009_stage0a_followup.py`.

| run | A KL | val KL | B fine σ_r | B coarse σ_r | A: σ_r off > 10 % | B fine KL | B coarse KL | C KL | D KL | spectra | time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base s0 / s1 | 0.0253 / 0.0245 | 0.0248 / 0.0231 | +11.0 / +10.5 % | +8.1 / +7.4 % | 13.6 / 16.2 % | 0.038 / 0.034 | 0.058 / 0.053 | 0.51 / 0.56 | 0.009 / 0.009 | 11.5 M | 17 min |
| D1 (270k steps, lr 1e-3) | 0.0137 | 0.0125 | +7.1 % | +3.2 % | 3.5 % | 0.022 | 0.035 | | 0.006 | 35 M | 62 min |
| O1 s0 / s1 | **0.0154 / 0.0152** | 0.0144 / 0.0153 | +6.7 / +7.1 % | +1.0 / +2.5 % | 8.9 / 10.0 % | 0.026 / 0.024 | 0.016 / 0.017 | 0.22 / 0.21 | 0.003 / 0.005 | 11.5 M | 20.5 min |
| O2 s0 / s1 | **0.0118 / 0.0118** | 0.0106 / 0.0096 | +6.2 / +5.8 % | +7.4 / +2.5 % | 3.8 / 3.0 % | 0.021 / 0.023 | 0.027 / 0.022 | 0.56 / 0.58 | 0.005 / 0.001 | 46 M | 70 min |

(Time: four runs in parallel on the shared GPU; D1 on another day. Coverage on A 0.69–0.70 / 0.957–0.960 in all runs.)
- **O1:** both seeds in 0.014–0.022 → the bin physics is part of the brake. B fine σ_r +7 % lies between the 5 % and 8 % marks: no reading.
  B coarse almost exact; better on finer bins than in training (C 0.21 vs 0.5); +20 % time (bin average computed in the model).
- **O2:** both seeds ≤ 0.014 → the number of spectra (gradient noise) is the main brake. At equal cost it is not cheaper: O2 (46 M spectra,
  90k steps, 70 min) and D1 (35 M spectra, 270k steps, 62 min) end close together, i.e. spectra seen matter, steps do not, and each
  spectrum costs the same. Profile (one run alone, R ≤ 100, batch 128): layouts + padding 3.5 ms, simulation 0.9 ms (host), training step
  2.7 ms (GPU), not overlapped.
