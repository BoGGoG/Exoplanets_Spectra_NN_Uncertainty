# 009: Why Stage 0a learns slowly, and a revised Stage 0a
Status: done (2026-12-09, Marco's OK) | Created: 2026-12-08 | Depends on: 007 | Branch: `slice-009-stage0a-followup` (worktree `../Exoplanets_Marco_009`, from `main` at `eafc491`)
Branch / worktree (when started, after 007 is closed into `main`): `git worktree add ../Exoplanets_Marco_009 -b slice-009-stage0a-followup main`,
then `ln -s ../Exoplanets_Marco/data data` inside it.

## Goal
Stage 0a (slice 007) showed that one Deep Sets network can return the exact posterior of the linear toy on any binning, but only slowly: on the two
fixed Fig. 1 layouts it is still 12–13 % too wide after 90k steps (11.5 M spectra), and 3× longer training (D1) roughly halves every error.
The toy has two parameters and a five-number sufficient statistic, so this cost will grow on real spectra. Find out **why** it learns slowly (the bin
average, the pooling, or the optimization), fix what is cheap, and then run a **revised Stage 0a** that can pass or fail cleanly, before Stage 0b.

## What 007 left (evidence for the plan below; RESULTS 2026-12-07, 2026-12-08)
- Errors are largest where the exact posterior is narrowest: low-noise spectra (B coarse width of r 1.36 at m < 0.6, 1.01 at m > 1.6), fixed layouts,
  finer bins. The network is too cautious, almost never overconfident.
- Within the training range (R ≤ 100) widths are 2–5 % too wide at every bin size; above it (set C) the error grows fast (R 200–300: 2.5×). No extrapolation.
- Validation KL falls mostly in the low-learning-rate phase (D1: ≈ 0.2 while the cosine lr is high, 0.0125 at the end, still falling).
- Merging two bins narrows the network's posterior in ~30 % of spectra, concentrated where the exact posterior widens by < 2 %: the same width error.
- Set B (the Fig. 1 layouts) has been looked at by 2b, D1 and D2, so it can only be a diagnostic set from now on, not a pass test.

## Scope
- In: diagnostic runs on the Stage 0a toy (`source_jax/binning/`), small code options they need (extra token feature, batch size, pooling variant,
  training R range), a revised Stage 0a protocol and its runs, a slice notebook `notebooks/slice_009_stage0a_followup.py`.
- Out: Stage 0b (nonlinear spectra; its own slice afterwards), simulators, real data, the 52-bin pilot.

## Plan (each step with Marco's OK; reading rules fixed in this file before the runs)
- [x] **0. A model that performs well (Marco, 2026-12-08), before steps 1–2.** _Done 2026-12-08 (result in the log and RESULTS 2026-12-08)._ The same model as 2b / D1 (Deep Sets, 24 fixed token features,
  φ 128-128-128→64, ρ 256×3, full-covariance Gaussian, M = 5, seed 0, batch 128, cosine lr 1e-3 → 1e-5), trained longer and on finer bins.
  Proposed settings (waiting for Marco's OK):
  - **R range [0.5, 300]** (2b / D1: [0.5, 100]): at most 884 bins over the full range (99th percentile 665; before 294 / 231). R ≤ 300 covers
    NIRSpec PRISM (R ≈ 30–300) and puts the old set C (R 150–300) inside the training range.
  - **1M steps** (D1: 270k, still improving at the end; the wider R range spends 17 % of the steps above R = 100). ≈ 2.5–3 h on the GPU.
  - Small changes (proposed; none changes the model): checkpoint + resume (the 2b run died in a PC hang); vectorized bin merges in
    `random_layout` (identical layouts on all test seeds, 3–10× faster host side, which limits the speed: GPU step 3 ms, host 18 ms at R ≤ 300);
    validation set of 2048 spectra from the new R range, every 10k steps, keep the best weights by validation KL; an exponential moving average (EMA)
    of the weights, evaluated next to the raw weights, the better one on validation is used; gradient clipping at global norm 1.
  - Not proposed: a wider network (out of GPU memory at 900 bins in a benchmark, and D2 helped little); batch 512 (same memory problem; it is step 2);
    a precision token feature 1/σ², y/σ² (probably a large gain, but it changes the model: steps 1 / 3).
  - Evaluation: the 0a sets A–E unchanged (C is now inside the training range; B diagnostic only), plus **C2** R ∈ [300, 1000] (beyond training) and
    **S**, a scan of regular full-range layouts from 1 to ≈ 3000 bins (loss and KL against the number of bins), for this model, 2b and D1.
  - Notebook `notebooks/slice_009_stage0a_long.py`, like `slice_007_stage0a_explained.py` (results part), with the loss against the number of bins.
- [x] **1. Oracle bin average (O1).** _Done 2026-12-08: part of the brake (A 0.015, two seeds)._ As attempt 2b (R ∈ [0.5, 100], 90k steps, batch 128, seed 0, GPU), but the token gets the exact bin average f̄ᵢ
  as a 25th feature. Tells apart "learning the bin physics f̄(λ, Δλ) is slow" from "pooling / head / optimization is slow".
- [x] **2. Larger batch (O2).** _Done 2026-12-08: the main brake (A 0.0118, two seeds); not cheaper per hour._ As 2b, but batch 512 (4× the spectra per step, same 90k steps). Compare with 2b (same steps) and D1 (3× steps):
  tells apart "gradient noise / number of spectra" from "number of steps / length of the low-lr phase".
  O1 and O2 are independent, ≈ 20–30 min each on the GPU; can run back to back.
- [ ] **3. Depending on 1–2:** if the bottleneck is the pooling or head: plain sum without the log, and attention pooling (Set Transformer PMA, plan
  Fig. 5 c2). If it is the optimization: a longer low-lr phase (e.g. constant then long decay) at fixed steps.
- [ ] **4. Training R range** _Not done here: moved out at closing (2026-12-09, Marco: no runs now); IDEAS, binning section._ up to the bin sizes we will apply the network to (decide with Marco; JWST native resolution goes well above 100).
  Long spectra (R = 1000 → ≈ 3000 bins) cost memory and time; may need sub-sampling of bins or a Perceiver-style encoder (plan Sec. 5).
- [ ] **5. Revised Stage 0a protocol** _Not done here: moved out at closing, with step 4._ (written and fixed here before its runs): train until the validation KL levels off (rule to be written), 3 seeds,
  a new fixed-layout test set F of ≈ 20 layouts drawn before the run (some instrument-like), criteria per layout instead of one median over random
  layouts; A, C, D and the merge check E reported as before. Same thresholds as 007 unless Marco changes them.
- [x] **3'. (replaces 3 after steps 1–2; Marco 2026-12-09: "do both a and b", runs up to 7 h)** _Done 2026-12-09: pool equivalent, features a small
  gain; phase 2 (both, 1M steps of 512): Stage 0a at R ≤ 100 passes in both seeds (A 0.0031 / 0.0032)._ (a) cheaper spectra: a layout pool on the device
  with fresh θ, exposure and noise drawn on the device (`train.pool_size`); (b) precision token features w = (σ_ref/σ)², w·ỹ
  (`model.precision_feats`). Phase 1 checks both at the O2 settings, phase 2 trains much longer with the cheap pipeline. Rules below.
- [x] Notebook `notebooks/slice_009_stage0a_followup.py` (results of 1–3'; plus `slice_009_stage0a_long.py` for step 0), `marimo check --fix`; RESULTS entries.

## Reading rules for steps 1–2 (fixed 2026-12-08, 17:50, before the runs; Marco: R ≤ 100, two seeds per arm)
Settings: the base of 2026-12-08 (2b settings: R ∈ [0.5, 100], 90k steps, plain cosine from peak 2e-3 to 1e-5, per-member clipping at 100, the same
512 validation spectra), seeds 0 and 1. O1 = base + the exact bin average f̄ᵢ as a 25th token feature (`SetConfig.oracle_fbar`). O2 = base with
batch 512 as 4 micro-batches of 128 with gradient accumulation (`train.grad_accum = 4`: the same update; one batch of 512 runs out of
GPU memory next to other jobs); the lr stays 2e-3 (√4 scaling would give 4e-3, next to the 5e-3 that diverged). Run `runs/2026_12_08_stage0a_steps12/`.
Baseline (base, seeds 0 / 1; `runs/2026_12_08_stage0a_lr/out_lr2e-3_clip{,_seed1}`): median KL on A 0.0253 / 0.0245 (eight cosine runs at peak
1e-3 to 3e-3: 0.0245–0.0270); B fine σ_r error +11.0 / +10.5 % (every cosine run +8.8 to +11.1 %); B coarse σ_r +8.1 / +7.4 %; share of A with
|σ_r ratio − 1| > 0.1: 13.6 / 16.2 %. D1 (2b for 270k steps): A 0.0137, B fine σ_r +7.1 %. Metrics: `runs/2026_12_08_stage0a_steps12/rule_metrics.py`.
**Primary: median KL on A at 90k, both seeds.**
- **O1 (bin physics).** Both seeds ≤ 0.014 (as good as D1 with a third of the steps) → learning f̄(λ, Δλ) is the main brake: for real spectra,
  physics-informed token features or a learned per-bin response come first. Both in (0.014, 0.022) → part of the brake. Both ≥ 0.022 → not the
  brake: go to step 3 (pooling / head). Secondary: B fine σ_r ≤ 5 % in both seeds → the +11 % bias of every cosine run comes from the bin physics;
  still ≥ 8 % → it comes from elsewhere.
- **O2 (number of spectra / gradient noise).** Same thresholds on A. ≤ 0.014 → the number of spectra matters: larger batches are the cheap fix
  (then also compared at equal training time, since a batch of 512 costs more host time). ≥ 0.022 → the number of steps or the low-lr phase matters,
  not the gradient noise (step 3, optimization branch). In between → part of it.
- Seeds disagreeing across a threshold → "unclear", a third seed before any conclusion. Also reported (information): validation KL against the
  step for all arms, B coarse, C, D, calibration on A, time per run.

## Reading rules for step 3' (fixed 2026-12-09, 01:00, before the runs; Marco: do both (a) and (b), runs up to 7 h)
Run `runs/2026_12_09_stage0a_pool/`. Benchmark (one run alone, R ≤ 100, 3k steps): fresh layouts batch 128 ≈ 11 ms per step; pool batch 128
≈ 4 ms; pool batch 512 ≈ 7.5 ms (≈ 5.5× the spectra per second of the fresh pipeline).
**Phase 1** (four runs in parallel, seeds 0 / 1): the O2 settings (R ∈ [0.5, 100], 90k steps, effective batch 512, peak 2e-3, clip 100), with a
pool of 1M layouts (each layout reused ≈ 46×; θ, exposure and noise always fresh), effective batch 512 as 2 × 256 with gradient accumulation
(four runs with a real 512 could exceed the free GPU memory). Validation and test sets unchanged (fresh layouts, so overfitting to the pool shows).
- **P (pool, no other change) vs O2 (fresh layouts; A 0.0118 / 0.0118).** Both seeds ≤ 0.0135 → the pool is equivalent: use it from now on.
  Both ≥ 0.0150 → reusing layouts costs accuracy: phase 2 with a pool of 4M. Otherwise → unclear: phase 2 with a pool of 4M (safe side).
- **F (pool + precision features) vs P̄ (mean of the two P seeds, same pipeline).** Both seeds ≤ 0.8 P̄ → the features help clearly; both in
  (0.8, 0.9] P̄ → small gain; both in (0.9, 1.1) P̄ → no effect; both ≥ 1.1 P̄ → they hurt; seeds in different bands → unclear. Phase 2 uses the
  features if "help clearly" or "small gain", else not. Secondary (information): B fine σ_r (O2 +6 %), B coarse, C, D, calibration.
**Phase 2** (after phase 1; two seeds in parallel; settings from phase 1, real batch 512 if two runs fit, else 2 × 256): train much longer with
the cheap pipeline. Steps chosen from the measured phase-1 speed so that both runs end within the 7 h (written into the log before the start);
plain cosine over the whole run, peak 2e-3, clip 100, EMA 0.9999, keep_best and checkpoints (as the 1M run; validation on the same 512 spectra per seed as phase 1). Readings (both seeds):
- All 007 criteria met on A, B fine and B coarse (KL ≤ 0.05, |σ ratio − 1| ≤ 5 %, |ρ error| ≤ 0.05, coverage) → Stage 0a at R ≤ 100 passes
  with the cheap pipeline; next step 4 (R range) with this pipeline.
- B fine σ_r still > 5 % → the bias is not a matter of data: architecture (pooling / head, old step 3) next.
- Information: validation KL against spectra seen (with O2, D1, the 1M run); "levels off" = less than 5 % relative drop over the last 20 % of steps.

## Definition of done
- Steps 1–2 run and read against the rules fixed beforehand; step 3–4 decided (run or dropped, with reason).
- Revised Stage 0a protocol fixed before its runs; run with 3 seeds; verdict recorded (passed / not passed) in RESULTS, STATE and here.
- Notebook with the results; next step (Stage 0b slice, or a further 0a revision) proposed to Marco.

## Log
- 2026-12-09 (Marco: "Close 009 as you say"; no runs now): step 3' committed (`be5189e`); Outcome written, steps 4–5 moved to IDEAS; run outputs
  moved to the main checkout; merged into `main` and pushed; worktree removed. Next: slice 010, an evaluation notebook built with Marco's feedback.
- 2026-12-09, 06:35–06:40: **phase 2 done, by the rule: both seeds meet every 007 criterion → Stage 0a at R ≤ 100 passes with the cheap
  pipeline; next step 4 (R range).** A 0.0031 / 0.0032, B fine σ_r +2.0 / +2.1 %, B coarse −0.3 / +0.5 %, coverage 0.686 / 0.96; selected raw @ 990k
  (s0), EMA @ 1M (s1); 4.5 h each. Not levelled off (raw val KL −74 / −60 % over the last 20 %). New sets: bin scan ≤ 0.006 up to 300 bins, then
  as before; C2 7.4 / 3.2. Loss spikes in ≈ 280 of 500 member windows (1M run 65, 90k runs 0), contained by clipping (0.04 % of steps), cause not
  examined. Phase 1 also by the 007 rule: F s0 passes, F s1 misses B fine by 0.1 pp; every earlier run fails on B fine. Correction: the validation
  set depends on the seed (seed + 2000), so "the same 512 validation spectra" holds per seed only (notebook and Readme fixed). Notebook sections 5–6.
- 2026-12-09, 01:00–02:00 (Marco: commit, then do both (a) and (b), runs up to 7 h): committed steps 1–2 (`6423f8c`). Code: `pool.py`
  (`LayoutPool`, on-device simulation), `TrainConfig.pool_size`, `SetConfig.precision_feats` (3 new tests; full JAX suite passes). Rules for
  step 3' fixed at 01:00, phase 1 started 01:01 (`runs/2026_12_09_stage0a_pool/`, 4 runs in parallel, 50 min). **Phase 1 by the rules:
  P (pool of 1M) equivalent** (A 0.0125 / 0.0131 ≤ 0.0135; O2 0.0118), **F (precision features) small gain** (0.0111 / 0.0113 = 0.87 / 0.88 P̄).
  Secondary: B fine σ_r P +7.2 / +6.9 %, F +4.8 / +5.1 %; C (R 150–300) P 0.54 / 0.59, F 0.25 / 0.33. Time: 50 min for four runs of 46 M spectra
  (O2 next to O1: 70 min). **Phase 2 settings (fixed 01:58, before the start at 01:59):** features on, pool 4M (each layout reused ≈ 128× instead of the
  512× a 1M pool would give at this length; phase 1 tested 46×), 1M steps of 2 × 256 (benchmark of two parallel runs: real 512 ≈ 46 ms per
  step with the GPU memory nearly full, 2 × 256 ≈ 16 ms → ≈ 4.5 h), seeds 0 and 1, `config_phase2.toml`.
- 2026-12-08: slice started (worktree `../Exoplanets_Marco_009`). Marco: first one model like the previous ones that performs well (longer training,
  more bins), with a notebook like the 007 explainer and a plot of the loss against the number of bins; then steps 1–2. Benchmark (GPU, batch 128,
  M = 5): R ≤ 100: layouts 7.3 + simulation 2.8 ms (host), step 2.2 ms (device); R ≤ 300: 14.0 + 4.0 ms, step 3.1 ms, peak 2.7 GiB. Batch 256 / 512 and
  φ 256 at R ≤ 300 run out of GPU memory (5.5–7.5 GiB single allocations; 6 GiB of the card used by other processes). The bin merges in `random_layout`
  were quadratic in the number of bins: vectorized, 128 layouts at R ≤ 300 take 3.8 ms instead of 14 ms, identical output (sha256 on seeds 101, 103, 0).
- 2026-12-08: Marco agreed to all of step 0. Code: vectorized merges in `layouts.py` (test against the old loop); `train0a.py` options
  `grad_clip` (per member), `ema_decay`, `checkpoint_every` + `--resume` (bit-for-bit, tested), `keep_best` (all off by default: old configs unchanged,
  tested); `eval0a.py` sets C2 (R 300–1000, seed 105) and S (bin-number scan 1–3000 bins, 400 paired spectra, seed 106) in `eval/new_sets.*`,
  `--only-new` for old runs. 20 binning tests pass. A 6k-step GPU test: median gradient norm per member 5 → 17, spikes 50–550 → clip at 100;
  12.7 ms per step (≈ 3.7 h for 1M steps with validation). Run `runs/2026_12_08_stage0a_long/` started 11:17 from a code snapshot in `out/code`
  (`run.sh`: resume + stall watchdog). Restarted 11:2x from the step-10k checkpoint: the watchdog watched `train.log`, which Python buffered
  (no line until exit), so it would have killed a healthy run; now `PYTHONUNBUFFERED=1` (RUNBOOK). 2b and D1 on the new sets: fine up to ≈ 300 bins,
  then the KL explodes (2b: 0.05 at 300 bins, 0.33 at 500, 2.4 at 800, 8.7 at 3000; D1 similar).
- 2026-12-08: proposed at the end of slice 007 (Claude), after Marco asked how to make the toy more useful (more complicated data or longer training?).
  Recommendation: neither yet; first find out why it learns slowly (steps 1–2), then a revised 0a, then Stage 0b.

## Outcome
_Written 2026-12-09; slice closed the same day with Marco's OK. Steps 4–5 were not done here (see the plan)._
1. **Why Stage 0a learned slowly: mainly the number of spectra seen** (gradient noise), partly the bin physics, not the learning rate.
   Batch 512 at the same 90k steps (O2): A KL 0.0118 vs 0.025; the exact bin average as an input (O1): 0.015. Peak lr 1e-3 to 3e-3 equal, lower
   is worse, 5e-3 diverges; cosine restarts did not help. At equal GPU time O2 and D1 end close together: each spectrum cost the same.
2. **The cheap fixes work.** A layout pool on the GPU with fresh θ, exposure and noise per batch (`train.pool_size`) is equivalent to fresh layouts
   and ≈ 5.5× faster per run; precision token features w = (σ_ref/σ)², w·ỹ (`model.precision_feats`) are a small gain (A 0.0111 vs 0.0125).
3. **With both, Stage 0a at R ≤ 100 passes every 007 criterion in both seeds** (1M steps of 512, 4.5 h each): A KL 0.0031 / 0.0032, B fine σ_r
   +2.0 / +2.1 % (every earlier run +4.8 to +11 %), B coarse within 0.5 %, coverage right. Step 0 (R ≤ 300, old pipeline, 1M steps of 128) came close
   (A 0.009) but missed B fine (+6.1 %).
4. **What does not work:** no generalization in the number of bins (fine up to ≈ 300 bins, KL 0.03 at 500, 0.4 at 800; R 300–1000: 3–7), so the
   training range must cover the application. Not levelled off at 1M steps. Rare loss spikes (gradient norms up to 1e18) contained by clipping;
   cause not examined.
5. **Left for later (IDEAS, binning section):** the final R range (step 4), a revised Stage 0a protocol (step 5), the loss spikes, then Stage 0b.
Notebooks `notebooks/slice_009_stage0a_long.py` (step 0), `notebooks/slice_009_stage0a_followup.py` (1–3'); RESULTS 2026-12-08 and 2026-12-09;
run outputs in the main checkout under `runs/2026_12_0{8,9}_stage0a_*` (gitignored).

Dated results during the slice:
- 2026-12-08 (afternoon): run `runs/2026_12_08_stage0a_long/` done at 15:07 (1M steps, 3.8 h GPU, no crash after the 11:22 restart); selected weights: EMA
  of step 990k (val KL 0.0095). `eval0a` (A–E, C2, S) with `b27552b`. **Close to exact inside the training range:** A KL 0.009, widths +1.4 / +1.6 %,
  coverage 68.3 / 96.0 %; C (R 150–300) KL 0.021, +4 / +5 % (D1 +41 %); D KL 0.001. **0a pass rule formally not passed by one criterion:** σ_r on
  B fine +6.1 % (limit 5 %, all members 5.5–6.4 %); B is diagnostic-only in this slice, so no verdict. B fine error is an offset of that layout
  (+8 % at m < 0.6, +5 % at m > 1.6, as in D1), B coarse's low-noise excess halved. **Bin-number scan S:** within 1.5 % up to 300 bins, then +4 % at 800,
  +9 % at 1200, +42 % at 2000, ×7.5 at 3000 (2b, D1 break after 294): no generalization in the number of bins. C2 (R 300–1000): KL 0.18, +20 %.
  **Loss spikes** in single members (47 of 100 windows of 10k steps from step 130k on, gradient norms up to 1e18), contained by the clipping, no trace in
  the test sets; cause not examined (to do before larger runs). Notebook `notebooks/slice_009_stage0a_long.py` finished (reading cells, learning-rate and
  spike panels in section 2); RESULTS 2026-12-08 (slice 009). Open for Marco: steps 1–2 at R ≤ 100 or ≤ 300; final R range (step 4).
- 2026-12-08 (15:31–15:47): **lr test** (Marco: was the lr what kept learning slow? before steps 1–2). `runs/2026_12_08_stage0a_lr/`: 2b with peak lr 3e-4
  and 1e-4. Validation KL at 90k: 0.0528 and 0.1835 vs 2b 0.0247 (same validation set): a lower peak lr is worse; the lr is not the brake in that
  direction (RESULTS 2026-12-08, lr test). Also: section 3.1 of `notebooks/slice_007_stage0a_explained.py` now has a diagram of the model (learned vs
  fixed parts, layer widths, parameter counts read from the model).
- 2026-12-08 (15:56–16:31, Marco away, "start one or more runs"): **lr test batches 1–2** (`runs/2026_12_08_stage0a_lr/`, 8 runs, rules in the Readme
  before each batch): peak lr 1e-3 / 2e-3 / 3e-3 equal on A (0.025–0.027, 4 seeds of 1e-3 for the spread), 5e-3 diverges; 2e-3 and 3e-3 halve the
  B coarse error (0.081–0.088 → 0.045–0.058, two seeds each). The lr is not the brake. Open for Marco: 2e-3 as the base lr for steps 1–2?
- 2026-12-08 (17:00): **Marco decided: base lr for steps 1–2 = peak 2e-3 + per-member gradient clipping at 100** (baseline already run:
  `runs/2026_12_08_stage0a_lr/out_lr2e-3_clip`, seeds 0 and 1). Next (Marco): test a warmup + cosine-with-restarts schedule whose restart peaks decay
  exponentially (number of restarts and decay as hyperparameters), 2–3 runs.
- 2026-12-08 (17:11): **restart schedule** (Marco): `train0a.make_schedule` with `restarts` / `restart_decay` (commit `07fa623`, off by default,
  tests). 3 runs at the 2e-3 + clip base: R = 2, g = 0.5; R = 4, g = 0.5; R = 4, g = 0.7 (`runs/2026_12_08_stage0a_restarts/`, rule in its Readme).
  Also: PDF of the 007 notebook (`notebooks/slice_007_stage0a_explained.pdf`, A2, untracked).
- 2026-12-08 (17:28): **restart runs done** (`runs/2026_12_08_stage0a_restarts/`, result in its Readme, RESULTS 2026-12-08 restarts): A at 90k
  0.0285 (R = 2, g = 0.5), 0.0303 (R = 4, g = 0.5), 0.0301 (R = 4, g = 0.7) vs cosine 0.025: worse by the rule, also on B coarse / C / D; the cycle
  ends are 2–6× better than the cosine at the same step up to 60k. Proposal: plain cosine for steps 1–2 (Marco to decide).
- 2026-12-08 (17:35): **Marco decided: plain cosine (peak 2e-3, clipping at 100) for steps 1–2**; restarts stay in the code, off by default.
  Notebook `slice_009_stage0a_long.py`: new section 11 (lr test and restarts: validation KL against the step with cycle ends marked, the
  schedules, table of all test sets at 90k); summary is now section 12.
- 2026-12-08 (17:45–18:17, Marco away until ≈ 21:45; "R ≤ 100 with two seeds, go ahead"): **steps 1–2.** Reading rules fixed in this file before
  the runs (against the 2e-3 + clip baseline). Code (uncommitted, tests in `tests_jax/test_binning_stage0.py`): `SetConfig.oracle_fbar` (exact bin
  average as the 25th token feature, computed in the model; float32 error ≤ 1.3e-5 at R ≤ 100) and `TrainConfig.grad_accum` (gradient
  accumulation; a real batch of 512 needs > 4 GB at 320 bins and ran out of GPU memory next to ≈ 11 GB of another job). Both off by default; the
  full JAX suite passes. 4 runs started 18:17 (`runs/2026_12_08_stage0a_steps12/`: O1 and O2, seeds 0 and 1).
- 2026-12-08 (18:38 / 19:28): **steps 1–2 done** (`runs/2026_12_08_stage0a_steps12/`, Readme, RESULTS 2026-12-08 steps 1–2, notebook
  `notebooks/slice_009_stage0a_followup.py`). By the rules above: **O1 part of the brake** (A 0.0154 / 0.0152; B fine σ_r +7 %, between the
  marks; B coarse +1–2.5 %); **O2 the main brake** (A 0.0118 / 0.0118, better than D1 at 270k). O2 and D1 end close at similar cost (46 M vs
  35 M spectra, 70 vs 62 min): the number of spectra seen matters, not the number of steps, and a spectrum costs the same either way
  (profile: host 4.4 ms + GPU 2.7 ms per 128, not overlapped). Step 3 as planned (pooling / head, or a longer low-lr phase) is not what the
  results point to; proposal for Marco: make spectra cheaper (prefetch, layout pool, real batch 512 when the GPU is free) and/or physics-like
  token features a real spectrum has. Nothing run beyond steps 1–2.
