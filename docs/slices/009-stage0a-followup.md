# 009: Why Stage 0a learns slowly, and a revised Stage 0a
Status: planned (proposed 2026-12-08 by Claude at the end of slice 007; nothing fixed or run yet) | Created: 2026-12-08 | Depends on: 007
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
- [ ] **1. Oracle bin average (O1).** As attempt 2b (R ∈ [0.5, 100], 90k steps, batch 128, seed 0, GPU), but the token gets the exact bin average f̄ᵢ
  as a 25th feature. Tells apart "learning the bin physics f̄(λ, Δλ) is slow" from "pooling / head / optimization is slow".
- [ ] **2. Larger batch (O2).** As 2b, but batch 512 (4× the spectra per step, same 90k steps). Compare with 2b (same steps) and D1 (3× steps):
  tells apart "gradient noise / number of spectra" from "number of steps / length of the low-lr phase".
  O1 and O2 are independent, ≈ 20–30 min each on the GPU; can run back to back.
- [ ] **3. Depending on 1–2:** if the bottleneck is the pooling or head: plain sum without the log, and attention pooling (Set Transformer PMA, plan
  Fig. 5 c2). If it is the optimization: a longer low-lr phase (e.g. constant then long decay) at fixed steps.
- [ ] **4. Training R range** up to the bin sizes we will apply the network to (decide with Marco; JWST native resolution goes well above 100).
  Long spectra (R = 1000 → ≈ 3000 bins) cost memory and time; may need sub-sampling of bins or a Perceiver-style encoder (plan Sec. 5).
- [ ] **5. Revised Stage 0a protocol** (written and fixed here before its runs): train until the validation KL levels off (rule to be written), 3 seeds,
  a new fixed-layout test set F of ≈ 20 layouts drawn before the run (some instrument-like), criteria per layout instead of one median over random
  layouts; A, C, D and the merge check E reported as before. Same thresholds as 007 unless Marco changes them.
- [ ] Notebook `notebooks/slice_009_stage0a_followup.py` (results of 1–5), `marimo check --fix`; RESULTS entries.

## Draft reading rules for steps 1–2 (proposal, to be fixed with Marco before the runs)
Compared with 2b (B fine σ_r error 11.6 %, B coarse 13 %, A share of spectra with |σ_r ratio − 1| > 0.1: 11 %) and D1 (7.1 %, 3.6 %, 3.5 %):
- O1 reaches ≤ 5 % on both B layouts at 90k steps → the bin average is the bottleneck: for real spectra, physics-informed token features or a
  learned per-bin response come first. O1 within ~2 points of 2b → the bottleneck is elsewhere: go to step 3.
- O2 at least as good as D1 → the number of spectra (gradient noise) matters: larger batches are the cheap fix. O2 ≈ 2b → steps or the low-lr phase matter.
- One seed each: differences of ~1 point are within seed noise; anything decisive gets 2 more seeds before step 5.

## Definition of done
- Steps 1–2 run and read against the rules fixed beforehand; step 3–4 decided (run or dropped, with reason).
- Revised Stage 0a protocol fixed before its runs; run with 3 seeds; verdict recorded (passed / not passed) in RESULTS, STATE and here.
- Notebook with the results; next step (Stage 0b slice, or a further 0a revision) proposed to Marco.

## Log
- 2026-12-08: proposed at the end of slice 007 (Claude), after Marco asked how to make the toy more useful (more complicated data or longer training?).
  Recommendation: neither yet; first find out why it learns slowly (steps 1–2), then a revised 0a, then Stage 0b.

## Outcome
(filled in when done)
