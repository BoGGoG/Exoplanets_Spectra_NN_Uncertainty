# 020: More precise answers where the spectrum is informative
Status: planned (draft by Claude, to be reviewed by Marco) | Created: 2026-12-24 | Depends on: 019 (frozen and finally evaluated) | Branch: `slice-020-nine-gas-precision` (worktree `../Exoplanets_Marco_020`, created at the start, from the tip of 019)

## Goal
Bring the network closer to the PLATON retrieval for parameters that the spectrum really measures, at S/N 10–1000, without getting worse elsewhere.

## Scope
- In: training length, number of planets, noise levels seen in training, network size; one final ensemble; new test planets.
- Out: other heads, combined instruments, JWST-like noise, WASP-39b (→ 021), repulsion, M_p / R_s as inputs.

## The gap (measured 2026-12-24, CPU, development data)
`runs/2026_12_23_nine_gas_training/gap.py`: visible planets, only parameters the retrieval measures (sd < 0.3 prior sd); sets Ariel, PRISM, SOSS + G395H + LRS. Width = network sd / retrieval sd, center = distance of the means / retrieval sd; medians. **Ideal: 1 and 0.**

| S/N | cases (planets) | 75k, seed 0 | 300k, seed 0 | 300k, seed 1 | seeds 0 + 1 together |
|---|---|---|---|---|---|
| **10–1000** | 671 (57) | 1.38 / 0.53 | **1.31 / 0.49** | **1.30 / 0.47** | 1.35 / 0.42 |
| 10–30 | 94 (18) | 1.23 / 0.32 | 1.22 / 0.30 | 1.19 / 0.32 | 1.21 / 0.28 |
| 30–100 | 268 (28) | 1.30 / 0.45 | 1.23 / 0.38 | 1.21 / 0.35 | 1.24 / 0.34 |
| 100–300 | 203 (17) | 1.37 / 0.69 | 1.33 / 0.54 | 1.35 / 0.59 | 1.40 / 0.52 |
| 300–1000 | 106 (9) | 1.89 / 1.17 | 1.79 / 0.87 | 1.62 / 1.07 | 1.84 / 0.77 |
| > 1000 | 146 (6) | 6.5 / 4.0 | 5.9 / 4.2 | 6.1 / 3.7 | 6.5 / 3.0 |

Error of the first row ≈ 0.05 in both numbers (redrawing the planets); runs are compared on the same cases.

**What it means**
- **Not the Gaussian shape:** the best possible Gaussian (lowest NLL) has exactly the mean and sd of the true posterior, so it would score 1 and 0. A new head does not close this gap.
- **Not a calibration problem:** the single networks' 68 % intervals hold the truth in 68–72 % of the detected cases at every S/N (validation). The error bar honestly includes the network's own error. **Shrinking it afterwards would make it wrong; the network itself must get more accurate.**
- **An ensemble helps the center, not the width.** It is no substitute.
- **S/N > 1000 is a separate regime** (3 % of the validation spectra, only 6 planets here): retrieval sd often < 0.01 of the prior sd. The stored R = 5,000 spectra are also inexact there (018: up to 3 σ per bin with exact edges). Reported, **not a target**.

## Four tests on the existing networks (2026-12-24, CPU, no training)
`runs/2026_12_24_nine_gas_precision/` (`predict.py`, `why.py` → `out/why.txt`). They rank the levers; they do not prove one.

1. **Error that moves with the noise, error that stays:** both present. S/N 10–300: no clear split. **S/N > 300: the part that stays grows** (1.7 retrieval sd at 300–1000, 6 above), the part that moves does not (1.1).
2. **Two networks make mostly the same error:** ≈ **70 %** of the squared distance to the retrieval is shared at S/N 10–1000, also between the 300k and the 75k network.
   → **More networks do not reach the center target:** expected 0.45 for one, 0.40 for five, 0.38 for infinitely many (target 0.3).
3. **Where:** the error grows with S/N. The number of bins alone shows no clear weak spot. Shared error: Ariel 0.41, PRISM 0.53, SOSS + G395H + LRS 0.69 (few planets per class; the last is outside the training layouts).
   **Unseen planets cost little:** 0.033 ± 0.024 nats at 300k. No sign of memorized planets.
   **But this does not rule out more planets:** at 75k the cost was as small (0.020 ± 0.026), and 300k planets still gave 0.12, even on planets both networks had seen.
4. **Informative spectra are not rare:** S/N 30–1000 is 28 % of a step. **Variant A only makes it 34 %**; all spectra from 5–50 ppm would make it 41 %.

**Reading (inference):** a shared error that is as large on seen planets points to training length, network size or design rather than to luck or memorization. So B and D move up, A moves last.

## Plan: which lever helps?
One network per variant, seed 0, everything else as in 019. **Reference: the five single networks of plan B** (their scatter = what is luck). Each GPU run only with Marco's OK.

| step | variant | question | GPU time | cost / risk |
|---|---|---|---|---|
| A | **Low noise more often:** L from 5–500 ppm, but half of the spectra from 5–50 | are informative spectra too rare in training? | ≈ 3.9 h | may cost a little at low S/N. The posterior stays right: L is drawn independently of the planet |
| B | **300k steps** instead of 100k | is it trained long enough? | ≈ 11.6 h | the loss still fell by 0.02 over the last 10k steps, but the lr decays there, so this proves nothing |
| C | **600k planets** (300k new, seed 3) | does the gain 75k → 300k go on? | ≈ 3.9 h + 9 min | **disk: 16 GB of 30 GB free; RAM: ≈ 30 GB of 54 GB**, not next to other large jobs |
| D | **Larger network** (d 256, 4 layers) | can it represent the answer? | probe first (short) | gained ≤ 1 % in 012, on simpler spectra and five molecules |

- **Order (proposal after the four tests): B, D, C, A.** Before: A, C, B, D (cheap first). After each: result to Marco, then the next.
  A is cheap but changes the training data little; C is supported by 75k → 300k only and needs half of the free disk.
- **Then combine** what helped in one run (a gain may not add up), and train the final ensemble with that recipe.
- Not enough after A–D: a network for Ariel bins only shows whether the price is "any binning" (proposal then, not now).

## Rules, fixed before the runs (limits = proposals, Marco decides)
- **Selection: `nll_val`** (019's 10,000 spectra and noise, also for variant A), as before. Test sets never.
- **A lever helps if** `nll_val` is ≥ 0.05 lower than the mean of the five reference networks **and** below the best of them. (Two seeds so far differ by 0.02; 300k instead of 75k gave 0.1.)
- **Check, not selection:** width and center at S/N 10–1000 must move the same way. No harm: `nll_val` for S/N < 30 at most 0.02 worse, 68 % coverage of detected parameters within ± 2 %.
- **Target of the slice** (final recipe, single network, median, S/N 10–1000): **width ≤ 1.15, center ≤ 0.3** (now 1.3 and 0.48). A judgment: the retrieval itself scatters by ≈ 5 % in width and 0.08 in center between sampler seeds.
- Missing the target is a valid result: then we know which levers do *not* work.

## Test data
- 019 is frozen and finally evaluated **first**. From then on its test sets count as development data for 020.
- **New for 020:** 10,000 test planets (new seed; under a minute of GPU, ≈ 0.5 GB) with the A–C recipe, scored once at the end.
- **New retrievals: proposal**, 100 new *visible* planets on Ariel and PRISM. In 018 a planet took ≈ 7 min with five running side by side → ≈ 5 h of GPU for both sets; visible planets probably longer. Marco's OK needed.

## Steps
- [ ] 0. Marco reviews this plan; plan B and the final evaluation of 019 are done.
- [ ] 1. CPU: worktree; option for the noise levels (A) and for two data directories (C), with tests; `gap.py` into the standard report; reference table from seeds 0–4.
  **Trainer fixes from the review of 2026-12-24 (written and tested 2026-12-24, not committed; the options for A and C are not started):** `batches._load_first` needs twice the RAM while loading (600k planets: ≈ 60 GB, so C cannot run without the fix: fill one array shard by shard);
  a lock per output directory; refuse a leftover `ckpt/` without `--resume`; the limit for rejected updates also in a short last window; `spectrum_norm` for `signed_norm` networks (integrated gradients are wrong there).
- [ ] 2. Variants B, D, C, A (proposal), one at a time.
- [ ] 3. Combined recipe, one network. Target reached?
- [ ] 4. Final ensemble (how many networks: decide from plan B). Widths too large in 019's ensemble of two: correct them on validation data or not?
- [ ] 5. New test planets and retrievals; freeze; final evaluation, once.
- [ ] 6. Notebook `notebooks/slice_020_nine_gas_precision.py` (plan first, static figures), RESULTS, Outcome.

**GPU total:** A–C ≈ 19.4 h, plus D, the combined run and the ensemble (at 019's 3.9 h per network ≈ 20 h for five; about 3 × that if 300k steps are needed) and ≈ 5 h of retrievals.

## Questions for Marco
0. New order B, D, C, A? It starts with the most expensive run (≈ 11.6 h).
1. Are the target (1.15 / 0.3) and the S/N range 10–1000 what you mean by precision?
2. Variant C needs half of the free disk: free space first, or replace planets during training instead of storing more (more code)?
3. New retrievals at the end: yes, and is 100 planets on two sets enough?

## Log
- 2026-12-24: Marco: precision first, then WASP-39b. Gap measured, plan drafted. No code, no runs.
- 2026-12-24 (night): Marco's OK for the four tests, the revision of this plan and the trainer fixes. Worktree created from 019 at `4ddaee6` (before 019 is finished: rebase later). Fixes: loader fills one array shard by shard;
  `OUT/.lock`; leftover `ckpt/` refused without `--resume`, and with it compared even if config.json is lost; rejected updates limited by their number per full window (Claude's reading of the review point: one rejected update stopped a run in a short last window);
  `spectrum_norm` gives (c, A) for `signed_norm` networks. Four new tests; all 28 test files of `tests_jax` pass on the CPU.

## Outcome
