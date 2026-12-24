# 019: Train the binning-independent network on the nine-gas PLATON database
Status: in progress (steps 1–3 done, step 4 measured, decision open; next: final five-member run) | Created: 2026-12-23 | Depends on: 018 | Branch: `slice-019-nine-gas-training` (worktree `../Exoplanets_Marco_019`, from 018 at `4aa3ad6`)

## Goal
One network that takes any binning (0.2–29 µm, R ≤ 300) with error bars and returns the posterior of the nine-gas PLATON model, checked against the PLATON retrievals of 018 (set D).

## Scope
- In: trainer on the stored spectra, Gaussian head, training noise, normalization constants, a few ranking runs, one final ensemble, evaluation on A–D, notebook.
- Out: the autoregressive head (later), combined instruments in the training (later), WASP-39b, clouds, M_p / R_s as inputs, R > 300, instrument-realistic σ (IDEAS), more simulations (unless step 4 asks for them).

## Measured for this plan (2026-12-23, CPU, no training)
**Posterior shapes** (`runs/2026_12_23_nine_gas_head_check/`): loss = estimated KL(retrieval ‖ fitted member of that family), nats per spectrum, **13 parameters**, mean of 100 planets (error of the mean ≈ 0.1).
Corrected 2026-12-23 (independent review): these are **estimates, not exact or irreducible floors**. ln Z is itself estimated (dynesty's error ≈ 0.27 per planet; two seeds differed by 0.5–1.0), the samples are finite, and each fit uses half of them and is scored on the other half, which makes the loss too large on average.

| family | Ariel | PRISM | SOSS + G395H + LRS |
|---|---|---|---|
| one Gaussian in θ (head of 011–015) | 2.37 | 2.39 | 2.24 |
| the same, cut at the prior | 1.78 | 1.77 | 1.69 |
| one Gaussian, R_p / R_s and M_p / R_s as coordinates (**R_p, M_p limits not respected**: 8–9 % outside) | 1.73 | 1.68 | 1.70 |
| the same, cut at the prior | 1.64 | 1.58 | 1.61 |
| 3 Gaussians, same coordinates (upper limit: few samples per fit) | 0.92 | 0.98 | 0.94 |

- **Estimate: a Gaussian for all 13 parameters loses ≈ 2.3 nats per spectrum.** Not the number for our head: it has ten outputs. There, the prototype's gain below (0.66–0.85) is an estimated *lower* limit of the Gaussian's loss; the loss itself is not known.
- Withdrawn: "the coordinates matter as much as the number of components". Most of the gain is the cut at the prior; the ratios add 0.1–0.2 nats. (The probit coordinates without ratios are worse, ≈ 7 nats.)
- These are test planets, and they influenced the choice of the head: **development, not final evaluation** (R6).

**Ten outputs only (Marco, 2026-12-23: T and the nine gases)** (`ar_head.py`, same run): gain of the proposed head's shapes over one Gaussian, mean nats per spectrum:
Ariel 0.85, PRISM 0.83, SOSS + G395H + LRS 0.66 (three Gaussians: 0.04, 0.02, −0.10). **Much less than the table above suggests**, because the R_p–M_p–R_s ridge is not an output.
Fitted per planet to retrieval samples, no network. Explained in `notebooks/slice_019_design.py`.

**Inputs** (`runs/2026_12_23_nine_gas_input_stats/`, 8,000 validation planets, random layouts, 10–100 ppm):
- ln c: mean −5.15, sd 1.64 (old constants −6.0, 1.35); ln s: −4.64, 1.28 (old −4.0, 1.33). Normalized depths have sd 1.01. So only constants change, the recipe holds.
- **48 % of the spectra have a feature S/N < 10, 23 % < 1**: often the right answer is "the prior".
- **Layout length: median 36 bins, 95 % ≤ 510, longest 1,427** (1,487 in another 20,000: the padding must fit the longest layout of the pool, not a fixed number). The 5 % above 512 bins make 67 % of the attention cost (∝ n²).

## Proposed design
**Under discussion (Marco, 2026-12-23), see `notebooks/slice_019_design.py`.** Decided: outputs = T + nine gases. **noise decided for now** (below); **head: the Gaussian first** (Marco's suggestion 2026-12-23, Claude agrees): one new thing at a time; the autoregressive head
(RNADE-like, arXiv:1306.0186, plus the cut at the prior) comes after it if undetected gases are badly calibrated or upper limits are needed.
The KL to the retrieval needs 13 outputs; with ten, compare samples and ln q on the retrieval samples (step 7).

**Head (decided by Marco, 2026-12-23): first the Gaussian, later at some point the autoregressive mixture head.**
1. **First: one Gaussian** with full covariance (known code, 65 numbers for ten outputs). Everything else is new (spectra, noise, 0.2–29 µm, up to 1,400 bins), so one new thing at a time; it is also the baseline.
   Known weakness: no upper limits, no flat posteriors, ignores the prior limits. Bad calibration of undetected gases is expected.
2. **Later: the autoregressive mixture head** (160 numbers; T, then the gases one by one; each a mixture of 5 Gaussians cut at the prior + a uniform part). Same encoder, data and noise, compared on validation.
   Not in this slice. When: Marco decides, after the Gaussian results. Reasons to switch: undetected gases badly calibrated, or upper limits needed.
   Explained in `notebooks/slice_019_design.py`, Appendix (longer version: sections 1.2–1.9 at commit `b0398a8`); prototype `runs/2026_12_23_nine_gas_head_check/ar_head.py`.

**Training noise (decided by Marco, 2026-12-23, for now; not implemented yet):** σ_bin = L √(R_bin / 100) × curve(λ) × scatter_bin, noise drawn with this σ, the network gets the same σ.
- L log-uniform 5–500 ppm per spectrum. **Half of the spectra: plain rule (no curve, no scatter); other half: both.** L, curve and scatter are drawn independently of the planet.
- Curve: exp of Legendre degrees 1–4 in ln λ (0.2–29.01 µm), coefficient sd ~ U(0, 1) per spectrum, width-weighted mean 0 over the spectrum's bins, clipped at ×10 / ÷10.
- Scatter: log-normal per bin, size log-uniform 0.02–0.15 dex (5–40 %) per spectrum (as `noise = "broad"` of 015).
- Why: real σ do not follow the rule (WASP-39b: 53–1,735 ppm on this scale). Steps between instruments were tried and dropped (closest curve ×1.45 instead of ×1.52 off).
- **FLAG: the effect is not measured, the split and sizes are guesses. Measure it if there is time** (test in `docs/IDEAS.md`, "Nine-gas training noise").

| part | proposal | why |
|---|---|---|
| encoder | Set Transformer of 012 (d 128, 2 layers, 4 heads), 0.2–29 µm encoding, new constants | bigger, longer, other lr: ≤ 1 % in 012 / 014 |
| **outputs** | **T and the nine gases** (Marco) | R_p, M_p, R_s vary in the training data and are averaged over |
| **head** | **Gaussian first**, autoregressive mixture later | see above |
| **noise** | fresh every step; 5–500 ppm; half plain rule, half with curve and scatter | see above |
| layouts | `mixed_layout`, pool drawn beforehand, edges snapped; batches grouped by length, smaller micro-batches for long ones | all lengths kept, memory bounded |
| planets | 300k in RAM (15 GB), binned on the CPU in the background (018 step 7) | – |
| optimizer | as 012: AdamW, 2e-3 → 1e-5 cosine, 512 spectra per step, clipping, EMA | converged there |
| members | **1 for tests**, 5 for the final run | 1 → 20 members gained ≤ 0.4 % in 012 |

## Plan review (2026-12-23)
Checks: `runs/2026_12_23_nine_gas_input_stats/review_checks.py` → `out/review_checks.txt` (CPU, seconds). Fixes 1–6 are Claude's proposals, in the plan below; decisions D1–D3 below.

**Gaps found, with fix**
1. **Head floor too high.** `min_diag = 0.01` (in prior sd, from 011) is wider than the retrieval posterior in some direction for 10–14 % of the D planets (30 ppm): 0.24–0.33 nats lost on average, up to 10.
   Checked with the full KL (follow-up F4, `head_floor.py`): this is the smallest loss a Gaussian with this floor can have against the Gaussian with the retrieval's covariance; with U kept fixed it is 0.26–0.36.
   Fix: floor 0.001 (≤ 0.005 nats either way). Risk: 011 raised it because of loss spikes, so watch them; the capped loss (`nll_q_cap = 50`) stays.
2. **One-member runs have no rescue.** `sick_members` compares with the median of the members, so a single member is never "sick" unless its loss is not finite. Fix: compare with its own best validation NLL.
3. **Batches of one length.** Grouping by length with smaller batches for long layouts would over-weight long ones. Fix: average the gradient over spectra, not over micro-batches; test it. Few length classes (each one compiles).
   **Not enough alone** (follow-up F1): the sampling of the layouts must be fixed too → R8.
4. **Validation.** It was 2,048 spectra and changed with the seed. Fix: all 10,000 validation planets, layouts, noise fixed for all runs; NLL also apart for plain-rule and curve + scatter noise.
5. **Order.** The final 5-member run was not clearly separated from the head question. Now: this slice is the Gaussian only (D3).
6. **GPU budget.** 13.2 GB in use now (8.5 GB this morning), limit 20 GB in total: at most ≈ 6 GB for the probe, not 8. Check right before.

**To know when reading the results**
- **A Gaussian trained on the NLL is not expected to be calibrated for undetected gases** (corrected 2026-12-23; before: "cannot be"). For a flat posterior the KL-optimal Gaussian contains 57.7 % within ± 1 sd and 95.0 % within ± 1.645 sd (analytic); the moment-matched Gaussians gave 55–57 %.
  A wider one could reach 68 %, at a cost in NLL. So the ± 2 % target for all parameters is for the later head; the Gaussian is judged on detected parameters.
- **The retrievals are a reference, not the truth:** T and gases, 100 planets, truth inside their 68 % interval in 62.4 ± 1.8 % (Ariel), 65.3 ± 1.5 % (PRISM), 67.4 ± 1.5 % (combined). Ariel is low by 3 errors: to look at in 018 step 10.
- **54 % of the training spectra have a feature S/N < 10, 27 % < 1** with the decided noise. Correct for the prior, but report the visible ones apart. More weight on them only as a variant (step 5).
- **The C sets test new planets, not new binnings:** the same instrument bins are among the training layouts. New binnings are tested by A, B and the combined set.
- Mean depth ≤ 0: 0 of 10,000, which was too few to see it: 128 per million (independent review, 2). Constants with the decided noise: ln c −5.15 ± 1.64, ln s −4.38 ± 1.48.

**Decisions**
- **D1. Combined instruments in the training layouts: not now, try later (Marco, 2026-12-23)** → `docs/IDEAS.md`, "Combined instruments in the training layouts".
  `mixed_layout` draws one instrument or one random grid at a time; C / D `soss_g395h_lrs` (752 bins, R 42–302) and WASP-39b (PRISM + LRS) combine several. So **these are outside the training layouts: read their results with that in mind.**
- **D2. Target against the retrieval, decided (Marco, 2026-12-23), fixed before any training.** For T and each gas, median over the 100 planets of a D set: |network mean − retrieval mean| **≤ 0.3 retrieval sd**, and network sd / retrieval sd
  **between 0.85 and 1.2**. The limits are a judgment, not derived. The retrieval itself: means of two sampler seeds differ by 0.08 sd (median), 0.24 (90 %), widths by ≈ 5 % (five planets, T and gases): small enough for these limits.
- **D3. The autoregressive head is not part of this slice** (Marco, 2026-12-23: Gaussian now, the other head at some point later). Consequence: if it is used later, the final ensemble is trained again.

## Independent review (2026-12-23): result and requirements
Seven concerns, each tested: `runs/2026_12_23_nine_gas_preflight/checks.py` → `out/checks.txt` (CPU, no training). **Requirements accepted by Marco (2026-12-23), see Q1–Q3 below.**

| # | concern | verdict | kind | severity for 019 |
|---|---|---|---|---|
| 1 | zero-padded bins → NaN | **confirmed** | integration requirement (`read` and the model are each fine alone) | blocks evaluation on A–D; training too if its batches pad with 0 |
| 2 | mean depth c ≤ 0 | **confirmed, ≈ 13 × more frequent than estimated** | requirement; the earlier fix (new draw) was wrong | high: 6 % of the batches |
| 3 | "skipped" updates still move the weights | **confirmed** | bug (code does not do what its docstring says) | high together with 2, else low |
| 4 | checkpoint without model config | **confirmed** | bug (resume) + requirement (constants) | high: this slice changes the constants |
| 5 | head check claims | **confirmed** | wrong wording and one wrong conclusion | medium: criteria, not code |
| 6 | D used for development | **confirmed** | method | medium: protocol |
| 7 | score = moment-matched Gaussian | **confirmed for ensembles**; no effect with one member | requirement | medium |

**Evidence**
1. Set Transformer: loss and gradient NaN with one zero-padded bin. **Deep Sets and GRU: loss finite, gradient NaN** (so a test of the outputs alone misses it). With safe values the results equal the unpadded ones (loss exactly, gradient to 1e-7).
   The existing padding tests use `layouts.pad` (dummy edges) and σ = 1.
2. Rates on 60,000 (validation planet, layout) pairs, probability integrated over the noise: 5–200 ppm plain rule 6 ± 1 per million (the reviewer's ≈ 10); **decided recipe (5–500 ppm, half curve + scatter) 128 ± 13 per million**
   → 6 % of the batches of 512, ≈ 6,600 spectra in 100k steps. One such spectrum makes the gradient of the whole batch NaN, for all members. 91 % of the risk is in the 1.6 % shallowest cases (c < 100 ppm): dropping or redrawing them would bias exactly the small planets.
   The review's 5–200 ppm is not our recipe, and there is no √c radius coordinate in the plan.
3. After a valid step, a member with a NaN gradient still moves by 67 % of a normal step (90 % after 200 steps); Adam moments and EMA change too. Seen in a real run: slice 015 broad, 0.03 % of the updates (worst window 0.10 %).
4. `state.json` has no `SetConfig`. Resuming with another `lam_max`, `min_diag`, `offdiag_max`, `c_weighted`, `snr_sigma` or `n_heads` loads silently. `init_from` and `branch_from` do not check it either. `meta.json` is written only at the end of a run.
   The constants (`LOGC_*`, `LOGS_*`, `SNR_SIGMA_REF`, ...) are saved nowhere: with the 019 values of `LOGC_*` a slice 012 checkpoint loads without a warning and its means move by up to 0.25 prior sd.
5. The ratio Gaussians put 8–9 % of their mass (up to 23 %) outside the R_p / M_p limits, the plain Gaussian 40–44 %. Cut at the prior: 1.69–1.78 nats (plain) against 1.58–1.64 (ratios). **So most of the "gain of the ratio coordinates" was the prior limits, not the ridge.**
7. Slice 012 final ensemble (5 members): the moment-matched NLL is 0.01–0.06 nats worse than the mixture's on average, but up to 38 nats for single spectra.

**Requirements**
- **R1 padding.** The model replaces padded lo, hi, y, σ by safe values (1, 2, 0, 1) *before* any log or division; one place, so every loader is safe. `read` stays as it is (its files and users do not change).
- **R2 normalization without ln c.** Tokens (y − c) / A and ln(σ / A), A² = weighted var(y) + (1e-3 c)² + (0.1 ppm)²; per spectrum asinh(c / 2c₀) (c₀ = 10 ppm; = ln(c / c₀) for c ≫ c₀) and ln A. Finite for every c, keeps the sign, y = c + A v gives the depths back;
  for normal spectra the bin tokens are the old ones (difference < 1e-3). **No example is dropped, redrawn or clipped.** New option of `SetConfig`, off by default. Its constants are measured on *training* planets with the final noise recipe.
- **R3 a rejected update changes nothing** for that member: weights, both Adam moments and EMA stay bit for bit; the other members update normally; the global step (lr schedule) goes on. Rejected = gradient norm, loss or new weights not finite.
  Every rejection is logged with its batch number. After R1 and R2 none is expected: **stop the run if > 0.1 % of the updates in a window are rejected.** For the new trainer only; old configs keep the old behavior (reproducibility), the docstring of `clip_members` gets corrected.
- **R4 configuration.** The normalization constants become `SetConfig` fields whose defaults are today's values, so old `meta.json` files give the old model. `config.json` (model, training, outputs and prior limits, noise recipe, database seed and commit) is written at the **start** and stored in every checkpoint.
  **This comes before any constant is changed.** What is compared (corrected 2026-12-23, follow-up F3; before: everything refuses any difference except the intervals):
  - **Resume = strict continuation.** Every field of `config.json` must be equal, and a field missing in the checkpoint is an error (no silent default). May differ: `checkpoint_every`, output path, `--stop-at`, logging.
    `eval_every` may **not** differ: rescue and `keep_best` act at the evaluations, so it changes the weights. Another code commit: recorded and warned about, not refused.
  - **`init_from` and `branch_from`: also in the 019 trainer** (Marco, 2026-12-23: useful in the future; before: left out). No run planned in 019 uses them. They exclude each other. `atmo/train.py` keeps its own versions as they are, for the older runs. Contract, with its own tests (P4):

    | | must be equal | may differ, written to the config as parent → new |
    |---|---|---|
    | `init_from` (weights only, new optimizer) | all of `SetConfig` incl. normalization constants, λ range, `min_diag`, `offdiag_max`; outputs, their order and units, prior limits, target mean and sd; number of members | optimizer, lr and schedule, steps, batch, seeds, loss cap, clipping, EMA, rescue, noise, layouts, planets |
    | `branch_from` (full state of the parent) | all of the above, and everything that makes the state meaningful: optimizer and weight decay, clipping, EMA, loss cap, rescue, batch, micro-batch sizes, noise, layouts, planets, seeds | lr after the branch point, `lr_final`, `branch_steps`, `checkpoint_every`, `eval_every` |

    A parent without a saved configuration is refused.
- **R5 wording.** The KL values are estimates for fitted families (see "Measured for this plan"), not floors.
- **R6 development against final evaluation:** section below.
- **R7 scores from the actual density.** Every head has `log_prob` (normalized, with all constants, in one unit: per unit prior cube) and `sample`. Ensemble = ln of the mean of the member densities. Used for validation NLL, `keep_best` and the test sets.
  Calibration from the quantiles of the mixture, not from ± sd of a matched Gaussian. D: also the mean ln q on the retrieval samples. The moment-matched NLL is reported next to it only to compare with older slices. (`gaussian_nll` leaves out 9.19 nats at ten outputs; prior-sd units → unit cube is another 12.42 nats.)
- **R8 sampling** (follow-up F1). Each step first draws its 512 examples independently: planet, layout (uniform from a pool drawn with `mixed_layout`), noise. **The length plays no role in the draw.** Then they are sorted into length classes and split into micro-batches that fit into memory.
  Every example is used once with weight 1 / 512: sum the losses, never average per micro-batch. Partly filled micro-batches get dummy rows of weight 0, so the shapes stay fixed. The layout pool of the run is saved by its seed.
  **Dummy rows must be valid spectra** (reviewer, 2026-12-23; before: safe values as in R1, which is wrong): a dummy row is a copy of a real example of the same micro-batch (bins, depths, σ, **bin mask and target**) with loss weight 0. Never a fully masked row:
  R2 divides by the sum of the bin weights, 0 / 0 = NaN, and weight 0 does not remove it (0 × NaN = NaN). Checked with the prototype `signed_norm` (CPU): one fully masked row of weight 0 → loss and all gradients NaN; a copy of weight 0 → both identical to no dummy row.
  Empty length classes are skipped (no micro-batch, no gradient call). R1 stays as it is for padded *bins* inside a real row.
- **R9 scores** (follow-up F2). Three numbers, never mixed up:

  | name | what | used for |
  |---|---|---|
  | `loss_opt` | loss of the optimizer: capped (`nll_q_cap`), raw weights that change during the window, training batches | watching the optimization only |
  | `nll_val` | R7 density, **uncapped**; 10,000 validation planets, layouts and noise fixed | **the only score for `keep_best`, rescue and the choice between runs** |
  | `nll_train` | exactly as `nll_val` (same code, units, weights, distribution of layouts and noise, number of spectra), on 10,000 fixed **training** planets with layouts and noise drawn for this purpose | only the diagnosis: `nll_val` − `nll_train` = **memorization of planets** |

  - Both `nll_*` for the raw and the EMA weights at every evaluation. The same 10,000 training planets for the 75k and the 300k run (they lie inside the 75k).
  - Give the error of the gap: with an NLL spread of ≈ 4 nats between spectra (slice 012) it is ≈ 0.06 nats, so a gap below ≈ 0.1 says nothing. Also medians and the share of spectra with q > 50, because without the cap single spectra can weigh a lot.

**Preflight tests (all pass before the GPU probe)**
- [x] P1. `testsets.write` → `read` → model: same loss **and gradient** as without padding, for every encoder; also for the training batches; also with NaN in the padded entries.
- [x] P2. c < 0, c = 0, one bin, flat spectrum, 28 ppm planet at 500 ppm with curve: finite loss and gradient; depths can be rebuilt; the sign of c changes the output. 1M recipe draws on validation planets: 0 not finite, and c ≤ 0 occurs at the expected rate (≈ 130), so the case is really tested.
- [x] P3. Two valid steps, then a rejected one, then a valid one: rejected member bit for bit unchanged (weights, m, v, EMA), healthy member bit for bit as without the other's failure; with one member and with accumulation (one bad micro-batch rejects the step).
- [x] P4. Resume refuses each changed `SetConfig` field, constant, prior limit, noise, layout and optimizer setting, `eval_every`, and a missing field; accepts `checkpoint_every` and the output path. `init_from` / `branch_from`: refuse each field of the "must be equal" column of R4, a parent without a saved configuration, and both set at once; accept the "may differ" column and record parent → new;
  `init_from` starts with the parent's weights bit for bit and a fresh optimizer, `branch_from` with the parent's full state bit for bit and its lr at the branch point; a resumed branch = an uninterrupted one. A file with predictions of three old checkpoints (Deep Sets, Set Transformer, flat), written **before** the change, is reproduced bit for bit on the CPU.
- [x] P5. `log_prob`: integrates to 1 in 1-d and 2-d cases; equal members = one member; two separated members: checked against a direct sum; `sample` and `log_prob` agree. `nll_val` and `nll_train` come from the same function: given the same spectra they are equal bit for bit, do not change with `nll_q_cap`, and `loss_opt` does (one spectrum with q > 50).
- [x] P6. Gradient of a step with unequal micro-batches = gradient of one big batch (fix 3 above). Resume = uninterrupted run, bit for bit.
  **Layout frequencies, measured on what reaches the loss** (after grouping, splitting and dummy rows), at the real micro-batch sizes: (a) exact: in every step the 512 (planet, layout) pairs used are the 512 drawn, each with weight 1 / 512, dummies 0;
  (b) over ≥ 100,000 examples the shares per length class and per kind of layout (each instrument, random) agree with a separate set of ≥ 100,000 direct `mixed_layout` draws within 4 standard errors; (c) the test must fail for the two wrong rules of F1.
  **Dummy rows** (R8), for every encoder, with one member and with several: (a) adding them leaves loss and parameter gradients unchanged (within float32 rounding, as the batch shape changes); (b) their total weight is exactly 0, and the rejection decision (R3) is the same with and without them,
  for a healthy batch and for one with a bad real example; (c) all intermediate values of the forward and backward pass are finite (run with `jax_debug_nans`), not only the final loss and gradient; (d) the test must fail for a fully masked dummy row; (e) a step with empty length classes = the same step computed as one big batch.

**Follow-up review (2026-12-23): four points, all worked in**
Checks: `runs/2026_12_23_nine_gas_preflight/followup_checks.py` (F1, F2), `runs/2026_12_23_nine_gas_input_stats/head_floor.py` (F4); F3 by reading the code. CPU, seconds.

| | point | verdict |
|---|---|---|
| F1 | layout sampling against gradient weights | **confirmed** → R8, P6. With illustrative micro-batches of 256 … 4, layouts above 256 bins get 4.3 % of the examples if the classes are picked equally often and 0.6 % if picked by their share (the rule of `AtmoPool`), instead of 11.4 %. Older runs are fine: their micro-batches all had the same size |
| F2 | training and validation NLL not comparable | **confirmed** → R9, P5, step 4. In `atmo/train.py` the training NLL is capped, averaged over changing raw weights and without the ensemble; the validation NLL is uncapped and at fixed weights. The cap alone is small for a trained network (0.002–0.024 nats on slice 012), the rest was not measured |
| F3 | resume, warm start and branch need different rules | **confirmed** → R4, P4. As written, R4 would have forbidden every warm start and decay branch. Today `init_from` checks nothing, `branch_from` only members, layout set and seed: weight decay, cap, EMA, noise or batch can change unnoticed |
| F4 | KL of the head floor | **numbers of both sides confirmed, for two different changes.** U fixed, D raised (rows): 0.30 / 0.26 / 0.36 nats. Regressions fixed, conditional sd raised (columns): 0.26 / 0.24 / 0.33, equal to the old formula. The second is no approximation but the minimum under the floor, and the bounded head can make it (largest \|U\| 3.6 < 10). Our text ("other entries fixed") described neither. Floor 0.001 stays. **Accepted by the reviewer** (2026-12-23): the original formula is exact with the conditional regressions fixed, the larger values belong to U fixed |

**Development against final evaluation (R6)**
| data | used so far for | from now on |
|---|---|---|
| `D_ariel`, `D_nirspec_prism`, `D_soss_g395h_lrs` (planets 0–99) | head family, prototype head, `min_diag`, coverage expectations | **development**: reported, but called that |
| `D_random_snapped` (planets 0–99) | nothing in 019 | **sealed for 019** until the network is frozen. Held-out layouts and posteriors, but the planets are those of the other D sets |
| A–C, planets 0–99 | the same planets as D | left out of the final score |
| A–C, planets 100–9,999 | 018 figures and checks of the binning; the reviewer's estimate of c ≤ 0; no design choice of ours | **final evaluation, scored once** |
| validation | noise and layout statistics, model selection | stays development |

*Frozen* = code commit, config, chosen weights and evaluation script written into the log before the first file of the final evaluation is read. After that, a changed network needs a new test set (another seed: minutes; retrievals: hours).

**Decided (Marco, 2026-12-23)**
- **Q1.** Yes: R2 instead of "new draw if c ≤ 0", and R1, R3, R4, R7 as above.
- **Q2.** `D_random_snapped` is enough as the held-out comparison with retrievals; **no new retrievals**. State its limit with the result: new layouts, but the planets of the other D sets.
- **Q3.** 018 step 10 may analyze `D_random_snapped` (coverage of the retrievals), as long as nothing in 019 is changed because of it.

## Plan (GPU runs each with Marco's OK)
- [x] 1. **Code + tests** (CPU; done 2026-12-23, see "Step 1" below), in this order: (a) predictions of old checkpoints saved (P4); (b) configuration and constants, resume, `init_from`, `branch_from` (R4; the three ways to continue are tested once the training loop of (e) exists); (c) padding, normalization, rejected updates (R1–R3); (d) densities and scores (R7, R9);
  (e) PLATON batches (R8; reproducible after a resume), noise recipe, Gaussian head with ten outputs, fixes 1–4; (f) constants measured on training planets. **Done when P1–P6 pass.**
- [x] 2. **Probe** (GPU, short, only after P1–P6): no rejected update allowed; speed and memory per length class, ≤ 6 GB while the D queue runs. Gives the run times and the number of steps for the next ones.
- [x] 3. **Gaussian baseline**, one member (2026-12-24, two seeds; RESULTS). First look: validation NLL, spikes, calibration of detected parameters.
- [ ] 4. **Enough planets?** *Measured 2026-12-24: 300k better than 75k by 0.095 and 0.116 nats (two seeds of 300k, one of 75k), at the limit of 0.1; decision open (Marco).* (i) Memorization: `nll_val` − `nll_train` (R9), a diagnosis only. (ii) The decision: one run on 75k planets, otherwise equal (same number of steps); if `nll_val` is still > 0.1 nats better with 300k (same validation spectra, error from the paired differences): generate more (300k: 9 min GPU, 16 GB disk; 32 GB free).
- [ ] 5. **Only if 3–4 point to it:** one or two variants (more weight on visible planets; plain-rule noise only = the flagged noise test). Proposed then, not now.
- [ ] 6. **Final run:** 5 members, Gaussian head, after the D queue has finished.
- [ ] 7. **Evaluation** (once, after the freeze, R6): A–C, planets 100–9,999, at 10 / 30 / 100 ppm: NLL of the mixture density (R7), calibration curves, error per parameter, visible planets apart. **Network against retrieval** (T and gases): D2, medians, widths, coverage,
  mean ln q on the retrieval samples; the three D sets used for planning as development, `D_random_snapped` as held out.
- [ ] 8. Notebook `notebooks/slice_019_nine_gas_training.py` (static), RESULTS, Outcome.

### Step 1: what was built (2026-12-23, CPU only)
- `source_jax/platon_sim/train.py` (trainer, configuration, resume / `init_from` / `branch_from`, rejected updates, rescue, scores), `batches.py` (layout pool, noise, R8), `density.py` (R7);
  `binning/model.py`: constants as `SetConfig` fields, `safe_padding`, `signed_norm`. Config: `runs/2026_12_23_nine_gas_training/config.toml`. `atmo/train.py` is unchanged.
- **Tests:** `tests_jax/test_nine_{model,batches,train}.py`, `test_old_checkpoints.py` (reference written before the model was changed). The whole JAX suite passes on the CPU.
- **Constants** (`measure.py constants`, 100,000 spectra of 10,000 training planets): asinh 6.392 ± 1.604, ln A −9.486 ± 1.646, `snr_sigma_ref` 0.2855; depth tokens have sd 1.02.
- **1M draws** (`measure.py draws`): 0 non-finite inputs, 131 with mean depth ≤ 0 (expected 128 ± 13).
- Data path: 9 ms per step of 512 spectra (8 threads), 40,000 layouts in 1.2 s.
- **Differences from the plan:**
  - R1: the safe values are an option (`safe_padding`, always on in the 019 trainer), not on for every model: always on, they change the rounding of the old checkpoints by up to ≈ 1e-5, and P4 wants them bit for bit. So *old networks still need the old padding*.
  - P6 (c): checked by running every operation of the forward and backward pass on its own, not with `jax_debug_nans`: that stops at a NaN constant inside `jnp.var` (LayerNorm) which is never used.
  - `branch_from`: a branch of a branch is refused; `steps`, `lr` and `warmup` must be those of the parent, because they define its lr up to the branch point.
- Not tested: the GPU (speed, memory, bitwise resume there) → step 2. Micro-batch sizes and the number of steps in the config are provisional.

## What counts as good (fixed before the runs)
- Selection: `nll_val` only (mixture density, uncapped, R7 and R9). Test sets and D only in step 7.
- **Calibrated** (the Gaussian head is expected to miss this for undetected gases): central 68 / 90 % intervals contain the truth in 68 ± 2 / 90 ± 2 % of the cases per parameter, on A and every C set.
  "Detected" there = the network's own sd < 0.3 prior sd: a function of the data, so a calibrated posterior stays calibrated in this selection (proposal; no retrieval exists for these planets).
- **Close to the retrieval:** per parameter, median planet: center within **0.3 retrieval sd**, width **0.85–1.2 ×** the retrieval's (Marco, D2). `soss_g395h_lrs` with the caveat of D1.
- B like A (edges off the stored grid do not matter).

## Risks
- GPU: D queue + desktop use 8.5–13 GB; everything together must stay ≤ 20 GB. The training also slows the D queue.
- 300k planets seen ≈ 170 times in 100k steps: may be memorized (Gebhard 2024 used 33 M spectra) → step 4.
- Very informative spectra (S/N > 1,000, 2–5 %) dominate NLL and gradients → report medians too; keep the capped loss tail of 011.

## Definition of done
Steps 1–8, Outcome, notebook, Marco's OK.

## Log
- 2026-12-23: worktree created; the two CPU checks above; draft plan. `runs/*/out` of 018 are symlinked (untracked, never `git add -A`); read only while the D queue runs.
- 2026-12-23: Marco: outputs only T and the nine gases; wants to think about head and noise → `notebooks/slice_019_design.py` (head, noise, normalization; no training). `ar_head.py` took 9 min on 16 cores.
- 2026-12-23: Marco: noise = half plain rule, half curve + scatter, for now; its effect should be measured at some point if there is time (IDEAS). Notebook section 2.4 added.
- 2026-12-23: notebook: head explained in more detail (picture, worked example, number of outputs, literature). Marco suggests the Gaussian head first; plan changed.
- 2026-12-23: Marco confirmed: Gaussian head first, the autoregressive head at some point later. Design table updated to the decisions.
- 2026-12-23: plan review (section above): six gaps fixed in the plan, three decisions open (D1–D3).
- 2026-12-23: Marco: no combined instruments in the training for now (IDEAS); the autoregressive head is not in this slice.
- 2026-12-23: Marco: target against the retrievals = center within 0.3 sd, width 0.85–1.2 × (D2). Handoff written, everything committed. Next: step 1, code.
- 2026-12-23: independent review of the plan (seven points) checked on the CPU: all confirmed, 7 only for ensembles. Requirements R1–R7, tests P1–P6, statements on the head check corrected. No trainer code, no training.
- 2026-12-23: Marco: yes to Q1–Q3, `D_random_snapped` is enough. Notebook updated (3.4 new normalization, 4 decisions, 5 review).
- 2026-12-23: design notebook reorganized (Marco): plan first (1), exact normalization with code and a worked example (3), head shortened and moved to the appendix. No change of the design.
- 2026-12-23: notebook again (Marco: plan first, details only if wanted): sections 2 and 3 = plan with illustration, options, then details; "half and half" explained (half of the spectra regular √R rule, the other half × curve × scatter).
- 2026-12-23: follow-up review, four points (F1–F4) checked on the CPU and worked in: R4 changed, R8 and R9 new, P4–P6 and step 4 extended, head-floor check redone with the full KL. No trainer code.
- 2026-12-23: Marco: `init_from` and `branch_from` are built in the 019 trainer too (R4, P4, step 1 changed). No code yet.
- 2026-12-23: the reviewer is satisfied with F1–F4 and accepts the head-floor clarification; one addition: zero-weight dummy rows are copies of valid examples, empty length classes are skipped (R8, P6). Confirmed on the CPU with the prototype. No trainer code.
- 2026-12-23: Marco: start step 1. Code, tests P1–P6 and constants done on the CPU (section "Step 1"); no training, no GPU.
- 2026-12-23: step 2, GPU probe (`probe.py all`, 6 GB cap, `--xla_gpu_deterministic_ops=true`, 6.4 min): 123 ms per step of 512 spectra, evaluation 3 s, peak 1.75 GB, 0 rejected updates; the same run twice and stopped + resumed: bit for bit equal after 80 steps.
  Micro-batches 256 / 128 / 64 / 32 / 16. 100k steps ≈ 3.4 h. Measured with 10,000 planets in RAM and the D queue stopped; training runs need the same XLA flag. The probe fails unless both comparisons are equal (`tests_jax/test_nine_probe.py`).
- 2026-12-23/24: Marco: commit and train overnight. Queue from the detached worktree `../Exoplanets_Marco_run019` (`0e6de23`): 300k s0, 75k s0, 300k s1 done, no crash, rescue or rejected update; 75k s1 skipped (would have ended after 09:00). The 018 D queue was stopped for it at 44 / 100 (Marco).
- 2026-12-24: evaluation on development data: network against retrieval, the horizontal line (no information), confident misses with new noise, twins of A–C from validation planets. **The sealed sets were not read.** Marco likes the plots: keep them for all future runs (`report.sh`, RUNBOOK).
- 2026-12-24: withdrawn: "the gap of 0.16 between validation and training loss is probably memorization". It is the same with 75k planets, each seen four times as often.
- 2026-12-24: probe for five members at once (`out_probe5/`, 13.5 min): 437 ms per step, evaluation 10 s, peak 2.3 GB, 0 rejected updates, repeat and resume bit for bit equal; 100k steps ≈ 12.2 h.
- 2026-12-24: Marco agreed to plan B for step 6: seeds 2, 3, 4 as single runs (≈ 11.6 h), together with seeds 0 and 1 the plain ensemble. Start in the next session. Marco asked about repulsion: the trainer has none; later as its own slice (IDEAS).
- 2026-12-24 (session 6): single networks can be combined and evaluated as an ensemble (`source_jax/platon_sim/ensemble.py`, `compare.py`; `diagnose.py`, `evaluate_dev.py`, `report.sh` and the notebook extended; old single-network files reproduced).
  Seeds 0 and 1 together: RESULTS 2026-12-24. Development data only. No training.
- 2026-12-24 (session 6): code review of 019 (nine findings, none changes a training result; plan B stays at `0e6de23`). Fixed: report without confident misses, aborted runs in the plots, combining into an existing directory;
  in `out/queue_b.sh` (untracked) a lock and `JAX_PLATFORMS=cuda` (no silent run on the CPU). The trainer's findings → slice 020, step 1.
- 2026-12-24 (session 6): step 7 prepared: `final_eval.py` (rehearse / freeze / run --unseal), rehearsed on validation planets, equal to the development scripts within 4e-4. **The sealed sets were not read.**

## Outcome
