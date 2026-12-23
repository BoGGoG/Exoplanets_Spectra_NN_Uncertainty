# 019: Train the binning-independent network on the nine-gas PLATON database
Status: in progress (plan reviewed with Marco 2026-12-23, no training code yet) | Created: 2026-12-23 | Depends on: 018 | Branch: `slice-019-nine-gas-training` (worktree `../Exoplanets_Marco_019`, from 018 at `4aa3ad6`)

## Goal
One network that takes any binning (0.2–29 µm, R ≤ 300) with error bars and returns the posterior of the nine-gas PLATON model, checked against the PLATON retrievals of 018 (set D).

## Scope
- In: trainer on the stored spectra, Gaussian head, training noise, normalization constants, a few ranking runs, one final ensemble, evaluation on A–D, notebook.
- Out: the autoregressive head (later), combined instruments in the training (later), WASP-39b, clouds, M_p / R_s as inputs, R > 300, instrument-realistic σ (IDEAS), more simulations (unless step 4 asks for them).

## Measured for this plan (2026-12-23, CPU, no training)
**Posterior shapes** (`runs/2026_12_23_nine_gas_head_check/`): exact posterior density from the retrievals; loss = KL(retrieval ‖ best fit of that family), nats per spectrum, 13 parameters, mean of 100 planets.

| family | Ariel | PRISM | SOSS + G395H + LRS |
|---|---|---|---|
| one Gaussian in θ (head of 011–015) | 2.37 | 2.39 | 2.24 |
| one Gaussian, bounds respected, R_p / R_s and M_p / R_s as coordinates | 1.73 | 1.68 | 1.70 |
| 3 Gaussians, same coordinates (upper limit: few samples per fit) | 0.92 | 0.98 | 0.94 |

- **The Gaussian head loses ≈ 2.3 nats per spectrum even with perfect training.** For scale: general model vs Ariel specialist in 011 was 0.68 nats.
- R_p, M_p, R_s ridge: respecting the bounds without the ratios is *worse* (≈ 7 nats). The coordinates matter as much as the number of components.
- Caveat: these are test planets. Used only for the shape of the exact posteriors, no network was involved. Networks are chosen on validation.

**Ten outputs only (Marco, 2026-12-23: T and the nine gases)** (`ar_head.py`, same run): gain of the proposed head's shapes over one Gaussian, mean nats per spectrum:
Ariel 0.85, PRISM 0.83, SOSS + G395H + LRS 0.66 (three Gaussians: 0.04, 0.02, −0.10). **Much less than the table above suggests**, because the R_p–M_p–R_s ridge is not an output.
Fitted per planet to retrieval samples, no network. Explained in `notebooks/slice_019_design.py`.

**Inputs** (`runs/2026_12_23_nine_gas_input_stats/`, 8,000 validation planets, random layouts, 10–100 ppm):
- ln c: mean −5.15, sd 1.64 (old constants −6.0, 1.35); ln s: −4.64, 1.28 (old −4.0, 1.33). Normalized depths have sd 1.01. So only constants change, the recipe holds.
- **48 % of the spectra have a feature S/N < 10, 23 % < 1**: often the right answer is "the prior".
- **Layout length: median 36 bins, 95 % ≤ 510, longest 1,427.** The 5 % above 512 bins make 67 % of the attention cost (∝ n²).

## Proposed design
**Under discussion (Marco, 2026-12-23), see `notebooks/slice_019_design.py`.** Decided: outputs = T + nine gases. **noise decided for now** (below); **head: the Gaussian first** (Marco's suggestion 2026-12-23, Claude agrees): one new thing at a time; the autoregressive head
(RNADE-like, arXiv:1306.0186, plus the cut at the prior) comes after it if undetected gases are badly calibrated or upper limits are needed.
The KL to the retrieval needs 13 outputs; with ten, compare samples and ln q on the retrieval samples (step 7).

**Head (decided by Marco, 2026-12-23): first the Gaussian, later at some point the autoregressive mixture head.**
1. **First: one Gaussian** with full covariance (known code, 65 numbers for ten outputs). Everything else is new (spectra, noise, 0.2–29 µm, up to 1,400 bins), so one new thing at a time; it is also the baseline.
   Known weakness: no upper limits, no flat posteriors, ignores the prior limits. Bad calibration of undetected gases is expected.
2. **Later: the autoregressive mixture head** (160 numbers; T, then the gases one by one; each a mixture of 5 Gaussians cut at the prior + a uniform part). Same encoder, data and noise, compared on validation.
   Not in this slice. When: Marco decides, after the Gaussian results. Reasons to switch: undetected gases badly calibrated, or upper limits needed.
   Explained in `notebooks/slice_019_design.py`, sections 1.2–1.9; prototype `runs/2026_12_23_nine_gas_head_check/ar_head.py`.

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
   Fix: floor 0.001 (≈ 0.00 nats). Risk: 011 raised it because of loss spikes, so watch them; the capped loss (`nll_q_cap = 50`) stays.
2. **One-member runs have no rescue.** `sick_members` compares with the median of the members, so a single member is never "sick" unless its loss is not finite. Fix: compare with its own best validation NLL.
3. **Batches of one length.** Grouping by length with smaller batches for long layouts would over-weight long ones. Fix: average the gradient over spectra, not over micro-batches; test it. Few length classes (each one compiles).
4. **Validation.** It was 2,048 spectra and changed with the seed. Fix: all 10,000 validation planets, layouts, noise fixed for all runs; NLL also apart for plain-rule and curve + scatter noise.
5. **Order.** The final 5-member run was not clearly separated from the head question. Now: this slice is the Gaussian only (D3).
6. **GPU budget.** 13.2 GB in use now (8.5 GB this morning), limit 20 GB in total: at most ≈ 6 GB for the probe, not 8. Check right before.

**To know when reading the results**
- **A Gaussian cannot be calibrated for undetected gases:** the best possible Gaussian per planet covers 55–57 % instead of 68 % there (retrieval itself 60–63 %, 100 planets). So the ± 2 % target for all parameters is for the later head;
  for the Gaussian it is judged on detected parameters and against the best possible Gaussian.
- **54 % of the training spectra have a feature S/N < 10, 27 % < 1** with the decided noise. Correct for the prior, but report the visible ones apart. More weight on them only as a variant (step 5).
- **The C sets test new planets, not new binnings:** the same instrument bins are among the training layouts. New binnings are tested by A, B and the combined set.
- Mean depth ≤ 0: 0 of 10,000. Constants with the decided noise: ln c −5.15 ± 1.64, ln s −4.38 ± 1.48.

**Decisions**
- **D1. Combined instruments in the training layouts: not now, try later (Marco, 2026-12-23)** → `docs/IDEAS.md`, "Combined instruments in the training layouts".
  `mixed_layout` draws one instrument or one random grid at a time; C / D `soss_g395h_lrs` (752 bins, R 42–302) and WASP-39b (PRISM + LRS) combine several. So **these are outside the training layouts: read their results with that in mind.**
- **D2. Target against the retrieval, decided (Marco, 2026-12-23), fixed before any training.** For T and each gas, median over the 100 planets of a D set: |network mean − retrieval mean| **≤ 0.3 retrieval sd**, and network sd / retrieval sd
  **between 0.85 and 1.2**. The limits are a judgment, not derived. The retrieval itself: two sampler seeds mostly agree to ≤ 0.4 sd (018 step 9, five planets).
- **D3. The autoregressive head is not part of this slice** (Marco, 2026-12-23: Gaussian now, the other head at some point later). Consequence: if it is used later, the final ensemble is trained again.

## Plan (GPU runs each with Marco's OK)
- [ ] 1. **Code + tests** (CPU): PLATON batches (reproducible after a resume), noise recipe, Gaussian head with ten outputs, constants, fixes 1–4. Old models must load unchanged.
- [ ] 2. **Probe** (GPU, short): speed and memory per length class, ≤ 6 GB while the D queue runs. Gives the run times and the number of steps for the next ones.
- [ ] 3. **Gaussian baseline**, one member. First look: validation NLL, spikes, calibration of detected parameters.
- [ ] 4. **Enough planets?** Train against validation NLL (same layouts and noise), and one run on 75k planets. If 75k → 300k still gains > 0.1 nats: generate more (300k: 9 min GPU, 16 GB disk; 32 GB free).
- [ ] 5. **Only if 3–4 point to it:** one or two variants (more weight on visible planets; plain-rule noise only = the flagged noise test). Proposed then, not now.
- [ ] 6. **Final run:** 5 members, Gaussian head, after the D queue has finished.
- [ ] 7. **Evaluation** (once, at the end): A–C at 10 / 30 / 100 ppm: NLL, calibration curves, error per parameter, visible planets apart. **D: network against retrieval** (T and gases): D2, medians, widths, coverage.
- [ ] 8. Notebook `notebooks/slice_019_nine_gas_training.py` (static), RESULTS, Outcome.

## What counts as good (fixed before the runs)
- Selection: validation NLL only. Test sets and D only in step 7.
- **Calibrated** (the Gaussian head is expected to miss this for undetected gases): central 68 / 90 % intervals contain the truth in 68 ± 2 / 90 ± 2 % of the cases per parameter, on A and every C set.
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

## Outcome
