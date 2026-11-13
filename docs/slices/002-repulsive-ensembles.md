# 002: Repulsive ensembles (JAX)
Status: in progress (Phase A started 2026-11-11) | Created: 2026-11-11 | Depends on: 001

## Goal
Train **function-space repulsive deep ensembles** in **JAX** for the spectra → atmospheric-parameter
regression. Test whether they give better-calibrated and better-separated uncertainties than our current
deep ensembles. Today the epistemic part is only about 10–30% of the aleatoric part, and the 1σ coverage is
0.93–0.997 instead of 0.683 (RESULTS 2026-11-11).

Use the evaluation protocol of the Heidelberg papers (pulls, coverage curves, N_train and noise
scans) so that each statement about calibration can be tested.

## Constraints (from CLAUDE.md)
- New code in **JAX**. The existing PyTorch code in `source/` stays as it is (legacy, still runnable).
- At least one **marimo notebook** showing the results: `notebooks/slice_002_repulsive_ensembles.py`.
- No commits without Marco's approval.

## Literature summary (PDFs in `references/papers/`, index in `references/README.md`)
- **D'Angelo & Fortuin 2021.** A repulsive ensemble is a Wasserstein gradient flow towards the posterior.
  With a KDE estimate of the ensemble density, member i's update is
  `∇ log p(θ_i|D) − Σ_j ∇k_ij / Σ_j k_ij`. The function-space version (fKDE-WGD) evaluates the kernel on the
  members' outputs on a batch (the "canonical projection") and maps the update back through the Jacobian.
  Function space works better than weight space for uncertainty and OOD. The RBF kernel uses the median heuristic,
  adapted per step. Strictly, the function-space update also needs a function-space **prior** gradient,
  for which they use the SSGE estimator.
- **Bahl et al. 2025 (2412.12069).** The same idea as a loss, used for heteroscedastic regression (their Eq. 24):
  `L = Σ_i [ −(1/B) Σ_b log p(y_b|x_b, θ_i) + (β/N) Σ_j k(f_i, f̂_j) / Σ_j k(f̂_i, f̂_j) ]`.
  Here `^` is a stop-gradient, β = 1 is the Bayesian value, and weight decay plays the role of the prior. They repel in
  **log-likelihood space** (repelling μ and σ separately "does not lead to different results").
  They also define systematic, statistical (per member) and scaled pulls.
- **Bahl et al. 2026 (2509.00155).**
  - (a) β barely matters once N_train exceeds about 1e5, and only matters for small N_train.
    Our N_train ≈ 67.8k is in the borderline regime.
  - (b) When model error dominates over data noise, averaging the members' σ² over-estimates the uncertainty
    of the ensemble **mean**. The systematic pulls are then under-confident.
  - (c) Their fix is to train jointly an extra head σ_syst(x, φ) on the residuals of the ensemble mean
    (λ_σ = N_ens).
  - Point (b) is the likely explanation of our over-coverage: the simulated spectra **are noise-free**
    (confirmed by Marco), so we are in the regime where model error dominates.
- **Butter et al. 2026 (2608.21509).** We use only its evaluation recipes:
  - pulls, globally and in slices of phase space;
  - coverage c_γ and calibration curves;
  - injected-noise scan: σ_syst should follow the injected noise and σ_stat should not;
  - N_train scan: σ_stat ∝ 1/√N, while σ_syst stays constant;
  - the minimum σ_syst scales with the learning rate.

## Design (recommended defaults; ablations in brackets)
1. **Framework.** JAX + **Equinox** (decided) + Optax + Orbax (checkpoints), in a new package `source_jax/`.
   Equinox models are pytrees, and `eqx.filter_vmap` builds and runs the ensemble as one stacked model.
2. **Architecture.** A faithful port of `CNNTimeSeriesRegressor` with the best hyperparameters from the existing
   runs, so that results can be compared with the PyTorch ensembles.
   **Keep BatchNorm** (decided) for comparability: `eqx.nn.BatchNorm` with `eqx.nn.State`, vmapped over
   members and with `axis_name` set for the batch axis. Train vs. inference mode is handled via `eqx.nn.inference_mode`.
3. **Validating the port.** Load a PyTorch checkpoint's weights into the JAX model and check that the outputs match
   (same approach as the slice-001 equivalence check).
4. **Ensemble training.** All M members are trained jointly (vmap over the stacked parameters) on the **same** batches.
   Default M = 10 [scan 5, 10, 20]. Gradient clipping per member.
   Optimizer: AdamW with the cosine-restart schedule as in PyTorch. **No SWA** for now (decided); the
   schedule simply runs to its end.
5. **Repulsion.** Function-space KDE (fKDE-WGD) as the loss above, with an RBF kernel and the median heuristic on the
   batch (h = med(d²)/log M). Measurement points = the training batch.
   - Repulsion space: [μ only] [(μ, log σ²)] [per-sample log-likelihood, as in Bahl].
   - Default: start with μ (standardized targets), then compare.
   - Strength: β = 1 with 1/N_train scaling (Bayesian) [scan β ∈ {0, 0.1, 1, 10, 100, 1000}].
     β = 0 is the **jointly trained deep-ensemble baseline**.
   - Prior: weight decay only. The function-space prior gradient is ignored, as in Bahl et al.
     [the SSGE prior estimator is optional].
   - [Optional: weight-space KDE-WGD; SGE/SSGE estimators; extra measurement points, e.g. noisy or
     out-of-range spectra.]
6. **Combining members into predictions.**
   - (a) moment matching: μ̄ = mean μ_i; σ²_stat = Var μ_i; σ²_syst = mean σ²_i (current method);
   - (b) inverse-variance weighting (Bahl 2026, Eq. 35);
   - (c) **global σ_syst head** trained on the ensemble-mean residuals (Bahl 2026, Sec. 3.3), jointly with
     λ_σ = M. **Part of this slice** (decided, Phase C2). Without it we cannot tell whether the over-coverage comes
     from too little diversity or from how σ is combined;
   - (d) post-hoc variance scaling fitted on the validation set (cheap reference).
7. **Data.** The same train/val/test split as PyTorch. The train/val split comes from `torch.random_split(seed 42)`,
   so export those indices once to a file and use the same file in both frameworks. Targets standardized with
   the training statistics; metrics reported in original units.

## Evaluation protocol (implemented once, in `source_jax/eval/`, framework-agnostic numpy)
Input format: `[M, N, D, (μ, σ²)]`, the same as the existing `ensemble_predictions.npz`. This means the old
PyTorch ensembles can be evaluated with the same code.
- **Accuracy.** RMSE/MAE per target. Distributions of Δ = pred − true, and bias. Binned vs. true value (as in the paper).
- **Pulls.** Each of the following, globally **and in slices** (bins of T and of each abundance; T > 3000 K separately).
  Each should be ~N(0, 1); report mean, std and a QQ plot.
  - systematic pull `(μ̄ − y)/σ_syst`;
  - statistical pull per member `(μ_i − y)/σ_stat`;
  - total pull `(μ̄ − y)/σ_tot`;
  - scaled pull with √M (Bahl 2025, Eq. 39).
- **Calibration.** Coverage c_γ for several γ, and calibration curves (expected vs. empirical). Report a calibration
  error and the NLL of the predictive Gaussian.
- **Scaling tests (the core of the protocol).**
  1. **N_train scan** {1k, 3k, 10k, 30k, 67.8k}: σ_stat should ∝ 1/√N, and σ_syst should stay roughly constant.
  2. **Injected-noise scans, two separate studies** (decided: both, never combined):
     - 2a. **Label noise** (clean test of the method): Gaussian noise with std = f × (target std), added to the
       standardized training targets, f ∈ {0, 1, 3, 10, 30}%. Expect σ_syst ≈ injected noise (pull vs. the
       noisy labels) while σ_stat stays unchanged.
     - 2b. **Spectral noise** (realistic): Gaussian noise on the input spectra, with a level relative to the
       per-bin flux or matched to JWST-like errors, at several levels. Expect σ_syst to grow. Report how it
       propagates into each target.
     The noise is fixed per training sample (drawn once, seeded), so it acts like real noisy data and not like
     augmentation. Test sets: clean, and noisy at the same level.
  3. **β scan** and **M scan**.
  4. ≥ 3 independent seeds per configuration, for error bars.
- **Diversity / OOD.**
  - Ratio σ_stat/σ_syst, and model disagreement.
  - Behaviour where data are sparse (T > 3000 K).
  - WASP-39b, where we expect a larger σ_stat than on simulated test spectra.
  - Spectra with added noise.
- **Cost.** Training time and memory compared with sequential training.

## Plan
**Phase A: JAX foundation**
- [x] Decide the open questions below
- [x] Conda env `exoplanets-jax`: jax[cuda12], equinox, optax, orbax-checkpoint, numpy, pandas/polars,
      scikit-learn, altair, marimo, pytest. Record the env in CLAUDE.md.
- [x] Export the train/val split indices; JAX data pipeline (whole dataset on the GPU, shuffled batches)
- [x] Port CNNTimeSeriesRegressor and the NLL to JAX; equivalence test against a PyTorch checkpoint
- [x] Single-model training reproduces the PyTorch single-model metrics (within seed noise)

**Phase B: Ensembles and repulsion**
- [x] vmap ensemble trainer (β = 0) + checkpointing; compare with the PyTorch deep ensembles 2025_09_10/ensemble_2/3
- [x] fKDE repulsion loss + unit tests: β = 0 gives an identical gradient; repulsion pushes close members apart;
      the bandwidth is computed correctly; the result does not depend on the order of the members
- [ ] Config-driven training script (`runs/<date>_repulsive_*/`), logging of loss terms, bandwidth and σ_stat

**Phase C: Evaluation and experiments**
- [ ] Evaluation module (pulls, slices, coverage curves, scans), plus tests on synthetic Gaussians where the
      truth is known; apply it to the existing PyTorch ensembles
- [ ] Experiments: β scan × repulsion space; then N_train scan, label-noise scan, spectral-noise scan, M scan, with ≥ 3 seeds
- [ ] **C2:** combination variants (b) and (d), plus the global σ_syst head (c), trained jointly; evaluate with the full protocol
- [ ] WASP-39b inference with the best configuration

**Phase D: Reporting**
- [ ] marimo notebook `notebooks/slice_002_repulsive_ensembles.py`: overview table, pull and coverage plots, scans,
      WASP-39b
- [ ] RESULTS.md entry and STATE.md update; mark the slice as done

## Definition of done
- JAX repulsive-ensemble training is reproducible from a config and tested (pytest).
- The JAX port matches PyTorch (equivalence test) and the β = 0 baseline reproduces the old deep-ensemble metrics.
- The evaluation protocol has been run for the baseline and the repulsive ensembles, with ≥ 3 seeds.
- There is a clear answer, with numbers, to: does repulsion change σ_stat, calibration and accuracy here,
  and is the over-coverage caused by how σ_syst is combined?
- The marimo notebook shows these results; RESULTS and STATE are updated.

## Decisions (Marco, 2026-11-11)
1. Model library: **Equinox**.
2. **Keep BatchNorm** in the JAX port.
3. **No SWA** for now.
4. Global σ_syst head: **in this slice** (Phase C2), as recommended.
5. Injected noise: **both label noise and spectral noise, as separate studies**.
6. Simulated spectra are **noise-free**, so we are in Bahl 2026's model-error-dominated regime.
7. PDFs are kept locally only (`references/papers/` is gitignored; `references/README.md` is tracked).

## Reference baseline (for the JAX port and comparisons)
`runs/2025_09_10/out/ensemble/ensemble_2`: 15 × CNNTimeSeriesRegressor with 3.58M params each,
in_length 51, num_blocks 3, base_channels 64, kernel 7, stride 2, fc_enc_hidden_dims [450],
feature_heads_dims [300, 500, 400], dropout 0.1, batch 32, lr 6.31e-4, 150 epochs, SWA from epoch 130,
grad clip 1.0, alpha 1. Test RMSE: T 68.7 K, H2O 0.150, CO2 0.042, CH4 0.144, CO 0.044, NH3 0.240;
1σ coverage 0.93–1.00. Second reference: ensemble_3 (10 members, nearly the same metrics).

## Risks
- With N_train ≈ 68k, β = 1 may have almost no effect (Bahl 2026). Mitigation: β scan, N_train scan.
- The over-coverage may come from combining σ_syst, not from too little diversity, so repulsion alone would not fix it.
  Mitigation: combination variants (c) and (d).
- The JAX BatchNorm port and the split replication may cost time. Mitigation: the equivalence test early in Phase A.

## Log
- 2026-11-11: references downloaded (`references/papers/`, 11 PDFs); plan written; decisions recorded. Not implemented yet.
  Handoff for the next session: `docs/HANDOFF.md`.
- 2026-11-11 (session 2): Phase A started.
  - Env `exoplanets-jax` (Python 3.12, jax[cuda12], equinox, optax, CPU torch for the equivalence tests).
  - Split exported: `train_val_indices.npz` (67,768 / 16,941; first train indices [13632, 24072, 70650, 80617, 63955]
    as expected). Label scaler (all 84,709 rows, ddof 0) is bit-identical to sklearn's.
  - `source_jax/`: `data.py`, `models/cnn.py` (batch-level Equinox model; own `BatchNorm1d` with exact PyTorch
    semantics: biased batch var for normalization, unbiased for the running var, momentum 0.1), `losses.py`,
    `torch_compat.py` (checkpoint loader), `repulsion.py`, `train.py` (vmap ensemble trainer), `run.py` (TOML config),
    `eval/metrics.py`. Tests in `tests_jax/`.
  - Design choices: TOML configs (typed lists) instead of .ini; checkpoints via `eqx.tree_serialise_leaves`
    (simpler than Orbax, enough for stacked ensembles); repulsion in the gradient-equivalent logsumexp form.
  - Replicated quirk: the PyTorch schedule gives lr = 0 in epoch 0 (warmup factor 0/3); kept for comparability.
  - Pulls follow Bahl 2025 Eqs. 33/36/39 (stat pull: (mu_i - y)/sigma_stat with ddof=1).
  - Env: cloned from `vaidya-ads` instead of a fresh install (download was ~1 MB/s); jax 0.11.2.
  - Equivalence: float64 agreement 1e-9 with the PyTorch checkpoint. Float32 differs by up to ~3e-3 because the
    per-spectrum normalization is ill-conditioned for nearly flat spectra (both frameworks equally; see IDEAS).
  - Single-model JAX run matches PyTorch members (val NLL -17.783 vs -17.745 ± 0.014; RMSE T 69.0 vs 69.1 K). Phase A done.
  - Re-evaluated ensemble_2 with the pull protocol: syst pull std 0.28-0.51, stat pull std 2.7-5.5 (RESULTS 2026-11-11).
  - ensemble_3 shares 5 of 10 members' weights with ensemble_2 (same seeds): not an independent reference.
  - Ensembles use 123 epochs (four complete cosine cycles; the single-model best epoch was 122).
  - Phase B started: `runs/2026_11_11_jax_ensemble` (M = 10, beta 0, then beta 1 on mu), ~18 s/epoch for M = 10.
  - Combination variants (b) IVW and (d) validation-fitted variance scale implemented (`eval/metrics.py`) and applied to
    ensemble_2: IVW nearly calibrates T/CO2 without fitting; after scaling, 95% coverage is right but 68% is 0.71-0.81
    (heavy-tailed pulls), so a per-spectrum sigma (C2 head) is needed. See RESULTS.
  - Global sigma_syst head (C2, Bahl 2026 Eqs. 36-37) implemented as an extra slot M of the vmapped stack
    (`train.global_sigma = true`, lambda_sigma = M, target sg(mean of members' mu)); saved as `sigma2_global`. Tested:
    member gradients unchanged by the head, head gets gradient only through sigma^2.
  - Bug fixed in `torch_compat.py` (found by a CPU-only test run): on the JAX CPU backend `jnp.asarray` can alias the
    numpy view of a torch tensor, so torch's in-place BatchNorm updates leaked into the "JAX" state. The loader now
    copies. No effect on results (re-predictions ran on the GPU; nothing modified the torch tensors).
  - WSL intermittently blocks GPU access for new processes ("GPU access blocked by the operating system"); running
    jobs are unaffected. The run queue (`runs/2026_11_11_jax_ensemble/queue.sh`) retries on CUDA init failure.
    Run the tests with `JAX_PLATFORMS=cpu` when the GPU is busy (~60 s).
  - Queued: beta1_mu, beta0_gsig (global head), beta100_mu, beta1000_mu (seed 0 each).
  - beta0_seed0 done (32 min for M = 10, ~3x faster than sequential): reproduces PyTorch ensemble_2 (member val NLL
    -17.746 vs -17.745, same pulls/coverage). Members slightly less diverse (shared batch order?). RESULTS Phase B entry.
  - beta1_mu: repulsion term ~6.6 (= M log(1.9) at the median bandwidth), h adapts per batch; with weight
    beta/N_train = 1.5e-5 it is negligible (as Bahl 2026 predict for large N). Added beta 1e4, 1e5 (weights ~0.15, 1.5)
    to the queue (`out/queue2.log`, starts after the first queue).
  - Notebook sections 6-9 (per-spectrum calibration): reliability diagram in bins of predicted sigma_tot + ENCE
    (`metrics.reliability`), binned profile of bias / central-68% errors vs ±sigma_tot / pulls / coverage on the
    predicted mu or another target's true value (`sliced(values=...)`), PIT histogram + Q-Q of pulls, calibration
    (ENCE / cal_err / NLL) vs sharpness (median sigma_tot) for all runs x variants. `summary` gains `ence`,
    `sig_tot_median`; `report.variant_kwargs` factored out of `variants` (same outputs, tested).
    First reading: even after the validation scale (a+d), ENCE 0.19-0.51; the ranking by sigma is right but too weak
    (T, PyTorch ens_2: easiest bin 2.4 K predicted vs 1.6 K actual, hardest 91 K vs 266 K). Other plot ideas -> IDEAS.md.
  - beta1_mu evaluated (RESULTS): no measurable effect vs beta 0 (RMSE, pulls, sigma_stat/sigma_syst nearly identical).
  - PC crash at 17:43: beta0_gsig_seed0 had finished training but all outputs were 0 bytes (not yet flushed to disk);
    beta100 had just started; queue2 (beta 1e4, 1e5) never started. Fix: `train.fsync_paths` is called after saving
    (ensemble.eqx, meta.json, predictions, history, config); `queue.sh` skips a run only if predictions_test.npz and
    ensemble.eqx are non-empty. Crashed outputs moved to `out/_crashed_2026_11_11/` (gsig train.log/history kept as a
    reference). Restarted: gsig, beta100, beta1000 (`out/queue.log`), then beta1e4, beta1e5 (`out/queue2.log`, waits
    for the first queue's process to exit).
  - **PC crash 2** (~18:45, session 4) during beta100_mu (epoch 90/123); the queue had finished gsig at 18:21 with
    complete (fsynced) outputs. Diagnosis: both crashes are Windows Kernel-Power 41 with BugcheckCode 0 (sudden power
    loss / hard reset, no bluescreen), no nvlddmkm/WHEA errors, no OOM in WSL. Both came after ≥ 30 min of sustained
    RTX 4090 load: suspected hardware/power (PSU transients, 12VHPWR connector, thermals), not code.
  - **Resumable checkpoints**: `train(..., ckpt_dir=...)` saves params, BN states, optimizer state, best-so-far
    params/states, RNG key, best_val/best_epoch and history every `train.checkpoint_every` epochs (default 5) to
    `<out>/checkpoint/` (~570 MB for M = 10), atomically (write `.tmp`, fsync, rename; `.old` is used if a crash hits
    between the renames). `run.py` resumes automatically and deletes the checkpoint once all outputs are fsynced; the
    history is rewritten up to the checkpoint (drops a line truncated by a crash). A resume with a different train
    config is refused. Tests: an interrupted + resumed run equals an uninterrupted one bit for bit (incl. global head,
    truncated history line, `.old` fallback). No change to results of runs without interruption.
  - gsig evaluated (RESULTS): (c+d) is the best combination on all targets (coverage within 0.03, ENCE 0.12–0.25 vs
    0.20–0.50 for (a+d), lower NLL); members unchanged.
  - Partial beta100 moved to `out/_crashed_2026_11_11_b/`. Queue restarted 18:55 (one queue, `out/queue.log`):
    beta100 → beta1000 → beta1e4 → beta1e5 (mu, seed 0), ~2 h.
  - **PC crash 3** (20:19, Kernel-Power 41, BugcheckCode 0 again) during beta1e5 at epoch 43, after ~65 min of continuous
    GPU load (beta100, beta1000, beta1e4 had finished). Resumed 23:57 from the epoch-39 checkpoint (`resumed from
    checkpoint after epoch 39`), finished 00:13. First real use of checkpointing; it worked.
  - β scan in mu space evaluated (RESULTS): no effect up to β = 1000; at β = 1e4 / 1e5 some members send a few % of
    spectra to absurd values (T ~1e6 K) and h explodes. Repulsion in mu space with the median bandwidth does not give
    a useful β. Next: mu_logs2 / loglik spaces, a robust bandwidth, or β in (1e3, 1e4).
  - Space scan (loglik / mu_logs2 × β 1e3, 1e4, 1e5) and loglik 1e4 seeds 1, 2 evaluated (RESULTS 2026-11-12/13).
    loglik 1e4: member val NLL -17.88 ± 0.01 (3 seeds) vs -17.746 at β = 0; small same-signed test gains; σ_stat
    unchanged (acts as a regularizer). loglik 1e5 stable but worse; mu_logs2 collapses at 1e5 like mu.
    Interruption on 2026-11-12 02:29 was a Windows Update restart, not a hardware crash; resumed from checkpoint.
- 2026-11-13 (session 5)
  - `notebooks/slice_002_jax_runs.py`: summary figure for the supervisor at the top (coverage curve, ENCE per target,
    Δ member val NLL vs β), auto-exported to `docs/figures/slice_002_summary.{png,pdf}` (needs `vl-convert-python`).
  - **Bug fix (notebook only):** `meta.json["best_val_nll"]` of runs with a global head has M + 1 entries (last = the
    head, scored with μ̄ as its mean). The "member val NLL" column of the at-a-glance table averaged all M + 1, so
    `β=0 +head (s0)` showed -18.080 instead of -17.746 (its members are no better than β = 0). Now the notebook uses
    the first M entries everywhere (`member_nll`). Section 2 was unaffected (the head row fell out of a join);
    docs/RESULTS.md never quoted the wrong value.
