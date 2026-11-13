# Ideas and open questions

Backlog. When an idea becomes concrete work, create a slice in `docs/slices/` and link it here.

## Uncertainty
- **Repulsive deep ensembles** (D'Angelo & Fortuin 2021): function-space repulsion should increase the
  epistemic part, which is small now. -> [slice 002](slices/002-repulsive-ensembles.md)
- Calibration: coverage is far above nominal. Try post-hoc variance scaling (fit on val), and report
  calibration curves / PIT histograms / interval coverage at several levels.
- Likely explanation (Bahl et al. 2026, 2509.00155): with noise-free simulated data, model error dominates, and averaging
  member sigma^2 over-estimates the uncertainty of the ensemble MEAN. Fix: a globally learned sigma_syst head (slice 002 item 6c).
- Investigate why sigma is overestimated. Possible causes: heavy-tailed errors (outliers at T > 3000 K),
  NLL alpha, SWA.
- Compare to the Forestano et al. 2025 uncertainty numbers on the same metrics.
- More calibration plots for the slice 002 notebook (sections 6-9 already have the reliability diagram,
  binned bias/pull/coverage profiles, PIT + Q-Q, calibration vs sharpness):
  - Grid of pull widths: rows = target whose pulls are shown, columns = variable binned on (6x6 small multiples,
    or a heatmap bins x targets coloured by log(pull std)), to see every slice on one screen.
  - Spread vs error for the epistemic part: reliability diagram with sigma_stat instead of sigma_tot against
    |mu_bar - y| (or the member errors). The direct test of whether repulsion makes the spread informative;
    overlay the beta values.
  - Correlations between targets: the model predicts independent sigmas per target. Check the 6x6 correlation
    matrix of the pulls (e.g. H2O vs CH4, T vs abundances), and the joint calibration via the sum of squared
    pulls against chi^2 with 6 dof. Strong correlations -> consider a full-covariance (Cholesky) head.
  - Members vs ensemble: calibration curves of each member alone (thin lines) next to the combined ensemble,
    to show how averaging the member sigma^2 makes the ensemble too wide.

## Models / training
- Re-run hpopt with validation-based selection (old studies selected on the test set).
- Decide whether best-trial selection should take the largest or the smallest model in the q-quantile.
- CNN padding `3*dilation` is independent of kernel size; for a new model version, use proper "same" padding.
- More data at T > 3000 K, or reweighting, since performance there is worst.
- Per-spectrum normalization is ill-conditioned in float32 for nearly flat spectra (std/mean down to ~1e-4,
  ~0.5% of test spectra with < 1e-3): rounding changes outputs by up to ~3e-3 (standardized). Option: compute
  the normalization in float64 on the host, or normalize by a robust scale. Would change model behavior (new version).
- The legacy inference script loads ensemble members in `os.listdir` order, so member i in
  `ensemble_predictions.npz` is not checkpoint i (ensemble statistics unaffected).

## Quantum track
- Rerun the QGRU vs own QRNN vs GRU comparison with the fixed QGRU. -> [slice 003](slices/003-rerun-qrnn-comparison.md)
- Make the ablations fair (same input mapping and noise in the quantum and NoQ variants).
- Parameter-matched classical baselines.

## Paper
- Fill the Integrated Gradients and Conclusion sections; mention the calibration finding. -> [slice 004](slices/004-paper-writeup.md)
