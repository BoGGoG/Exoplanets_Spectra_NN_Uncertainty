# Ideas and open questions

Backlog. When an idea becomes concrete work, create a slice in `docs/slices/` and link it here.

## Uncertainty
- **Repulsive deep ensembles** (D'Angelo & Fortuin 2021): function-space repulsion should increase the
  epistemic part, which is small now. -> [slice 002](slices/002-repulsive-ensembles.md)
- Calibration: coverage is far above nominal. Try post-hoc variance scaling (fit on val), and report
  calibration curves / PIT histograms / interval coverage at several levels.
- Investigate why sigma is overestimated. Possible causes: heavy-tailed errors (outliers at T > 3000 K),
  NLL alpha, SWA.
- Compare to the Forestano et al. 2025 uncertainty numbers on the same metrics.

## Models / training
- Re-run hpopt with validation-based selection (old studies selected on the test set).
- Decide whether best-trial selection should take the largest or the smallest model in the q-quantile.
- CNN padding `3*dilation` is independent of kernel size; for a new model version, use proper "same" padding.
- More data at T > 3000 K, or reweighting, since performance there is worst.

## Quantum track
- Rerun the QGRU vs own QRNN vs GRU comparison with the fixed QGRU. -> [slice 003](slices/003-rerun-qrnn-comparison.md)
- Make the ablations fair (same input mapping and noise in the quantum and NoQ variants).
- Parameter-matched classical baselines.

## Paper
- Fill the Integrated Gradients and Conclusion sections; mention the calibration finding. -> [slice 004](slices/004-paper-writeup.md)
