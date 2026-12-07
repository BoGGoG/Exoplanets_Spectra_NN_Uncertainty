# Davey et al. 2024: The effect of spectroscopic binning on atmospheric retrievals

Davey, Yip, Al-Refaie, Waldmann (UCL). MNRAS 536, 2618–2644 (2025, online Dec 2024), doi:10.1093/mnras/stae2731; arXiv:2407.09296.
PDF: `../papers/retrieval/Davey2024_SpectroscopicBinningRetrievals_2407.09296.pdf`. Summary written 2026-12-03 (abstract, Sec. 1–3, conclusions read).

## In one sentence
TauREx 3 + MultiNest retrievals on simulated WASP-39b NIRSpec PRISM spectra over a grid of resolving power R and error bar σ show that marginal
error bars stop shrinking above R ≈ 100, while the correlations between parameters keep changing up to R ≈ 500–1000.

## Setup
- Simulated WASP-39b-like transmission spectra (TauREx 3), three cases: cloud-free, low opaque cloud (1000 Pa), high opaque cloud (10 Pa).
- Grid: constant R from 10 to 100 (step 10) and 100 to 1000 (step 100), equal σ in every bin (several σ levels, e.g. 50–200 ppm).
  Second scheme: start from the ERS PRISM grid (FIREFLy reduction, Rustamkulov 2023) and keep every N-th point (N = 2–8), propagating the published errors.
- Retrieval: MultiNest (PyMultiNest), 500 live points. "Binning paths" assume equal photon counts per bin before binning.

## Results
- **Width:** 1σ width of marginals falls roughly logarithmically with R and barely changes above R = 100; at high R it becomes insensitive to σ.
- **Bias:** well retrieved above R ≈ 200 even for the high cloud; high clouds need much higher R (features muted). CO2/SO2 blend at R = 10.
- **Correlations (Sec. 3.3):** Pearson correlation of posterior samples per parameter pair vs R. High cloud: corr(CO, CO2), corr(CO, H2O) grow
  from ≈ 0 at low R to ≈ +0.5 at R = 1000. Low cloud: cloud-top pressure degenerate with T, Rp, H2O at low R, disentangled at high R.
  All correlations stable only above R ≈ 500: "we require a much higher resolution to reveal degeneracies than to fit the correct values".

## Relevance for us
- Direct evidence for the plan's point that binning changes **joint** posteriors while marginal widths look settled: compare joint contours,
  not only marginal errors (Q1). Their R-σ grid is a natural Stage 2 test: does our network reproduce how correlations change with R?
- Their binning assumes equal σ per bin / photon-count paths: the same kind of noise model per bin that our tokens carry.
