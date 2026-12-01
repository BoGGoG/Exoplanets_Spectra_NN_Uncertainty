# Deka et al. 2025: NEXOTRANS emission retrievals of WASP-69 b (JWST NIRCam + MIRI)

Deka, Majumdar, Khan, Dewan, Ghosh, Das, Patra. ApJ 996, 116 (2026), doi:10.3847/1538-4357/ae1cc5; arXiv:2510.27223.
PDF: `../papers/sbi/Deka2025_NEXOTRANS_EmissionRetrievalWASP69b_2510.27223.pdf`. Summary written 2026-12-01; read: introduction, retrieval framework,
ML evaluation, conclusions, ML appendix (forward-model details and per-model tables skimmed).

## In one sentence
Extends the NEXOTRANS retrieval code (transmission: Deka et al. 2025) to **emission** spectra and applies it to WASP-69 b (2–12 µm); retrievals with
nested sampling (PyMultiNest) and, for comparison, a **point-estimate ML regressor**. **Not SBI.**

## Method
- Forward model: one-stream and two-stream radiative transfer, free / equilibrium / hybrid / equilibrium-offset chemistry (approximate disequilibrium,
  for photochemical SO2), grey and non-grey clouds, MgSiO3 Mie aerosols, uniform or non-uniform coverage. Species H2O, CO2, CO, SO2, CH4.
- Bayesian: PyMultiNest, 1000 live points, model resolution 15 000. Validated against POSEIDON on MIRI data (agreement within 1σ).
- ML: scikit-learn **stacking regressor** (random forest + gradient boosting + k-nearest neighbours, ridge meta-model), trained on 100 000 simulated spectra
  per chemistry setup. Point estimates only; "uncertainties" come from **perturbing the observed spectrum by ±10 %** and re-predicting
  (16th / 84th percentiles). The authors say this does not give real parameter uncertainties.
- ML evaluation: R² (k-fold), residuals, reduced χ².

## Results (WASP-69 b)
- Best fit: free chemistry + non-uniform aerosols, log VMR H2O = −3.78 (+0.15 / −0.17), CO2 = −5.77 (≈ ±0.1); reduced χ² ≈ 2.37.
  Hybrid equilibrium with non-uniform aerosols second (χ² 2.43) and preferred by AIC / BIC → hints of SO2 (7–8 µm), i.e. photochemistry.
- No CH4; super-solar metallicity (≈ 6–19× solar Bayesian, 8–40× ML); C/O 0.3–0.8 depending on clouds; T–P from ≈ 1400 K deep to ≈ 500 K at the top.
- MIRI-only retrievals overestimate H2O strongly → wide wavelength coverage matters.
- The ML regressor finds similar best models and lower reduced χ² than the Bayesian fits.

## Relevance for us
Low for the method: emission, not transmission; ML without proper uncertainties. Useful only as (1) an example of the "noise-perturbation" error bars
that we should not use, and (2) a recent JWST retrieval with SO2 as a photochemistry marker (cf. SO2 in WASP-39b, IDEAS item (c)).
