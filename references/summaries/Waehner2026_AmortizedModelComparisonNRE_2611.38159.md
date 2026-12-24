# Waehner et al. 2026: Amortized Bayesian model comparison for exoplanet atmospheres

Waehner, Cuesta-Lazaro, Muthukrishna, Glidden, Garraffo (Buenos Aires, CfA, Flatiron, MIT). NeurIPS 2026 workshop ML4PS; arXiv:2611.38159.
PDF: `../papers/sbi/Waehner2026_AmortizedModelComparisonNRE_2611.38159.pdf`. Summary written 2026-12-24 from the main text (appendices not read).

## In one sentence
The Bayes factor for "is water there?" read off a neural posterior or ratio at zero abundance (Savage–Dickey); **ratio estimation beats flows** because it is trained in the tail
where the number is read; a five-network ensemble is calibrated in distribution.

## Setup
- POSEIDON transmission spectra, NIRSpec PRISM range, 207 fixed channels, fixed 50 ppm noise; models with 3 and 21 parameters.
- Compared: flow matching on spectra, evidence networks, Savage–Dickey with NPE and with NRE.

## Results
- 3 parameters (exact reference): RMSE of ln K 2.00 (flow matching), 1.49 (evidence network), 1.08 (NPE), **0.79 (NRE)**. NPE and the evidence network break down at ln K ≈ 5, NRE is calibrated up to 10.
- **NPE overestimates ln K**: the flow extrapolates its tail and puts too little density at the null.
- 21 parameters: ensemble of 5 NRE networks, **512 million** training spectra; RMSE 0.99 against nested sampling (28 spectra), whose own runs differ by 0.61. Good TARP coverage.
  The ensemble beats each member.

## Limitations
One fixed noise level, simulated spectra only, one molecule. Calibration tested in distribution only.

## Relevance for us
- Ensembles of amortized retrieval networks are in use; here for accuracy, not to measure epistemic uncertainty and **not off the data**. Supports the gap of idea 1, narrows its wording.
- Warning for upper limits and detections: tails of a posterior network are extrapolated; this holds for our Gaussian head too (inference).
- Model comparison is taken twice now (with FASTER).
