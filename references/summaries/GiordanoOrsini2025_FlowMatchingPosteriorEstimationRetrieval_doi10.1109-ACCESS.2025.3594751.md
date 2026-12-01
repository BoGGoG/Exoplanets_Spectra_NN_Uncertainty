# Giordano Orsini et al. 2025: FMPE for simulation-based retrieval on the Ariel Data Challenge 2023 data

Giordano Orsini, Ferone, Inno, Casolaro, Maratea (Parthenope University of Naples). IEEE Access 13 (2025), doi:10.1109/ACCESS.2025.3594751
(published 1 Aug 2025; no arXiv version). PDF: `../papers/sbi/GiordanoOrsini2025_FlowMatchingPosteriorEstimationRetrieval_doi10.1109-ACCESS.2025.3594751.pdf`.
Code: github.com/gomax22 (repository name cut off in the PDF text). Summary written 2026-12-01 from the full text.

## In one sentence
Continuous normalizing flows trained with flow matching (FMPE, as in Gebhard et al. 2024) on the **ADC 2023 data** (41 k spectra), conditioned on
spectrum + per-bin error bars + auxiliary planet data; compared with nested sampling, the ADC CNN baseline (MC dropout), a Gaussian ensemble
("Ex-o-plain") and a neural spline flow (Aubin et al. 2023) using a broad set of calibration metrics.

## Data and training
- ADC 2023 (TauREx3 + ArielRad): **52 bins**, 0.5–7.8 µm, per-bin σ, 8 auxiliary variables, 7 targets (Rp, T, log X of H2O, CO2, CO, CH4, NH3).
  "Real" spectra = ideal + N(0, σ_i²). Targets are the **true input parameters**, not the NS samples. Split: test 676 (spectra with NS samples),
  train 38 709 / val 2 038.
- Variants coded [S][U][A][P]: ideal or real spectra, with/without σ (U), with/without auxiliary data (A), min-max (N) or z-score (Z) targets;
  architectures "A" (autoencoder-like widths 128…1024…128) or "P" (512 × 7); 3.7–8.4 M parameters; dropout 0–0.1.
- Thousands of configurations; Adam, cosine annealing (period 150 epochs), batch 64, up to 450 epochs, best validation loss kept. Time prior exponent
  α of FMPE was the most important hyperparameter; α = 4 (more weight near the data end of the path) was best, as in Gebhard et al.
- Sampling: dopri5 ODE solver, 2048 samples per spectrum; inference ≥ 10× slower than the other networks.

## Evaluation framework (useful list)
ADC score (K-S vs NS + spectral score); MAE / MSE / MedAE / RMSE on parameters and on reconstructed spectra; NLL, pinball loss, quantile calibration
error (QCE), UCE, **ENCE**; reliability diagram; simulation-based calibration (SBC); **TARP** coverage test; their own **marginal / joint coverage ratio
(MCR / JCR)**: fraction of true values inside μ ± zσ per parameter / for all parameters at once (Gaussian approximation of the marginals).

## Results (test set of 676 spectra)
- All FMPE variants beat the others on the ADC score and on calibration metrics; FMPE (IUAZ-P) lowest parameter errors in 3 of 4 metrics; NS has the
  lowest median absolute error. NSF reconstructs spectra best; FMPE spectra reconstructions are poor.
- Calibration: CNN baseline and Ex-o-plain over-confident; NSF biased; NS under- then over-confident; **FMPE under-confident (conservative)** in TARP.
- Coverage at 1σ: FMPE (IUAZ-A) MCR 77.4 % (above the nominal 68 %), JCR 27.8 % (28 % better than NS). Over the full support FMPE covers 99.8 % (marginal),
  98.7 % (joint).
- Ablation: auxiliary data reduce parameter MSE by ~60 % and posterior widths of Rp (−58 %) and T (−30 %), abundances only up to −7 %.

## Caveats (our reading)
- Their best variants mostly use **ideal (noise-free) spectra** as input (the "I" variants); the realistic "R" variants are fewer.
- NS posteriors are run on ideal spectra with the ADC priors and are themselves miscalibrated, so "better than NS" partly measures the reference.
- Only one test set from the same simulator; no out-of-distribution test.

## Relevance for us
- Same data family and targets as ours; a direct comparison point for calibration of a flow-based posterior vs Gaussian / ensemble / MC-dropout models.
- Uses metrics we use (NLL, ENCE, coverage at 1σ / 2σ) and some we do not (QCE, pinball loss, TARP, joint coverage) → candidates for our evaluation.
- Their MC-dropout baseline being miscalibrated matches our slice 005 finding about dropout (though in the other direction: theirs over-confident).
- Auxiliary planet data (gravity, radius, …) helps T a lot; we do not use auxiliary inputs.
