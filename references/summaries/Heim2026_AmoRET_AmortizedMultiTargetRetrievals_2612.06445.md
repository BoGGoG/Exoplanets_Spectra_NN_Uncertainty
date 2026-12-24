# Heim et al. 2026: AmoRET, amortized multi-target retrievals of hot Jupiters

Heim, Karchev, Lueber, Taylor, Fisher, Trotta, Heng (LMU, Barcelona, SISSA, Oxford). arXiv:2612.06445 (3 Dec 2026; MNRAS format, not yet accepted).
PDF: `../papers/sbi/Heim2026_AmoRET_AmortizedMultiTargetRetrievals_2612.06445.pdf`. Summary written 2026-12-24 from the main text (appendix not read).

## In one sentence
Successor of FASTER: **one** neural-ratio network for **six real hot Jupiters** (BOWIE-ALIGN, NIRSpec G395H) without retraining, in agreement with nested sampling;
the wavelength grid is fixed, and the authors name this as a limitation.

## Setup
- BeAR forward model; isothermal, 7 gases, detector offset, extra scatter ς; cloud-free as main model. R_p marginalized; log g, R_star and noise scale Ω are inputs.
- Noise: one spline shape for the instrument × Ω (0.5–3), plus ς² (0.1–200 ppm); redrawn every epoch.
- Spectrum scaled to [0, 1] per spectrum, minimum and maximum given as inputs; residuals of a smoothing filter as a further input.
- Shared MLP (3 × 512) + one ratio estimator per parameter pair. 90,000 training spectra; 15 min simulation + 30 min training on a V100; 50 ms per planet.

## Results
- Medians vs. truth on 1,000 validation spectra: R² 0.20 (CO) to 0.81 (detector offset), T 0.69. They say this does **not** test calibration; no coverage result in the main text.
- Six real planets: 1D and 2D marginals agree with MultiNest (same noise model in both).
- With abundances up to 10 % the network was less precise than nested sampling; they cut the prior at 1 %.
- One planet lacks one bin: the value had to be **invented** (neighbor + noise), in both methods.

## Limitations they name
Only marginals; misspecification unchecked; **fixed wavelength binning, retraining for other formats**. "The next iteration" could use Transformers for variable-length inputs
(they cite RoMAE, arXiv:2505.20535, by a partly overlapping group).

## Relevance for us
- **Any-binning network:** strongest support for the need (quote the missing bin) and the clearest sign of competition: this group announces the same step.
- Idea 1: the "largest fully amortized" analysis of real spectra has one network, no ensemble, no coverage and no off-data test.
- "Same network for several real planets" is now taken.
