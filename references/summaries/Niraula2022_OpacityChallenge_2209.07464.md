# Niraula et al. 2022: The impending opacity challenge in exoplanet atmospheric characterization

Niraula, de Wit, Gordon, Hargreaves, Sousa-Silva, Kochanov. Nature Astronomy 6, 1287 (2022), doi:10.1038/s41550-022-01773-1; arXiv:2209.07464.
PDF: `../papers/retrieval/Niraula2022_OpacityChallenge_2209.07464.pdf`. Summary written 2026-12-03 (abstract and main text read).

## In one sentence
Retrievals with nine different opacity models on synthetic JWST-like spectra mostly give **good fits (reduced χ² ≈ 1) with biased parameters**
(often > 5σ, up to tens of σ): an "accuracy wall" of ≈ 0.5–1.0 dex from opacities alone.

## Details
- Opacity perturbations: line lists (HITRAN vs HITEMP), broadening, far-wing treatment, etc.; warm Jupiter and super-Earth scenarios.
- Biases come with shrinking posteriors in some cases (wrong *and* more confident); priors on the p-T profile reduce the bias by ≤ 20 %.

## Relevance for us
- A simulator mismatch can be invisible in the residuals but shift abundances by ~dex; in the appendix, vary opacities and code separately.
- Same warning as our WASP-39b finding: a good fit / small residual does not mean a correct abundance.
