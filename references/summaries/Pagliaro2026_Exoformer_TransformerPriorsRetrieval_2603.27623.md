# Pagliaro et al. 2026: Exoformer, Transformer priors for Bayesian atmospheric retrievals

Pagliaro, Zingales, Piotto, Giovannini, Mantovan (Padova). A&A 709, A17 (2026), doi:10.1051/0004-6361/202558264; arXiv:2603.27623.
PDF: `../papers/retrieval/Pagliaro2026_Exoformer_TransformerPriorsRetrieval_2603.27623.pdf`. Summary written 2026-12-03 (abstract, architecture, discussion skimmed).

## In one sentence
A Transformer predicts informative priors for TauREx nested-sampling retrievals of hot Jupiters, speeding them up 3–8× (WASP-39b, WASP-17b JWST)
while keeping the retrieved parameters.

## Input
- **Fixed custom grid of 515 points (0.3–50 µm)**, each point embedded by an MLP; real spectra are **interpolated onto this grid**. The discussion
  names the grid (designed for HST/Spitzer resolution) as a critical limitation, with information lost in the interpolation.

## Relevance for us
- Another fixed-grid neural retrieval, using a Transformer but not its ability to take variable-length input; a further example for plan Sec. 3.
