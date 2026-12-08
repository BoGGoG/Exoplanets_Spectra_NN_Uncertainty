# Carnall 2017: SpectRes

Carnall. arXiv:1705.05165 (2017), research note (4 pages). PDF: `../papers/retrieval/Carnall2017_SpectRes_1705.05165.pdf`.
Summary written 2026-12-08 (whole note read).

## In one sentence
A Python function that resamples flux densities (and their errors) onto any new wavelength grid, also non-uniform, while preserving the
integrated flux: each new bin gets the overlap-weighted average of the old bins it covers.

## Relevance for us
- Its operator is the top-hat bin average of our binning operator (Stage 0a: f̄_i = average of f over bin i). The plan (Sec. 2) found our own
  top-hat average agrees with SpectRes to 0.6 ppm on WASP-39b.
