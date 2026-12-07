# Asensio Ramos, Díaz Baso, Kochukhov 2021: Approximate Bayesian neural Doppler imaging

Asensio Ramos, Díaz Baso, Kochukhov. A&A 658, A162 (2022), doi:10.1051/0004-6361/202142027; arXiv:2108.09266.
PDF: `../papers/sbi/AsensioRamos2021_NeuralDopplerImagingTransformer_2108.09266.pdf`. Summary written 2026-12-03 (abstract and Sec. 4.3 read).

## In one sentence
Amortized NPE (conditional normalizing flow) for stellar surface temperature maps from high-resolution spectra; the conditioning uses
**Transformer encoders that accept an arbitrary number of wavelength samples and of rotation phases**.

## Details
- Tokens: per wavelength point (a monotonic wavelength-like coordinate, the mean spectrum, the observed profile); phase information enters by FiLM;
  a second Transformer aggregates over phases, then averaging.
- They note that a variable number of wavelength samples is "a minor inconvenience because one can always apply interpolation".

## Relevance for us
- Early astrophysical example of a variable-length Transformer encoder for NPE; no bin widths, no held-out layouts.
