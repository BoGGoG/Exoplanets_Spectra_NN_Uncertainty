# Senouf et al. 2025: Inductive domain transfer in misspecified SBI

Senouf, Wehenkel, Vincent-Cuaz, Abbé, Frossard (EPFL, Apple). NeurIPS 2025; arXiv:2508.15593.
PDF: `../papers/sbi/Senouf2025_InductiveDomainTransfer_2508.15593.pdf`. Summary written 2026-12-03 (abstract and introduction read).

## In one sentence
An inductive, amortized version of RoPE: mini-batch OT with a closed-form coupling aligns real and simulated observations of the same parameters,
using **paired calibration data and unpaired samples**; a conditional normalizing flow then approximates the OT-induced posterior, no test batch needed.

## Relevance for us
- Plan appendix (simulator transfer): a candidate when simulator B supplies paired spectra with known parameters.
