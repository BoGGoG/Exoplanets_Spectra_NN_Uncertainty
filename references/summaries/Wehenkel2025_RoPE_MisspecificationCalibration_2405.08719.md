# Wehenkel et al. 2025: Addressing misspecification in SBI through data-driven calibration (RoPE)

Wehenkel, Gamella, Sener, Behrmann, Sapiro, Jacobsen, Cuturi. ICML 2025 (PMLR 267); arXiv:2405.08719.
PDF: `../papers/sbi/Wehenkel2025_RoPE_MisspecificationCalibration_2405.08719.pdf`. Summary written 2026-12-03 (abstract and introduction read).

## In one sentence
Robust posterior estimation (RoPE): an NPE trained on simulations is corrected for simulator–reality mismatch with a **small calibration set of
real observations with measured parameters**, by solving an optimal-transport problem between learned representations of real and simulated data.

## Details
- Transductive: needs a batch of real test observations at inference time. Benchmarks: SBI tasks plus real "Causal Chambers" light- and wind-tunnel
  experiments with ground truth.

## Relevance for us
- Plan appendix (simulator transfer). For real planets the "measured parameters" would come from another retrieval, which breaks the calibration-set assumption.
