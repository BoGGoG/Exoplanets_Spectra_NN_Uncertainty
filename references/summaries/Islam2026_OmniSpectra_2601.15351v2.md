# Islam et al. 2026: OmniSpectra

Islam, Xia, Bolton, Fox (UVA, SLAC). arXiv:2601.15351v2 (Oct 2026; AAAI 2027 copyright line).
PDF: `../papers/ml/Islam2026_OmniSpectra_2601.15351v2.pdf`. Summary written 2026-12-03 (abstract, introduction, architecture read).

## In one sentence
A "wavelength-native" masked-autoencoder foundation model for astronomical spectra from heterogeneous surveys (8 surveys): tokens live at continuous
log λ, positions enter by **continuous rotary position embeddings**, and a resolution-gated Fourier decoder reconstructs each instrument's native grid
without resampling.

## Key points
- Argues that pixel-index positional encodings force lossy resampling and tie the representation to one instrument's grid.
- In log λ a redshift is a shift, which cancels in rotary (relative) position embeddings.
- Related work explicitly lists set-based models (Deep Sets, Set Transformer) as handling irregular sampling.
- Goal: general-purpose representation (classification, redshift, properties), not posteriors with error bars; no per-bin σ or bin widths as input.

## Relevance for us
- Closest architectural precedent for "wavelengths as coordinates" (plan Sec. 3); rotary encoding of log λ is an alternative to our absolute
  sin/cos encoding (we keep absolute wavelengths because molecular bands sit at fixed λ, no redshift).
