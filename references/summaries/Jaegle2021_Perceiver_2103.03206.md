# Jaegle et al. 2021: Perceiver

Jaegle, Gimeno, Brock, Zisserman, Vinyals, Carreira (DeepMind). ICML 2021 (PMLR 139); arXiv:2103.03206.
PDF: `../papers/ml/Jaegle2021_Perceiver_2103.03206.pdf`. Summary written 2026-12-03 (abstract and Sec. 2 read).

## In one sentence
A small latent array (N ≪ M) cross-attends to a very long input array (M elements, e.g. pixels with Fourier-feature position encodings), so
the cost is linear in M; latent self-attention blocks follow.

## Relevance for us
- The option for very long lists of bins (native-resolution spectra with 10^3–10^4 points). Its Fourier-feature position encoding of continuous
  coordinates is the same idea as our positional encoding of log λ.
