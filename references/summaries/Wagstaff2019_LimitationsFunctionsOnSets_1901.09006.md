# Wagstaff et al. 2019: On the limitations of representing functions on sets

Wagstaff, Fuchs, Engelcke, Posner, Osborne (Oxford). ICML 2019 (PMLR 97); arXiv:1901.09006.
PDF: `../papers/ml/Wagstaff2019_LimitationsFunctionsOnSets_1901.09006.pdf`. Summary written 2026-12-03 (abstract and Sec. 3–4 read).

## In one sentence
Sum-decomposition ρ(Σφ(x_i)) (Deep Sets) can represent every continuous permutation-invariant function of sets of up to M real numbers **if and only if
the latent dimension is at least M**; the fixed-small-latent constructions rely on highly discontinuous maps.

## Relevance for us
- Theoretical caveat for our Deep Sets encoder: with a code shorter than the number of bins, it is a compression and its length is a setting to tune.
  In Stage 0a the exact posterior needs only 5 sums, so a short code suffices; in real spectra, test the code length (plan Sec. 5).
