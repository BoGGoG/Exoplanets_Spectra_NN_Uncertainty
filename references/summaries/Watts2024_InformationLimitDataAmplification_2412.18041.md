# Watts & Crow 2024: An information theoretic limit to data amplification

Watts, Crow (University of Manchester). arXiv:2412.18041 (Dec 2024). PDF: `../papers/uq/Watts2024_InformationLimitDataAmplification_2412.18041.pdf`.
Summary written 2026-12-01 from the full text.

## In one sentence
A generative model trained on N events can produce G·N useful events ("amplification", G > 1) without creating information, but only up to
**2 log(generated) / log(training) ≤ 3, i.e. G ≤ √N**; the price is that the resolution of each variable stays that of the training set.

## Not SBI
Information theory of generative surrogates (GANs etc. for Monte Carlo simulation). Filed under `uq/` (what a network trained on N samples can know).

## Argument
- The Shannon entropy of a histogram of N entries is H = (1/M) log N for any pdf; the bin width is Δ = exp(h)/N^(1/M) (h = differential entropy).
- Good histograms have 2 ≤ M ≤ 3: M = 2 removes excess Poisson noise, M > 3 under-resolves the shape (M = 3 is Scott's N^(-1/3) rule).
- Keeping the bin width (resolution) of the training data and its entropy fixed while increasing the sample size gives
  M_eff = 2 log(G N) / log N ≤ 3 → **G ≤ N^(1/2)**, independent of the number of dimensions.
- Amplified data "remembers" the training size: amplifying amplified data does not help.

## Evidence
- A simple bin-and-resample amplifier on N(0, 1) and LogNormal(0, 1) with N = 2000: KL divergence to a true sample stays small up to M_eff ≈ 3
  and then grows linearly. Heavy-tailed pdfs fail earlier unless first mapped to a normal (Box-Cox); fits show the bin errors are too small by √G.
- Literature check: Butter et al. ("GANplifying event samples") and Bieringer et al. (calorimeter showers: 1k → comparable to 50k Geant4, M_eff ≈ 3.13)
  both plateau around M_eff ≈ 3.

## Relevance for us
Background only. Useful for the intuition "a network trained on N spectra carries about N spectra's worth of information", which is behind the
σ_stat ∝ 1/√N argument of Butter et al. 2026 and our N_train scan.
