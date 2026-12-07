# Kofler et al. 2025: Flexible gravitational-wave parameter estimation with Transformers (Dingo-T1)

Kofler, Dax, Green, Wildberger, Gupte, Macke, Gair, Buonanno, Schölkopf. Phys. Rev. Lett. 136, 251401 (2026), doi:10.1103/n3ld-b4wv; arXiv:2512.02968.
PDF: `../papers/sbi/Kofler2025_DingoT1_FlexibleGWTransformers_2512.02968.pdf`. Summary written 2026-12-03 (main text read; supplement not read).

## In one sentence
**One** Transformer-based NPE model (Dingo-T1) handles many data-analysis settings at inference time (which detectors, minimum/maximum frequency,
cut-out frequency ranges) by tokenizing the data and **randomly dropping tokens during training**.

## Method
- Frequency-domain strain + PSD (multibanded) split into segments of 16 bins; a shared tokenizer maps each segment plus **its frequency range
  (f_k, f_k+1) and detector identity** to a token (needed because a Transformer is permutation invariant). Learnable summary token; its output
  (128-d) conditions a normalizing flow. NLL loss over (θ, noise, data, mask).
- Mask distribution p(m) "data-based" (drop detectors, move f_min/f_max, random cuts): **beats masks drawn uniformly at random**.
- At inference only the available tokens are passed; **importance sampling against the exact likelihood** validates and corrects the posterior.
- 2.5 × 10^7 waveforms, 8 A100 GPUs, 9.5 days.

## Results
- P–P plots calibrated per detector configuration; median sample efficiency 26.9 / 6.8 / 3.3 % (1/2/3 detectors). Real O3 events: 4.2 % vs 1.4 %
  for the fixed-setting Dingo baseline; 48 events, 17 data configurations; enables studies of how the configuration changes the posterior.
- Future work: **varying frequency resolution** (tokens conditioned on resolution) "would require substantial modifications".

## Relevance for us
- **The same idea in another field**: one model, many observation layouts, tokens carrying where they are, trained with random layouts,
  checked against the exact likelihood. Differences: their tokens sit on one fixed grid (subsets only); bin widths / merges / foreign grids (our core)
  are their stated future work. Their finding that realistic masks beat uniform random masks is a direct input to our layout-diversity scan.
