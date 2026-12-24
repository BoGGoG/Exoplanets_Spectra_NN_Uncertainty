# Tirapongprasert & Ho 2026: Don't cut corners (training outside the prior)

Tirapongprasert, Ho (Columbia). arXiv:2608.12470 (v1, 12 Aug 2026).
PDF: `../papers/sbi/Tirapongprasert2026_TailedUniformTrainingOutsidePrior_2608.12470.pdf`. Code: github.com/chaipattira/tailed-uniform-sbi.
Summary written 2026-12-24 from the main text (appendix not read).

## In one sentence
NPE gets worse near and beyond the edge of a uniform training box; **adding simulations beyond the edge** repairs much of it, more simulations inside or a larger network do not.

## Method
- Training parameters from a uniform core with decaying tails (Gaussian, linear, exponential, or a wider box as control); importance weights in the loss keep the intended prior.
- Tail width σ = 10 % of the box. Networks: an ensemble of two flows (MAF + MADE). Test: C2ST against the exact posterior, binned by the distance from the center.

## Results
- 2 to 12 parameters, 3,000 simulations: tails better near and beyond the edge up to 8 dimensions, although most simulations then lie outside; no gain at 12 (93 % outside).
- **500 → 10,000 simulations barely changes the error near the edge**; nor do network widths 4 → 32. "Support, not data volume."
- Also shown on four cosmological parameters from the matter power spectrum.

## Limitations
Toy problems with simple posteriors; an ensemble is used everywhere but never compared with a single network; the measure is C2ST, not coverage.

## Relevance for us
- **Idea 1:** the general-SBI version of "posterior networks fail where they were not trained", studied at the edge, not in a held-out interior region, and without asking
  whether the error bars show it.
- Practical: generate training planets a little beyond the prior range we report (nine-gas data).
