# Heraty 2026: Amortized opacity marginalization for brown-dwarf retrievals

Heraty (single author, sculptorai.org). arXiv:2609.01665 (v4, 14 Dec 2026; preprint, no journal given; states that an AI assistant helped with text and figures).
PDF: `../papers/sbi/Heraty2026_OpacityMarginalizationBrownDwarfNPE_2609.01665.pdf`. Code: github.com/kaileh57/opacity-marginalization.
Summary written 2026-12-24 from the main text (appendices not read).

## In one sentence
**Closest paper to idea 1:** single flows and three-seed flow ensembles for an atmospheric retrieval, with coverage measured **under distribution shift** (wrong opacities,
bad-pixel masks, wrong line broadening); ensembles help but do not repair the shift, training on the perturbation does.

## Setup
- Simulated JWST / NIRSpec G395H **emission** spectra of brown dwarfs (ExoJAX), R ≈ 2,700, 15 parameters, uniform priors. 384,000 training spectra.
- CNN embedding + neural spline flow; ensemble = pooled draws of 3 seeds.
- "Marginalized" networks: each training spectrum gets opacities multiplied by a smooth random field and a random line list. Control: fixed opacities.

## Results (coverage of nominal 90 % C/O intervals)
| test spectra | control, single | control, 3 seeds | marginalized, single | marginalized, 3 seeds |
|---|---|---|---|---|
| perturbed opacities | **0.433** | **0.614** | 0.824 | 0.894 |
| unperturbed (in distribution) | 0.619 | 0.932 | 0.900 | 0.932 |

- **More training spectra make the control worse** on shifted data (0.57 → 0.47).
- Recalibrating the control on shifted validation data: only 0.705 (single), 0.830 (ensemble).
- Opacity errors 2.14 × larger than trained: marginalized ensemble falls to 0.75. Line broadening never seen: C/O holds (0.901), a temperature knot falls 0.885 → 0.613.
- Real bad-pixel masks: 0.894 → 0.683; back to 0.928 when masks are part of the training.
- 14 real dwarfs; one benchmark object agrees with the literature, with a wide interval.

## Limitations
Marginal coverage only; SBC still rejects uniformity; only 3 seeds; no check against a sampler; opacity field is ad hoc.

## Relevance for us
- **Takes part of idea 1:** "flows and flow ensembles are overconfident off the training data" is shown for a neighboring problem (emission, brown dwarfs, *simulator* shift).
- **Still open:** held-out regions of *parameter* space, transmission spectra, error growth vs. error-bar growth, flow vs. Gaussian head, repulsion, WASP-39b.
- For the any-binning network: missing pixels must be in the training; and even at 384,000 spectra a single flow was overconfident in distribution.
