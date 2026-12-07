# Barstow et al. 2020: A comparison of exoplanet spectroscopic retrieval tools

Barstow, Changeat, Garland, Line, Rocchetto, Waldmann. MNRAS 493, 4884 (2020), doi:10.1093/mnras/staa548; arXiv:2002.01063.
PDF: `../papers/retrieval/Barstow2020_ComparisonRetrievalTools_2002.01063.pdf`. Summary written 2026-12-03 (abstract, Sec. 3–4 skimmed).

## In one sentence
Forward models and cross-retrievals between TauREx, NEMESIS and CHIMERA: spectra agree to 20–40 ppm; cross-retrievals mostly agree within 1σ,
but with 30 ppm error bars small forward-model differences give errors of several σ.

## Details
- Simple forward-model tests (single gas, isothermal, 1 ppmv–100 %), then "realistic" planets (hot Jupiter, warm Neptune, super-Earth).
- Cross-retrievals (spectrum from code A retrieved by code B) at 30, 60, 100 ppm error envelopes. 100 ppm: all within 1σ.
  30 ppm, super-Earth: T and gas abundances no longer within 1σ.
- Interpretation: forward-model differences act like systematic noise / missing physics.

## Relevance for us
- Precedent for the simulator-transfer appendix of the plan (train on A, test on B) and a scale for "simulator mismatch" (tens of ppm).
