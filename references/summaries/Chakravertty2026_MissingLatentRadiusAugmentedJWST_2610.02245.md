# Chakravertty & Raj 2026: A missing latent, not a missing simulator (MIRAGE)

Chakravertty, Raj. arXiv:2610.02245.
PDF: `../papers/sbi/Chakravertty2026_MissingLatentRadiusAugmentedJWST_2610.02245.pdf`. Summary written 2026-12-03 (abstract and Sec. 1–3 skimmed).

## In one sentence
An amortized flow posterior collapsed on real WASP-39b (importance-sampling ESS = 1, χ²/N = 301); nested sampling rules out the usual
forward-model suspects, and the fix is to infer the **planet radius** as an extra latent (radius-augmented flow matching, calibrated against
nested sampling with importance sampling and an OT map): χ²/N 301 → 0.06.

## Details
- Three real JWST targets (hot Saturn ↔ cold sub-Neptune; NIRSpec PRISM ↔ NIRISS SOSS; one spectrum self-reduced from MAST, WASP-96b).

## Relevance for us
- Supports the plan's choice to make **R_p an output** (Sec. 4): a latent the simulator encodes but the inference omits can look like misspecification.
- Closest exoplanet work to the plan's appendix (listed as "taken or crowded" in the ideas note).
