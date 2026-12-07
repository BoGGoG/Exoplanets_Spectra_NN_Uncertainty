# Khan et al. 2026: NEXONN, Transformer-based NPE for JWST transmission spectroscopy of WASP-39b

Khan, Majumdar, Patra, Deka, Dewan, Ghosh, Meena (NISER). arXiv:2611.23818 (Nov 2026).
PDF: `../papers/sbi/Khan2026_NEXONN_TransformerNPEWASP39b_2611.23818.pdf`. Summary written 2026-12-03 (abstract, Sec. 2 (architecture, data, noise, training), Sec. 4 read).

## In one sentence
A Transformer-conditioned autoregressive normalizing flow inside the NEXOTRANS retrieval framework, trained on 2 M simulated spectra with
PandExo noise, compared with PyMultiNest on a simulated MIRI/LRS spectrum and on real WASP-39b (MIRI/LRS alone and NIRISS+NIRSpec+MIRI, 0.6–12 µm).

## Architecture (closest to our plan)
- **Each spectral element is a token of three numbers: wavelength λ, transit depth x, 1σ uncertainty σ.** No attention mask on spectral tokens.
- Parameter tokens (128-d) with a causal mask query the spectral tokens by cross-attention; six affine autoregressive flow layers; 4 heads.
- **No bin width in the tokens.**

## Training and evaluation
- **"For each retrieval experiment, we independently generated a training dataset of two million synthetic spectra"**: one model per data set
  (MIRI/LRS 8 parameters; full JWST 15 parameters), spectra binned to the observation's resolution. So the architecture could take any
  layout, but **no model is trained across layouts and none is tested on an unseen one.**
- Simulated MIRI/LRS: mean marginal overlap with PyMultiNest 80 %; coverage slope ≈ 1.01. Full WASP-39b: C/O 0.82 vs 0.80, [M/H] 1.13 vs 1.19;
  noticeable differences in log P_ref, [M/H], P–T parameters.
- They caution that agreement on well-constrained WASP-39b should not be generalized to less informative / more degenerate data.

## Relevance for us
- **Closest exoplanet precedent**: our tokens are theirs plus the bin width, and our question (one network for all layouts, tested on unseen
  layouts against a reference) is the step they do not take. Must be cited and positioned in the plan.
