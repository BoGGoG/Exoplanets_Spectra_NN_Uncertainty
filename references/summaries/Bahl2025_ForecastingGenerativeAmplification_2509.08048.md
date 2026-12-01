# Bahl et al. 2025: Forecasting generative amplification

Bahl, Diefenbacher, Elmer, Plehn, Spinner (Heidelberg, LBNL). arXiv:2509.08048 (v4, Jul 2026), SciPost Physics submission.
PDF: `../papers/uq/Bahl2025_ForecastingGenerativeAmplification_2509.08048.pdf`. Code: github.com/heidelberg-hepml/gan_estimate.
Summary written 2026-12-01 from the full text (same group as our Bahl 2025 / 2026 and Butter 2026 references).

## In one sentence
Two ways to estimate the **amplification factor G = n_equiv / n_train** of a generative network (how many true events its samples are worth)
**without a large hold-out set**: one from the **Bayesian-network / ensemble spread** of integrals over phase-space regions, one from a
Kolmogorov–Smirnov test on a classifier score.

## Not SBI
LHC event generation. Filed under `uq/`. Relevant because the "averaging" estimate uses the ensemble spread as model uncertainty, our σ_stat.

## Methods
- **Averaging amplification:** for a region V, compare the fraction of generated events in V with the truth. Error² = σ_stat²(n_gen) + σ_model²
  with σ_stat² = I(1−I)/n_gen (binomial) and σ_model from the **spread of a BNN or an ensemble** (σ_model² = ensemble variance − binomial part).
  n_equiv is where the binomial error equals σ_model (σ_model ∝ 1/√n_train if the network is expressive enough). Regions can be combined in quadrature.
- **Differential amplification:** KS test between generated and training data on a 1D summary (classifier likelihood ratio, the most powerful
  summary); its known asymptotic ⟨K⟩ = √(π/2) log 2 for identical distributions gives n_equiv. Stricter (no resolution limit), so smaller G.

## Results
- 1D Gaussian with a fitted mean, n_train = 1000, region [0, 0.5]: analytic and numerical G = 70.
- Gaussian ring (autoregressive transformer, Gaussian-mixture conditionals, Bayesian): estimate matches truth in bulk regions (2D G = 2.6, 4D 1.9);
  combined regions 2D G ≈ 7 (true 5.1), 4D 2.8 (true 1.3: **optimistic**); tails G < 1, correctly predicted. Warning: with too few training events
  the uncertainty estimate and thus G can be too optimistic.
- Top pairs (conditional flow matching with transformer, L-GATr, LLoCa; **ensembles of 10, no repulsion**): in 2–2.2 TeV m_tt̄ region, ensemble-based
  G agrees with the truth (tt̄+0j, transformer / L-GATr / LLoCa: G ≈ 0.3 / 0.8 / 1.7, true 0.3 / 0.7 / 1.2); tt̄+4j: transformer 2.3,
  the two Lorentz-equivariant networks ≈ 11–12 (no truth available). Differential test: G ≈ 0.1 over the full
  phase space, ≈ 2–5 in the high-mass region.

## Relevance for us
- They state that the **repulsive kernel can be neglected for large enough training sets** (citing Bahl 2026) and use plain ensembles, as our
  slices 005 / 006 found for our data.
- The ensemble spread works as model uncertainty in their bulk regions and fails (optimistic) where data are sparse, like our hold-out finding
  that σ_stat is too small off the training data.
