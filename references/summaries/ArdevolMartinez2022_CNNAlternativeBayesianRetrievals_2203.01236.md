# Ardévol Martínez et al. 2022: CNNs as an alternative to Bayesian retrievals for exoplanet transmission spectra

Ardévol Martínez, Min, Kamp, Palmer (Groningen, SRON, Edinburgh). A&A 662, A108 (2022), doi:10.1051/0004-6361/202142976; arXiv:2203.01236.
PDF: `../papers/retrieval/ArdevolMartinez2022_CNNAlternativeBayesianRetrievals_2203.01236.pdf`. Summary written 2026-12-03 (abstract, Sec. 2–3.4, discussion read).

## In one sentence
CNNs that output the **mean and full covariance of a multivariate Gaussian** (trained with the Gaussian NLL) are compared with MultiNest on
1000 simulated spectra per setup (HST/WFC3 and JWST/NIRSpec grids; free and equilibrium chemistry) and on 48 real WFC3 spectra.

## Results
- CNNs: slightly lower R² than MultiNest, comparable bias, **better-calibrated uncertainties**: MultiNest underestimates the uncertainty in ≈ 8 %
  of retrievals (12–41 % with wrong model assumptions, e.g. spots, clouds), the CNNs in < 10 %.
- Real WFC3 spectra: CNN and MultiNest agree within 2σ for ≈ 86 %; for that, the CNNs were **retrained with each observation's noise**.
- Alternatives tried: random forest (lower R²); a CNN with **MC dropout trained with MSE** reaches a similar R² but "is very overconfident and yields
  too narrow posterior distributions".

## Limitations they name (Sec. 3.4, discussion)
- Noise level not an input (all training spectra share one noise distribution); retraining per observation "far from ideal".
- Gaussian output cannot represent upper limits / multimodality.
- **"The fixed wavelength grid": the training examples contain only the transit depth, no wavelength axis**; an observation must match the
  training grid exactly. Future work: "adding flexibility in this regard".

## Relevance for us
- Precedent for our Stage 0 output (full-covariance Gaussian + NLL) and for the problem the plan solves (fixed grid, fixed noise).
- Correction to the plan: the "too narrow despite good point predictions" model is the MC-dropout CNN trained with MSE, not a simulation-based model.
