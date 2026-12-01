# Benevedes & Thaler 2025: Frequentist uncertainties on neural density ratios with w_i f_i ensembles

Benevedes, Thaler (MIT, IAIFI). arXiv:2506.00113 (v2, Sep 2025), hep-ph, MIT-CTP/5874.
PDF: `../papers/uq/Benevedes2025_WifiEnsemblesFrequentistDensityRatios_2506.00113.pdf`. Code: github.com/benevedes/wifi-ensembles.
Summary written 2026-12-01 from the full text.

## In one sentence
Write the log density ratio as a **weighted sum of M trained networks, log r(x) = Σ w_i f_i(x)**; freeze the networks, fit the weights w_i on a separate
dataset (a convex problem), and get the weights' covariance from asymptotic M-estimator theory → frequentist error bars on r(x) and on any parameter
inferred from it, without bootstrapping the whole training.

## SBI or not?
Partly. Density-ratio estimation is the core of neural ratio estimation (NRE, the method of FASTER), and the paper's application is parameter
estimation. But the contribution is **how to get calibrated uncertainties from an ensemble**, so it is filed under `uq/`.

## Key ideas
- **Mismodeling vs uncertainty:** mismodeling (no parameter value reproduces the truth) cannot be quantified and does not shrink with data;
  uncertainty can. Limited NN expressivity and training stochasticity count as mismodeling. The w_i turn part of this mismodeling into a quantified
  statistical uncertainty, like nuisance parameters in a collider analysis.
- Assumptions: (1) the ansatz is well specified (some w* gives the true log r), (2) the f_i are fixed when fitting w (use separate data;
  in practice they saw no problem reusing the data).
- Fit: symmetrized "maximum likelihood classifier" loss, convex in w, Newton's method; extra constant f_0 = 1 for normalization.
  Covariance by the **sandwich formula** C = V⁻¹ U V⁻¹; σ²(x) = f(x)ᵀ C f(x). Propagation to a parameter θ via the Gong–Samaniego theorem (pseudo-MLE).
- Building the f_i: train each on a **bootstrap resample** or on a **disjoint partition** of the training data (for diversity); baseline
  "naive ensemble" = same networks with equal weights 1/M (as in deep ensembles), no uncertainty.

## Results
- 1D Gaussian toy (N = 25 000 per class): coverage of zσ intervals on log r reaches nominal as M grows (under-coverage at small M = misspecification).
  Mixture-fraction task: w_i f_i nominal coverage; **naive ensemble under-covers at every κ**.
- Quark/gluon jets (energy flow networks, 10 000 jets per class): nominal coverage needs M = 32; **bootstrap beats partition** in this
  higher-dimensional case (partitioning leaves each network too weakly trained). The naive ensemble is **biased** (sign and size vary between trainings)
  and under-covers; fitted weights do not look like 1/M (some negative, magnitudes 1e-2 … 1).
- Large M with fixed N: higher-order bias appears (coverage first improves, then worsens); a leading-order bias correction restores it (App. C).

## Relevance for us
- A frequentist alternative to our view of the ensemble spread as σ_stat. Their finding that an **equal-weight ensemble's spread does not give
  calibrated uncertainties** (bias, under-coverage) is a counterpart to our "plain ensemble too wide; needs a fitted factor per target".
- Fitting combination weights on held-out data (instead of 1/M) is a cheap thing to try on our existing members; it would need a separate fit set.
- Badaracco et al. 2026 (same group) show this ensemble approach is not enough for validating generative models (see that summary).
