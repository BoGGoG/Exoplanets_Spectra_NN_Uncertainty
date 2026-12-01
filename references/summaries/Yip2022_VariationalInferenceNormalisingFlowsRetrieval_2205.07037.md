# Yip et al. 2022: To Sample or Not To Sample (variational inference + normalizing flows for retrieval)

Yip, Changeat, Al-Refaie, Waldmann (UCL). arXiv:2205.07037 (v2, Nov 2023). PDF: `../papers/sbi/Yip2022_VariationalInferenceNormalisingFlowsRetrieval_2205.07037.pdf`.
Summary written 2026-12-01 from the full text.

## In one sentence
A retrieval for **one observed spectrum** by variational inference: a normalizing flow is optimized (ELBO) with a differentiable TauREx3 clone (Diff-τ,
TensorFlow) in the likelihood; no training set, not amortized.

## Strictly speaking, not SBI
The likelihood is explicit (Gaussian with the observed error bars, forward model inside the loss). It is "ML for Bayesian retrieval" but not
simulation-based inference. It is a per-spectrum alternative to nested sampling, not an amortized network like ours.

## Method
- Flow: 10 inverse autoregressive flow (IAF) units, each a 2-layer MLP with 64 units, batch norm; uniform seed distribution.
- Loss: ELBO = E_q[log N(x | Diff-τ(z), σ)] − KL(q || prior), KL by Monte Carlo (10 000 samples). Annealing: the likelihood term is divided by
  β = max(1, β0 · τ / epoch), starting large, so the flow first explores and then converges to the true ELBO. Cyclic lr; early stopping; 2000–5000 epochs.
- Gradient through the forward model: they had to replace the non-differentiable grey cloud by Mie scattering.

## Results
- Case I: real HST/WFC3 spectrum of HD 209458b; Case II: simulated Ariel Tier-2 spectrum (T, Rp, H2O, CH4, CO2, NH3, CO); Case III: WASP-43b-like
  spectrum with N-point T–P profile (6–12 free parameters).
- Posteriors agree with nested sampling within 1σ, including correlations; VI is worse on sharp "cliff" edges and sometimes captures only part of a mode.
- Forward-model calls: 8781 vs 105 622 (WFC3) and 9570 vs 65 414 (Ariel), i.e. 6–12× fewer; wall time depends on how fast the forward model is
  (Diff-τ is slower than TauREx3, so in Case II VI took longer).
- ELBO ≤ log evidence by construction, close to the NS evidence in practice → model comparison (Bayes factor) possible (their Table 3).

## Limitations they state
Not generalizable (retrain per spectrum); non-convex, local minima; tends to **under-dispersed (too narrow) posteriors** because the likelihood term
dominates the KL term; flow expressiveness; hyperparameters (annealing) need tuning.

## Their view on grid-trained (amortized) networks
Lack of generalization (new species / range / resolution → retrain), not Bayesian (maximum likelihood point estimates), little interpretability.
They note that noise augmentation in ML retrievals has given **over-estimated** error bars compared with nested sampling (Ardévol Martínez et al. 2022).

## Relevance for us
- Background on VI / ELBO for retrieval; a possible reference check for single spectra (e.g. WASP-39b) if we ever have a differentiable forward model.
- Reminder that "fitting for parameters" (our setup) and "fitting for the observation" (likelihood-based) differ when the data are noisy.
