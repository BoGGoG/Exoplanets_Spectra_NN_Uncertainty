# Delaunoy et al. 2024: Low-budget SBI with Bayesian neural networks

Delaunoy, de la Brassinne Bonardeaux, Mishra-Sharma, Louppe (Liège, MIT / IAIFI). arXiv:2408.15136 (v1, preprint).
PDF: `../papers/sbi/Delaunoy2024_LowBudgetSBIBayesianNN_2408.15136.pdf`. Code: github.com/ADelau/low_budget_sbi_with_bnn.
Summary written 2026-12-24 from the main text (appendices not read).

## In one sentence
NPE / NRE with a **Bayesian neural network** whose weight prior is tuned so that the untrained network returns the parameter prior; the posteriors
stay calibrated or conservative from about ten simulations on.

## Method
- "Computational uncertainty" = many networks fit few simulations equally well (what we call epistemic / σ_stat).
- Ordinary normal priors on the weights are not calibrated even before training. Instead: a Gaussian process in **function space**, centered on p(θ)
  (Proposition 1: its model average is calibrated), mapped to a weight prior by minimizing a KL (entropy gradient with SSGE).
- Mean-field variational inference; optional temperature T = 0.01 (weaker prior).
- Baselines: NPE (neural spline flow), balanced NPE, NPE ensemble.

## Results
- Four benchmarks, 10 to 10^6 simulations: BNN-NPE (T = 1) has positive coverage AUC (conservative) at all budgets, but needs more simulations to become sharp;
  T = 0.01 is sharper and sometimes overconfident.
- Splitting the entropy: **only BNN and ensembles carry epistemic uncertainty**; balanced NPE inflates the aleatoric part instead.
- Cosmology (Quijote, 1,800 training simulations, 24 features): a single NPE is overconfident, BNN-NPE (T = 0.01) conservative and with better log posterior.

## Limitations
Slower gain in precision; T needs trial and error; prediction cost × number of weight samples. Tests in distribution only.

## Relevance for us
- Baseline for idea 1 ("calibration by method"). The function-space prior is an alternative to repulsion: off the data the network should fall back to the
  parameter prior. Whether it does on held-out regions is **not tested** here.
- Cites Cobb 2019 as an earlier Bayesian network used for SBI, "empirical and limited in evaluation".
