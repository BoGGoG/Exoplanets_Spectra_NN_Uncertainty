# Laplante, Hikida et al. 2026: DRO-NPE, conservative NPE by distributionally robust training

Laplante*, Hikida*, Dellaporta, Briol, Bharti (UCL, Turing Institute, Aalto; * equal contribution). NeurIPS 2026; arXiv:2605.28516 (v2).
PDF: `../papers/sbi/Laplante2026_DRO-NPE_ConservativePosteriorEstimation_2605.28516.pdf`. Code: github.com/yugahikida/dro-npe.
Summary written 2026-12-24 from the main text (proofs and appendices not read).

## In one sentence
Train the flow against the worst case in a small neighborhood of the training set; in practice **one extra gradient penalty in the NPE loss**, which widens
posteriors at small simulation budgets.

## Method
- Loss: L_NPE + ε · sqrt( mean_i ‖∇_z log q(θ_i | x_i)‖² ), z = (x, θ): an upper bound on the worst-case loss in a Wasserstein ball of radius ε (second-order terms dropped).
- New KL-based measures of miscoverage and miscalibration, which do not reward returning the prior; both are bounded by the NPE loss.
- ε is chosen on validation data by the KL miscalibration (ten Bayesian-optimization runs plus a final training).
- Assumptions verified for masked autoregressive and coupling flows. Cost ≈ 1.25 × on a GPU, 2 × on a CPU, at fixed ε.

## Results
- Four benchmarks, 1,024 to 16,384 simulations, 5 seeds, against NPE, balanced NPE and coverage-regularized NPE: best log predictive density overall and
  low miscalibration; slightly overconfident once (Lotka–Volterra, 1,024).
- Cosmology (CAMELS, 900 training simulations, 39 features, 2 parameters): plain NPE severely overconfident; DRO-NPE closest to nominal.

## Limitations
Choosing ε costs retraining; the theoretical ε is far too conservative. **No comparison with ensembles** and **no out-of-distribution test**: both are named as future work.

## Relevance for us
- Cheap baseline for idea 1 (a penalty, no architecture change); could also be added to our Gaussian NLL (inference, not tested by them).
- Whether robustness to a small neighborhood helps across a held-out temperature range is open; our gaps are not small shifts.
