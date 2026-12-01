# Seitzer et al. 2022: On the pitfalls of heteroscedastic uncertainty estimation with probabilistic neural networks (β-NLL)

Seitzer, Tavakoli, Antić, Martius (MPI-IS Tübingen, Univ. Tübingen). ICLR 2022 (conference paper); arXiv:2203.09168 (v2).
PDF: `../papers/uq/Seitzer2022_PitfallsHeteroscedasticUncertainty_2203.09168.pdf`. Code: github.com/martius-lab/beta-nll.
Summary written 2026-12-01 from the full text (main text read; appendix skimmed: moment matching (A), B.1–B.4, training settings (C, D), code (D.5)).

## In one sentence
Training mean and variance jointly with the Gaussian NLL can get stuck in **poor mean fits**, because the NLL weights each point's squared error
by 1/σ̂², so badly fit regions get ever less weight; **β-NLL** multiplies each point's NLL by stop-grad(σ̂^{2β}) and fixes this (β = 0.5 recommended).

## Setup / data
- Toy: y = 0.4 sin(2πx) + ξ, σ_ξ = 0.01, 1000 points on [0, 12]; heteroscedastic sine of Detlefsen et al. 2019 (y = x sin x + x ξ1 + ξ2).
- Real: 12 UCI regression data sets (20 random 80/20 splits, lr chosen on validation log-likelihood); dynamics models for RL (ObjectSlide,
  Fetch-PickAndPlace, 840k transitions); VAEs with Gaussian decoders (MNIST, Fashion-MNIST); depth regression on NYUv2 (AdaBins).
- Networks: MLP with two linear heads (μ, σ̂²), softplus + 1e-8 for σ̂², σ̂² clamped at 1000; Adam. Model selection on **validation NLL**.

## Method / analysis
- NLL gradients: ∇_μ = (μ̂ − y)/σ̂², ∇_σ² = (σ̂² − (y − μ̂)²)/(2σ̂⁴). With calibrated σ̂² ≈ residual², the mean gradient becomes ~1/(μ̂ − y):
  **well-fit points dominate ("rich get richer")**, unlike MSE, which focuses on large errors.
- Equivalent view: NLL = MSE under a reweighted data distribution P̃ ∝ P/σ̂². In the toy, the effective sampling probability of the badly fit
  region drops to ~1e-5 (vs 1e-3 uniform). Plus: early in training the feature space is "flat" (low Jacobian variance), giving a locally stable
  under-complex (nearly linear) fit that needs symmetry breaking.
- **β-NLL:** L = E[ stopgrad(σ̂^{2β}) · (½ log σ̂² + (y − μ̂)²/(2σ̂²)) ]. β = 0 → NLL; β = 1 → the mean gradient equals MSE's, σ̂² still learned;
  same optima as NLL. The β-NLL value is not a quality metric: monitor/select with plain NLL (and RMSE).
- They frame Kendall & Gal's "learned loss attenuation" as the same mechanism: good for true noise, bad if it makes the network give up on hard
  but learnable regions. Which one you want is task dependent; β sets it.

## Results
- Toy sine: NLL stalls at RMSE > 0.1 for every optimizer tried (optimum 0.01) after 1e7 updates; MSE reaches the optimum in ~1e5. β = 0.5 and 1 fit
  well over most learning rates and architectures (Fig. 7). On the heteroscedastic sine all β give practically the same calibrated σ inside the data.
- UCI (Table 1, RMSE): e.g. energy 2.25 (NLL) → 1.12 (β = 0.5) vs 0.92 (MSE); naval 0.0021 → 0.0006 (MSE 0.0004); concrete 6.08 → 5.61 (MSE 4.96).
  Log-likelihood on par or better with β > 0; Student-t-type baselines (xVAMP, VBEM) usually get better LL but worse RMSE.
- Dynamics (Table 2, 5 seeds): ObjectSlide RMSE 0.0192 ± 0.006 (NLL) → 0.0064 ± 0.002 (β = 0.5), LL 7.97 ± 3.62 → 9.28 ± 0.75;
  Fetch RMSE 0.00163 → 0.00096, LL 18.72 ± 7.32 → 24.68 ± 0.08. **NLL is much more sensitive to hyperparameters** (Fig. 9).
- NLL residuals on ObjectSlide are bimodal: easy points fit very precisely, a long tail of hard (and physically most important) points ignored.
- VAEs: MNIST RMSE 0.237 → 0.151 (β = 0.5). NYUv2 depth: little difference (RMSE 0.3854 NLL, 0.3789 β = 0.5, 0.3776 MSE).
- Moment matching (MSE for μ, MSE on |residual| for σ) fixes the mean but underestimates σ and is unstable.

## Limitations (stated)
No single best loss; β is a modelling choice. Student-t / prior-on-variance methods give better likelihoods, especially on small data sets.

## Relevance for us
- Directly about our loss (heteroscedastic Gaussian NLL per target). Their diagnosis predicts NLL-trained means can be worse than MSE-trained ones;
  a cheap check for us: RMSE of an MSE-trained CNN vs our NLL members, and **β-NLL with β = 0.5** as an ablation (one-line change).
- My interpretation: hard regions in our problem (low abundances below the "knee", rare high-T planets) are exactly where NLL would let σ̂ grow
  instead of improving μ; whether that is "true" degeneracy or under-fitting is the question their β lets us probe.
- Their Fig. 6-style histogram of log residuals is a quick diagnostic for "ignored" points.
- β-NLL changes the training loss only; model selection should stay on plain NLL on validation (as we do).
- **Name clash:** their β (variance weighting) is not our repulsion strength β; use another symbol (e.g. β_NLL) if we try it.
