# Trinh et al. 2024: Input-gradient space particle inference for neural network ensembles (FoRDE)

Trinh, Heinonen, Acerbi, Kaski (Aalto, Helsinki, Manchester). ICLR 2024 (as printed in the PDF); arXiv:2306.02775 (v3, Mar 2024).
PDF: `../papers/uq/Trinh2024_FoRDE_InputGradientSpaceParticleInference_2306.02775.pdf`. Code: github.com/AaltoPML/FoRDE.
Summary written 2026-12-01 from the full text (appendices D.2–D.4 figures skimmed).

## In one sentence
**First-order Repulsive Deep Ensembles (FoRDE)**: Wasserstein-gradient-descent particle inference as in D'Angelo & Fortuin 2021, but with the
kernel comparing the members' **normalized input gradients** ∇_x f(x)_y on the training batch. This forces functionally different members
without the underfitting that function-space repulsion on training points causes. The gain is mainly robustness under input corruptions.

## Setup
- Image classification: ResNet18 on CIFAR-10/100, PreActResNet18 on TinyImageNet, transfer learning on frozen ViT features.
  Ensembles of **M = 10** (16 in the 1D/2D toys).
- Baselines: deep ensembles (DE), weight-RDE and function-RDE (D'Angelo & Fortuin 2021), feature-RDE (Yashima et al. 2022), LIT, node-BNNs, SWAG.
- Motivation: weight-space repulsion is ineffective (symmetries, dimension). Function-space repulsion on **training inputs leads to underfitting**
  because those points have known labels and leave no room for diverse predictions.

## Method
- WGD update: θ_i ← θ_i + η [ ∇ log π(θ_i) − Σ_j ∇_{θ_i} k(θ_i, θ_j) / Σ_j k(θ_i, θ_j) ] (driving force + KDE repulsion).
- Kernel: k(θ_i, θ_j) = E_{(x,y)}[ κ(s_i(x), s_j(x)) ], with **s = ∇_x f(x; θ)_y / ||∇_x f(x; θ)_y||**, the gradient of the **true-class logit**
  normalized to the unit sphere. The norm is dropped because it shrinks to 0 as the softmax saturates. Mini-batch estimate
  k_B = (1/B) Σ_b κ(...); this sits inside the log, so the gradient is biased, but they saw no convergence problems.
- Base kernel: RBF on the sphere with diagonal lengthscales in the **PCA basis of the training inputs**:
  κ = exp(−(Uᵀs − Uᵀs')ᵀ Λ (Uᵀs − Uᵀs') / (2h)), where the eigenvalues Λ of the data covariance act as inverse squared lengthscales.
  The result is **stronger repulsion along high-variance data directions**, so members rely on them; this is related to the EmpCov prior.
  Variants: identity lengthscales, or tuned Σ_α = αΛ⁻¹ + (1−α)I (best α = 0.4 on CIFAR-100, 0.2 on CIFAR-10).
- Bandwidth: **median heuristic per batch sample**, h_b = median_ij(d_ijb)/(2 ln M).
- Cost: about **3× a DE** (extra forward/backward pass for input gradients plus a double-backward pass). ResNet18/CIFAR-100, M = 10:
  ~101 s vs ~31 s per epoch on an A100.

## Results
- Toys: 1D regression and 2D classification show higher uncertainty away from the data than DE and weight/function RDE. FoRDE is the
  only method with high uncertainty in **all** regions outside the data (GP-like). Figures only.
- CIFAR-100 (Table 1): clean NLL 0.71 (DE 0.70), accuracy 81.4 % (DE 81.8 %). Corrupted CIFAR-100-C accuracy **56.1 %** vs DE 54.3 %
  (+1.3 points over the second best), cNLL 1.90 vs 1.99. Function-RDE is worse than DE everywhere (accuracy 80.1 %, NLL 0.76, cA 51.9 %).
- CIFAR-10 (Table 2): FoRDE-PCA clean NLL 0.125 vs DE 0.117 (worse). CIFAR-10-C accuracy **80.5 % vs 78.1 %** (+2.4), cNLL 0.71 vs 0.78.
  FoRDE-Identity has the best clean NLL (0.113) but is slightly less robust than DE. FoRDE-Tuned is good on both.
- TinyImageNet: cA 32.2 % vs DE 31.8 %, cNLL 3.28 vs 3.38; clean accuracy 71.4 vs 71.6 %.
- Still more robust than baselines that use the EmpCov prior (Table 3). Ensemble size (App. B, WideResNet16×4): FoRDE underperforms DE on
  clean data, but **10 FoRDE members match or beat 30 DE members** under corruption.
- Transfer learning (ViT features): better NLL, ECE and accuracy than baselines in-distribution and under shift. Higher epistemic
  uncertainty on OOD sets. Gradient cosine distance and epistemic uncertainty both rise with corruption severity, more for FoRDE than for DE.

## Limitations
- 3× training cost (proposed fixes: repel only every k epochs or on a batch subset). Lengthscales need choosing, and a trade-off exists
  between clean accuracy and robustness (PCA vs identity). Only classification is studied.

## Relevance for us
- The "alternative repulsion space" on our list. It is designed to avoid our failure mode: function-space repulsion on training points
  trades fit for diversity. Here only the gradient **direction** is repelled, so members can agree on the training values and still
  differ in how they extrapolate. Their function-RDE baseline is worse than DE, which matches our "no gain" from μ/loglik repulsion.
- Easy to port in JAX: the input is 52 bins and the gradient is a 52-vector per target. PCA lengthscales are natural for strongly correlated
  spectral bins.
- (Our interpretation) For a mean+variance regressor the analogue of the "true-class logit" is not unique: ∇_x μ_t per target (6 gradients),
  or ∇_x of the per-sample log-likelihood (ties it to the label, closest to their choice). The norm-dropping argument (saturating softmax)
  does not carry over directly.
- Caveat: their gains are under **input corruption** (covariate shift). Our held-out failure is extrapolation in **parameter space**, where
  spectra are clean but come from unseen regions. Whether input-gradient diversity widens error bars there is untested; their OOD
  epistemic-uncertainty increase is a hopeful sign.
