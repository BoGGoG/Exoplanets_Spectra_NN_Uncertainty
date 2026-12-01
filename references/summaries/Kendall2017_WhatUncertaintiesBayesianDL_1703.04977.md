# Kendall & Gal 2017: What uncertainties do we need in Bayesian deep learning for computer vision?

Kendall, Gal (Cambridge). NIPS 2017 (31st Conference on Neural Information Processing Systems, Long Beach); arXiv:1703.04977 (v2).
PDF: `../papers/uq/Kendall2017_WhatUncertaintiesBayesianDL_1703.04977.pdf`.
Summary written 2026-12-01 from the full text (no appendix in this version).

## In one sentence
The standard reference for splitting predictive uncertainty into **aleatoric** (input-dependent noise, learned with a heteroscedastic NLL) and
**epistemic** (model uncertainty, here from MC dropout), combining both as variance of the means + mean of the variances, and showing that only
epistemic uncertainty grows away from the training data.

## Setup / data
- Computer vision, per-pixel tasks: semantic segmentation (CamVid: 367 train / 233 test images, 11 classes; NYUv2 40-class: 1449 images) and
  monocular depth regression (Make3D: 400 train / 134 test; NYUv2 Depth).
- DenseNet (Tiramisu) and DeepLab-LargeFOV backbones; RMSProp, lr 1e-3, weight decay 1e-4; dropout p = 0.2 after each conv layer; 50 MC samples.

## Method
- **Epistemic:** BNN approximated by MC dropout (dropout at test time); epistemic part of the variance = spread of the T sampled predictions.
- **Aleatoric (heteroscedastic):** the network outputs ŷ and σ̂² per output; loss (Eq. 7/8)
  L = 1/D Σ_i [ ½ exp(−s_i) ||y_i − ŷ_i||² + ½ s_i ], with **s = log σ̂²** predicted for numerical stability. No uncertainty labels needed.
- **Combined predictive variance (Eq. 9):** Var(y) ≈ (1/T) Σ ŷ_t² − ((1/T) Σ ŷ_t)² + (1/T) Σ σ̂_t².
- **"Learned loss attenuation":** large σ̂ down-weights the residual of hard/noisy points; the log σ̂² term stops σ̂ → ∞. Presented as a feature
  (robustness to noisy labels).
- Classification: Gaussian noise on the logits, MC integration through the softmax.
- In the experiments the regression likelihood is **Laplace (L1 residual)**, not Gaussian, because L1 worked better for depth.

## Results
- Accuracy gains from modelling uncertainty are small: CamVid IoU 67.1 (baseline) → 67.4 (aleatoric) / 67.2 (epistemic) / 67.5 (both);
  NYUv2 40-class IoU 36.5 → 37.3 (both); NYUv2 depth rel 0.117 → 0.110, rms 0.517 → 0.506; Make3D rel 0.167 → 0.149 (rms 3.92 → 4.08 for both).
  The aleatoric part gives more of the gain than the epistemic part.
- Calibration (Fig. 3, regression, Make3D): **aleatoric-only model is clearly over-confident** (calibration MSE 0.031; curve below the diagonal),
  epistemic-only MSE 0.00364. Classification (CamVid): non-Bayesian 0.00501, aleatoric 0.00272, epistemic 0.007, both 0.00214.
- Precision–recall curves: both uncertainties rank pixels by error almost identically; they read this as each type compensating for the missing other.
- **Training-set size and distance from data** (Table 3, regression): Make3D/4 → /2 → full: RMS 5.76 → 4.62 → 3.87, aleatoric variance
  0.506 / 0.521 / 0.485 (flat), epistemic 7.73 / 4.38 / 2.78 (falls). Test on NYUv2 (out of distribution): epistemic 15.0 (Make3D/4) and 4.87 (full),
  aleatoric 0.388 / 0.461 (does not rise). Same pattern for classification.
- Cost: aleatoric adds negligible compute; MC dropout with 50 samples ≈ 50× slower for DenseNet (150 ms per 640 × 480 image without).

## Limitations / conclusions (stated)
Aleatoric matters for large data and real-time use; epistemic for small data and safety (out-of-distribution). Real-time epistemic uncertainty is
left as future work.

## Relevance for us
- Source of our loss (heteroscedastic Gaussian NLL with log-variance output) and of our total-variance formula: Eq. 9 with ensemble members
  instead of dropout samples = σ_stat² + mean σ_syst² (Bahl et al.'s naming; Kendall's "epistemic"/"aleatoric").
- Their Table 3 is the expectation we test: epistemic (our σ_stat) should fall with N_train and **rise off the training data**, aleatoric should not.
  Our hold-out results (error bars 2–7× too small off the training data, shared bias) say the ensemble spread does **not** rise enough there;
  their own OOD test is a whole new data set, a much bigger shift than our T hold-out (my interpretation).
- Caveat (my interpretation): their aleatoric = observation noise. Our spectra are noise-free, so our σ_syst stands for degeneracies between
  parameters (several atmospheres → nearly the same spectrum) plus approximation error, not measurement noise.
- Their over-confident aleatoric-only regression model and our "fewer training spectra → over-confident members" point the same way.
- Their combined model is a σ head plus MC dropout (p = 0.2); in our setting dropout made σ far too wide, so we use deep ensembles for the
  epistemic part instead. They do not report the calibration of the combined regression model (Fig. 3a shows only aleatoric and epistemic).
