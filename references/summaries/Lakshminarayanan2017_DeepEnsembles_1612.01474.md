# Lakshminarayanan et al. 2017: Simple and scalable predictive uncertainty estimation using deep ensembles

Lakshminarayanan, Pritzel, Blundell (DeepMind). NIPS 2017 (31st Conference on Neural Information Processing Systems, Long Beach); arXiv:1612.01474 (v3, Nov 2017).
PDF: `../papers/uq/Lakshminarayanan2017_DeepEnsembles_1612.01474.pdf`.
Summary written 2026-12-01 from the full text (supplementary classification figures only skimmed).

## In one sentence
The **deep ensembles** paper: train M networks that each output a mean and a variance with the Gaussian NLL (a proper scoring rule), from different
random initializations, and combine them as a uniform mixture; this simple non-Bayesian recipe matches or beats MC-dropout and approximate BNNs
on NLL and gives higher uncertainty on out-of-distribution inputs. The baseline our whole setup is built on.

## Setup
- Regression: 1D toy y = x³ + ε, ε ~ N(0, 3²), 20 training points; 10 UCI benchmarks (Boston … Year Prediction MSD) with the protocol of
  Hernández-Lobato & Adams (20 train/test folds; 1 hidden layer of 50 units, 100 for Protein and Year; 40 epochs; M = 5).
- Classification: MNIST (3-layer MLP, 200 units), SVHN (VGG-style CNN), ImageNet (Inception, M up to 10).
  OOD tests: MNIST → NotMNIST, SVHN → CIFAR-10, ImageNet dogs → non-dogs.
- Adam, batch 100, "fixed learning rate of 0.1" (as stated); Torch default initialization.

## Method
- Proper scoring rule as loss. Regression: network outputs μ(x) and σ²(x) (softplus + minimum variance 1e-6), loss
  −log p(y|x) = log σ²(x)/2 + (y − μ(x))² / (2σ²(x)) + const.
- Optional adversarial training (fast gradient sign, ε = 1 % of the input range per dimension): loss on x and on x' = x + ε sign(∇_x ℓ).
- Ensemble: M members on the **full** training set; diversity only from random initialization and data shuffling.
  **Bagging made results worse** (a bootstrap sample has only ≈ 63 % unique points).
- Prediction = uniform mixture, approximated by a Gaussian with
  μ*(x) = (1/M) Σ μ_m(x), σ*²(x) = (1/M) Σ (σ_m²(x) + μ_m²(x)) − μ*²(x), i.e. mean of the members' variances + variance of the members' means.
  Recommended default M = 5.

## Results
- UCI NLL (Table 1, deep ensemble vs MC-dropout vs PBP): better or equal on most sets, e.g. Boston 2.41 vs 2.46 vs 2.57, Energy 1.38 vs 1.99 vs 2.04,
  Naval −5.63 vs −3.80 vs −3.73, Yacht 1.18 vs 1.55 vs 1.63. RMSE sometimes slightly worse (e.g. Boston 3.28 vs 2.97), attributed to optimizing NLL rather than MSE.
- Ablation (App. A.1): one network trained with NLL (ML-1) beats an ensemble of 5 or 10 MSE networks using their spread as σ
  (Boston NLL 2.55 vs 17.28 / 10.61). Adversarial training does not help significantly on these regression sets.
- Calibration (Year MSD, App. A.2): learned variance is close to the diagonal; the spread of 5 MSE networks is far too narrow
  (the 80 % interval contains only 20 % of test points).
- ImageNet: M = 1 → 10 lowers top-1 error 22.2 → 18.7 % and NLL 0.959 → 0.789.
- OOD: predictive entropy on unseen classes grows with M much faster than for MC-dropout, which stays over-confident on some OOD inputs;
  accuracy-vs-confidence curves (MNIST + NotMNIST) show MC-dropout makes confident wrong predictions, ensembles much less.

## Limitations (as stated)
- MLE of μ and σ² may overfit (MAP suggested); a Gaussian may be too restrictive (mixture density or heavy tails suggested).
- Members are independent; explicit decorrelation, optimized ensemble weights (stacking), distillation and implicit ensembles are left as future work.
- Even exact Bayesian model averaging is not guaranteed to be robust under domain shift.

## Relevance for us
- Our model is this recipe: per-target μ and σ², Gaussian NLL, members differing only by initialization and batch order (we train 10 jointly with
  vmap, but they do not interact). Our σ_syst² and σ_stat² are exactly the two terms of their σ*².
- Their calibration claims are for noisy targets; our targets are a deterministic function of noise-free spectra, where the learned σ mostly
  measures model error (my interpretation). That we find the total σ too wide on normal test data (fixed by one factor per target) is not
  something this paper addresses.
- "Explicitly de-correlating the networks' predictions" is listed as future work here; the repulsive ensembles of D'Angelo & Fortuin are one answer.
