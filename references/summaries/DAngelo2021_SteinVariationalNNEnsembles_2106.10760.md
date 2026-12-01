# D'Angelo et al. 2021: On Stein variational neural network ensembles

D'Angelo, Fortuin (ETH Zürich), Wenzel (HU Berlin). Preprint ("under review" in the PDF); arXiv:2106.10760 (v2, Jun 2021).
PDF: `../papers/uq/DAngelo2021_SteinVariationalNNEnsembles_2106.10760.pdf`.
Summary written 2026-12-01 from the full text (corruption and calibration-curve figures in App. B only skimmed).

## In one sentence
A unified **SVGD framework for NN ensembles** with kernels in weight space, function space or both (deep ensembles and SGLD are special cases),
with deterministic or stochastic (Langevin-like) updates; function-space and hybrid kernels give more diverse ensembles and better OOD detection
than deep ensembles on toys and FashionMNIST, while on CIFAR-10 the deterministic deep ensemble stays best in accuracy and NLL.
Companion paper to D'Angelo & Fortuin 2021 (repulsive ensembles = WGD), which drops the kernel-averaged driving force.

## Setup
- 1D regression with a gap (y = x sin x + ε, same toy as the WGD paper, 50 particles) and 2D classification (5 Gaussians on a ring, 100
  particles), HMC as reference; FashionMNIST (3×100 MLP, 50 particles, OOD = MNIST); CIFAR-10 (ResNet32, 20 particles, OOD = SVHN,
  no augmentation or batch norm). Prior N(0, I) (CIFAR N(0, 0.1 I)), Adam, 5 seeds.

## Method
- SVGD: φ(w_i) = (1/n) Σ_j [ k(w_j, w_i) ∇ log p(w_j|D) / T + ∇_{w_j} k(w_j, w_i) ] (driving force + repulsive force; T = temperature).
  Stochastic SVGD adds Σ_j sqrt(2 K_ij / ε) η_j, K_ij = k(w_i, w_j) I / n, η ~ N(0, I); a switch β ∈ {0, 1} selects deterministic/stochastic.
  Deterministic SVGD converges only for n → ∞; the stochastic one has the posterior as stationary distribution for finite n (if K is positive definite).
- **Functional kernel**: RBF on outputs at a batch of B data points, k(f_i, f_j) ≈ exp(−‖f_i(X) − f_j(X)‖² / B) (bandwidth by median
  heuristic); evaluated on logits (-l) or softmax (-s). Composed with the network map it is a valid but only positive-semidefinite weight kernel.
- Variants: **DE** = indicator kernel n·1(w_i = w_j) (no repulsion; β = 1 gives SGLD); **w-SVGD** (weight kernel);
  **fw-SVGD** (new): functional kernel, each member's posterior gradient pulled back with its own Jacobian J_jᵀ;
  **f-SVGD** (Wang et al. 2019): all functional gradients pulled back with J_iᵀ only (a global linearization), needs a functional prior gradient (SSGE);
  **h-SVGD** (new): weight kernel for averaging the driving force, functional kernel for the repulsion (no convergence guarantee).
- Repulsion annealed at the start (hyperbolic, linear or cyclical schedule, first 1000–2000 steps).

## Results
- Toys: DE and w-SVGD miss the in-between uncertainty (regression) and are over-confident away from the data (classification); f-, fw-, h-SVGD
  are close to HMC. Stochastic updates capture uncertainty better than deterministic ones.
- FashionMNIST, deterministic (Table 1): h-SVGD-l best accuracy 89.08 % (DE 88.86 %), NLL 0.173 (DE 0.179), AUROC(model disagreement) 0.985
  vs 0.977; f-SVGD best entropy AUROC 0.974 but worst accuracy 87.78 % and ECE 0.067. Stochastic: fw-SVGD-s best OOD detection (AUROC(MD) 0.984).
- CIFAR-10, deterministic (Table 2): **DE best accuracy 85.43 % and NLL 0.296**; h-SVGD-s best entropy AUROC 0.861 (DE 0.854);
  f-SVGD clearly worst (81.95 %, AUROC 0.782, ECE 0.208), attributed to the bad global Jacobian linearization in large networks.
  Stochastic: h-SVGD-l 86.86 % (+1.2 % over pSGLD), h-SVGD-s best NLL 0.269 and AUROC 0.890, but pSGLD best ECE (0.065 vs ≥ 0.20 for the SVGD variants).
- Blur corruption: DE tends to flag corrupted data as OOD and loses accuracy faster; functional methods are more robust in accuracy.

## Limitations (as stated)
- Functional kernel is only positive-semidefinite, so weight-space convergence is not guaranteed; h-SVGD has no guarantee at all.
- Kernel-weighted averaging of gradients is problematic in high dimension; f-SVGD degrades for large networks.
- Stochastic SVGD at a finite time need not give the best finite particle set.

## Relevance for us
- Places our repulsive ensembles in context: kde-fWGD (what we use) is the "own gradient + functional repulsion" corner; SVGD variants also
  share gradients between members, which the WGD paper argues against.
- Gains over deep ensembles are again small and dataset-dependent (DE wins accuracy/NLL on CIFAR-10), in line with our finding that no β
  improves the validation NLL.
- Two knobs we have not tried: annealing the repulsion at the start of training, and stochastic (noise-injected) updates, which here helped
  more than the choice of kernel. The kernel-on-logits vs -softmax choice mirrors our μ vs log-likelihood repulsion spaces (my analogy).
