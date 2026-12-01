# D'Angelo & Fortuin 2021: Repulsive deep ensembles are Bayesian

D'Angelo, Fortuin (ETH Zürich). NeurIPS 2021 (35th Conference on Neural Information Processing Systems); arXiv:2106.11642 (v3, Mar 2023).
PDF: `../papers/uq/DAngelo2021_RepulsiveDeepEnsemblesAreBayesian_2106.11642.pdf`. Code: github.com/ratschlab/repulsive_ensembles.
Summary written 2026-12-01 from the full text (derivations in App. C–E only skimmed).

## In one sentence
Add a kernel **repulsion** between ensemble members to the gradient update; if the repulsion is the gradient of a kernel density estimate of the
members' own distribution, training becomes a discretized **Wasserstein gradient flow of KL(ensemble ‖ posterior)** (WGD), so for many members it
samples the Bayesian posterior instead of collecting MAP solutions. Done in weight space (WGD) or function space (fWGD). The method we implemented.

## Setup
- Deep ensemble = particles following ∇ log p(w|D); diversity relies only on initialization, minibatch noise and local optima; wide networks
  tend to collapse to the same function. Weight-space diversity can be fake (permutations etc. give the same function).
- Experiments: 2D Gaussian and Neal's funnel (sampling); 1D BNN regression with a gap (y = x sin x + ε, 45 + 45 points in [1.5, 2.5] and
  [4.5, 6], 2×50 MLP, 50 particles, HMC as reference); 2D classification (5 Gaussians on a ring, 100 particles); FashionMNIST (3×100 MLP,
  50 particles, OOD = MNIST); CIFAR-10 (ResNet32, 20 particles, OOD = SVHN). Prior N(0, I) (CIFAR N(0, 0.1 I)); Adam; 5 seeds.

## Method
- Weight space: w_i ← w_i + ε [∇ log p(w_i|D) − ∇ log ρ(w_i)], ρ = density of the particles, estimated with
  - **KDE**: ∇ log ρ(w_i) ≈ Σ_j ∇_{w_i} k(w_i, w_j) / Σ_j k(w_i, w_j) (normalized sum of kernel gradients; no free strength β in the
    Bayesian version, the generic "β Σ_j ∇k" form only motivates it). Exact in the limit n → ∞ particles.
  - **SGE** (Li & Turner): replaces the KDE term by Σ_k (K + ηI)⁻¹_ik Σ_j ∇_{x_k} k(x_k, x_j), K = Gram matrix; uses all pairwise interactions.
  - **SSGE** (Shi et al.): spectral (Nyström eigenfunction) estimator with the J leading eigenpairs of K. SGE/SSGE cost O(M³ + M²d).
- Function space (fWGD): same update for f_i, with ∇ log p(f|D) = ∇_f log p(y|x, f) + ∇_f log p(f); the kernel is evaluated on the
  **canonical projection onto a batch B of training inputs**, k(π_B(f_i), π_B(f_j)), and the update is pulled back with member i's own Jacobian:
  φ(w_i) = (∂f_i/∂w_i)ᵀ [∇_{f_i} log p(f_i|D) − Σ_j ∇_{f_i} k(f_i, f_j) / Σ_j k(f_i, f_j)].
  The functional prior gradient of the implicit (weight-space) prior is estimated with **SSGE**; a GP prior could be used instead.
- Contrast with SVGD: SVGD averages the posterior gradients of all particles with the kernel (problematic in high dimension and, in f-SVGD,
  projected with one Jacobian); WGD keeps each member's own gradient, closest to a plain deep ensemble.
- Kernel: RBF with the **median heuristic** bandwidth, recomputed each step (adaptive was better than a fixed tuned value). KDE needs only a
  symmetric density as kernel, SGE/SSGE need a Stein-class kernel. A Laplace (L1) kernel showed no substantial difference.

## Results
- Toys: SGE-WGD, SSGE-WGD and SVGD fit the 2D Gaussian almost perfectly; SGE-WGD and SVGD best on the funnel.
- 1D regression: DE, weight-space SVGD and WGD miss the **in-between uncertainty** in the gap; f-SVGD and fWGD come very close to HMC.
  2D classification: weight-space methods and f-SVGD over-confident away from the data; fWGD confident only near the data.
- FashionMNIST (Table 1): accuracy DE 91.12 %, best sge-WGD 91.31 %; NLL DE 0.129, ssge-fWGD 0.124 (lowest); OOD AUROC(entropy) DE 0.958,
  kde-/ssge-fWGD 0.971; entropy ratio OOD/test 6.26 (DE) vs 7.13 (ssge-fWGD); hyper-deep ensemble best AUROC(model disagreement) 0.981.
- CIFAR-10: accuracy DE 85.55 %, kde-WGD 85.90 %; NLL 0.277 vs 0.275 (sge-WGD); here **DE has the best entropy AUROC (0.843)**, fWGD
  only 0.79; fWGD best AUROC(model disagreement) 0.758 vs 0.736. Differences between methods are small (sub-percent accuracy, ~0.005 NLL).

## Limitations (as stated or visible)
- Guarantee is asymptotic (n → ∞ particles, small steps); no finite-n convergence bounds; the role of the Jacobian projection in fWGD is open.
- Function space needs an estimate of the functional prior gradient (SSGE) or an explicit functional prior.
- Only classification on real data; no regression benchmark beyond the 1D toy.

## Relevance for us
- Our implementation is their kde-fWGD with RBF kernel, median heuristic and measurement points = training minibatch. Differences:
  we use no functional prior term, and our "loglik" space (kernel on per-member log-likelihoods) is not in this paper (it follows Bahl et al.).
- The paper has no tunable β: the KDE term enters with unit weight next to the full-data log posterior. How minibatch likelihoods are scaled
  against it is left implicit; our β = 1e2 … 1e5 scan on a mean NLL is our way to set that ratio (my interpretation).
- Their headline effect (in-between uncertainty in a 1D gap) appears in a tiny, noisy, low-dimensional toy with 50 particles and a prior term;
  in our T-gap hold-out it did not appear. Their real-data gains are small and DE wins some metrics on CIFAR-10, consistent with our null result.
- Their finding that an adaptive (median) bandwidth beats a fixed one is worth keeping in mind for the open idea of repulsion at unlabeled points with a fixed bandwidth.
