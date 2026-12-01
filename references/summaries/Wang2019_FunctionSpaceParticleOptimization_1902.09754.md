# Wang et al. 2019: Function space particle optimization for Bayesian neural networks (f-SVGD)

Wang, Ren, Zhu, Zhang (Tsinghua). ICLR 2019 (as printed in the PDF); arXiv:1902.09754 (v2, May 2019, extends the ICLR version with the
Wasserstein gradient-flow results). PDF: `../papers/uq/Wang2019_FunctionSpaceParticleOptimization_1902.09754.pdf`. Code: github.com/thu-ml/fpovi.
Summary written 2026-12-01 from the full text (appendix tables of UCI results, bandit and derivation details skimmed).

## In one sentence
Particle VI (SVGD and related methods) in **weight space** degenerates for over-parameterized nets, because many distant weight modes encode
the same function. Running the particle update on the **function values at a finite set of input points** and backpropagating it into the
weights fixes this: an ensemble whose top-layer error signal gets a repulsive term.

## Setup
- BNN regression and classification; n particles = n networks f(·; θ_i). Weight-space POVI methods (SVGD, w-SGLD, pi-SGLD, GFSF) all have the
  form "smoothed log-posterior gradient + repulsive force" (Table 1).
- Failure mode: as the network grows, weight-space particles sit in different but functionally equivalent modes, and predictions
  collapse to one function (no better than the MAP). For RBF-SVGD this is also linked to the curse of dimensionality (Zhuo et al. 2018).

## Method
- Treat f(x) on a finite set of inputs x (B points) as the particle. Exact update: f^i(x) ← f^i(x) − ε v[f^i(x)], with v from any POVI rule.
- Parametric version (eq. 4): **θ_i ← θ_i − ε (∂f(x; θ_i)/∂θ_i)ᵀ v[f^i(x)]**: one gradient step that moves the network's outputs toward the
  updated function values. With f-SVGD + RBF the repulsive part is ∝ Σ_{j≠i} (f^i − f^j) k(f^i, f^j). This is
  "**backprop with a modified top-layer error signal**", i.e. a deep ensemble plus a function-space repulsive force.
- **Choice of measurement points x (Sec. 3.1.2, Alg. 1):** each step draws x ~ μ, where a sample from μ is **B′ < B points from the
  training mini-batch** (these also give the likelihood term) **plus B − B′ i.i.d. points from a continuous distribution ν over input space**.
  ν = **KDE of the training inputs** if the test data are distributed like the training data. Otherwise ν should encode the test distribution,
  e.g. a **KDE of unlabeled test-domain inputs** (unsupervised domain adaptation). The paper does not state the B′, B − B′ or ν used in the
  experiments. The appendix gives only the likelihood batch sizes and the prior batch.
- Theory: in the limit of many particles this is a Wasserstein gradient flow in weight space minimizing E_μ KL(q(f(x)) || p(f(x)|X,Y)),
  which gives **marginal consistency** on the measurement distribution, not the full function-space posterior. The parametric step acts like
  an NTK-type kernel and keeps f smooth between measurement points (a heuristic argument).
- Function-space prior: implicit. It is approximated by a **GP fitted to prior network samples** (moments of k draws). The prior gradient uses a
  separate small batch (UCI: 40 prior draws, batch of 4 points). The kernel is RBF with median-heuristic bandwidth.

## Results
- Synthetic 1D (12 points in [0, 0.6], 8 in [0.8, 1], 2×50 ReLU, 50 particles): f-SVGD gives epistemic bands **roughly like HMC**.
  Weight-space SVGD **severely underestimates** them and collapses to a single function as width grows from 5 to 100 units (App. B.1).
- UCI (1×50 ReLU, 20 particles, 20 splits): function-space versions beat weight-space ones for all POVI rules, e.g. RMSE Concrete 4.31 vs 5.32,
  Protein 3.98 vs 4.61, Yacht 0.59 vs 0.86 (f-SVGD vs SVGD). Test NLL Boston 2.47 vs 2.50, Yacht 1.01 vs 1.23, Concrete 2.96 vs 3.08.
- MNIST (2×400): test error 1.21 % vs 1.29 % KIVI, 1.36 % / 1.82 % Bayes-by-backprop.
- Adversarial robustness: better than SVGD and MC dropout on MNIST (I-FGSM). On CIFAR-10 (ResNet-32, 8 particles) better than a single model
  and an 8-member ensemble under FGSM. On clean data it is slightly worse than the ensemble (acc 0.934 vs 0.937, NLL 0.218 vs 0.203).
- Contextual bandits (Thompson sampling), cumulative regret: wheel **7.54 ± 0.41** vs 42.16 (bootstrap), 55.77 (BBB), 60.80 (GP).
  Mushroom 4.39 vs 2.71 for bootstrap (bootstrap better here).
- App. C: weight-space SVGD with a "function-value kernel" (an RBF kernel on f(x) used to compare weights) is not positive definite.
  It does not improve NLL and **drastically overestimates** epistemic uncertainty on the synthetic data. An activation kernel also collapses.
- App. D (toy GP with exact posterior, 1000 particles): the parametric and mini-batch approximations add negligible KL error.

## Limitations
- Only marginal consistency on the chosen μ; the result depends on that choice. The GP prior approximation needs small prior batches.
- Classification needs normalized logits and subsampling of classes per input (App. B.3).

## Relevance for us
- The original function-space repulsive ensemble; D'Angelo & Fortuin 2021 and Bahl et al. 2025 build on it. Our "μ-space" repulsion is
  their f(x) repulsion. Our version evaluates it **only on the training mini-batch**, i.e. B′ = B, with no ν part and no function-space prior.
- **Their recipe is exactly our open idea:** add measurement points drawn from ν, either a KDE of training inputs or unlabeled
  target-domain inputs (for us: the held-out-region spectra, later the WASP-39b spectrum). The theory says the ensemble matches the
  posterior marginals **only where μ puts mass**. This fits our finding that repulsion at training points does nothing for the
  held-out regions.
- (Our interpretation) Without a prior term, repulsion at unlabeled points has nothing to stop it except the smoothness of the network. Their
  GP-prior approximation (moments of prior network samples at x) is a cheap way to add that term, and it would also set a natural scale
  in place of the median-heuristic bandwidth.
