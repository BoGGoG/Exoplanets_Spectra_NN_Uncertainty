# Liu & Wang 2016: Stein variational gradient descent (SVGD)

Liu, Wang (Dartmouth). arXiv:1608.04471 (v3, Sep 2019), stat.ML. (No venue printed in the PDF.)
PDF: `../papers/uq/LiuWang2016_SVGD_1608.04471.pdf`. Code: github.com/DartML/Stein-Variational-Gradient-Descent.
Summary written 2026-12-01 from the full text (proofs and the appendix on small logistic-regression datasets only skimmed).

## In one sentence
A deterministic **particle method for Bayesian inference**: n particles are moved along the direction in an RKHS that decreases
KL(q || p) fastest. The update has a kernel-smoothed **driving force** (log-posterior gradient) plus a **repulsive force** (kernel gradient).
This is the origin of all "repulsive ensemble" methods.

## Setup
- Target: posterior p(x) ∝ p0(x) Π_k p(D_k | x), known only up to its normalization. Only the score ∇_x log p(x) is needed.
- Approximating family: distributions obtained by pushing a reference q0 through a chain of small maps T(x) = x + ε φ(x).

## Method
- Stein operator A_p φ(x) = φ(x) ∇_x log p(x)ᵀ + ∇_x φ(x); E_{x~p}[A_p φ] = 0 (Stein's identity).
- Theorem 3.1: d/dε KL(q_[T] || p) at ε=0 = −E_{x~q}[trace(A_p φ(x))]. Within the unit ball of the RKHS the steepest-descent direction is
  φ*(·) = E_{x~q}[ k(x,·) ∇_x log p(x) + ∇_x k(x,·) ], and the rate of decrease is the kernelized Stein discrepancy (KSD).
  So the step is functional gradient descent on the KL.
- Algorithm (empirical version): x_i ← x_i + ε φ̂(x_i), with φ̂(x) = (1/n) Σ_j [ k(x_j,x) ∇_{x_j} log p(x_j) + ∇_{x_j} k(x_j,x) ].
  First term: smoothed gradient towards high density. Second term: **repulsion**. For RBF it is Σ_j (2/h)(x − x_j) k(x_j,x).
- Limits: n = 1 → plain gradient ascent to the MAP; bandwidth h → 0 → independent MAP runs (no repulsion), i.e. a plain ensemble.
- Mini-batches: log p(x) ≈ log p0(x) + (N/|Ω|) Σ_{k∈Ω} log p(D_k|x), so the likelihood gradient is **scaled to the full data size N**.
- Kernel: RBF k = exp(−||x−x'||²/h) with **median heuristic h = med²/log n** (med = median pairwise distance between particles,
  recomputed each step). Rationale: Σ_j k(x_i,x_j) ≈ n exp(−med²/h) = 1, so a particle's own gradient balances the influence of the others.
  AdaGrad step sizes. Cost O(n²) for the kernel matrix, small next to the gradient cost for n of a few hundred.

## Results
- 1D Gaussian mixture (1/3 N(−2,1) + 2/3 N(2,1)), particles started at N(−10,1) with almost no overlap: n = 100 particles recover both
  modes after ~500 iterations. MSE of E[x], E[x²], E[cos(ωx+b)] is as good as or better than exact i.i.d. Monte Carlo with the same n.
  The authors attribute this to the repulsion spreading the particles.
- Bayesian logistic regression: on 8 small datasets it matches NUTS and NPV. On Covertype (581 012 points, 54 features, mini-batch 50,
  n = 100) it beats parallel SGLD, PMD, DSVI and sequential SGLD in test accuracy.
- Bayesian NN (1 hidden layer, 50 units; 100 for Protein/Year), **only 20 particles**, vs probabilistic backprop (PBP), 10 UCI datasets:
  better RMSE on 9/10 (e.g. Energy 1.374 vs 1.734, Boston 2.957 vs 2.977; worse on Yacht 0.864 vs 0.778) and better test LL on 9/10.
  Faster (Year: 684 s vs 7777 s).

## Limitations
- No convergence theory for a finite number of particles (left for future work); error rate vs Monte Carlo is open.
- O(n²) kernel matrix; the paper suggests subsampling particles or random features if n is large.
- (From Wang et al. 2019, not this paper:) with an RBF kernel in high-dimensional weight space the particles collapse to the MAP.

## Relevance for us
- The ancestor of our method. D'Angelo & Fortuin 2021 replace SVGD's update with Wasserstein gradient descent: an unsmoothed driving force plus
  KDE repulsion Σ∇k/Σk. Our "KDE repulsion with RBF + median heuristic" is that variant.
- The bandwidth h = med²/log n comes from here. With n = 10 members, log n ≈ 2.3. The heuristic is chosen so that the self term and the
  sum over the others are of the same size, not tuned for function space.
- (Our interpretation) In the Bayesian form the likelihood term is the **sum** over all N training points (N/|Ω| scaling), and the repulsion
  enters with weight 1. If the loss is a per-sample mean, the "Bayesian" relative repulsion weight is 1/N_train. Whether a given β
  corresponds to this depends on how our loss and repulsion are normalized; worth checking against our β scan (1e2–1e5).
- The n = 1 and h → 0 limits are a clean sanity check for our implementation: both should reproduce the plain ensemble.
