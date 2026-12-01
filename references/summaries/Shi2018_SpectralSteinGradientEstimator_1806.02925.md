# Shi et al. 2018: A spectral approach to gradient estimation for implicit distributions (SSGE)

Shi, Sun, Zhu (Tsinghua; Toronto). ICML 2018 (PMLR 80, as printed in the PDF); arXiv:1806.02925 (v1, Jun 2018).
PDF: `../papers/uq/Shi2018_SpectralSteinGradientEstimator_1806.02925.pdf`. Code: github.com/thjashin/spectral-stein-grad.
Summary written 2026-12-01 from the full text (appendix proofs skimmed; MNIST appendix read).

## In one sentence
The **Spectral Stein Gradient Estimator (SSGE)** estimates the score ∇_x log q(x) of a distribution known only through M samples.
It expands the score in the eigenfunctions of a kernel operator, gets the coefficients from Stein's identity, and approximates the
eigenfunctions with the Nyström method. The result is an estimate of the score function at any point, not only at the samples.

## Setup
- Implicit distribution q(x) on R^d: samples x_1..x_M, no density. Wanted: g(x) = ∇_x log q(x), e.g. for the entropy gradient in VI
  or for HMC without gradients.
- Baseline: the Stein gradient estimator of Li & Turner 2018 (ridge regression that inverts Stein's identity, kernel trick):
  Ĝ = −M (K + ηI)⁻¹ Hᵀ∇h. It gives estimates only at the samples. For a new point it must be refit with that point added ("Stein+").

## Method
- Nyström: eigenfunctions ψ_j of k under q, orthonormal in L2(q). Solve K u_j = λ_j u_j for the Gram matrix K;
  ψ̂_j(x) = (√M/λ_j) Σ_m u_jm k(x, x_m), μ_j ≈ λ_j / M.
- Expand g_i(x) = Σ_j β_ij ψ_j(x). Stein's identity E_q[ψ_j g + ∇ψ_j] = 0 plus orthonormality gives **β_ij = −E_q[∂_{x_i} ψ_j(x)]**.
- Estimator: ĝ_i(x) = Σ_{j=1..J} β̂_ij ψ̂_j(x), with β̂_ij = −(1/M) Σ_m ∂_{x_i} ψ̂_j(x_m). The derivative of the Nyström ψ̂ is a
  consistent estimate of ∇ψ (eq. 15).
- Cost: O(M³ + M²d) to build (Gram matrix + eigendecomposition), O(M(d+J)) per evaluation; the same order as the Stein estimator.
- Error bound (Theorem 2): estimation error from Nyström (grows with J, shrinks with M) + truncation bias ||g_i||²_H O(μ_J).
  So J sets a bias–variance trade-off. Smoother scores (small RKHS norm) are easier.
- Hyperparameters: RBF bandwidth = **median of pairwise distances**. J chosen through an eigenvalue-mass threshold
  r̄ = Σ_{j≤J} λ_j / Σ λ_j; **r̄ in [0.95, 0.99] usually works**.
- Entropy gradient for reparameterized x = f(ε; φ): ∇_φ H(q) = −E_ε[∇_x log q(f(ε;φ)) ∇_φ f(ε;φ)], with ∇_x log q from SSGE.
- Interpretation: SSGE is a linear estimator on kernel-PCA features and adapts to the geometry (manifold) of the samples.

## Results
- 1D standard normal, M = 100 samples, J = 6: Stein, Stein+ (best η = 0.1) and SSGE all fit well where samples are dense ([−2, 2]).
  **SSGE is clearly better in the tails** where samples are sparse (shown only in a figure).
- Gradient-free HMC for GP-classification hyperparameters (UCI Glass), estimators fitted on M = 200 posterior samples, 10 repeats:
  SSGE (r̄ = 0.95) gets higher acceptance rates than Stein+ (η = 0.001) and than kernel HMC (KMC). Shown as a figure only, no numbers in the text.
- BNN 1D regression (20 points, y = x³ + noise, 1×20 hidden units), implicit posterior, J = 100: large uncertainty outside the data, similar
  to HMC. Variance in the middle of the data is underestimated. With a factorized posterior it reproduces Bayes-by-backprop.
- Implicit VAE on CelebA (latent 32, M = 100, r̄ = 0.99): without the entropy term the samples degrade. With the SSGE entropy gradient it
  converges faster and reaches a slightly better FID than a plain VAE (figure). MNIST (8-dim latent, AIS on 2048 test images):
  test LL −89.4 ± 0.7 (SSGE) vs −89.5 ± 0.6 (plain VAE).
- They report that a well-tuned Stein estimator performs very close to SSGE when no out-of-sample estimates are needed.

## Limitations
- Choosing J (or r̄) is the hard part. The validation surface is non-smooth, and cross-validation on the downstream task is recommended.
- O(M³) eigendecomposition. The bound assumes distinct eigenvalues. Kernel choice matters (future work: learned kernels).

## Relevance for us
- One of the "alternative gradient estimators" on our list. In repulsive ensembles the repulsion is −∇ log ρ̂ (the score of the particle
  distribution in function space). KDE gives Σ∇k/Σk; SSGE would estimate the same score from the 10 member outputs.
- (Our interpretation) With M = 10 particles the Gram matrix is 10×10, so J ≤ 10 and the cost is negligible. But estimating a score in a
  space of dimension batch × outputs from 10 samples is crude with any estimator. The authors' own finding that SSGE ≈ Stein at the
  sample points suggests a switch from KDE to SSGE changes the direction of the repulsion more than its feasibility.
- SSGE's real advantage is the out-of-sample estimate, which we do not need: the repulsion is evaluated only at the particles.
- Its median-heuristic bandwidth is the same as ours, so it does not address our open question of a fixed bandwidth at measurement points.
