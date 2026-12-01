# Vasist et al. 2023: Neural posterior estimation for exoplanetary atmospheric retrieval

Vasist, Rozet, Absil, Mollière, Nasedkin, Louppe (Liège, MPIA). A&A 672, A147 (2023), doi:10.1051/0004-6361/202245263; arXiv:2301.06575.
PDF: `../papers/sbi/Vasist2023_NeuralPosteriorEstimationRetrieval_2301.06575.pdf`. Code: gitlab.uliege.be/francois.rozet/sbi-ear.
Summary written 2026-12-01 from the full text.

## In one sentence
The first amortized **neural posterior estimation (NPE)** retrieval: a conditional normalizing flow trained on 12 M simulated emission spectra
gives posteriors in seconds that agree with MultiNest and pass coverage and posterior-predictive checks. The baseline that Gebhard et al. 2024 extend.

## Setup
- petitRADTRANS emission model of HR 8799 e (Mollière et al. 2020): disequilibrium chemistry, equilibrium clouds (Fe, MgSiO3), spline T–P profile;
  **16 parameters**, uniform priors; 0.95–2.45 µm at R = 400 → **379 bins**.
- Noise: white Gaussian, the same σ in every bin (S/N = 10 per bin), **added on the fly** during training.
- **12 M (θ, spectrum) pairs**, split 90 / 9 / 1 %; 17 000 CPU h to simulate (17 h on 1000 CPUs); training 13 h on one GTX 1080 Ti.

## Method
- Loss: expected KL(p(θ|x) || q(θ|x)) = E_{p(θ,x)}[−log q(θ|x)], i.e. the NLL of the true parameters under the flow (no likelihood needed).
- Flow: neural autoregressive flow (3 transforms, MLPs 5 × 512, ELU); embedding ResMLP (10 residual blocks 512→128) compresses the spectrum to 64 features.
- AdamW, lr 1e-3 halved on validation plateau (patience 32) down to 1e-6; **weight decay 1e-2 was the most important hyperparameter** (spectra span
  six orders of magnitude in brightness); 1024 epochs × 1024 batches of 2048. NSF flow was tried and lost on validation loss.

## Results
- Benchmark spectrum: NPE posteriors centred on the truth, **slightly wider than MultiNest** (4000 live points). Peaks shift with the noise
  realization in the same way for both methods.
- Posterior predictive check: 68 % band of predicted noise-free spectra within the 1σ noise, truth inside; switching clouds off changes spectra a lot,
  so the posterior really uses clouds.
- **Expected coverage** of highest-posterior-density regions over test spectra: close to the diagonal, a slight tendency to under-dispersion
  (too narrow). They argue posteriors should rather be conservative.
- MultiNest being narrower than NPE suggests MultiNest is the more over-confident one (also seen by Ardévol Martínez et al. 2022).
- Cost: 1000 retrievals = 34.5 h total (incl. simulation and training) vs ≈ 134 000 h for MultiNest (each run 134 h on 440 CPUs).

## Relevance for us
- Reference method for "a full posterior instead of mean + σ per target"; its training loss is our NLL with a flow in place of our Gaussian.
- Uses the same calibration ideas as we do (expected coverage over a test set), and posterior predictive checks that need a simulator (we have none).
- Training data are 100× ours; noise is added on the fly with one fixed σ (contrast: Gebhard et al. condition on σ).
