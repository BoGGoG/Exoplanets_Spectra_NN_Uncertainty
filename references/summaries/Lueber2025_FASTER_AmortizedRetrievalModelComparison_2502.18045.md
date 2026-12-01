# Lueber et al. 2025: FASTER, near-instantaneous retrievals and model comparison (WASP-39b)

Lueber, Karchev, Fisher, Heim, Trotta, Heng. ApJL 984, L32 (2025), doi:10.3847/2041-8213/adc7aa; arXiv:2502.18045 (v2).
PDF: `../papers/sbi/Lueber2025_FASTER_AmortizedRetrievalModelComparison_2502.18045.pdf`. Summary written 2026-12-01 from the full text.

## In one sentence
Amortized SBI for transmission spectra with **neural ratio estimation (NRE)** for 1-D marginal posteriors plus a **classifier for Bayesian model comparison**
over 12 atmosphere models; matches nested sampling on mock data and on the **JWST NIRSpec PRISM spectrum of WASP-39b**.

## Setup
- Forward model BeAR (ex HELIOS-R2): 99 layers, 0.53–5.34 µm, **207 bins** (PRISM). Species H2O, CO2, CO, SO2, H2S, Na, K; H2–H2 and H2–He CIA.
- 12 models = 4 T–P profiles (isothermal TP1 … TP4 with 3 slopes) × 3 cloud models (cloud-free, grey, non-grey). 12–20 parameters.
- Priors: T0 U(500, 3000) K, VMRs log-U(1e-12, 1e-1); log g, Rp, R* Gaussian from WASP-39b measurements (so the networks are **specific to WASP-39b**).
- **Noise model:** D_i ~ N(F_i, s_i² + ς²) with s_i the reported JWST error bars and an extra **scatter ς** (log-U 4–420 ppm) inferred as a parameter
  ("error inflation", for model / instrument mismatch). Noise added on the fly each epoch.
- 10^5 noise-free spectra per model (1.2 M total), 6 h on an RTX 4090; training ~3 h per network; 100 epochs, best val checkpoint.

## Method
- NRE: an MLP classifies (θ, D) pairs as joint vs. shuffled; its output is log p(θ|D)/p(θ). One ratio estimator per parameter, shared MLP summary
  of the spectrum (256 dims). Only 1-D marginals (joint possible with autoregressive NRE).
- Model selection: MLP + softmax over the 12 models, trained with cross-entropy on the mixture of all simulations; outputs are posterior model
  probabilities, logits = log evidence + const → Bayes factors.

## Results
- Mock spectrum (TP1, grey clouds): marginals consistent with MultiNest, several with identical shapes. Model probabilities agree with NS
  (12 NS runs ≈ 100 h vs 24 ms).
- Amortization lets them map Bayes factors over cloud parameters (9000 mock spectra in 0.6 s): clouds are detected only if τ_cloud ≳ 1 and the cloud
  top is above ~0.1 bar; otherwise Occam's razor prefers cloud-free. "Expected model posterior probability" matrix: average model probabilities per true model.
- **WASP-39b:** preferred model TP1 grey (26.7 %), then TP2/4/3 grey (21.1 / 18.1 / 17.6 %); non-grey ≤ 4.2 %, cloud-free ≤ 2.4 %, as in the
  nested-sampling study (Lueber et al. 2024). Marginals agree with NS, but less well than on mock data; residuals largest at 3 µm and 4.4 µm (H2O, CO2).
- **Extra scatter ς ≈ 100 ppm needed for WASP-39b** (also found with NS) → the real spectrum is probably not a typical simulator draw (misspecification);
  SBI and likelihood methods can then fail differently. Checking that real data are in distribution is called an open problem.

## Relevance for us
- The closest SBI reference for **WASP-39b** in transmission: their preferred model, the ≈ 100 ppm excess scatter and the misspecification
  remark are directly relevant to our WASP-39b application and to IDEAS item (c) "is WASP-39b in distribution".
- Their noise treatment (reported σ_i plus a learned extra term ς) is a concrete option for the noise slice.
- They admit the training-choice "systematics" (architecture, epochs, lr, N) are hard to estimate and report only point estimates of model
  probabilities: our ensembles address exactly this.
- Their T prior (500–3000 K) and species differ from ours (no CH4, NH3; SO2, H2S, Na, K instead).
