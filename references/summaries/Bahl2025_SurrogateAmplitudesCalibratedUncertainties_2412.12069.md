# Bahl et al. 2025: Accurate surrogate amplitudes with calibrated uncertainties

Bahl, Elmer, Favaro, Haußmann, Plehn, Winterhalder (Heidelberg, Louvain, SDU Odense, Milano). arXiv:2412.12069 (v2, Sep 2025), SciPost Physics
submission (cited in Butter 2026 as SciPost Phys. Core 8 (2025) 073). PDF: `../papers/uq/Bahl2025_SurrogateAmplitudesCalibratedUncertainties_2412.12069.pdf`.
Code: github.com/heidelberg-hepml/arlo. Summary written 2026-12-01 from the full text (KAN section 4 and appendix tables skimmed).

## In one sentence
Regression networks for loop amplitudes that learn a **systematic σ_syst** (heteroscedastic loss) and a **statistical σ_stat** (BNN or repulsive
ensemble); calibration is tested with **systematic, statistical and scaled pulls**. The ensemble mean with the averaged member σ_syst is
**under-confident**, and one global factor T fixes it.

## Setup
- g g → γγg loop amplitudes (SHERPA + NJET), 1.1 M phase-space points; 70 / 10 / 20 % train / val (model selection) / test; 1000 epochs.
- Networks: MLP (3 × 128, ~4e4 params), MLP-I (+ log Mandelstam invariants), Deep Sets (DS / DSI), L-GATr. KAN / GroupKAN activation study (Sec. 4):
  GroupKAN ≈ GELU > ReLU; full KANs bring no gain. GELU is used from then on.
- Accuracy Δ(x) = (A_NN − A_true) / A_true.

## Method (definitions)
- **Heteroscedastic loss** (Eq. 3): L_het = ⟨ |A_true − A_NN|² / (2σ²) + log σ ⟩.
- **Uncertainty split** (Eq. 8, BNN; same for ensembles with θ_i): σ_tot² = σ_syst² + σ_stat²,
  σ_syst² = ⟨σ²(x, θ)⟩_θ (mean of predicted variances), σ_stat² = Var_θ A(x, θ) (spread of means). σ_stat → 0 for infinite data;
  σ_syst reaches a plateau (noise, expressivity, symmetries, hyperparameters). They map systematic ↔ "aleatoric", statistical ↔ "epistemic".
- **Repulsive ensemble** (Eq. 14 → 24): weight update θ ← θ + α ∇ log p(θ|D) − α ∇_θ Σ_j k(θ, θ_j) / Σ_j k(θ, θ_j); with a kernel density
  estimate this is a discretised Fokker–Planck flow whose stationary density is the posterior. In **function space**, evaluated on a batch:
  L_RE = Σ_i [ −(1/B) Σ_b log p(A_b | x_b, θ_i) + (β/N) Σ_j k(f_i, f̂_j) / Σ_j k(f̂_i, f̂_j) ] + (weight decay),
  N = training-set size, B = batch size, hat = stop-gradient. Strictly **β = 1**; Gaussian kernel, width by the **median heuristic**.
  Because the output contains the variance, f is taken in **log-likelihood space** (f_i = the per-point log-likelihoods of member i on the batch,
  my reading); repelling on amplitudes and variances separately "does not lead to different results".
- **Pulls** (Sec. 2.4):
  - systematic: t_syst = (⟨A⟩ − A_train) / σ_syst (Eq. 33), compared with the (possibly noisy) training label, should be N(0, 1);
  - statistical, member-wise: t_stat(θ) = (A(x, θ) − A_true) / σ_stat (Eq. 36);
  - **scaled**: σ_stat,M = σ_stat / √M and t_stat,M = (⟨A⟩_M − A_true) / σ_stat,M (Eqs. 37–39); M = 1 recovers the member-wise pull.
- **Global calibration** (Eq. 55): σ_syst → T σ_syst, T fitted by SGD with the heteroscedastic loss on the training set, applied to test.

## Results
- **Injected noise** A_train ~ N(A_true, (f_smear A_true)²), f_smear = 0.25–10 %: BNN, RE and a deterministic heteroscedastic net all recover the
  noise (σ_noise² = σ_syst² − σ_syst,0², Eq. 54); plateau without noise ≈ 0.5 % (3-layer MLP). Systematic pulls are unit Gaussians for BNN and Det.
- **N_train scan** (BNN, 1e4–1e6): σ_stat → 0 and σ_syst plateaus at the noise level; at small N σ_syst also depends on N_train
  (the split is only clean for large N).
- **REs without heteroscedastic loss do not learn the noise** (App. Tab. 2: σ_MSE,RE stays ≈ 0.7–1.5 % for all f_smear): repulsion gives σ_stat only.
- **Ensemble miscalibration:** single members have calibrated t_syst; the ensemble pull gets **narrower with more members** (2 → 250):
  the mean improves, the averaged σ_syst does not. **T = 0.27** fixes it. "For our setup the repulsive kernel has hardly any impact."
- **Expressivity:** median σ_Det/A drops from 5 % (1 hidden layer) to 0.38 % (5–6 layers). Large BNNs: only last layer Bayesian.
- **Architecture:** σ_syst/A ≈ 0.1 % (MLP-I) → 0.02 % (DS) → 0.005 % (DSI, double precision); all but the RE calibrated.
- **Statistics:** the scaled pull t_stat,M (512 members) gets too narrow as M grows ("the sample variance of the mean is not a reliable
  uncertainty"); member-wise t_stat: RE calibrated at 10 % and 100 % of the data, **BNN over-confident by ~2×** at full data.

## Limitations
The σ_syst/σ_stat split is not unique away from large N; σ_stat calibration "conceptually challenging"; noise-free targets give non-Gaussian
residuals for small networks (1 layer: pull tails from extreme amplitudes).

## Relevance for us
- Source of our vocabulary and of the **loss we implement** (β/N_train prefactor, median heuristic, log-likelihood-space repulsion; matches
  `source_jax/repulsion.py`). Their default is β = 1; our scan β = 1e2–1e5 is far stronger, and like them we see no gain.
- Our finding "total σ of the plain ensemble too wide, one factor per target fixes it" is their T = 0.27 result (they scale σ_syst only).
- Their scaled pull failing beyond M = 1 is a warning for our scaled pulls: the members are not independent samples.
- The injected-noise test (Eq. 52–54, quadrature subtraction of the noise-free baseline) is a template for our planned noise slice.
