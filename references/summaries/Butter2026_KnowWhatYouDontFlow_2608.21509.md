# Butter et al. 2026: Know what you don't flow

Butter, Diefenbacher, Plehn, Vogel (Heidelberg, LPNHE Paris). arXiv:2608.21509 (v1, Aug 2026), SciPost Physics submission.
PDF: `../papers/uq/Butter2026_KnowWhatYouDontFlow_2608.21509.pdf`. Code: github.com/heidelberg-hepml (no repo named).
Summary written 2026-12-01 from the full text (hyperparameter tables in App. A skimmed).

## In one sentence
Systematic and statistical uncertainties for a **generative** network: a **heteroscedastic normalizing flow** (HNF: flow + MLP for σ_syst) learns
σ_syst on the density, a Bayesian flow (BNF) learns σ_stat, and a **battery of calibration tests** (injected noise, learning rate, N_train,
nuisance parameter) checks both; for real data the explicit target density comes from a **classifier-reweighted** approximate flow.

## Setup
- Toy: 2D wedge ramp p(x1, x2) = 2 x1 on [0, 1]²; 5 RQS coupling blocks (1 × 32 subnets); σ-MLP 4 × 64 with input (x, p_θ(x)); 100k iterations,
  batch 512, constant lr 1e-5 (HNF), 1e-3 (BNF); test grid 500 × 500.
- Physics: g g → t t̄ → dileptons at LO (MadGraph), 16D phase space with known matrix-element likelihood (used only as truth); 100k events
  (80k train+val, 20k test).

## Method
- HNF loss (Eq. 5): [p_θ(x) − p_truth(x)]² / (2σ_syst²) + log σ_syst; for t t̄ on log p (Eq. 29). BNF: KL/N_train + NLL (Eq. 12); σ_stat² = Var_θ p_θ(x).
- Classifier target (Eqs. 15–16): train C(x) between p_expl and data, use p_expl · C/(1 − C) as explicit density. p_expl either
  "statistics-motivated" (flow on half the data, 100 steps) or "theory-motivated" (factorised, uniform angles). Weights clipped to [1/5000, 50];
  10 classifiers ensembled.
- **Evaluation tools:**
  - Accuracy Δ = (p_θ − p_truth)/p_truth; pull t = (p_θ − p_truth)/σ_syst (Eq. 7), shown **globally and per phase-space slice / quantile**
    (4 slices along x1; 1 % and 5 % lowest / highest M_tt̄ and cos θ_ℓ+).
  - **Coverage** (Eqs. 8–9): c_γ = fraction of test points with P_Gauss > 1 − γ, P_Gauss = 2(1 − Φ(|p_truth − p_θ| / σ_syst)); **calibration curve**
    c_γ vs γ (App. B, Fig. 18).
  - **Injected noise:** p_smear ~ N(p_truth, (f_smear p_truth)²); learned σ_syst against injected σ (medians over the test set); the noise-free
    baseline is removed in quadrature, σ_syst² = σ_syst²|_{f=0} + σ_syst,f² with σ_syst,f ≈ σ_smear (Eq. 32). For log-density targets
    σ_smear² = Var[log(1 + f_smear N(0, 1))] (Eq. 31).
  - **Learning rate:** SGD noise gives weight variance ∝ η, so **min_x σ_syst ∝ √η** (Eq. 21); with a baseline,
    (min σ_syst)² ≈ (min σ_syst|_{η→0})² + σ_syst,η², σ_syst,η ∝ √η (Eq. 33). Step-to-step fluctuation Δ_step = relative density change between
    consecutive steps, over the last 25 step pairs (Eq. 22).
  - **N_train scan:** σ_syst should be flat, σ_stat ∝ 1/√N_train.

## Results
- Toy, f_smear = 0.25–10 %: σ_syst follows the injected noise, pulls are unit Gaussians **in every slice**; BNF σ_stat (MSE likelihood) does not
  react to noise. Without noise: median σ_syst = 7.56e-5; pulls are non-Gaussian with **symmetric peaks** (a persistent offset absorbed
  deterministically) but have approximately unit width.
- Learning rate η = 1e-3 … 1e-6, trained to convergence, 3 runs: min σ_syst = 0.019 √η fits; Δ_step narrows with η and the lower edge of σ_syst²
  follows it; at small η an MSE shoulder appears (persistent offset).
- N_train = 125 … 512k: median σ_syst flat, σ_stat = 12.735/√N_train.
- Classifier-reweighted toy (25k points): p_θ follows the target; σ_syst at f = 0 is 4.29e-4; with 10 % noise unit-Gaussian pulls, without noise
  larger tails but order-one width.
- t t̄: marginals good to a few % (tails inherit the percent-level error of the reweighted target); statistics-motivated p_expl gives nearly
  Gaussian quantile pulls, theory-motivated gives peaked, heavy-tailed ones (so they use the former). Calibration curves: largest deviations
  where pulls are asymmetric; **heavy tails alone barely affect the calibration curve**.
- t t̄ noise f_smear = 5–40 %: σ_syst,f = σ_smear "perfectly". Learning rate (min = lowest 0.1 quantile, start from a joint pre-trained net,
  4 runs): σ_syst,η = 2.73 √η.
- t t̄ N_train = 2.5k … 2.4M, BNF with 6.4M vs 1.3M params: the large net has larger σ_stat at small N (over-parametrised BNN instability);
  both scale the same around 1e5; deviations once N_train ≈ network size (systematics leaking into σ_stat).
- Top mass m_t = 167 … 179 GeV: conditional HNF matches MadGraph; unconditioned HNF with Gaussian prior σ_m ∈ {0.25, 0.5, 1, 2} GeV absorbs it as
  σ_syst² = σ_syst²|_{σm=0} + (1.013 σ_m^0.873)² (Eq. 39), an empirical scaling law.

## Limitations
HNF needs an explicit density (hence the classifier); one σ_syst implies Gaussian systematics, which fails for the theory-motivated target;
BNF needs a prior check (σ_prior 1e-2 … 1e3 flat, App. B).

## Relevance for us
- **Noise slice recipe (Sec. 3.1):** add relative Gaussian label noise at several known levels, plot the median learned σ_syst against the median
  injected σ, subtract the noise-free baseline in quadrature, check pulls per region. For us: noise on the targets θ, expected
  σ_syst² ≈ σ_syst,0² + σ_noise² per target, with σ_stat unchanged (my translation).
- **Learning-rate test:** gives a way to read our lr_schedule results: with a constant lr the σ_syst floor should scale ∝ √η and drop with the
  linear decay (my interpretation; not yet tested by us).
- **N_train:** they see σ_stat ∝ 1/√N with σ_syst flat. We saw σ_stat/σ_syst not growing at small N, so compare the absolute scaling.
- Pulls per region and calibration curves per quantile are the local checks we use for hold-out regions; noise-free targets giving
  peaked, unit-width pulls is what we expect on noise-free spectra.
