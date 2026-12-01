# Bahl et al. 2026: Amplitude uncertainties everywhere all at once

Bahl, Elmer, Plehn, Winterhalder (Heidelberg, Milano). arXiv:2509.00155 (v2, Mar 2026), SciPost Physics submission (cited in Butter 2026 as
SciPost Phys. 20 (2026) 083). PDF: `../papers/uq/Bahl2026_AmplitudeUncertaintiesEverywhereAllAtOnce_2509.00155.pdf`.
Summary written 2026-12-01 from the full text (evidential-regression derivations and App. A skimmed).

## In one sentence
Follow-up to Bahl 2025: **repulsion (β) matters only for small N_train**, ensembling removes noise but **not bias**, the averaged member σ_syst is
**miscalibrated when model error dominates**, and a **separately learned global σ_syst for the ensemble mean** fixes it; plus evidential regression
and tests with local noise and a gap in the training data.

## Setup
- Same g g → γγg data as Bahl 2025 (1.1 M points, 70 / 10 / 20 %, 1000 epochs). MLP, 6 × 128, GELU, one-cycle lr 1e-3, batch 1024; inputs:
  4-vectors + log Mandelstams; target log A, standardised (back-transform in App. A; linear regime, v_tot ~ 1e-10).
- Pulls (Eqs. 8–10): t = (A_NN − A_train)/σ_tot; t_syst = (A_NN − A_train)/σ_syst; t_stat = (A_NN − A_true)/σ_stat (needs the noise-free truth).

## Method
- **RE loss** (Eq. 23): L_RE = Σ_i [ −(1/B) Σ_b log p(A_b | x_b, θ_i) + (β/N) Σ_j K(A(x, θ_i), Â(x, θ_j)) / Σ_j K(Â_i, Â_j) + |θ_i|² / (2N σ_prior²) ],
  RBF kernel, β = 1 and σ_prior = 1 by default.
- **Ensemble combination** (Eq. 25): A_NN = mean of member means, σ_syst² = mean of member variances. Alternative (Eq. 35): inverse-variance
  weighting, σ_syst² = (Σ_i 1/σ_i²)⁻¹.
- **Why the averaged σ_syst fails** (Sec. 3.3, toy argument): labels A_train ~ N(A_true, σ_train²); members A_i ~ N(A_true + σ_bias, σ_stat²).
  Each member learns σ_i² ≈ σ_bias² + σ_stat² + σ_train².
  - Data-noise dominated (σ_train² ≫ σ_stat² + σ_bias²): noise is shared, averaging does not reduce it → averaged σ_syst calibrated.
  - Model-error dominated: σ_i² ≈ σ_bias² + ε_het σ_stat² (0 ≤ ε_het < 1), but the mean's residual has variance ε_het σ_stat² / N_ens around σ_bias.
    The averaged σ_syst does not scale with N_ens → too wide; 1/√N_ens scaling or Eq. 35 → too narrow, because members are biased.
- **Globally learned σ_syst** (Eqs. 36–37): an extra network φ predicts σ_syst(x, φ) for the **ensemble mean**:
  L_σ = (1/B) Σ_b [ |A_train − A_NN|² / (2 σ_syst²(x_b, φ)) + log σ_syst(x_b, φ) ]. It is trained jointly, L = L_RE + λ_σ L_σ with **λ_σ = N_ens**
  (joint training prevents mode collapse of σ_syst(x, φ)). σ_stat is still the member spread. (Eq. 36 says A_NN is "as defined in Eq. 35", the
  weighted mean; unclear whether they mean Eq. 25.)
- Natural parametrisation (η1 = A/σ², η2 = −1/(2σ²)) and Gaussian mixtures (K = 2) tested; evidential regression (Normal-Inverse-Gamma, Student-t
  loss; σ_syst² = β/(α−1), σ_stat² = β/(v(α−1)); constraint 2α = v better than the regulariser).

## Results
- **β scan** β ∈ {0, 1e-5, 0.01, 1, 10} × N_train ∈ {1.2, 3.4, 10.3, 30.5, 80} % of 1.1 M (5 runs each): β only changes σ_syst/A, σ_stat/A, ⟨Δ⟩,
  ⟨t_syst⟩ for small sets; **above ~1e5 points (10 %) the effect vanishes**; for ⟨Δ⟩ it disappears above 30 %. Spread at small N comes from
  training dynamics, not from β.
- **Bias is not removed by ensembling**: 1 layer × 32: 45.4 % negative vs 54.6 % positive Δ, the same in single members and the mean, unchanged
  by 10× longer training; 3 × 128: 49.85 / 50.15 %. Bias largest at large, rare amplitudes; it is an expressivity effect.
- ⟨|Δ|⟩ of the mean vs N_ens (8–512): fit ≈ 10.2e-5/√N_ens + 5.0e-5 (my reading of the figure label): a bias floor.
- **Pulls (no noise):** averaged σ_syst over-estimates (pull too narrow); √N_ens scaling / Eq. 35 under-estimates; the **global σ_syst is well
  calibrated for small N_ens**; for N_ens ≳ 100 the pull shows **peaks at ±1** (σ_syst(x) fits |A_NN − A_train| directly, non-Gaussian residual).
  With 5 % noise both variants are calibrated. GMM: one mode takes all weight → the Gaussian likelihood is adequate.
- Evidential regression: ⟨|Δ|⟩ ~ 3e-5, calibrated σ_syst; σ_stat much smaller than σ_syst.
- **Local noise** (box ±w around m_γγg = 200 GeV, ε = 0.1–0.001; peaked ∝ ε m_thresh / |m − m_thresh|): σ_syst/A follows the box down to w = 1 GeV
  (RE best in shape; BNN / ER better calibrated). σ_stat stays below the noise (interpolation). Do not early-stop when noise is very local.
- **Gap** (no training points with |m_γγg − 200| < 40 GeV): accuracy in the gap barely worse (amplitude flat there); RE σ_stat rises **locally**
  in the gap, BNN σ_stat rises everywhere; σ_syst also rises in the gap (split not clean); bands too wide overall; ER flat.

## Limitations
Global σ_syst breaks down for large ensembles (non-Gaussian bias); the σ_syst / σ_stat split is not clean in the gap; one process, one MLP.

## Relevance for us
- Our noise-free spectra are the **model-error-dominated regime**: their argument predicts our "averaged member σ too wide" and why the
  per-target factor works; the global-σ_syst head is our "head" variant (their λ_σ = N_ens, joint training).
- β irrelevant above ~1e5 points matches our null result for β 1e2–1e5 at ~1e5 spectra; we did not find a small-N effect either.
- Their gap test is the analogue of our hold-out regions: RE σ_stat rises locally there, but they had a flat function in the gap; our
  2–7× too small error bars suggest σ_stat underestimates off-support errors when the function changes (my interpretation).
- Watch for ±1 peaks in our t_syst for the head variant (sign of a deterministic residual being fitted).
