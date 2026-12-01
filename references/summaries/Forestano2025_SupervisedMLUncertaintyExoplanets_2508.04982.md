# Forestano et al. 2025: Supervised ML methods with uncertainty quantification for retrieval from transmission spectra

Forestano, Matchev, Matcheva, Unlu (Florida, Alabama). arXiv:2508.04982 v1 (Aug 2025; the PDF is marked "Draft version", AASTeX, no journal given).
PDF: `../papers/uq/Forestano2025_SupervisedMLUncertaintyExoplanets_2508.04982.pdf`. Data: zenodo doi:10.5281/zenodo.6770103 (ABC database).
Summary written 2026-12-01 from the full text (pp. 1–27 read; the 18 appendix figures, pp. 33–51, skimmed: captions read, only Fig. 18 XGB row looked at closely).

## In one sentence
**Our baseline:** 8 classical regressors (PLS, SVM, KNN, DT, RF, VOTE, STACK, XGB), each trained with 6 preprocessing variants, on noise-free
ABC-like spectra; the best are **XGB and SVM with per-spectrum normalized inputs and log abundances ("NL")**. Their "uncertainty quantification"
is binned |y_true − y_pred| statistics, not a per-spectrum σ.

## Setup / data
- Modeled after the Ariel Big Challenge (ABC) database (NeurIPS 2022): TauREx3, **5900 real Ariel-candidate planets**, **105,887 spectra**;
  the same forward model as ABC but **without instrument noise**. 52 bins, 0.55–7.275 µm.
- Isothermal, 100 layers from 1 Pa to 10^6 Pa; H2/He with He/H2 = 0.17; μ = 2.29 amu fixed; line absorption + CIA (H2–H2, H2–He) + Rayleigh;
  **no clouds/hazes**; star = black body.
- Targets: **T = planet equilibrium temperature** (so T follows the planet and is not sampled freely; distribution skewed, few hot planets), and log X
  sampled uniformly and independently: H2O, CH4 ∈ (1e-9, 1e-3); CO2, NH3 ∈ (1e-9, 1e-4); CO ∈ (1e-6, 1e-3).
- Training: a **random subset of 60,000 spectra, random 80/20 split → 48,000 train / 12,000 test**. No validation set is mentioned; hyperparameters
  were "optimized to achieve best performance" without saying on which data.
- Preprocessing variants: S (standardize each bin over the data set), N (normalize **each spectrum** by its own mean and std over bins),
  M (add the spectrum's mean and std as 2 extra features), L (log abundances as targets). Targets are always standardized.

## Method
- scikit-learn / xgboost models; hyperparameters given (e.g. SVM RBF C = 500, ε = 0.1, γ = 0.028; KNN k = 6; RF 115 trees; XGB ≤ 500 trees, depth 6,
  lr 0.1, early stopping 15 rounds). SVM fits one target at a time. VOTE = SVM+KNN+DT+RF; STACK = SVM, KNN, DT with RF on top.
- "UQ"/evaluation: (i) predicted vs true scatter plots; (ii) test set cut into equally populated quantile bins (~520 spectra per bin) of y_true,
  plotting mean and std of |y_t − y_p| per bin (accuracy = bias, precision = spread); (iii) the same with bins in y_pred ("given a prediction,
  what range of true values?"); (iv) correlation matrix of predicted targets (should be diagonal because targets were sampled independently).
- **No single-number metrics (RMSE, R², coverage) are reported**; the paper argues one number cannot describe performance across parameter space.

## Results
- Normalization N beats standardization S (against common lore, as in the Ariel challenges); log targets help at low and high abundance;
  adding mean/std (M) does not help. Best overall: **XGB and SVM (NL)**, then STACK and VOTE; RF (popular in the literature) is worse than most.
- Low abundances: a **"knee"** at X ~ 1e-6 to 1e-7 (depends on molecule) below which predictions flatten (weak spectral signal). CO hardest.
- **T errors grow with T** (few hot planets in training). My reading of Fig. 18, XGB (NL), approximate: mean |ΔT| from a few tens of K to
  ~300 K in the hottest bin (≈ 3200 K); mean |Δlog X| ~ 0.1–0.4 dex over most of the range, up to ~0.8 dex at the lowest H2O and NH3 bins.
- Training time on 48k spectra (Table 1): DT < 1 s, PLS ~5 s, XGB 158–368 s, RF 143–352 s, SVM 1192–2774 s, STACK up to 11,265 s.
- **WASP-39b** (JWST, Rustamkulov 2023 + Powell 2024, combined 0.51–11.4 µm, rebinned to the 52 bins with TauREx FluxBinner); XGB (NL) retrained
  on all 105,887 spectra. Predictions (Table 2), without error bars and without T:
  log X_H2O −6.68 (lit. −5.94 ± 0.61, Tsiaras 2018); CO2 −4.50 (−6.59 to −4.16); CH4 −7.98 (< −5.3); CO −2.80 (−4.25 to −2.58); NH3 −10.36 (< −6).
  They call these consistent with the literature; H2O sits at the knee, CH4/NH3 below it (upper limits only); **CO and NH3 lie just outside
  the training range** (extrapolation).

## Limitations (stated)
Non-uniform planet/star parameters (few hot planets) bias the models; they call for a better sampled database. No deep learning (left to future
work). Ideas: physics-motivated preprocessing, symmetries, known degeneracies.

## Relevance for us
- **Same data and task**, so the natural comparison. But they give no RMSE/R²/coverage tables: to compare we must either reproduce their XGB/SVM
  (NL) on our split or read numbers off their binned plots (approximate). They have **no per-spectrum uncertainty**; our μ + σ_syst + σ_stat is a
  step beyond, and their binned |Δ| plots are a population-level analogue of our calibration plots.
- My interpretation: their **random split by spectrum** puts the same planet (and hence the same T) in train and test (~18 spectra per planet);
  this is what our grouped split by planet avoids, so their T accuracy is likely optimistic compared to ours.
- Their "knee" and growing T error at high T match our findings (hold-out T > 2000 K). Their WASP-39b values (no T, no σ, CO/NH3 extrapolated)
  are the numbers to set next to ours, keeping in mind that the literature reference values themselves are inconsistent (they say so for H2O).
- Normalizing each spectrum by its own mean/std is their key preprocessing choice; worth stating what we do in comparison.
