# Badaracco et al. 2026: An end-to-end framework for uncertainty-aware validation of generative models (SIGMA)

Badaracco, Benevedes, Reissel, Harris, Grosso (ETH, MIT, IAIFI). arXiv:2610.37398 (v1, 27 Oct 2026), stat.ML.
PDF: `../papers/uq/Badaracco2026_UncertaintyAwareValidationGenerativeModels_2610.37398.pdf`. Code: github.com/gbadarac/UQ-GoF-GenModels (branch paper).
Summary written 2026-12-01; read: introduction, motivation, related work, method, results, conclusion, start of App. A (App. B–E skimmed).

## In one sentence
Any density fitted to N_train samples is rejected by a powerful enough goodness-of-fit test once N_test ≳ N_train, **even if the model family is exact**;
SIGMA fits a Gaussian mixture, gets its parameter covariance from the Fisher information, and tests a **composite null** ("the model within its fit
uncertainty") with those uncertainties profiled as nuisance parameters, which stays calibrated on test sets ~10× larger than the point-null test.

## Not SBI
Validation of generative models (background densities for anomaly detection). Filed under `uq/`.

## Key points
- Two sources of error of a fitted model (both epistemic): **model bias** (architecture cannot represent the truth; does not shrink with N) and
  **statistical uncertainty of the fit** (finite training data + optimization randomness; shrinks with N). They address the second.
- Expected KL(true || fit) ≈ P / (2 N_train) for a well-specified model with P parameters: each identifiable direction adds 1/(2N) nats (App. A).
- Method: GMM fitted by EM; linearize around the fit (score ψ = ∂ log p / ∂θ), covariance F⁻¹/N_train, drop poorly constrained directions, standardize.
  Null = exponential tilt of the fit along the standardized scores (Gaussian constraint); alternative = null + 500 Gaussian kernels with free amplitudes
  (NPLM-style). Calibrate with pseudo-experiments: "Gaussian" (sample the nuisances) or **parametric bootstrap** (refit each time; best).
- 1D Gaussian demo: point-null p-values collapse once N_test ≳ N_train; composite-null stays at median 0.5 up to N_test = 10–1000 × N_train.
- 2D toy (N_train = 1e5): point null fails beyond N_train/10; Gaussian composite to ≈ N_train/5; bootstrap composite to 2 N_train.
- 4D jet embedding (JetClass QCD): bootstrap composite to ≈ N_train/5 (point null fails before N_train/10); with K = 128 components model bias shows.
- **App. B: a weighted ensemble of normalizing flows (the w_i f_i ensembles of Benevedes & Thaler) captures only part of the fit uncertainty**, even with
  O(100) flows, because it varies only the combination weights, not all parameters.

## Relevance for us
- Conceptual: the distinction "model bias vs fit (statistical) uncertainty" is the same as our σ_syst / σ_stat discussion, and their point that an
  ensemble spans only part of the parameter uncertainty is another reason why ensemble spread can be too small (cf. our hold-out results).
- Their "test against more data than you trained on" framing explains why calibration checks need test sets that are not tiny compared with N_train.
- Method itself (GMM, low dimensions) is not directly usable for our regression networks.
