# Aubin et al. 2023: SBI for retrieval, winning the Ariel Data Challenge 2023 with normalizing flows

Aubin, Cuesta-Lazaro, Tregidga, Viaña, Garraffo, Gordon, López-Morales, Hargreaves, Makhnev, Drake, Finkbeiner, Cargile (AstroAI, CfA).
arXiv:2309.09337 (Sep 2023, short paper, 7 pp. + refs). PDF: `../papers/sbi/Aubin2023_SBIRetrievalArielDataChallenge_2309.09337.pdf`.
Code: github.com/AstroAI-CfA/Ariel_Data_Challenge_2023_solution. Summary written 2026-12-01 from the full text.

## In one sentence
Amortized neural posterior estimation with neural spline flows (Zuko) on the Ariel Data Challenge (ADC) 2023 data; the winning
entry fits the challenge metric, but the authors argue that a model trained on noisy spectra against the true input parameters is the better retrieval.

## Data (ADC 2023)
- TauREx3 forward model; **52 bins** (transit depth + noise σ per bin), 8 auxiliary stellar/planet variables (distance, M*, R*, T*, Mp, period,
  semi-major axis, surface gravity). **7 targets: Rp, T, log X of H2O, CO2, CO, CH4, NH3.** Close to our data (our data is modeled after the ABC
  database of the 2022 challenge; same five gases and T, no Rp; see Forestano 2025).
- 41 423 (spectrum, input parameter) pairs; nested sampling (NS) posterior samples ("tracedata") for only 6766 of them.
- Spectra are **ideal (noise-free)**; a noise array is given separately. Test set uses modified forward models (clouds, extra species, stellar activity,
  non-isothermal T) that were unknown to participants.
- Score: 80 % two-sample K-S test of the marginals against the NS samples, 20 % spectral score.

## Method
- Neural spline flows conditioned on spectrum + auxiliary data. Loss = forward KL = −log q(θ|x), weighted over the NS samples (winning model) or on the
  true input parameters (alternative models).
- Preprocessing: each spectrum standardized individually (mean, std kept as extra features); min-max scaling of everything else; radius predicted as an
  offset to an estimator from the spectrum mean / gravity + mass.
- **Winning model: 7 independent 1-D flows (one per target)**, Optuna per target, ensemble of the 10 best flows per target (samples allocated by K-S score).
- Alternative models: one joint 7-D flow, trained on the input parameters, either on ideal spectra or on spectra with noise drawn from the given σ.

## Results (local test set, their Fig. 4)
| | winning | alt. ideal | alt. noised |
|---|---|---|---|
| log prob, ideal spectra | 3.16 | **5.02** | 2.86 |
| log prob, noised spectra | 1.03 | **−6.30** | **2.48** |
| K-S, ideal spectra (lower better) | **0.11** | 0.59 | 0.42 |
| challenge score | **688** | 458 | 577 |

- Trained on ideal spectra, the model is sharp on ideal spectra but **badly over-confident once noise is added** (log prob 5.0 → −6.3).
  The model trained with noise is stable (2.86 → 2.48).
- Coverage plots: NS samples themselves are miscalibrated w.r.t. the true parameters (possibly prior mismatch); the winning model copies that.
  The noised alternative model is better calibrated.

## Their critique of the challenge
Marginals only (loses correlations, e.g. T vs H2O), evaluation only on ideal spectra, and training to imitate NS copies its biases.
They propose log probability of the true input parameters on **noised** spectra as the metric.
Open issues for real data: observational noise (they point to SBI++ for out-of-distribution noise levels), fixed binning, choice of forward model / misspecification.

## Relevance for us
- Nearly the same task and targets; their data is a sibling of ours.
- Direct evidence for the noise slice: **training on noise-free spectra gives over-confident results on noisy ones**. Our simulated spectra are noise-free too.
- Independent per-target flows ≈ our per-target Gaussian (no correlations); they show what is lost.
- Their log-prob metric on the true parameters is the same quantity as our NLL.
