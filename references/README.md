# References

PDFs in `papers/` (local only, gitignored; re-download from arXiv by ID). File names: `<FirstAuthor><Year>_<ShortTitle>_<arXivID>.pdf`
(papers without an arXiv ID: DOI with `/` replaced by `-`). Add new papers here with one line on why they matter for this project.

**Folders:** `papers/sbi/` = simulation-based inference (full posteriors from simulations; exoplanet retrieval); `papers/uq/` = everything on
uncertainty quantification (heteroscedastic NLL, deep / repulsive ensembles, physics UQ and evaluation, finite-training-data uncertainty, and our
baseline Forestano 2025, a supervised retrieval with UQ). The sections below sub-group them.

**Summaries** (tracked): `summaries/<same name as the PDF>.md`, one page per paper (setup, method, key numbers, limitations, relevance for us).
Read the summary first; open the PDF only for details. Every PDF has one (2026-12-01).

## Baseline / application (`papers/uq/`)
| File | Paper | Why relevant |
|---|---|---|
| `uq/Forestano2025_SupervisedMLUncertaintyExoplanets_2508.04982.pdf` | Forestano, Matchev, Matcheva, Unlu, *Supervised ML Methods with Uncertainty Quantification for Exoplanet Atmospheric Retrievals from Transmission Spectroscopy*, arXiv:2508.04982 | Same data/task; our comparison baseline (binned accuracy/precision plots, WASP-39b). |

## Simulation-based inference (SBI) for exoplanet retrieval (`papers/sbi/`, added 2026-12-01)
Methods that learn the full posterior p(θ | spectrum) (normalizing flows, flow matching, ratio estimation) instead of a mean and a σ per target.
Each has a summary in `summaries/`. Data note: ADC 2023 (Aubin, Giordano Orsini) is a TauREx + ArielRad set with 52 bins and the same five gases + T (+ Rp)
as ours; our data is modeled after the ABC database of the 2022 challenge (Forestano 2025).
| File | Paper | Why relevant |
|---|---|---|
| `sbi/Yip2022_VariationalInferenceNormalisingFlowsRetrieval_2205.07037.pdf` | Yip, Changeat, Al-Refaie, Waldmann, *To Sample or Not To Sample: Retrieving Exoplanetary Spectra with Variational Inference and Normalising Flows*, arXiv:2205.07037 | Normalizing flow + differentiable forward model (Diff-τ), trained per observation (not amortized; explicit likelihood, so strictly not SBI); posteriors match nested sampling with 6–12× fewer forward-model calls. |
| `sbi/Vasist2023_NeuralPosteriorEstimationRetrieval_2301.06575.pdf` | Vasist, Rozet, Absil, Mollière, Nasedkin, Louppe, *Neural posterior estimation for exoplanetary atmospheric retrieval*, A&A 672, A147 (2023), doi:10.1051/0004-6361/202245263, arXiv:2301.06575 | First amortized NPE retrieval (normalizing flow, 12 M emission spectra, 379 bins); agrees with MultiNest, coverage and posterior predictive checks; the baseline extended by Gebhard et al. |
| `sbi/Aubin2023_SBIRetrievalArielDataChallenge_2309.09337.pdf` | Aubin, Cuesta-Lazaro, Tregidga, Viaña, Garraffo, et al., *Simulation-based Inference for Exoplanet Atmospheric Retrieval: Insights from winning the Ariel Data Challenge 2023 using Normalizing Flows*, arXiv:2309.09337 | Amortized flow posteriors on ADC 2023 data (winning model); a model trained on noise-free spectra is badly over-confident on noisy ones; critique of the challenge metric. |
| `sbi/Gebhard2024_FlowMatchingAtmosphericRetrieval_2410.21477v1.pdf` | Gebhard, Wildberger, Dax, Kofler, et al., *Flow Matching for Atmospheric Retrieval of Exoplanets: Where Reliability meets Adaptive Noise Levels*, arXiv:2410.21477 (v1) | FMPE and NPE, both conditioned on the noise level (error bars) of a spectrum; importance sampling to check and correct the ML posterior. Relevant for the noise slice and for checking results on real spectra. |
| `sbi/Lueber2025_FASTER_AmortizedRetrievalModelComparison_2502.18045.pdf` | Lueber, Karchev, Fisher, Heim, Trotta, Heng, *Near-instantaneous Atmospheric Retrievals and Model Comparison with FASTER*, ApJL 984, L32 (2025), doi:10.3847/2041-8213/adc7aa, arXiv:2502.18045 | Amortized SBI retrieval plus Bayesian model comparison; posteriors match nested sampling on mock spectra and on the **WASP-39b** NIRSpec PRISM spectrum. |
| `sbi/Deka2025_NEXOTRANS_EmissionRetrievalWASP69b_2510.27223.pdf` | Deka, Majumdar, Khan, Dewan, Ghosh, Das, Patra, *A Next-generation Exoplanet Atmospheric Retrieval Framework NEXOTRANS for Emission Spectroscopy: ... WASP-69 b Using JWST NIRCam and MIRI Observations*, ApJ 996, 116 (2026), doi:10.3847/1538-4357/ae1cc5, arXiv:2510.27223 | **Not SBI:** emission (not transmission) retrieval with nested sampling (PyMultiNest), and an ML Stacking Regressor (point estimates) as a comparison. Kept here as requested. |
| `sbi/GiordanoOrsini2025_FlowMatchingPosteriorEstimationRetrieval_doi10.1109-ACCESS.2025.3594751.pdf` (downloaded by Marco; IEEE blocks automated access) | Giordano Orsini, Ferone, Inno, Casolaro, Maratea, *Flow Matching Posterior Estimation for Simulation-Based Atmospheric Retrieval of Exoplanets*, IEEE Access 13 (2025), doi:10.1109/ACCESS.2025.3594751 (no arXiv version) | FMPE on the ADC 2023 data, conditioned on per-bin σ and auxiliary planet data; broad calibration comparison (NLL, ENCE, QCE, TARP, joint coverage) against NS, MC dropout, a Gaussian ensemble and NSF. |

## Uncertainty from finite training data: ensembles, amplification, validation (`papers/uq/`, added 2026-12-01)
Mostly particle physics / statistics, not SBI: how much a network trained on N samples knows, and how to quantify it. Each has a summary in `summaries/`.
| File | Paper | Why relevant |
|---|---|---|
| `uq/Watts2024_InformationLimitDataAmplification_2412.18041.pdf` | Watts, Crow, *An information theoretic limit to data amplification*, arXiv:2412.18041 | A generative model trained on N events gives at most ≈ √N × N useful events (2 log N_gen / log N_train ≤ 3); resolution stays that of the training set. Background for σ_stat ∝ 1/√N. |
| `uq/Benevedes2025_WifiEnsemblesFrequentistDensityRatios_2506.00113.pdf` | Benevedes, Thaler, *Frequentist Uncertainties on Neural Density Ratios with w_i f_i Ensembles*, arXiv:2506.00113 | Ensemble with fitted combination weights + sandwich covariance → calibrated frequentist error bars on (neural-ratio-estimation) density ratios; an equal-weight ensemble is biased and under-covers. SBI-adjacent. |
| `uq/Bahl2025_ForecastingGenerativeAmplification_2509.08048.pdf` | Bahl, Diefenbacher, Elmer, Plehn, Spinner, *Forecasting Generative Amplification*, arXiv:2509.08048 | Amplification factor from the BNN / ensemble spread (σ_model vs binomial σ_stat) and from a KS test; plain ensembles without repulsion "for large enough training sets"; spread too optimistic where data are sparse. |
| `uq/Badaracco2026_UncertaintyAwareValidationGenerativeModels_2610.37398.pdf` | Badaracco, Benevedes, Reissel, Harris, Grosso, *An end-to-end framework for uncertainty-aware validation of generative models*, arXiv:2610.37398 | Fitted densities fail goodness-of-fit tests once N_test ≳ N_train; profiling the fit uncertainty (GMM + Fisher information, composite null) fixes it; an ensemble of flows captures only part of the fit uncertainty. Model bias vs statistical uncertainty. |

## Networks that learn their own error bar (`papers/uq/`; reading list of the slides, added 2026-11-26)
| File | Paper | Why relevant |
|---|---|---|
| (not downloaded: no arXiv version; doi:10.1109/ICNN.1994.374138, checked with Crossref) | Nix, Weigend, *Estimating the mean and variance of the target probability distribution*, Proc. IEEE ICNN 1994, vol. 1, pp. 55–60 | Origin of the heteroscedastic Gaussian NLL: one network predicts mean and variance. Slides, reading list. |
| `uq/Kendall2017_WhatUncertaintiesBayesianDL_1703.04977.pdf` | Kendall, Gal, *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?*, NeurIPS 2017 | Aleatoric vs. epistemic, with learned variance + MC dropout; the standard reference for the two names. |
| `uq/Seitzer2022_PitfallsHeteroscedasticUncertainty_2203.09168.pdf` | Seitzer, Tavakoli, Antic, Martius, *On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks*, ICLR 2022 | What goes wrong when training with the Gaussian NLL (poorly fitted regions get large σ and are neglected); proposes the β-NLL. |

## Ensembles and repulsive ensembles (`papers/uq/`; slice 002)
| File | Paper | Why relevant |
|---|---|---|
| `uq/Lakshminarayanan2017_DeepEnsembles_1612.01474.pdf` | Lakshminarayanan, Pritzel, Blundell, *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS 2017 | Our current method: heteroscedastic NLL plus a deep ensemble, combined by mixture moment matching. |
| `uq/DAngelo2021_RepulsiveDeepEnsemblesAreBayesian_2106.11642.pdf` | D'Angelo, Fortuin, *Repulsive Deep Ensembles are Bayesian*, NeurIPS 2021 | **Core method.** Wasserstein gradient flow with KDE/SGE/SSGE estimators, in weight and function space; median-heuristic RBF kernel. |
| `uq/DAngelo2021_SteinVariationalNNEnsembles_2106.10760.pdf` | D'Angelo, Fortuin, Wenzel, *On Stein Variational Neural Network Ensembles* | SVGD-style ensembles in weight/function space; alternative update rules and comparisons. |
| `uq/LiuWang2016_SVGD_1608.04471.pdf` | Liu, Wang, *Stein Variational Gradient Descent*, NeurIPS 2016 | Origin of kernelized particle updates and the median heuristic. |
| `uq/Wang2019_FunctionSpaceParticleOptimization_1902.09754.pdf` | Wang, Ren, Zhu, Zhang, *Function Space Particle Optimization for BNNs*, ICLR 2019 | Function-space repulsion evaluated on mini-batch measurement points. |
| `uq/Shi2018_SpectralSteinGradientEstimator_1806.02925.pdf` | Shi, Sun, Zhu, *A Spectral Approach to Gradient Estimation for Implicit Distributions*, ICML 2018 | SSGE estimator: optional alternative to KDE, and a way to get function-space prior gradients. |
| `uq/Trinh2024_FoRDE_InputGradientSpaceParticleInference_2306.02775.pdf` | Trinh et al., *Input-gradient space particle inference for NN ensembles* (FoRDE), ICLR 2024 | Repulsion on input gradients; an alternative "space" for repulsion (ablation idea). |

## Physics applications and uncertainty evaluation (`papers/uq/`; slice 002 evaluation protocol)
| File | Paper | Why relevant |
|---|---|---|
| `uq/Bahl2025_SurrogateAmplitudesCalibratedUncertainties_2412.12069.pdf` | Bahl, Elmer, Favaro, Haussmann, Plehn, Winterhalder, *Accurate Surrogate Amplitudes with Calibrated Uncertainties*, SciPost Phys. Core 8 (2025) 073 | **Closest setup:** heteroscedastic loss with function-space repulsive ensembles (loss Eq. 24, β=1, repulsion in log-likelihood space). Defines systematic, statistical and scaled pulls. |
| `uq/Bahl2026_AmplitudeUncertaintiesEverywhereAllAtOnce_2509.00155.pdf` | Bahl, Elmer, Plehn, Winterhalder, *Amplitude Uncertainties Everywhere All at Once*, SciPost Phys. 20 (2026) 083 | Two findings: β has little effect once N_train is large, and averaging member σ's is miscalibrated when model error dominates data noise. Proposes a globally learned σ_syst for the ensemble mean. |
| `uq/Butter2026_KnowWhatYouDontFlow_2608.21509.pdf` | Butter, Diefenbacher, Plehn, Vogel, *Know What You Don't Flow*, arXiv:2608.21509 | Not for the flows. We use its **evaluation methods**: pulls globally and in slices, coverage c_γ and calibration curves, injected-noise scans (systematics), N_train scans (statistics, σ_stat ∝ 1/√N), learning-rate systematics. |
