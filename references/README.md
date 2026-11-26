# References

PDFs in `papers/` (local only, gitignored; re-download from arXiv by ID). File names: `<FirstAuthor><Year>_<ShortTitle>_<arXivID>.pdf`.
Add new papers here with one line on why they matter for this project.

## Baseline / application
| File | Paper | Why relevant |
|---|---|---|
| `Forestano2025_SupervisedMLUncertaintyExoplanets_2508.04982.pdf` | Forestano, Matchev, Matcheva, Unlu, *Supervised ML Methods with Uncertainty Quantification for Exoplanet Atmospheric Retrievals from Transmission Spectroscopy*, arXiv:2508.04982 | Same data/task; our comparison baseline (binned accuracy/precision plots, WASP-39b). |

## Networks that learn their own error bar (reading list of the slides, added 2026-11-26)
| File | Paper | Why relevant |
|---|---|---|
| (not downloaded: no arXiv version; doi:10.1109/ICNN.1994.374138, checked with Crossref) | Nix, Weigend, *Estimating the mean and variance of the target probability distribution*, Proc. IEEE ICNN 1994, vol. 1, pp. 55–60 | Origin of the heteroscedastic Gaussian NLL: one network predicts mean and variance. Slides, reading list. |
| `Kendall2017_WhatUncertaintiesBayesianDL_1703.04977.pdf` | Kendall, Gal, *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?*, NeurIPS 2017 | Aleatoric vs. epistemic, with learned variance + MC dropout; the standard reference for the two names. |
| `Seitzer2022_PitfallsHeteroscedasticUncertainty_2203.09168.pdf` | Seitzer, Tavakoli, Antic, Martius, *On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks*, ICLR 2022 | What goes wrong when training with the Gaussian NLL (poorly fitted regions get large σ and are neglected); proposes the β-NLL. |

## Ensembles and repulsive ensembles (slice 002)
| File | Paper | Why relevant |
|---|---|---|
| `Lakshminarayanan2017_DeepEnsembles_1612.01474.pdf` | Lakshminarayanan, Pritzel, Blundell, *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS 2017 | Our current method: heteroscedastic NLL plus a deep ensemble, combined by mixture moment matching. |
| `DAngelo2021_RepulsiveDeepEnsemblesAreBayesian_2106.11642.pdf` | D'Angelo, Fortuin, *Repulsive Deep Ensembles are Bayesian*, NeurIPS 2021 | **Core method.** Wasserstein gradient flow with KDE/SGE/SSGE estimators, in weight and function space; median-heuristic RBF kernel. |
| `DAngelo2021_SteinVariationalNNEnsembles_2106.10760.pdf` | D'Angelo, Fortuin, Wenzel, *On Stein Variational Neural Network Ensembles* | SVGD-style ensembles in weight/function space; alternative update rules and comparisons. |
| `LiuWang2016_SVGD_1608.04471.pdf` | Liu, Wang, *Stein Variational Gradient Descent*, NeurIPS 2016 | Origin of kernelized particle updates and the median heuristic. |
| `Wang2019_FunctionSpaceParticleOptimization_1902.09754.pdf` | Wang, Ren, Zhu, Zhang, *Function Space Particle Optimization for BNNs*, ICLR 2019 | Function-space repulsion evaluated on mini-batch measurement points. |
| `Shi2018_SpectralSteinGradientEstimator_1806.02925.pdf` | Shi, Sun, Zhu, *A Spectral Approach to Gradient Estimation for Implicit Distributions*, ICML 2018 | SSGE estimator: optional alternative to KDE, and a way to get function-space prior gradients. |
| `Trinh2024_FoRDE_InputGradientSpaceParticleInference_2306.02775.pdf` | Trinh et al., *Input-gradient space particle inference for NN ensembles* (FoRDE), ICLR 2024 | Repulsion on input gradients; an alternative "space" for repulsion (ablation idea). |

## Physics applications and uncertainty evaluation (slice 002 evaluation protocol)
| File | Paper | Why relevant |
|---|---|---|
| `Bahl2025_SurrogateAmplitudesCalibratedUncertainties_2412.12069.pdf` | Bahl, Elmer, Favaro, Haussmann, Plehn, Winterhalder, *Accurate Surrogate Amplitudes with Calibrated Uncertainties*, SciPost Phys. Core 8 (2025) 073 | **Closest setup:** heteroscedastic loss with function-space repulsive ensembles (loss Eq. 24, β=1, repulsion in log-likelihood space). Defines systematic, statistical and scaled pulls. |
| `Bahl2026_AmplitudeUncertaintiesEverywhereAllAtOnce_2509.00155.pdf` | Bahl, Elmer, Plehn, Winterhalder, *Amplitude Uncertainties Everywhere All at Once*, SciPost Phys. 20 (2026) 083 | Two findings: β has little effect once N_train is large, and averaging member σ's is miscalibrated when model error dominates data noise. Proposes a globally learned σ_syst for the ensemble mean. |
| `Butter2026_KnowWhatYouDontFlow_2608.21509.pdf` | Butter, Diefenbacher, Plehn, Vogel, *Know What You Don't Flow*, arXiv:2608.21509 | Not for the flows. We use its **evaluation methods**: pulls globally and in slices, coverage c_γ and calibration curves, injected-noise scans (systematics), N_train scans (statistics, σ_stat ∝ 1/√N), learning-rate systematics. |
