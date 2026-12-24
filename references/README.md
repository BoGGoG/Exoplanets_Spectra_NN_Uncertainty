# References

PDFs in `papers/` (local only, gitignored; re-download from arXiv by ID). File names: `<FirstAuthor><Year>_<ShortTitle>_<arXivID>.pdf`
(papers without an arXiv ID: DOI with `/` replaced by `-`). Add new papers here with one line on why they matter for this project.

**Folders:** `papers/sbi/` = simulation-based inference (full posteriors from simulations; exoplanet retrieval); `papers/retrieval/` = conventional retrieval, binning and code comparisons (slice 007); `papers/ml/` = set and attention encoders (slice 007); `papers/uq/` = everything on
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

## Slice 007 literature check (binning-independent plan; added 2026-12-03)
All † references of `docs/plans/BinningIndependent.tex`, checked against the full text (or the abstract, where marked), plus related work found in a
search for variable-length / layout-flexible encoders. Each has a summary in `summaries/`.

### Binning, retrieval comparisons, fixed-grid neural retrieval (`papers/retrieval/`)
| File | Paper | Why relevant |
|---|---|---|
| `retrieval/Davey2024_SpectroscopicBinningRetrievals_2407.09296.pdf` | Davey, Yip, Al-Refaie, Waldmann, *The effect of spectroscopic binning on atmospheric retrievals*, MNRAS 536, 2618 (2025), doi:10.1093/mnras/stae2731 | R–σ grid of TauREx retrievals of simulated WASP-39b PRISM: marginal widths settle above R ≈ 100, correlations only above R ≈ 500. Binning changes joint posteriors. |
| `retrieval/Schmidt2025_K218bReanalysis_NIRISS_NIRSpec_2501.18477.pdf` | Schmidt, MacDonald, et al., *A comprehensive reanalysis of K2-18 b's JWST NIRISS+NIRSpec transmission spectrum*, AJ 170, 298 (2025) | 60 data treatments: marginal DMS evidence only at R ≈ 100–200 and with one pipeline. Real case of resolution changing a detection. |
| (not downloaded: A&A blocks automated access, no arXiv version; doi:10.1051/0004-6361/202557718) | Fernández-Rodríguez, Morello, Tan, Pallé, Swain, et al., *The atmospheric composition of the sub-Neptune K2-18b and insights into its formation*, A&A 710, A375 (2026) | 12 spectrum versions (binning, limb darkening, spot correction, error inflation, offsets). Summary from the abstract only. |
| `retrieval/ArdevolMartinez2022_CNNAlternativeBayesianRetrievals_2203.01236.pdf` | Ardévol Martínez, Min, Kamp, Palmer, *Convolutional neural networks as an alternative to Bayesian retrievals for interpreting exoplanet transmission spectra*, A&A 662, A108 (2022) | CNN with full-covariance Gaussian output vs MultiNest; names the fixed wavelength grid and fixed noise as the main limits. |
| `retrieval/Pagliaro2026_Exoformer_TransformerPriorsRetrieval_2603.27623.pdf` | Pagliaro, Zingales, Piotto, Giovannini, Mantovan, *Exoformer*, A&A 709, A17 (2026) | Transformer priors for TauREx; fixed 515-point grid, observations interpolated onto it (limitation named). |
| `retrieval/Barstow2020_ComparisonRetrievalTools_2002.01063.pdf` | Barstow, Changeat, Garland, Line, Rocchetto, Waldmann, *A comparison of exoplanet spectroscopic retrieval tools*, MNRAS 493, 4884 (2020) | TauREx/NEMESIS/CHIMERA cross-retrievals: 20–40 ppm model differences, several-σ errors at 30 ppm error bars. Plan appendix. |
| `retrieval/Barstow2022_ArielRetrievalChallenge_2203.00482.pdf` | Barstow, Changeat, Chubb, Cubillos, Edwards, MacDonald, Min, Waldmann, *A retrieval challenge exercise for the Ariel mission*, Exp. Astron. 53, 447 (2022) | Five codes on the same synthetic Ariel spectra, good agreement. Plan appendix. |
| `retrieval/Niraula2022_OpacityChallenge_2209.07464.pdf` | Niraula, de Wit, Gordon, Hargreaves, Sousa-Silva, Kochanov, *The impending opacity challenge in exoplanet atmospheric characterization*, Nat. Astron. 6, 1287 (2022) | Nine opacity models: good fits with > 5σ biases, 0.5–1 dex accuracy wall. Plan appendix. |
| `retrieval/LecavelierDesEtangs2008_RayleighHD189733b_0802.3228.pdf` | Lecavelier des Etangs, Pont, Vidal-Madjar, Sing, *Rayleigh scattering in the transit spectrum of HD 189733b*, A&A 481, L83 (2008), doi:10.1051/0004-6361:200809388 | Eq. 1, z(λ) = H ln(ξσ(λ)…): the apparent radius grows with H × log opacity. The Stage 0a toy r + a f is its weak-band limit; Stage 0b keeps the log (added 2026-12-08). |
| `retrieval/Carnall2017_SpectRes_1705.05165.pdf` | Carnall, *SpectRes: A Fast Spectral Resampling Tool in Python*, arXiv:1705.05165 (2017) | Flux-conserving rebinning (bin value = average over the bin), the operator of our toy and of our WASP-39b rebinning (added 2026-12-08). |
| (not downloaded: book; doi:10.1007/978-0-387-45528-0) | Bishop, *Pattern Recognition and Machine Learning*, Springer (2006) | Sec. 3.3.1, eqs. 3.50–3.51: posterior of Bayesian linear regression, the exact Stage 0a posterior (added 2026-12-08). |

PLATON (no paper checked): `transit_depth_calculator.py` (devel branch, read 2026-12-03) bins user-given intervals as the **stellar-spectrum-weighted**
average of the depths on its grid; the binned wavelength is the mean of the grid points inside the bin.

### Set and attention encoders (`papers/ml/`)
| File | Paper | Why relevant |
|---|---|---|
| `ml/Wagstaff2019_LimitationsFunctionsOnSets_1901.09006.pdf` | Wagstaff, Fuchs, Engelcke, Posner, Osborne, *On the limitations of representing functions on sets*, ICML 2019 | Sum decomposition is exact iff the latent dimension ≥ the maximum set size. Deep Sets code length. |
| `ml/Lee2019_SetTransformer_1810.00825.pdf` | Lee, Lee, Kim, Kosiorek, Choi, Teh, *Set Transformer*, ICML 2019 | Attention pooling (PMA) and inducing points (ISAB). |
| `ml/Devlin2019_BERT_1810.04805.pdf` | Devlin, Chang, Lee, Toutanova, *BERT*, NAACL 2019 | [CLS] summary token. |
| `ml/Dosovitskiy2021_ViT_2010.11929.pdf` | Dosovitskiy et al., *An image is worth 16x16 words (ViT)*, ICLR 2021 | Class token + MLP head; drawing convention of plan Fig. 5 c2. |
| `ml/Jaegle2021_Perceiver_2103.03206.pdf` | Jaegle, Gimeno, Brock, Zisserman, Vinyals, Carreira, *Perceiver*, ICML 2021 | Latent cross-attention, cost linear in input length; Fourier position features. |
| `ml/Islam2026_OmniSpectra_2601.15351v2.pdf` | Islam, Xia, Bolton, Fox, *OmniSpectra*, arXiv:2601.15351v2 | Wavelength-native spectral foundation model (continuous log λ, rotary encoding), 8 surveys, no resampling. |

### Layout-flexible SBI and misspecification (`papers/sbi/`)
| File | Paper | Why relevant |
|---|---|---|
| `sbi/Khan2026_NEXONN_TransformerNPEWASP39b_2611.23818.pdf` | Khan, Majumdar, Patra, Deka, Dewan, Ghosh, Meena, *NEXONN*, arXiv:2611.23818 | **Closest exoplanet precedent:** tokens (λ, depth, σ) per point, Transformer + flow, WASP-39b; but one model per data set, no width, no held-out layouts. |
| `sbi/Kofler2025_DingoT1_FlexibleGWTransformers_2512.02968.pdf` | Kofler, Dax, Green, et al., *Flexible gravitational-wave parameter estimation with Transformers* (Dingo-T1), PRL 136, 251401 (2026) | **Same idea in GW physics:** one model for many detector / frequency configurations via token dropping; realistic masks beat uniform ones; resolution changes are future work. |
| `sbi/AsensioRamos2021_NeuralDopplerImagingTransformer_2108.09266.pdf` | Asensio Ramos, Díaz Baso, Kochukhov, *Approximate Bayesian neural Doppler imaging*, A&A 658, A162 (2022) | NPE with Transformer encoders over arbitrary wavelength samples and rotation phases. |
| `sbi/Wehenkel2025_RoPE_MisspecificationCalibration_2405.08719.pdf` | Wehenkel, Gamella, Sener, Behrmann, Sapiro, Jacobsen, Cuturi, *Addressing misspecification in SBI through data-driven calibration* (RoPE), ICML 2025 | OT + labelled calibration set. Plan appendix. |
| `sbi/Senouf2025_InductiveDomainTransfer_2508.15593.pdf` | Senouf, Wehenkel, Vincent-Cuaz, Abbé, Frossard, *Inductive domain transfer in misspecified SBI*, NeurIPS 2025 | Amortized RoPE with paired + unpaired data. Plan appendix. |
| `sbi/Jang2026_SPIN_DomainTransferUnlabeled_2605.05652.pdf` | Jang, Jeong, Choi, Kim, *Information-preserving domain transfer with unlabeled data in misspecified SBI* (SPIN), arXiv:2605.05652 | Unlabelled real data; benchmarks without spectra. Plan appendix. |
| `sbi/Chakravertty2026_MissingLatentRadiusAugmentedJWST_2610.02245.pdf` | Chakravertty, Raj, *A missing latent, not a missing simulator*, arXiv:2610.02245 | Amortized flow collapses on real WASP-39b until R_p is inferred; supports R_p as an output. |

## Novelty check of the paper ideas (added 2026-12-24; verdicts in `docs/notes/novelty_check_2026_12.md`)
| File | Paper | Why relevant |
|---|---|---|
| `sbi/Heraty2026_OpacityMarginalizationBrownDwarfNPE_2609.01665.pdf` | Heraty, *Amortized opacity marginalization*, arXiv:2609.01665 (preprint) | **Closest to idea 1:** coverage of single flows and 3-seed flow ensembles under simulator shift (brown-dwarf emission); ensembles help, do not repair it. |
| `sbi/Heim2026_AmoRET_AmortizedMultiTargetRetrievals_2612.06445.pdf` | Heim, Karchev, Lueber, Taylor, Fisher, Trotta, Heng, *AmoRET*, arXiv:2612.06445 | **Competitor of the any-binning network:** one network for six real hot Jupiters on a fixed grid; variable-length inputs announced as next step. |
| `uq/Steger2024_RepulsiveLastLayerEnsembles_2412.15758.pdf` | Steger, Knoll, Klein, Fröning, Pernkopf, *Repulsive last-layer ensembles*, arXiv:2412.15758 | **Principle of idea 3:** function-space repulsion works at unlabeled out-of-distribution inputs, not on the training data. |
| `sbi/Hermans2022_TrustCrisisSBI_2110.06581.pdf` | Hermans, Delaunoy, Rozet, Wehenkel, Begy, Louppe, *A trust crisis in SBI?*, TMLR 2022 | All SBI algorithms can be overconfident; ensembles raise coverage, no guarantee. In distribution only. |
| `sbi/Delaunoy2024_LowBudgetSBIBayesianNN_2408.15136.pdf` | Delaunoy, de la Brassinne Bonardeaux, Mishra-Sharma, Louppe, *Low-budget SBI with Bayesian NNs*, arXiv:2408.15136 | Function-space prior keeps NPE conservative from about ten simulations; baseline for idea 1. |
| `sbi/Laplante2026_DRO-NPE_ConservativePosteriorEstimation_2605.28516.pdf` | Laplante, Hikida, Dellaporta, Briol, Bharti, *DRO-NPE*, NeurIPS 2026 | Gradient penalty in the NPE loss against overconfidence; cheap baseline, no ensemble or shift test. |
| `uq/Cobb2019_EnsembleBayesianNNRetrieval_1905.10659.pdf` | Cobb, Himes, et al., *An ensemble of Bayesian neural networks for exoplanetary atmospheric retrieval*, AJ 158, 33 (2019) | **Ancestor of our method:** 5 dropout networks, Gaussian head, moment matching; no calibration test. |
| `sbi/Geffner2023_CompositionalScoreModeling_2209.14249.pdf` | Geffner, Papamakarios, Mnih, *Compositional score modeling for SBI*, ICML 2023 | Method of idea 2: add single-observation scores, sample with annealed Langevin dynamics. |
| `sbi/Waehner2026_AmortizedModelComparisonNRE_2611.38159.pdf` | Waehner, Cuesta-Lazaro, Muthukrishna, Glidden, Garraffo, *Beyond nested sampling*, arXiv:2611.38159 | Amortized Bayes factors for exoplanets with an ensemble of 5 ratio networks; flows misjudge tails. |
| `sbi/Tirapongprasert2026_TailedUniformTrainingOutsidePrior_2608.12470.pdf` | Tirapongprasert, Ho, *Don't cut corners*, arXiv:2608.12470 | NPE fails near the edge of the training box; simulations beyond the edge help, more data inside do not. |
| `uq/Grens2026_SafetyCageArielSpectroscopy_2609.13514.pdf` | Grens, Simões, Yip, Lueftinger, *A safety cage for ML in spectroscopy*, arXiv:2609.13514 | Trust indicators under a shift between two Ariel data sets, for light curve → spectrum (no retrieval). |
