# Grens et al. 2026: A safety cage for machine-learning models in (Ariel) spectroscopy

Grens, Simões, Yip, Lueftinger (ML Analytics, TU Delft, King's College London, ESA). RASTI format, not yet accepted; arXiv:2609.13514 (v1).
PDF: `../papers/uq/Grens2026_SafetyCageArielSpectroscopy_2609.13514.pdf`. Summary written 2026-12-24 from Secs. 1–4, the start of 5 and the conclusions.

## In one sentence
A monitor next to the network decides **per prediction, without the truth**, whether to trust it (ensemble disagreement, out-of-domain detection, conformal intervals, influence
functions, ...), tested in domain and across two Ariel Data Challenge data sets.

## Setup
- Task: **light curves → transmission spectrum** (55 channels), *not* spectrum → atmosphere. Model: extreme learning machine (one random hidden layer, 5,000 units).
- Trained on ADC 2021 (realistic instrument noise), tested on ADC 2021 and 2019 (stellar and photon noise only): a shift of the noise, not of the planets.
- Score of an indicator: rank correlation with the true error; error left after rejecting the least trusted predictions.

## Results
- No single indicator is best everywhere; a combination (generalized mean, p = 3) is.
- Rejecting ≈ 20 % of the predictions lowers the relative error by ≈ 45 % (ADC 2021) and > 65 % (ADC 2019), the shape error by ≈ 35–40 %.
- Ensemble disagreement (relative to its size in training) ranks errors usefully: Spearman ≈ −0.6 for the relative error on both sets.

## Relevance for us
- Closest work on "does the model know when it is wrong?" in the Ariel community, from the group behind the data challenges. It **ranks** predictions; it does not ask whether
  **error bars** are honest, and it does no retrieval. Idea 1 must cite it.
- Supports using our member disagreement as an out-of-range flag; its rejection curves are a useful extra figure.
