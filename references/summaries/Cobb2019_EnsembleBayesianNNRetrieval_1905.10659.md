# Cobb, Himes et al. 2019: An ensemble of Bayesian neural networks for retrieval (plan-net)

Cobb*, Himes*, Soboczenski, Zorzan, O'Beirne, Baydin, Gal, Domagal-Goldman, Arney, Angerhausen (NASA FDL 2018; * equal contribution).
AJ 158, 33 (2019); arXiv:1905.10659. PDF: `../papers/uq/Cobb2019_EnsembleBayesianNNRetrieval_1905.10659.pdf`. Code: github.com/exoml/plan-net.
Summary written 2026-12-24 from the full text (appendix figures skimmed).

## In one sentence
First retrieval with Bayesian neural networks: **five MC-dropout networks with a full-covariance Gaussian head**, combined by moment matching; more accurate than a
random forest, wider posteriors than a single network, applied to WASP-12b.

## Setup
- 100,000 synthetic HST / WFC3 transmission spectra (Márquez-Neila 2018), **13 channels**, 50 ppm noise; T, H2O, HCN, NH3, gray cloud opacity.
  80,000 training (10,000 of them validation), 20,000 test.

## Method
- 4 dense layers of 1,024 units with concrete dropout; output: mean and Cholesky factor of the precision matrix; loss = multivariate Gaussian NLL.
- 30 dropout passes per network: only the **mean** of μ and L is used, so the spread between passes is dropped (from their Eqs. 1–3).
- Ensemble of 5: mean and covariance of the mixture (spread of the means + mean covariance), then one Gaussian. Same recipe as ours.

## Results
- Mean R²: ensemble 0.673, single network 0.673, random forest 0.651 (Table 1; the best single parameters differ in the third digit only).
- "More robust uncertainties" rests on examples (one test spectrum, WASP-12b), **not on a coverage or calibration test**.
- WASP-12b: T = 1142 ± 412 K, log H2O = −2.78 ± 0.43, consistent with the literature.

## Limitations
They say that variational networks underestimate uncertainty and that accurate uncertainties still need a sampler. **No off-data test, no scan of the training-set size.**

## Relevance for us
- The direct ancestor of our method (heteroscedastic Gaussian + ensemble + moment matching): must be cited; "ensembles for retrieval" is **not** new.
- It leaves the calibration questions of idea 1 open. Fills the "?" in Table 1 of the ideas note: N = 70,000–80,000, off the data: no.
