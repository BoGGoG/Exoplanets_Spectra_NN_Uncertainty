# Results log

Append-only. For each entry: date, what was run (run dir), data size, seeds, metric
definitions, numbers, and caveats. Newest at the bottom.

---

## 2025-08 to 2025-10: classical deep ensembles (CNNTimeSeriesRegressor)
_Recomputed 2026-11-11 from the saved `test_predictions/ensemble_predictions.npz` files
against `labels_test.csv` (n_test = 21,178). Metrics are in original units. Ensemble mean = mean of member mus;
total var = mean(sigma^2) + var(mu). cov1s = fraction of test points with |mean - y| <= total std
(ideal for a calibrated Gaussian: 0.683). epi/ale = sqrt(mean epistemic var / mean aleatoric var)._

Caveat: the label scaler used at prediction time was hard-coded in the inference script and swapped
by hand, so it may not match every ensemble. 2025_09_10/ensemble_5 (not in the table) was trained on only
5,000 events (`n_events = 5000` in its config), which explains its poor metrics.

| Ensemble | M | RMSE T [K] | H2O | CO2 | CH4 | CO | NH3 | cov1s range | epi/ale range |
|---|---|---|---|---|---|---|---|---|---|
| 2025_08_27/ensemble_2 (in_length 50) | 10 | 82.7 | 0.182 | 0.066 | 0.166 | 0.070 | 0.273 | 0.93-1.00 | 0.11-0.32 |
| 2025_09_10/ensemble_2 | 15 | **68.7** | **0.150** | **0.042** | **0.144** | **0.044** | **0.240** | 0.93-1.00 | 0.08-0.16 |
| 2025_09_10/ensemble_3 | 10 | 68.9 | 0.151 | 0.043 | 0.144 | 0.045 | 0.241 | 0.93-1.00 | 0.07-0.13 |
| 2025_09_10/ensemble_4 | 10 | 69.1 | 0.172 | 0.069 | 0.201 | 0.078 | 0.275 | 0.82-0.97 | 0.08-0.18 |
| 2025_09_15_InputNoise/ensemble_2 | 10 | 76.2 | 0.309 | 0.091 | 0.201 | 0.150 | 0.379 | 0.90-1.00 | 0.05-0.07 |

Observations:
- Best ensembles: 2025_09_10/ensemble_2 and ensemble_3.
- **Uncertainties are over-conservative.** 1-sigma coverage is about 0.93-0.997 instead of 0.683.
- Epistemic uncertainty is small, about 10-30% of the aleatoric std. This motivates slice 002 (repulsive ensembles).
- Input-noise training worsens RMSE and reduces the epistemic fraction further.

## 2025-10-02: QRNN comparison (`runs/2025_10_02_QRNNComp`)
_Extracted 2026-11-11 from the TensorBoard logs. n_load_train = 5,000 (80/20 train/val), 100 epochs, Adam lr 1e-3,
one seed unless noted. Metrics are on standardized targets: NLL = Gaussian NLL summed over 6 targets;
MSE averaged over targets; RMSE = sqrt(MSE)._

| Model | quantum part | test NLL | test MSE | test RMSE |
|---|---|---|---|---|
| QNN_06 (own QRNN circuit, 6 qubits) | trained | -3.47 | 0.294 | 0.54 |
| QNN_07 (QGRU, 6 qubits) | **random, untrained (bug)** | -6.72 | 0.216 | 0.46 |
| QNN_07_NoQ (classical GRU) | none | **-8.71** | **0.066** | **0.26** |
| QNN_06_NoSigma (RMSE loss) | trained | – | – | 0.46 (best val) |
| QNN_07_NoSigma_NoQ (RMSE loss, 6 seeds) | none | – | – | 0.219-0.237 |

Conclusion so far: the classical GRU clearly beats both quantum variants. The QGRU numbers are invalid
because its quantum weights were never trained. Slice 003 reruns the comparison.

## 2026-11-11: slice 002 Phase A: JAX port validated; old ensembles re-evaluated with the full pull protocol
_Env `exoplanets-jax`; code `source_jax/`. n_train = 67,768 (shared split `train_val_indices.npz`),
n_val = 16,941, n_test = 21,178. NLL in standardized units = training loss (sum over 6 targets, mean over
samples, no constants). RMSE in original units. Pulls: Bahl et al. 2025 Sec. 2.4 (`source_jax/eval/metrics.py`);
a calibrated model has pull std 1._

**Port equivalence** (`tests_jax/test_cnn.py`): `ensemble_2/CNNTimeSeriesRegressor_0.ckpt` loaded into Equinox
gives the PyTorch outputs to 1e-9 in float64 on 2,048 test spectra. In float32 both frameworks deviate from float64
by up to ~3e-3 (ill-conditioned normalization of nearly flat spectra, see IDEAS), equally.

**Single model, JAX vs PyTorch** (`runs/2026_11_11_jax_single/out/seed0`, seed 0, 150 epochs, no SWA, best epoch 122):

| | val NLL | test NLL | RMSE T [K] | H2O | CO2 | CH4 | CO | NH3 |
|---|---|---|---|---|---|---|---|---|
| JAX seed 0 | -17.783 | -17.851 | 69.03 | 0.151 | 0.043 | 0.143 | 0.045 | 0.240 |
| PyTorch ensemble_2 members (mean ± std, n=15) | -17.745 ± 0.014 | -17.813 ± 0.015 | 69.07 ± 0.41 | 0.152 | 0.043 | 0.145 | 0.045 | 0.242 |

Training time: 711 s on the RTX 4090 (shared GPU). Conclusion: the JAX port trains as well as PyTorch.

**Old ensembles re-predicted** through the port with the label scaler recomputed from the data
(`$JPY -m source_jax.eval.torch_ensemble`, outputs in `runs/2025_09_10/out/ensemble/ensemble_{2,3}/test_predictions/jax_repredict/`).
Moment matching (σ²_stat = Var μ_i with ddof 0, σ²_syst = mean σ²_i). Test set, ensemble_2 (M = 15):

| | T | H2O | CO2 | CH4 | CO | NH3 |
|---|---|---|---|---|---|---|
| RMSE | 68.74 | 0.150 | 0.042 | 0.144 | 0.044 | 0.240 |
| coverage 68.3% | 0.997 | 0.963 | 0.989 | 0.976 | 0.969 | 0.930 |
| total pull std | 0.28 | 0.42 | 0.31 | 0.35 | 0.43 | 0.51 |
| syst pull std (Eq. 33) | 0.28 | 0.43 | 0.32 | 0.35 | 0.44 | 0.51 |
| stat pull std (Eq. 36) | 2.8 | 3.5 | 2.7 | 3.8 | 3.1 | 5.5 |
| σ_stat/σ_syst | 0.08 | 0.13 | 0.13 | 0.10 | 0.15 | 0.10 |

Reading: σ_syst is 2–3.5× too large (syst pull std 0.28–0.51) and σ_stat is 3–5× too small (stat pull std 2.7–5.5).
The total is dominated by σ_syst, hence the over-coverage. This is the model-error-dominated regime of Bahl et al. 2026
(noise-free simulated spectra): the heads' σ² absorbs the model error of one member, while the ensemble mean
has a smaller error.

Caveats found:
- **ensemble_3 is not independent of ensemble_2:** members 2, 3, 4, 8, 9 have identical weights (same seeds 1234+i,
  same config); the other five differ only because swa_start = 160 vs 130. Do not use it as a second seed.
- The saved `ensemble_predictions.npz` files order members by `os.listdir`; after matching members they agree with
  the re-prediction to <= 1.1 K (float32 rounding), and the ensemble metrics are identical.

**Combination variants on ensemble_2** (same predictions; (d) scale fitted on **validation**, applied to test;
`source_jax/eval/metrics.py`: `combine(method, var_scale)`, `fit_variance_scale`). Test set:

| variant | 68.3% coverage (T, H2O, CO2, CH4, CO, NH3) | 95.4% coverage | total pull std | calibration error |
|---|---|---|---|---|
| (a) mean (current) | 0.997 0.963 0.989 0.976 0.968 0.930 | 0.999–1.000 | 0.28–0.51 | 0.23–0.34 |
| (b) inverse-variance weighting (Bahl 2026 Eq. 35) | 0.769 0.608 0.688 0.748 0.528 0.578 | 0.79–0.95 | 0.96 1.44 1.07 1.21 1.45 1.79 | 0.01–0.10 |
| (a) + (d) variance scale | 0.749 0.752 0.738 0.800 0.710 0.749 | 0.93–0.96 | 0.94–1.02 | 0.02–0.09 |
| (b) + (d) | 0.751 0.763 0.743 0.808 0.714 0.763 | 0.93–0.95 | 0.94–1.01 | 0.03–0.10 |

Fitted σ²_tot scale for (a): k = 0.075 0.187 0.109 0.118 0.212 0.248 (σ factor 0.27–0.50). RMSE unchanged
(IVW mean: T 68.67 vs 68.74 K).

Reading:
- For T, k ≈ 1/M (= 0.067): the members' errors are nearly independent, so the error variance of the ensemble mean is
  ~σ²/M, which averaging σ² misses. This is Bahl 2026 Eq. 34. IVW contains the 1/M and is nearly calibrated for T and CO2
  without any fit; for the others it is over-confident (members' errors are correlated, ε_het < 1).
- After rescaling (pull std = 1), 95% coverage is right but 68% coverage is 0.71–0.81: the pulls are heavy-tailed
  (narrow core, wide tails). A global factor cannot fix the shape; a per-spectrum σ_syst (global head, Phase C2) is needed.

## 2026-11-11: slice 002 Phase B: jointly trained JAX deep ensemble (β = 0) vs PyTorch ensemble_2
_Run `runs/2026_11_11_jax_ensemble/out/beta0_seed0`: M = 10, jointly trained (vmap, same batches, per-member dropout
keys and grad clipping), 123 epochs, seed 0, best epoch per member by validation NLL (all 121–122).
Reference: PyTorch ensemble_2 (M = 15, re-predicted). Test set, n = 21,178; tool `source_jax.eval.report`._

| | JAX β=0 (M=10) | PyTorch ensemble_2 (M=15) |
|---|---|---|
| member val NLL (mean) | -17.746 | -17.745 |
| RMSE T [K] / H2O / CO2 / CH4 / CO / NH3 | 68.88 / 0.150 / 0.043 / 0.144 / 0.044 / 0.241 | 68.74 / 0.150 / 0.042 / 0.144 / 0.044 / 0.240 |
| (a) 68.3% coverage | 0.93–1.00 | 0.93–1.00 |
| (a) syst pull std | 0.29–0.51 | 0.28–0.51 |
| stat pull std (Eq. 36) | 3.1–7.1 | 2.8–5.5 |
| σ_stat/σ_syst | 0.07–0.12 | 0.08–0.16 |
| (b) IVW total pull std | 0.85–1.55 | 0.96–1.79 |
| (a+d) 68.3% / 95.4% coverage | 0.71–0.79 / 0.93–0.96 | 0.71–0.80 / 0.93–0.96 |

Training time 1,923 s for all 10 members (single model, 123 epochs, sequentially: ~10 × 580 s ≈ 97 min): ~3× faster.

Reading: the JAX deep ensemble reproduces the PyTorch one (accuracy, NLL, calibration; RMSE T 68.88 vs 68.74 is the
expected M = 10 vs 15 difference, cf. ensemble_3 with M = 10: 68.9). The members are somewhat **less diverse**
(σ_stat/σ_syst 0.07–0.12 vs 0.08–0.16, wider stat pulls), plausibly because jointly trained members see the same
batch order (PyTorch members had independent shuffles). This is the β = 0 baseline for the repulsion runs;
an independent-shuffle option would separate the two effects.

## 2026-11-11: slice 002 Phase B: repulsion β = 1 (space mu) vs β = 0
_Run `runs/2026_11_11_jax_ensemble/out/beta1_mu_seed0`: as beta0_seed0 but `train.beta=1`, `repulsion_space="mu"`
(fKDE, effective weight β/N_train ≈ 1.5e-5). M = 10, 123 epochs, seed 0, best epoch per member by validation NLL.
Test set, n = 21,178; tool `source_jax.eval.report`._

| | β = 0 | β = 1 (mu) |
|---|---|---|
| member val NLL (mean) | -17.746 | -17.753 |
| RMSE T [K] / H2O / CO2 / CH4 / CO / NH3 ((a) mean) | 68.88 / 0.150 / 0.043 / 0.144 / 0.044 / 0.241 | 68.79 / 0.149 / 0.043 / 0.144 / 0.044 / 0.240 |
| (a) total pull std | 0.28–0.51 | 0.29–0.51 |
| stat pull std (Eq. 36) | 3.1–7.1 | 3.2–7.3 |
| σ_stat/σ_syst ((a) mean) | 0.072–0.124 | 0.071–0.124 |
| (b) IVW total pull std | 0.85–1.55 | 0.87–1.55 |
| (a+d) total pull std | 0.92–1.02 | 0.92–1.02 |

Training time 1,704 s. Repulsion term ≈ 6.6, kernel bandwidth h ≈ 0.79 at the end.

Reading: β = 1 has no measurable effect (differences ≤ 0.1 K in T RMSE and ≤ 0.02 in pull std; a seed-to-seed
spread for the JAX ensembles is not measured yet). This is expected from
Bahl 2026 at N ≈ 68k. Larger β (100, 1000, 1e4, 1e5) are queued.

Note: `beta0_gsig_seed0` (global σ_syst head) finished training on 2026-11-11 (best member val NLL ≈ -17.75,
head -21.4), but the PC crashed before its outputs reached the disk (0-byte files). It is being re-run. Since then,
`run.py` / `save_ensemble` fsync their outputs. The re-run's first epochs differ from the crashed run at the 1e-3 level
(GPU nondeterminism; same seed, epoch 0 identical to float32 precision).

## 2026-11-11: slice 002 Phase B: global σ_syst head (C2) vs β = 0
_Run `runs/2026_11_11_jax_ensemble/out/beta0_gsig_seed0`: as beta0_seed0 plus `train.global_sigma=true` (one extra
network trained with λ_σ = M on NLL(sg(μ̄), σ²_global), Bahl 2026 Eqs. 36–37). M = 10, 123 epochs, seed 0, best epoch
per slot by validation NLL (all at 122). Test set, n = 21,178; tool `source_jax.eval.report`; (d) = one variance scale
per target fitted on the validation set. Ranges over the 6 targets (T, H2O, CO2, CH4, CO, NH3)._

| | β = 0, (a) mean | gsig, (a) mean | gsig, (a+d) | gsig, (b) IVW | gsig, (c) head | gsig, (c+d) |
|---|---|---|---|---|---|---|
| RMSE T [K] | 68.88 | 68.99 | = (a) | = (a) | = (a) | = (a) |
| total pull std | 0.28–0.51 | 0.30–0.51 | 0.93–1.01 | 0.89–1.54 | 0.65–0.90 | 0.92–1.01 |
| 68.3% coverage | 0.93–1.00 | 0.93–1.00 | 0.71–0.79 | 0.56–0.79 | 0.70–0.88 | **0.67–0.72** |
| 95.4% coverage | ≥ 0.999 | ≥ 0.999 | 0.93–0.95 | 0.83–0.96 | 0.96–0.996 | **0.94–0.96** |
| cal_err | 0.22–0.33 | 0.22–0.33 | 0.02–0.08 | 0.02–0.08 | 0.01–0.14 | **0.004–0.027** |
| ENCE | 0.53–0.71 | 0.54–0.70 | 0.20–0.50 | 0.20–0.62 | 0.13–0.36 | **0.12–0.25** |
| NLL T / NH3 | 3.854 / -1.293 | 3.857 / -1.293 | 3.106 / -1.594 | 3.117 / -1.321 | 3.124 / -1.796 | **3.019 / -1.841** |

Member val NLL -17.746 (= β = 0: the head does not affect the members, as tested); head val NLL -21.41. Training time
1,775 s (+4% vs β = 0 for the 11th network).

Reading: the global head gives the best per-spectrum uncertainties. With the validation scale, (c+d) is the best
variant on every target: NLL lower than (a+d) on all targets (largest gain for NH3, CH4, H2O), coverage within 0.03
of nominal, and ENCE roughly halved vs (a+d) (e.g. CO2 0.12 vs 0.20, NH3 0.21 vs 0.50). On its own, the head is
too wide by ~1.1–1.5× (pull std 0.65–0.90), so it still needs the scale (d) fitted on validation. Accuracy unchanged.
Only seed 0, no seed spread yet.

## 2026-11-11/12: slice 002 Phase B: β scan, repulsion in mu space (β = 0 … 1e5)
_Runs `runs/2026_11_11_jax_ensemble/out/beta{0_seed0, 1, 100, 1000, 1e4, 1e5}_mu_seed0`: M = 10, 123 epochs, seed 0,
fKDE repulsion on the standardized μ (weight β/N_train), best epoch per member by validation NLL. Test set,
n = 21,178; tool `source_jax.eval.report`; (d) = per-target variance scale fitted on validation. beta1e5 was
interrupted by a PC crash at epoch 43 and resumed from the epoch-39 checkpoint (first resumed run)._

| β | member val NLL | RMSE T [K] (a) | σ_stat/σ_syst T (a) | NLL T (a+d) | ENCE (a+d), 6 targets | rep / h at ep 122 | time [s] |
|---|---|---|---|---|---|---|---|
| 0 | -17.746 | 68.88 | 0.072 | 3.060 | 0.19–0.51 | 0 / – | 1,923 |
| 1 | -17.753 | 68.79 | 0.071 | 3.082 | 0.19–0.50 | 6.6 / 0.79 | 1,704 |
| 100 | -17.748 | 68.89 | 0.072 | 3.083 | 0.19–0.50 | 6.6 / 0.80 | 1,450 |
| 1000 | -17.755 | 68.13 | 0.074 | 3.062 | 0.19–0.49 | 6.6 / 0.81 | 1,432 |
| 1e4 | -17.572 | **99,589** | 2.9 | 3.806 | 0.18–0.49 | 13.3 / 7.8e6 | 1,553 |
| 1e5 | -14.950 | **3.3e7** | 5.7 | 5.027 | 0.19–0.52 | 13.5 / ~1e12 | 1,434 |

Other targets: β ≤ 1e4 leaves H2O/CO2/CH4/CO/NH3 unchanged (RMSE, pulls, coverage within ±0.01). β = 1e5 degrades
all of them (RMSE H2O 0.173 vs 0.150, NH3 0.264 vs 0.241; CO2 67,053 and CO 2,300 from outliers; NLL (a+d) worse by
0.3–1.6 per target).

Failure mode at β ≥ 1e4 (per member, test set): the repulsion is satisfied by a few members sending a small fraction
of spectra to absurd values, not by a moderate spread. β = 1e4: 4 of 10 members predict T ≈ 1e6 K for 2.6–3.7% of the
spectra (other members 0.13%, same as β = 0), while their median |error| stays 2.7 K; the ensemble of the other 6
members has RMSE T 68.81 K. β = 1e5: outlier members in T (member 5: 8.3% of spectra > 1000 K off), CO2 (member 0),
CO (members 6, 9); member 8 kept its epoch-39 weights (best val). The median-heuristic bandwidth h follows the
outliers (1e6–1e12), so the kernel stops constraining the bulk.

Reading: in mu space the fKDE repulsion is negligible up to β = 1000 (weight β/N ≈ 0.015) and then collapses into
outlier predictions instead of a calibrated spread; no β gives more σ_stat without breaking accuracy. Options:
a bounded / robust bandwidth (e.g. fixed h, or median over the bulk), repulsion in a bounded space (mu_logs2, loglik),
or β between 1000 and 1e4. Only seed 0.

## 2026-11-12/13: slice 002 Phase B: repulsion spaces loglik / mu_logs2 (β = 1e3, 1e4, 1e5) + seeds of loglik 1e4
_Runs `runs/2026_11_11_jax_ensemble/out/beta{1000,1e4,1e5}_{loglik,mulogs2}_seed0`, `beta1e4_loglik_seed{1,2}`: as the
mu scan (M = 10, 123 epochs). beta1000_loglik_seed0 was interrupted by a Windows Update restart at epoch 76 and resumed
from the epoch-74 checkpoint. Test set, n = 21,178; `source_jax.eval.report`; (d) = validation-fitted variance scale._

| run | member val NLL | RMSE T [K] / H2O / NH3 (a) | NLL (a+d) T / NH3 | ENCE (a+d) | σ_stat/σ_syst (a) |
|---|---|---|---|---|---|
| β = 0 (seed 0) | -17.746 | 68.88 / 0.150 / 0.241 | 3.060 / -1.594 | 0.19–0.51 | 0.07–0.12 |
| loglik 1e3 | -17.765 | 68.76 / 0.150 / 0.240 | 3.076 / -1.599 | 0.19–0.50 | 0.07–0.13 |
| **loglik 1e4, seed 0 / 1 / 2** | **-17.890 / -17.875 / -17.877** | 68.54–68.71 / 0.148–0.149 / 0.238–0.239 | 3.02–3.07 / -1.607 to -1.610 | 0.17–0.49 | 0.07–0.14 |
| loglik 1e5 | -17.285 | 69.79 / 0.159 / 0.245 | 3.309 / -1.474 | 0.16–0.41 | 0.14–0.43 |
| mu_logs2 1e3 | -17.754 | 68.67 / 0.150 / 0.240 | 3.080 / -1.598 | 0.19–0.49 | 0.07–0.13 |
| mu_logs2 1e4 | -17.724 | 68.63 / 0.152 / 0.242 | 3.091 / -1.599 | 0.18–0.49 | 0.07–0.13 |
| mu_logs2 1e5 | -15.296 | 3.4e7 / 46,044 / 67,345 | 4.888 / -0.097 | 0.21–0.73 | 0.24–6.3 |

Reading:
- **loglik β = 1e4 is the first setting that helps**, consistently over 3 seeds: member val NLL -17.88 ± 0.01 vs
  -17.746 (β = 0) and -17.746…-17.765 for all runs with negligible repulsion (a rough seed-like spread of ~0.01).
  Test effects are small but same-signed in all seeds: RMSE T -0.2 to -0.3 K, NH3/H2O/CH4 -1%, NLL (a+d) lower on
  4–5 of 6 targets. The ensemble spread (σ_stat) barely changes, so the gain is in the members' fit (regularization),
  not in more diversity. Caveat: β = 0 has only seed 0.
- loglik 1e5: stable (no outliers; h ≈ 530), spread up 2–5× for H2O/CH4/NH3, but some members get worse on single
  targets (e.g. H2O 0.20–0.23 vs 0.15) → accuracy and NLL worse.
- mu_logs2 behaves like mu: no effect up to 1e4, outlier collapse at 1e5 (members at ~1e5–1e8, h ≈ 4e12).

## 2026-11-24: CORRECTION to the 2026-11-11 and 2026-11-12/13 readings (no new training runs)
_Recomputed from saved predictions: PyTorch ensemble_2 (`runs/2025_09_10/out/ensemble/ensemble_2/test_predictions/jax_repredict`,
M = 15) and the JAX runs in `runs/2026_11_11_jax_ensemble/out` (M = 10). Test set, n = 21,178; k fitted on validation
(n = 16,941). Ranges over the 6 targets. Member quantities are pooled or averaged over members, correlations averaged
over member pairs. Most JAX numbers: `docs/slides/repulsive_ensembles/make_figures.py` -> `assets/numbers.json`;
the PyTorch column, Spearman, median and k rows: one-off check with `source_jax.eval.metrics`, not saved as a script._

**1. Origin of the over-wide σ.** Superseded: in "slice 002 Phase A", the explanation that the ensemble mean has a smaller
error than one member and, under "Combination variants", that the members' errors are nearly independent (k ≈ 1/M for T),
so that averaging σ² misses a factor 1/M. The tabulated numbers there stay valid. The data show instead:

| | PyTorch ensemble_2 | JAX β = 0, seed 0 |
|---|---|---|
| single-member pull std, (μ_i − y)/σ_i | 0.31–0.53 | 0.31–0.53 |
| ensemble total pull std, variant (a) | 0.28–0.51 | 0.28–0.51 |
| single-member 68.3% coverage | 0.92–0.99 | 0.92–0.99 |
| member error correlation, Pearson | 0.93–0.99 | 0.95–0.99 |
| member error correlation, Spearman | 0.73–0.88 | 0.78–0.90 |
| RMSE(μ̄) / mean member RMSE | 0.964–0.995 | 0.977–0.996 |
| median abs. error, ensemble / member | 0.80–0.92 | 0.89–0.96 |
| variance scale k, single member | 0.09–0.27 | 0.09–0.27 |
| variance scale k, ensemble (a) | 0.07–0.25 | 0.08–0.25 |

Reading: each member's σ is already about 2–3× too large, and averaging makes the errors only slightly smaller. The main
cause is therefore in the single networks, not in the combination. k ≈ 1/M for T is a coincidence: a single member
needs k ≈ 0.09 too (PyTorch and JAX), and the JAX ensemble with 1/M = 0.10 has k = 0.078. The approximate calibration
of IVW (b) for T and CO2 has the same origin. Averaging does reduce typical (median) errors by 4–20%, but RMSE is set
by the tails, which the members share.
Suspected cause, **not tested**: σ is learned in training mode (dropout 0.1, batch BatchNorm) and used in evaluation mode.
Consistent with this, JAX β = 0 at the last epoch has train NLL −15.30 vs validation NLL −17.75. Test: train without dropout.

**2. Gain of loglik β = 1e4.** Qualified: the "2026-11-12/13" reading "small but same-signed" test gains. They were measured
against one run (β = 0, seed 0). Comparison with all 7 runs without or with weak repulsion (β ≤ 1e3: beta0, beta0_gsig,
mu 1 / 100 / 1000, mu_logs2 1000, loglik 1000; all seed 0), changes relative to beta0_seed0:

| | 7 weak runs | loglik 1e4, seeds 0–2 |
|---|---|---|
| Δ member test NLL (standardized, sum over targets) | −0.019 … 0.000 | −0.143 … −0.128 |
| NLL (a+d), summed over targets (absolute) | −7.256 … −7.206 | −7.307 … −7.275 |
| Δ RMSE T [%] | −1.09 … +0.16 | −0.50 … −0.25 |
| Δ RMSE H2O [%] | −0.68 … 0.00 | −1.03 … −0.47 |
| Δ RMSE CO2 [%] | −0.57 … +0.06 | −1.22 … −0.50 |
| Δ RMSE CH4 [%] | −0.16 … +0.15 | −1.29 … −0.64 |
| Δ RMSE CO [%] | −0.89 … 0.00 | −1.64 … +1.24 |
| Δ RMSE NH3 [%] | −0.82 … 0.00 | −1.07 … −0.76 |

Reading: the NLL gain is confirmed on the test set (all 3 seeds outside the weak-run range). For RMSE only CH4 is clearly
better; H2O, CO2 and NH3 overlap the weak-run range, T lies inside it, CO has no consistent sign.
Caveat: the weak runs share seed 0, so their range probably underestimates the seed scatter; β = 0 seeds 1, 2 are still
missing.

## 2026-11-24: slice 005 motivation: dropout and the over-wide σ (checks on slice 002 members, no training)
_`runs/2026_11_24_nodropout/checks/{dropout_modes,kernel_spread}.py` on `runs/2026_11_11_jax_ensemble/out/beta0_seed0` (CPU)._
8,192 validation spectra: member pull std / 68% coverage 0.30–0.52 / 0.93–0.995 with dropout off (evaluation), 0.99–1.00 /
0.69–0.70 with dropout on and running BN; batch BN alone changes little (0.32–0.53). So σ was learned for dropout-noisy residuals;
BatchNorm is not the cause. This supersedes "suspected, not tested" in the correction entry above.
2,048 validation spectra in batches of 32: median member std of μ 7–9× larger in training mode than in evaluation (6.6–8.8 over the
targets), kernel bandwidth h 0.80 vs 0.019 (μ), 86 vs 0.55 (loglik): the slice 002 repulsion mostly acted on dropout noise,
so its β values do not carry over.

## 2026-11-24: slice 005 step 1: β = 0 without dropout, seeds 0–2
_Runs `runs/2026_11_24_nodropout/out/beta0_seed{0,1,2}`: as slice 002 (M = 10, 123 epochs, n_train = 67,768), `model.dropout = 0.0`
only change; 27–29 min each. Reference: slice 002 `beta0_seed0` (dropout 0.1, one seed). `checks/evaluate.py`; n_val = 16,941,
n_test = 21,178; ranges over the 3 seeds. Member val NLL: standardized, best epoch per member, mean over members.
Pulls, coverage: (a) mean of σ² + spread; (a+d) one variance factor per target fitted on validation._

| | dropout 0.1 (seed 0) | no dropout (seeds 0–2) |
|---|---|---|
| member val NLL | −17.746 | **−27.19 / −27.22 / −27.20** |
| best epochs | 121–122 | 119–122 |
| final epoch train / val NLL | −15.30 / −17.75 | −27.45…−27.40 / −27.19…−27.04 |
| member pull std (test, 6 targets) | 0.31–0.53 | **0.97–1.04** |
| member 68% coverage (test) | 0.92–0.99 | **0.65–0.71** |
| ensemble (a) pull std | 0.28–0.51 | 0.57–0.78 |
| ensemble (a) 68% coverage | 0.93–1.00 | 0.79–0.92 |
| ensemble (a+d) 68% coverage | 0.71–0.79 | 0.67–0.74 |
| ensemble (a+d) ENCE | 0.19–0.51 | 0.06–0.15 |
| RMSE T [K] | 68.9 | 58.3–59.0 |
| RMSE H2O / CO2 / CH4 | 0.150 / 0.043 / 0.144 | 0.090–0.091 / 0.018–0.019 / 0.102–0.104 |
| RMSE CO / NH3 | 0.044 / 0.241 | 0.017 / 0.164–0.167 |
| median \|error\| T [K] | 2.42 | 1.18–1.32 |
| σ_stat/σ_syst | 0.07–0.12 | 0.17–0.60 |
| stat pull std | 3.1–7.1 | 1.5–2.6 |
| member error correlation, Spearman | 0.78–0.91 | 0.41–0.64 |

Criteria of slice 005 (validation): NLL better in 3/3 seeds, best epoch in the last cycle, member val pull std 0.96–1.04 for all
targets: no step 2 (milder dropout) needed.

Reading:
- Without dropout the single members are calibrated on average and much more accurate (RMSE −15% T, −28 to −61% abundances).
- The **ensemble** (a) is still over-wide (pull 0.57–0.78). Now this *is* the combination effect of Bahl 2026 that the correction
  entry rejected for the dropout runs: the members' errors are only partly correlated, the mean is better than a member
  (RMSE 0.83–0.99×, median error 0.65–0.86×), but averaging σ² keeps the single-member width.
- One factor per target (a+d) calibrates well on average; per-spectrum ENCE improves from 0.19–0.51 to 0.06–0.15.
- σ_stat/σ_syst (β = 0) is 2.3–4.8× larger than with dropout, but still too small for the member error (stat pull 1.5–2.6).
- Caveats: simulated, noise-free spectra; whether the gain without dropout survives noisy or real spectra (WASP-39b) is open.
  The reference with dropout has one seed, but the difference (9.4 in NLL) is far beyond any seed scatter seen (≤ 0.04).

## 2026-11-25: slice 005 steps 3 and 4: loglik β scan and global head without dropout (seed 0)
_Runs `runs/2026_11_24_nodropout/out/beta{100,1000,1e4,1e5}_loglik_seed0` and `beta0_gsig_seed0` (M = 10, 123 epochs, n_train = 67,768, no dropout;
`beta1e4` interrupted after epoch 44 on 2026-11-24 and resumed 2026-11-25). `checks/evaluate.py`,
n_val = 16,941, n_test = 21,178, definitions as in step 1. β = 0: seeds 0–2 of step 1. The head numbers come from a one-off script that uses the
definitions of the notebook (section 8). **One seed per β and for the head.**_

| run | member val NLL | member pull std (test) | σ_stat/σ_syst (test) | RMSE T [K] | (a+d) ENCE |
|---|---|---|---|---|---|
| β = 0 (seeds 0–2) | −27.186 / −27.224 / −27.203 | 0.97–1.04 | 0.17–0.60 | 58.3–59.0 | 0.06–0.15 |
| β = 1e2 | −27.208 | 0.99–1.04 | 0.16–0.60 | 58.6 | 0.07–0.13 |
| β = 1e3 | −27.177 | 1.00–1.04 | 0.18–0.59 | 59.3 | 0.07–0.14 |
| β = 1e4 | −27.185 | 1.03–1.06 | 0.16–0.62 | 59.7 | 0.07–0.14 |
| β = 1e5 | **−25.961** | 1.11–1.23 | 0.22–9.8 | 56.8 | 0.09–0.18 |
| β = 0 + head | −27.211 | 1.00–1.04 | 0.17–0.60 | 60.2 | 0.07–0.14 |

Head run on the test set, ranges over the 6 targets (head-only: pull of the ensemble mean with σ² = head output, no spread):

| variant | pull std | 68% coverage | ENCE |
|---|---|---|---|
| (a) | 0.58–0.78 | 0.80–0.92 | 0.20–0.39 |
| (a+d) | 0.97–1.00 | 0.68–0.73 | 0.07–0.14 |
| (c) head + spread | 0.74–0.91 | 0.72–0.83 | 0.09–0.24 |
| (c+d) | 0.97–1.00 | 0.67–0.72 | **0.05–0.11** |
| head only | 1.05–1.15 | – | – |

Reading:
- **No β helps at seed 0.** Gains over β = 0 seed 0: +0.021, −0.009, −0.002, −1.23 (1e2, 1e3, 1e4, 1e5); the β = 0 seed spread is 0.04. The criterion
  (gain > spread, in 3 seeds) cannot be met from one seed; the largest gain (1e2) is about half the spread.
- **Up to 1e4 repulsion adds practically no spread:** σ_stat/σ_syst and the member error correlations stay within or close to the β = 0 range
  (largest change: NH3 at 1e4, 0.31 vs 0.29–0.30). At 1e4 the member pulls are slightly wider (1.03–1.06 vs 0.97–1.04).
- **β = 1e5 breaks members:** val NLL worse by 1.2, member pulls 1.11–1.23; members have bad outliers (member RMSE CO2 7.7 for one, NH3 9.9 for
  another, others ≤ 0.021 / ≤ 0.201; 740 test spectra with some member error > 5 in a non-T target), which makes σ_stat and the RMSE of CO2 and NH3 large.
- Single-member loss spikes in one early epoch (train NLL up to 3e4 at β = 1e3, 1.6e4 at 1e4, 3.4e5 in the head run) recovered; at 1e5 spikes up to
  3e6 in several early epochs.
- **Head:** (c+d) has lower ENCE than (a+d) of the same run for 5 of 6 targets (H2O slightly higher) and lower test NLL for all 6, also below
  all three β = 0 (a+d) seeds in ENCE for 5 of 6. The gain is small compared with dropout and rests on one seed. (c) alone is still
  1.1–1.4× too wide (pull 0.74–0.91; dropout run: 0.65–0.90), while the head alone is 5–15% too narrow: adding σ_stat on top over-corrects.

## 2026-11-25: slice 005 step 4: global head without dropout, seeds 0–2
_Runs `runs/2026_11_24_nodropout/out/beta0_gsig_seed{0,1,2}` (M = 10 + head, β = 0, 123 epochs, n_train = 67,768, no dropout; seeds 1, 2 trained 2026-11-25).
Definitions as in the entry above; n_val = 16,941, n_test = 21,178; factors fitted on validation. Paired numbers: notebook section 8 (`head_paired`).
Supersedes the one-seed head numbers of the entry above._

Member val NLL −27.211 / −27.190 / −27.205 (β = 0 without head: −27.186 / −27.224 / −27.203): the head does not change the members.

Test set, ranges over 3 seeds × 6 targets:

| variant | pull std | 68% coverage | ENCE |
|---|---|---|---|
| (a) | 0.56–0.78 | 0.79–0.92 | 0.18–0.40 |
| (a+d) | 0.95–1.01 | 0.67–0.74 | 0.07–0.14 |
| (c) head + spread | 0.71–0.91 | 0.69–0.85 | 0.06–0.28 |
| (c+d) | 0.94–1.00 | 0.66–0.73 | **0.05–0.13** |
| head only | 1.03–1.17 | – | – |

(c+d) against (a+d), same members, 18 seed × target pairs:

| | lower ENCE | lower NLL | mean Δ ENCE | mean Δ NLL per target |
|---|---|---|---|---|
| validation | 15 / 18 | 18 / 18 | −0.014 | −0.021 |
| test | 16 / 18 | 18 / 18 | −0.016 | −0.022 |

Reading:
- (c+d) improves the NLL for every target in every seed, and the ENCE in most pairs (test exceptions: H2O seed 0, NH3 seed 1). The gain is consistent but small:
  ENCE 0.016 lower on average where (a+d) has 0.07–0.14.
- (c) without the factor stays too wide (pull 0.71–0.91, 1.1–1.4×); the head alone is 3–17% too narrow.
- Validation is not independent for the factors (fitted there); the test numbers are the independent ones. The head is not needed for calibrated widths on average.

## 2026-11-25: slice 005: mean pull (bias) and tails without dropout
_Runs `runs/2026_11_24_nodropout/out/beta0_seed{0,1,2}`, (a+d), factors from validation; per-target mean of the pull (ensemble mean − truth)/σ_tot.
Found while making the pull histograms of the notes (`make_figures.py` section 13; pulls with dropout on / off from `checks/dropout_modes.py`)._

| | T | H2O | CO2 | CH4 | CO | NH3 |
|---|---|---|---|---|---|---|
| mean pull, test, seeds 0 / 1 / 2 | 0.18 / 0.08 / 0.25 | 0.16 / 0.08 / 0.15 | 0.28 / 0.22 / 0.32 | 0.28 / 0.28 / 0.31 | 0.02 / −0.01 / 0.08 | 0.17 / 0.17 / 0.18 |
| \|pull\| > 3, (a+d), seed 0 (Gaussian 0.27 %) | 0.32 % | 0.82 % | 0.63 % | 0.85 % | 0.96 % | 0.55 % |

- Mean pull is significant (chance ~0.007 per target at N = 21,178) and the same on validation; ensemble mean bias is ≤ 8 % of the RMSE. Pull widths (std) and
  coverage quoted earlier do not include it; the rms pull of (a+d) on validation is 1 by construction. Cause unknown.
- Tails heavier than Gaussian: 0.3–1.0 % beyond 3σ, largest |pull| 8–14.

## 2026-11-25: slice 005: loglik β = 3e4 and μ space β = 1e3, 1e4 without dropout (seed 0)
_Runs `runs/2026_11_24_nodropout/out/{beta3e4_loglik,beta1000_mu,beta1e4_mu}_seed0` (M = 10, 123 epochs, n_train = 67,768, no dropout). Criteria fixed beforehand
(slice 005 2026-11-25), validation only: (i) member val NLL ≤ −27.165; (ii) stat. pull width below β = 0 mean − range in ≥ 4 of 6 targets; (iii, μ) worst member
RMSE below 2 × the worst of the β = 0 seeds. Scripts as in the entries above; one seed each._

| run | member val NLL | (i) | stat. pull below threshold | (ii) | (iii) | member pull (test) |
|---|---|---|---|---|---|---|
| β = 0 (seeds 0–2) | −27.186 / −27.224 / −27.203 | | | | | 0.97–1.04 |
| loglik 3e4 | −27.123 | fail (by 0.042) | 4 of 6 | pass | – | 1.08–1.12 |
| μ 1e3 | −27.188 | pass | 2 of 6 | fail | pass | 1.00–1.04 |
| μ 1e4 | −27.016 | fail | 2 of 6 | fail | **fail** (CH4 4245, NH3 3074 dex) | 1.00–1.05 |

Stat. pull width on validation (T, H2O, CO2, CH4, CO, NH3): β = 0 mean 2.49 / 1.69 / 1.50 / 1.67 / 1.51 / 2.05; loglik 3e4 2.46 / 1.64 / 1.47 / 1.64 / 1.48 / 1.89;
μ 1e3 2.42 / 1.66 / 1.50 / 1.60 / 1.49 / 1.88; μ 1e4 2.45 / 1.68 / 1.49 / 1.55 / 1.51 / 1.90.

Reading:
- **None passes, so by the rule repulsion at full N_train is closed.** The nearest miss is loglik 3e4: it lowers the stat. pull widths by 1–8 % (pass on (ii)) but the NLL
  misses by 0.042, about the seed spread, and the members get slightly over-confident (pulls 1.08–1.12). One seed, so this is not a proof of no effect;
  the effect is small compared with what is needed (widths of 1.5–2.5 against 1).
- **Typical spread (median over validation spectra of σ_stat/σ_syst):** β = 0 0.49–0.64 (seeds 0–2); loglik 3e4 0.53–0.71, higher than all β = 0 seeds in all 6 targets; μ 1e3 as
  β = 0 (0.50–0.65). The rms-based ratio of the earlier tables is dominated by rare spectra: at μ 1e3 it rises for T, CH4, NH3 (0.34 vs 0.18–0.29) only because of a few
  spectra and members (T RMSE 61–67 K in 3 members).
- **μ space: no typical change at 1e3; at 1e4 it collapses again** (bandwidth h ends at 3.9e7, huge CH4 and NH3 outliers), the same failure
  as with dropout. A fixed or robust bandwidth is still untested.
- Spikes: loglik 3e4 and μ 1e3 only at epoch 8 (lr 8e-4); μ 1e4 at epochs 10, 41 and 59.

## 2026-11-25: slice 005: learning rate schedule tests (β = 0, no dropout)
_Runs `runs/2026_11_25_lr_schedule/out/*` (M = 10, n_train = 67,768, n_val = 16,941, n_test = 21,178). Reference: `runs/2026_11_24_nodropout/out/beta0_seed{0,1,2}`.
`checks/evaluate.py` of the run directory. Criteria fixed beforehand (slice 005 2026-11-25), validation only. Spike = any member with train NLL > 0 after epoch 0.
σ_stat/σ_syst: rms-based as in the earlier tables; "median" = median over spectra. Targets in the order T, H2O, CO2, CH4, CO, NH3._

| run | epochs | member val NLL | spikes (epoch) | member pull (val) |
|---|---|---|---|---|
| reference seeds 0 / 1 / 2 | 123 | −27.186 / −27.224 / −27.203 | 7 / – / – | 0.96–1.04 |
| `lr3e-4_seed0` (peak lr 3e-4) | 123 | −27.254 | – | 0.98–1.04 |
| `warmup10_seed0` | 130 | −27.276 | – | 0.99–1.03 |
| `cyc5_seed0 / 1 / 2` (one more cycle) | 198 | −27.920 / −27.844 / −27.825 | 5 / 7 / 19 | 1.04–1.11 |
| `onecos198_seed0` (one cosine) | 198 | −27.594 | 5, 6, 9–13, 16, 23 | 0.97–1.03 |

**Test 1 (spikes).** Neither setting spikes and neither is worse in NLL (0.07 and 0.09 better; `warmup10` trains 7 epochs longer). Weak evidence: one seed each, and spikes are
not reproducible (seed 0 spikes at epoch 7 in the reference and at epoch 5 in `cyc5`, seed 1 only in `cyc5`). The test RMSE is worse than `beta0_seed0`:
`lr3e-4` T 83.1 vs 58.7 K, CO2 0.032 vs 0.019, CH4 0.162 vs 0.104; `warmup10` T 69.1 K, CO2 0.026, CH4 0.119.

**Test 2 (convergence), validation:**

| | T | H2O | CO2 | CH4 | CO | NH3 |
|---|---|---|---|---|---|---|
| stat. pull width, β = 0 range | 2.40–2.54 | 1.68–1.71 | 1.49–1.51 | 1.62–1.69 | 1.50–1.52 | 2.03–2.09 |
| stat. pull width, `cyc5` range | 2.41–2.52 | **1.63–1.65** | 1.47–1.50 | 1.60–1.68 | **1.47–1.49** | **1.95–2.02** |
| σ_stat/σ_syst, β = 0 range | 0.18–0.21 | 0.36–0.37 | 0.37–0.42 | 0.26–0.29 | 0.58–0.61 | 0.28–0.29 |
| σ_stat/σ_syst, `cyc5` range | 0.16–0.19 | **0.38–0.39** | 0.37–0.43 | 0.26–0.28 | **0.62–0.65** | **0.30–0.31** |

(bold: all 3 seeds outside the β = 0 range.)

Reading:
- **3 of 6 targets leave the range (H2O, CO, NH3, the same three for both quantities); the rule needs 4. The schedule does not "change the picture"**, so loglik and μ at
  β = 1e4 are not repeated. The shifts are small (stat. pull −2 to −4 %, ratio +4 to +6 %).
- Not part of the rule: the median σ_stat/σ_syst rises by 6–8 % in 5 targets (all but T), in all 3 seeds. A ratio: it can also rise because σ_syst shrinks (next point).
- Longer training gains 0.62–0.73 in val NLL but starts to over-fit: final train / val NLL −28.45…−28.50 / −27.68…−27.91 (123 epochs −27.40…−27.45 / −27.04…−27.19), member pulls
  1.04–1.11 (over-confident). Test RMSE: T 58.5–60.9 (58.3–59.0), H2O 0.086–0.087 (0.090–0.091), CO2 unchanged within 0.001, CO 0.015–0.016 (0.017).
  Ensemble (a) stays too wide (val pull 0.59–0.79).
- One long cosine (one seed) has a worse NLL than `cyc5` (same 198 epochs; still 0.41 better than the reference), with nine spike epochs while lr is near 1e-3.
- Spikes also occur after a restart (`cyc5_seed2`, epoch 19, lr 6e-4) and in all seeds: the earlier statement (only epochs 7–8, only seed 0) does not hold.

## 2026-11-25: check of the dataset and the train / val / test split (no training)
_Ad-hoc scripts, not kept. Files: `data/cleaned_up_version/{spectra,labels}.csv`, `train_test_split/`. "T value" = `planet_temp` rounded to 1e-6 K.
Nothing was changed. Open points: IDEAS, section "Data and split"._

- 105,887 spectra, no NaN, no duplicate spectra or label rows. Train 67,768 / val 16,941 / test 21,178; no spectrum or label row is in two parts.
  sklearn `train_test_split(test_size=0.2, random_state=42)` reproduces the stored train + val and test files.
- **Planets are shared between the parts.** 6,301 distinct T values: 5,702 occur more than once (mostly 17–19 times), 599 once. Forestano et al. 2025 (2508.04982): about 5,900 planets,
  each with many random compositions, T = equilibrium temperature. The spread of log10(min. transit depth) within a T value is 0.006 (mean), 0.61 over all spectra.
  That equal T means the same planet is therefore an inference, there is no planet ID in the files. 99.5 % of the test rows and 99.4 % of the val rows have their T value in train
  (on average 11.1 training spectra per test spectrum).
- T overlap in the subsets of the planned N_train scan (`load_dataset(n_train=N)`, `subset_seed` 0):

| N_train | distinct T in train | test rows with T in train | val rows |
|---|---|---|---|
| 1,000 | 921 | 15.0 % | 15.1 % |
| 3,000 | 2,349 | 38.9 % | 39.4 % |
| 10,000 | 4,828 | 81.6 % | 81.7 % |
| 30,000 | 5,865 | 99.0 % | 99.1 % |
| 67,768 | 6,084 | 99.5 % | 99.4 % |

- Nearest neighbor on log spectra (k = 1): 19.9 % of the test rows get their exact T, RMSE T 404 K. With whole T groups held out (20 % of the T values, train = the rest, one seed)
  508 K. Different test sets and train sizes, and a crude model: says nothing about the size of the effect for our networks.
- **`bin_00` is missing from the training data.** `spectra.csv` has 52 bins; `load_spectra` (`source/IO.py`) reads it with `index_col=0`, so `bin_00` becomes the index and is
  not written to the split files (51 bins). WASP-39b inference drops the first bin as well (`x_obs[:, 1:]`), so the two are consistent.
  Correlation of `bin_00` with `bin_01`: 0.99996, median ratio 1.022.

## 2026-11-26: grouped split (by planet), seed 0: no effect of the planet overlap at full N_train
_Run: `runs/2026_11_25_grouped_split/out/grouped_seed0` (M = 10, β = 0, no dropout, 123 epochs; train / val / test 67,745 / 16,957 / 21,185 rows with disjoint T values, `split_seed` 42).
Interrupted by a power loss after epoch 35, resumed from the checkpoint. Evaluated with `checks/evaluate.py`, criteria in slice 005 (2026-11-25 19:59). "Same spectra" = the 4,297 rows
(1,142 planets) in the grouped test set and in the original test set: 99.6 % have their planet in the references' train part, 0 % in the grouped run's. References:
`runs/2026_11_24_nodropout/out/beta0_seed{0,1,2}`. Ratios = grouped / mean of the references, 95 % interval = planet bootstrap. Targets T, H2O, CO2, CH4, CO, NH3._

| | T | H2O | CO2 | CH4 | CO | NH3 |
|---|---|---|---|---|---|---|
| RMSE ratio | 1.02 | 1.00 | 1.03 | 0.93 | 0.91 | 0.99 |
| 95 % interval | 0.97–1.22 | 0.98–1.03 | 0.98–1.10 | 0.88–0.99 | 0.86–0.96 | 0.97–1.00 |
| median \|error\| ratio | 0.97 | 0.98 | 0.98 | 1.01 | 1.00 | 0.98 |
| member pull std, grouped (refs) | 1.06 (1.04–1.05) | 0.99 (0.99–1.01) | 0.97 (0.97–0.98) | 0.99 (0.97–0.99) | 1.02 (1.01–1.04) | 1.03 (1.01–1.03) |

- **(A) and (B) both fail: no evidence that recognizing planets helps our networks at full N_train.** The grouped run is as accurate on these spectra (CH4 and CO even 7–9 % better)
  and equally calibrated. σ_stat/σ_syst, ensemble (a) pull and stat. pull width are within a few % of `beta0_seed0` on the same rows. One seed; seeds 1, 2 are running.
- Own validation: best val NLL −27.33 (all members at epoch 122), spikes at epochs 7 and 19 (recovered). Full grouped test set: RMSE T 54.4 K, CO2 0.021, others as above.

## 2026-11-26: grouped split, seed 1: same result as seed 0
_Run `runs/2026_11_25_grouped_split/out/grouped_seed1`, `checks/evaluate.py 1` (the script now takes the seed), same rows and references as the seed 0 entry._
- RMSE ratio T 1.00, H2O 1.03, CO2 1.04, CH4 0.95, CO 0.98, NH3 1.00 (95 % upper ends ≤ 1.10); member pull std 0.97–1.08. **(A) and (B) fail again.**
- Not in the rule: median |error| ratio T 1.10 (1.06–1.13), H2O 1.04 (1.00–1.07), CH4 0.89 (0.86–0.92); seed 0 had T 0.97, CH4 1.01. Small and of changing sign between seeds.
- Best val NLL −27.24 (best epochs 120–121), no spikes, 27 min.

## 2026-11-26: grouped split, seed 2, and the 3-seed conclusion
_Run `runs/2026_11_25_grouped_split/out/grouped_seed2`, `checks/evaluate.py 2`._
- RMSE ratio T 1.00, H2O 1.00, CO2 1.08 (0.98–1.14), CH4 0.96, CO 1.02, NH3 1.00; member pull std 0.97–1.05. (A) and (B) fail. Best val NLL −27.25, no spikes.
- **3 seeds: (A) and (B) fail in all three. Whether the network has seen the planet makes no measurable difference at full N_train** (RMSE ratios 0.91–1.08 per target and seed,
  no target above 1.10 in any seed; member pulls unchanged). The median |error| ratio of T is 0.97 / 1.10 / 1.05 (seeds 0 / 1 / 2): at most a few % for typical spectra.
  Full-N grouped member val NLL: −27.33 / −27.24 / −27.25 (seeds 0–2).

## 2026-11-26: N_train scan, constant-steps arm (β = 0, seeds 0–2) and loglik repulsion at N = 1k (seed 0)
_Runs: `runs/2026_11_26_ntrain_scan/out/n{1,3,10,30}k_seed{0,1,2}`, `n1k_loglik{1e2,3e2,1e3}_seed0`; full N = `runs/2026_11_25_grouped_split/out/grouped_seed{0,1,2}`.
Grouped split (by planet; val and test as in the grouped runs, 16,957 / 21,185 rows), subset of the grouped train part (`subset_seed` = seed). M = 10, no dropout, ~260k gradient
steps at every N (schedule stretched, `jobs.sh`), validation every round(k/2) epochs, per-member best-validation selection. Evaluated with `checks/evaluate.py`; criteria S1, S2, R:
slice 005, 2026-11-26 00:40 / 01:55 / 04:40. Validation unless stated; RMSE on test, original units. Ranges over seeds 0–2._

| N | member val NLL | best epochs (of) | σ_stat/σ_syst T / CO | member pull std | ens (a) pull std | test RMSE T (K) / H2O / CO |
|---|---|---|---|---|---|---|
| 1k | −8.75 … −9.61 | 131–362 (8,258) | 0.63–0.68 / 0.63–0.78 | 1.00–1.49 | 0.43–0.83 | 84–97 / 0.35–0.37 / 0.18–0.19 |
| 3k | −15.02 … −15.22 | 208–582 (2,813) | 0.55–0.74 / 0.67–0.72 | 1.09–1.40 | 0.54–0.85 | 66–68 / 0.22–0.23 / 0.085–0.088 |
| 10k | −21.55 … −21.66 | 113–119 (839) | 0.20–0.23 / 0.54–0.55 | 1.15–1.39 | 0.69–0.91 | 58–59 / 0.14–0.15 / 0.041–0.042 |
| 30k | −25.87 … −25.96 | 165–278 (282) | 0.17–0.21 / 0.62–0.64 | 1.18–1.31 | 0.65–0.88 | 55–57 / 0.10–0.11 / 0.022 |
| full (67,745) | −27.24 … −27.33 | 119–122 (123) | 0.22 (mean) / 0.58 | 0.97–1.06 (test) | 0.59–0.80 (test) | 54 / 0.09 / 0.015–0.016 |

- **Selection at small N happens at the lr peak.** At 1k and 3k the members' best validation epochs are in the first cycle (~5k–18k of 260k steps); afterwards the val NLL
  explodes (1k: final val NLL +2e4, train −35; 3k: +600; 10k: +270, best at the end of cycle 1; 30k: val −25.7, hardly over-fits).
- **S1 holds** (σ_stat/σ_syst at 1k ≥ 1.5 × full N in 5 / 5 / 4 of 6 targets, seeds 0 / 1 / 2). **But** the ratio is flat from full N to 10k and jumps ~3× (T) between 10k and 3k,
  exactly where selection switches from annealed (end of a cycle) to the lr peak. Possibly an artifact of selecting un-annealed members; the constant-epochs arm decides (rule: a statement
  counts only if it holds in both arms).
- **S2 holds at every N** (member val pull std > 1.2 in 3–6 of 6 targets, all seeds): below full N the members are over-confident, also at 30k (1.18–1.31) where selection is annealed.
  At full N they are calibrated (0.97–1.06). σ shrinks on the training spectra (no variance floor).
- **Repulsion at N = 1k (loglik, seed 0):** ens (a) val NLL (mean over targets, original units) β = 0 seeds 0 / 1: 0.4268 / 0.4225 (spread 0.0043); β = 1e2 0.4219 (gain +0.0049:
  **passes R narrowly**), 3e2 0.4540, 1e3 0.4859 (fail); no collapse. Per target, 1e2's gain is all in T (4.84 vs 4.94 / 4.85 for the β = 0 seeds), worse than seed 0 in all 5 abundances:
  likely noise. Follow-up as fixed in R (seeds 1, 2, N = 3k, both arms) is queued; judging rule fixed 04:40. Member val NLL 1e2 / 3e2 / 1e3: −9.29 / −9.22 / −8.55 (β = 0: −9.47).

## 2026-11-26: N_train scan, constant-epochs arm (control; β = 0 seeds 0–2, loglik at N = 1k seed 0): S1 is an artifact, S2 holds for N ≤ 10k, repulsion does not help
_Runs: `runs/2026_11_26_ntrain_scan/out/e123_n{1,3,10,30}k_seed{0,1,2}`, `e123_n1k_loglik{100,300,1000}_seed0`: the inherited 123-epoch schedule at every N (3.9k steps at 1k,
115k at 30k; 1–14 min per run). Otherwise as the constant-steps entry above. Added after seeing `n1k_seed0` (slice 005, 01:55): a statement counts only if it holds in both arms._

| N | member val NLL | best epochs | σ_stat/σ_syst T / CO | member pull std | ens (a) pull std | test RMSE T (K) / H2O / CO | (a+d) test cov68 |
|---|---|---|---|---|---|---|---|
| 1k | −11.40 … −11.54 | 39–104 | 0.32–0.33 / 0.33–0.37 | 1.11–1.57 | 0.86–1.33 | 86–95 / 0.36–0.37 / 0.20–0.21 | 0.73–0.79 |
| 3k | −16.61 … −16.86 | 72–118 | 0.20–0.27 / 0.41–0.43 | 1.09–1.33 | 0.79–1.01 | 70–73 / 0.25 / 0.092–0.098 | 0.72–0.77 |
| 10k | −21.77 … −21.82 | 115–122 | 0.22–0.25 / 0.53–0.55 | 1.15–1.35 | 0.72–0.92 | 58–59 / 0.15–0.16 / 0.041 | 0.71–0.77 |
| 30k | −25.28 … −25.34 | 120–122 | 0.21–0.23 / 0.58–0.60 | 1.05–1.14 | 0.62–0.85 | 54–55 / 0.11 / 0.023 | 0.69–0.74 |

Member val NLL, mean over 3 seeds, steps / epochs arm: 1k −9.28 / **−11.47**, 3k −15.10 / **−16.77**, 10k −21.60 / −21.80, 30k **−25.91** / −25.30.

- **S1 does not hold in this arm** (σ_stat/σ_syst at 1k ≥ 1.5 × full N in 0 / 0 / 1 of 6 targets). So **S1 is not found**: the ~3× jump in the constant-steps arm came from selecting
  members at the lr peak. With annealed members the ratio is roughly independent of N (T 0.20–0.33; CO even falls from 0.58 to 0.35 at 1k). The absolute spread grows as N shrinks,
  but the members' σ grows with it.
- **S2 holds at 1k, 3k, 10k in both arms: members are over-confident below ~10k spectra** (pull std 1.1–1.6). At 30k only in the constant-steps arm (1.18–1.31 vs 1.05–1.14 here:
  the longer training shrinks σ further). At 1k the ensemble (a) is over-confident too for H2O, CH4, CO, NH3 (pull 1.07–1.33), unlike every larger N where it is too wide.
  One factor per target (a+d, fitted on val) gives 68 % coverage 0.69–0.79 on test: heavy tails, worst at small N.
- **Constant epochs is the better protocol for N ≤ 3k** (member val NLL better by 1.7–2.2, ens val NLL 0.15–0.17 vs 0.42–0.50 at 1k), equal at 10k, worse at 30k (by 0.6). Test RMSE is
  about the same in both arms at every N.
- **Repulsion at N = 1k fails R in this arm for every β** (spread of the two β = 0 seeds 0.020; β = 1e2 gain +0.0045, 3e2 −0.019, 1e3 −0.053; no collapse). Together with the
  constant-steps arm: **no evidence that repulsion helps at N = 1k.** The pre-registered follow-up of β = 1e2 (seeds 1, 2, N = 3k, both arms) is running and judged by the rule of 04:40.

## 2026-11-26: follow-up of loglik β = 1e2 at N = 1k: does not help
_Runs `n1k_loglik1e2_seed{1,2}`, `n3k_loglik1e2_seed0`, `e123_n1k_loglik100_seed{1,2}`, `e123_n3k_loglik100_seed0` in `runs/2026_11_26_ntrain_scan/out`. Rule fixed 04:40 (slice 005)._

| ens (a) val NLL at N = 1k | seed 0 | seed 1 | seed 2 | gain of means | β = 0 range | per-target lower (T, 5 abundances) | rule |
|---|---|---|---|---|---|---|---|
| steps: β = 0 / 1e2 | 0.427 / 0.422 | 0.422 / 0.408 | 0.498 / 0.470 | +0.016 | 0.076 | no, 5 of 5 | **no** |
| epochs: β = 0 / 1e2 | 0.149 / 0.145 | 0.169 / 0.168 | 0.159 / 0.171 | −0.002 | 0.020 | no, 3 of 5 | **no** |

- **Repulsion does not help at N = 1k either; together with full N (2026-11-25) it is closed for this setup** (loglik space, median-heuristic bandwidth, on the training batch).
- Not in the rule: in the steps arm β = 1e2 is lower than β = 0 for each seed (paired gains +0.005, +0.014, +0.028), in the epochs arm not (+0.005, +0.002, −0.012). Member val NLL
  is slightly worse with repulsion in 5 of 6 pairs; test RMSE T unchanged within the seed spread. N = 3k seed 0 (reported only): steps −0.523 → −0.546, epochs −0.676 → −0.649.

## 2026-11-26: extra σ network (head) without dropout: size of the parts, and easy vs. hard spectra (re-analysis, no new runs)
_Runs `beta0_gsig_seed{0,1,2}` in `runs/2026_11_24_nodropout/out`, test set (21,178 spectra), factors fitted on validation. Script: `docs/notes/make_note_figures.py`
(`head_budget`; numbers in `docs/notes/figures/numbers.json`, key `head_budget`). Mean over 3 seeds, targets in the order T, H2O, CO2, CH4, CO, NH3._

| per target, mean over test spectra and seeds | T, H2O, CO2, CH4, CO, NH3 |
|---|---|
| mean of σ_i² / σ²_tot(a) | 0.79, 0.72, 0.70, 0.71, 0.70, 0.73 |
| σ_stat² / σ²_tot(a) | 0.21, 0.28, 0.30, 0.29, 0.30, 0.27 |
| σ²_head / σ²_tot(a) | 0.52, 0.35, 0.44, 0.35, 0.33, 0.71 |
| variance factor of (a+d) ("needed") | 0.62, 0.39, 0.36, 0.36, 0.37, 0.46 |
| variance factor of (c+d) | 0.84, 0.61, 0.57, 0.59, 0.58, 0.71 |

- **The members' σ_i² alone are larger than what calibration asks for; σ²_head alone is close to it** (except NH3, and CO2 somewhat above), so adding σ_stat² overshoots: this is
  why (c) is too wide and still needs a factor (0.57–0.84 instead of 0.36–0.62).
- Reliability as actual RMSE / claimed σ in 15 equal-count groups of claimed σ (mean over targets and seeds), easiest to hardest group:
  (a+d) 0.95, 0.92, 0.90, 0.91, 0.92, 0.94, 0.94, 0.98, 0.98, 1.00, 1.02, 1.06, 1.09, 1.13, 1.42; (c+d) 1.05, 0.97, 0.94, 0.93, 0.92, 0.94, 0.94, 0.96, 0.96, 0.97, 1.00, 1.01, 1.08, 1.13, 1.24. Both slightly too wide for easy and too narrow for the hardest spectra; the head mainly helps
  the hardest group (1.24 vs 1.42). Consistent with the small ENCE gain of 2026-11-25.
