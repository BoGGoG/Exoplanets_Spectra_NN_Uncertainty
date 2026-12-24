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

## 2026-11-26: constant learning rate scan (slice 006 A): no value passes; at constant lr the networks stay far from the cosine result
_Runs `lr{3e-5,1e-4,3e-4,1e-3}_seed0` in `runs/2026_11_26_constant_lr/out` (M = 10, β = 0, no dropout, 150 epochs, constant lr after a 3-epoch warmup, split by planet,
**52 bins**, n_train as the grouped split). Reference: `runs/2026_11_25_grouped_split/out/grouped_seed{0,1,2}` (cosine with restarts, 123 epochs, split by planet, **51 bins**).
Script `checks/evaluate.py` → `out/checks/lr_scan.json`. Rules fixed beforehand in `docs/slices/006-repulsion-hold-out.md` (step A). One seed each. Targets T, H2O, CO2, CH4, CO, NH3._

| lr | member val NLL (std. units) | val RMSE (T [K], 5 log X) | member pull std, val | best epochs ≥ 140 | rules |
|---|---|---|---|---|---|
| 3e-5 | −22.63 | 82.5, 0.140, 0.044, 0.144, 0.030, 0.216 | 0.84–0.91 | 8 / 10 | R1, R2, R4 fail |
| 1e-4 | **−22.85** | 76.7, 0.134, 0.034, 0.128, 0.021, 0.200 | 0.80–0.88 | 2 / 10 | R1, R2 fail |
| 3e-4 | −21.72 | 67.2, 0.132, 0.033, 0.121, 0.027, 0.214 | 0.80–0.89 | 5 / 10 | R1, R2 fail |
| 1e-3 | −15.97 (member spread 1.39) | 56.8, 0.173, 0.037, 0.143, 0.048, 0.256 | 0.78–0.86 | 2 / 10 | R1, R2, R4 fail |
| ref. cosine, 3 seeds | −27.33 / −27.24 / −27.25 | 49.4–50.5, 0.094–0.096, 0.020–0.022, 0.091–0.093, 0.015–0.017, 0.163–0.165 | 0.96–1.07 | — | — |

- **No lr passes the rules.** R2: all members too wide (pull std 0.78–0.91). R1 flags every run: at constant lr the member val NLL jumps by > 1 between epochs hundreds of times
  (264 at 3e-5 … 932 at 1e-3), so the spike rule (threshold 1.0) does not separate the values; 1e-3 is clearly unstable (member spread of the best val NLL 1.4).
- **The gap to the cosine reference (−22.8 vs −27.3, RMSE T 77 vs 50 K) is the missing decay, not the constant lr value:** in the cosine reference the member val NLL is
  −21.1 at lr ≈ 2e-4 (epoch 80), −22.4 at 1.2e-4 (epoch 60), −23.6 at 9e-5 (epoch 100) and reaches −27.3 only at lr ≈ 2e-7 (epoch 122); the same values as the constant runs.
  Not separated from the 52nd bin (the reference has 51 bins): a cosine run with 52 bins would settle it.
- **Butter et al. test** (0.1 quantile of member σ_syst on test against η): local log-log slope ≈ 0 from 3e-5 to 1e-4, 0.17–0.32 from 1e-4 to 3e-4, 0.56–1.05 from 3e-4 to 1e-3
  (√η predicts 0.5). The learned σ floor follows the lr noise at large η; below 1e-4 it does not shrink (3e-5 is also not converged: best epochs at the end).

## 2026-11-26: constant_decay schedule (slice 006 A, second scan): matches cosine in member NLL, not in RMSE; the 52nd bin helps the NLL
_Runs `wsd1e-4_seed0`, `wsd3e-4_seed0` (`lr_schedule = "constant_decay"`: warmup 3, constant, linear decay over epochs 112–149 to lr/39, 150 epochs) and `cos52_seed0`
(cosine with restarts, lr 1e-3, 123 epochs) in `runs/2026_11_26_lr_decay/out`. All: M = 10, β = 0, no dropout, split by planet, 52 bins, one seed. Script `checks/evaluate.py`
→ `out/checks/lr_decay.json`. Rules W1–W4 and the bins check fixed beforehand in `docs/slices/006-repulsion-hold-out.md`. Validation set; targets T, H2O, CO2, CH4, CO, NH3._

| run | member val NLL | worst − median member | val RMSE (T [K], 5 log X) | member pull std, val | σ_stat/σ_syst T, val |
|---|---|---|---|---|---|
| constant_decay 1e-4 | **−27.66** | 0.12 | 76.5, 0.122, 0.037, 0.138, 0.017, 0.184 | 0.98–1.05 | 0.05 |
| constant_decay 3e-4 | −27.44 | 0.27 | 68.3, 0.100, 0.034, 0.109, 0.016, 0.170 | 0.97–1.03 | 0.08 |
| cosine, 52 bins (`cos52`) | −27.63 | 0.07 | 49.4, 0.094, 0.021, 0.093, 0.015, 0.161 | 0.97–1.04 | 0.21 |
| cosine, 51 bins, 3 seeds | −27.33 / −27.24 / −27.25 | 0.07–0.17 | 49.4–50.5, 0.094–0.096, 0.020–0.022, 0.091–0.093, 0.015–0.017, 0.163–0.165 | 0.96–1.07 | 0.20–0.23 |
| constant 1e-4 (no decay) | −22.85 | 0.20 | 76.7, 0.134, 0.034, 0.128, 0.021, 0.200 | 0.80–0.88 | 0.07 |

- **Rules:** both lrs pass W1 (stable) and W2 (members calibrated). W3: 1e-4 has the lower NLL, but its RMSE is > 10 % worse than 3e-4 on 3 targets (T, H2O, CH4), so the guard
  picks **3e-4**. W4 passes: 3e-4 is 0.18 above `cos52` (limit 0.5). Best epochs are the last epoch for nearly all members (as for cosine: the decay ends there).
- **The final decay closes the NLL gap** (−22.8 → −27.7 at lr 1e-4) and fixes the member calibration (pull std 0.80–0.88 → 0.98–1.05).
- **It does not close the RMSE gap:** the ensemble-mean val RMSE of 3e-4 is 1.38 (T), 1.06, 1.62 (CO2), 1.17, 1.07, 1.06 × `cos52`. The members also disagree less
  (σ_stat/σ_syst for T 0.08 vs 0.21). The per-member NLL is reached by narrower σ around worse means relative to the cosine run, not by better means.
- **Bins check fails:** `cos52` is 0.35 better than the mean of the three 51-bin seeds (limit 0.3; seed spread 0.05) with the same RMSE (ratio 0.94–1.02). The 52nd bin
  (`bin_00`) carries some information on σ. Comparisons with the new defaults must use 52-bin references.
- σ_syst 0.1 quantile (test, T): 3.10 K at constant 1e-4, 1.31 K after the decay to 1e-4/39 (√39 ≈ 6.2 would predict 0.50 K): the floor drops, but less than √η.

## 2026-11-26: schedule decision (slice 006 A, stage 0 of the 12 h queue): no decay peak matches cosine, the queue keeps cosine with restarts
_Runs `wsd6e-4_seed0`, `wsd1e-3_seed0` in `runs/2026_11_26_lr_decay/out` (constant_decay, 150 epochs, otherwise as the entry above). Rule fixed beforehand
(slice 006, "Rule of stage 0"), applied by `checks/decide.py` → `out/checks/schedule.json`. Validation set, seed 0. Targets T, H2O, CO2, CH4, CO, NH3._

| run | member val NLL | worst − median member | val RMSE (T [K], 5 log X) | member pull std | RMSE / cos52 within 10 % | passes |
|---|---|---|---|---|---|---|
| constant_decay 6e-4 | −26.84 | 0.23 | 57.2, 0.106, 0.031, 0.106, 0.019, 0.175 | 0.96–1.01 | 1 of 6 | no (RMSE, NLL gap 0.79) |
| constant_decay 1e-3 | −25.40 | 1.34 | 53.5, 0.103, 0.024, 0.100, 0.019, 0.177 | 0.87–0.96 | 4 of 6 | no (W1, W2, NLL gap 2.23) |
| cosine, 52 bins (`cos52`) | −27.63 | 0.07 | 49.4, 0.094, 0.021, 0.093, 0.015, 0.161 | 0.97–1.04 | — | reference |

- **Trade-off with one decay:** a higher peak lr gives a better ensemble mean (T RMSE 76.5 → 68.3 → 57.2 → 53.5 K from 1e-4 to 1e-3) but a worse NLL and, at 1e-3,
  unstable, over-wide members (loss spikes in 11 epochs after warmup; final member val NLL −24.2 … −26.3). Cosine with restarts gets both (best RMSE *and* NLL).
  Plausible reason: the high-lr phases find good means, each restart's decay settles σ; one decay at the end does only one of the two well.
- **Decision (automatic, by the rule): `cosine_restarts`, 123 epochs, peak 1e-3, 52 bins** for the hold-out test and the new reference; B (N_train with a new
  schedule) is not needed (cosine was scanned in slice 005). The default for new configs stays `constant_decay` in the code for now (decision for Marco:
  set the default back to cosine?).

## 2026-11-26: the temperature RMSE is set by the hottest 2 % of the spectra (re-analysis of `cos52_seed0`, no new run)
_`runs/2026_11_26_lr_decay/out/cos52_seed0/predictions_val.npz` (cosine, 52 bins, split by planet, β = 0, M = 10), validation set (16,957 spectra), ensemble mean,
σ_tot of combination (a). Found while checking the first hold-out runs._

| true T [K] | spectra | RMSE T [K] | median σ_tot T [K] | RMSE log X_CO2 |
|---|---|---|---|---|
| ≤ 1000 | 7,656 | 2.5 | 2.2 | 0.008 |
| 1000–2000 | 7,429 | 2.0 | 2.1 | 0.011 |
| 2000–3000 | 1,537 | 5.6 | 6.7 | 0.035 |
| > 3000 | 335 | **351** | 369 | 0.111 |
| all | 16,957 | 49.4 | | 0.021 |

- **The quoted T RMSE (≈ 50 K, all JAX tables so far) is almost entirely the 2 % of spectra above 3000 K.** Below 2000 K the error is about 2 K, and the error bar follows
  it in every range (σ_tot ≈ RMSE), also above 3000 K. Abundances show the same pattern, weaker (CO2: 0.008–0.011 below 2000 K, 0.11 above 3000 K).
- Consequence for reporting: RMSE over all spectra is a poor summary; report it in T ranges (or the median absolute error). For WASP-39b (T ≈ 1100–1200 K)
  the relevant range is the 1000–2000 K row (noise-free simulated spectra only).

## 2026-11-27: hold-out test (slice 006 C): off the training data the errors grow 7–12×, the error bars only 1.8–3.5×; repulsion does not change it
_Heading corrected 2026-12-07 (Marco's OK): it said "error bars grow 2–7× too little". Per spectrum a typical error bar is ≈ 2× too small (hot, every target; CO ≈ 3×) and
≈ 4× for T in the band (RESULTS 2026-12-02); the growth ratios below compare growths, not absolute sizes._
_Runs `runs/2026_11_26_hold_out/out/{hot,band}_{b0,loglik3e4,mu1e3}_seed{0,1,2}` (18 runs, 2026-11-26 19:41 – 2026-11-27 03:10, no crash). Cosine with restarts
(stage 0), 123 epochs, lr 1e-3, M = 10, no dropout, split by planet, 52 bins. Regions removed from train, val and test (`data.holdout`): **hot** T > 2000 K
(n_train 61,034, n_val 15,085, ood_val 8,583, ood_test 2,175); **band** 1000 < T ≤ 1200 K (58,943 / 14,874 / 10,885 / 2,638). Full-data reference: `cos52_seed0`,
`full_b0_seed{1,2}` (same split). Scripts `checks/evaluate.py` (→ `out/checks/hold_out.json`, log `evaluate.log`) and `checks/spread_factor.py`. Rules O0–O2 fixed
beforehand (O0, O2 corrected before any result, slice log). Error = median |error|, error bar = median σ_tot (combination (a)). Mean over 3 seeds; targets T, H2O, CO2, CH4, CO, NH3._

**Same held-out test spectra, ensemble trained without the region ÷ full-data ensemble** (reported analysis):

| region, ensemble | error grows × | error bar grows × | 68 % coverage (held-out test) |
|---|---|---|---|
| hot, β = 0 | 8.5, 10.1, 6.6, 10.5, 10.7, 8.9 | 3.2, 2.8, 2.0, 3.4, 2.2, 2.6 | 0.44, 0.42, 0.48, 0.41, 0.25, 0.42 |
| hot, loglik 3e4 | 8.9, 10.2, 6.4, 10.3, 10.5, 8.6 | 3.1, 2.8, 2.0, 3.2, 2.2, 2.9 | 0.41, 0.42, 0.48, 0.42, 0.27, 0.44 |
| hot, μ 1e3 | 8.3, 10.0, 6.6, 10.2, 10.6, 8.4 | 3.1, 2.9, 2.0, 3.3, 2.2, 3.0 | 0.43, 0.44, 0.48, 0.43, 0.27, 0.44 |
| band, β = 0 | **11.7**, 1.5, 1.3, 1.2, 1.5, 1.3 | **1.8**, 1.2, 1.2, 1.2, 1.2, 1.2 | **0.10**, 0.87, 0.93, 0.93, 0.91, 0.91 |
| band, loglik 3e4 | 11.8, 1.5, 1.2, 1.2, 1.6, 1.3 | 1.7, 1.1, 1.1, 1.1, 1.1, 1.1 | 0.09, 0.86, 0.92, 0.93, 0.89, 0.90 |
| band, μ 1e3 | 12.2, 1.5, 1.3, 1.3, 1.6, 1.3 | 1.7, 1.2, 1.1, 1.2, 1.2, 1.2 | 0.09, 0.87, 0.92, 0.92, 0.91, 0.91 |

Full-data ensemble on the same spectra: hot error 3.5 K (T), error bar 7.7 K, coverage 0.82–0.91; band 0.66 K, 1.57 K, 0.90–0.96.

- **The ensemble notices the missing data, but far too little.** Off the data the spread σ_stat grows (hot: 4–28× vs. validation spectra, band: T 2.3×) and ranks the errors
  well (rank correlation of σ_stat with |error| on ood_val 0.74–0.83 in hot), but the error bars grow 2–3.5× (hot) or 1.8× (band, T) while the errors grow 7–12×.
  Coverage of ±1 σ_tot drops from 0.8–0.95 to 0.25–0.48 (hot) and to **0.10 for T in the band gap**.
- **In the gap the error is a bias shared by all networks:** T is predicted ≈ 10 K too high in the middle of the band (mean pull on ood_val +2.5, std ≈ 1.1); the networks
  agree on the wrong value, so the spread cannot show it. For hot planets T is predicted too low (mean pull −1.2) on top of a wide scatter. The band is close
  to the training spectra in input space (nearest-neighbour distance median 0.54 vs. 0.46 for validation; hot: 0.70).
- **Repulsion: no effect off the data** (both regions, both spaces, all 6 targets within the seed spread). Rules: O2 fails for loglik 3e4 and μ 1e3 in hot
  ((a) σ_stat on ood_val not larger beyond the seed range on any target; loglik also (c): val NLL +0.17). In band O0 fails (the RMSE-based rule: the val RMSE is set by
  the T > 3000 K spectra, 53 K vs. 8 K in the band), so band is reported, not judged; O2 would fail there too ((a) 0 of 1). Expected in hindsight: the repulsion acts on
  the training batch only, where the members are pinned down.
- **A variance factor fitted on validation spectra makes it worse off the data** (k = 0.33–0.67 shrinks σ; pull width on ood_val 2–7 in hot).
- **Spread factor fitted on a held-out region** (`spread_factor.py`, exploratory): σ_tot² = σ_syst² + c σ_stat², c fitted on ood_val. For T, √c ≈ 3.3–3.6 in *both* regions and
  transfers: fitted on hot → band T coverage 0.10 → 0.66; fitted on band → hot T coverage 0.44 → 0.81. For abundances it does not transfer (band gives c at the lower
  bound 0.1), and on normal spectra the error bars get wider (coverage 0.94–1.00).
- **New β = 0 reference (full data, cosine, 52 bins, 3 seeds):** member val NLL −27.63 / −27.48 / −27.59 (51 bins: −27.33 / −27.24 / −27.25: the 52nd bin gains 0.29);
  val RMSE 49.7, 0.094, 0.020, 0.094, 0.015, 0.163 (same as 51 bins); member pull 0.97–1.07; σ_tot pull on test 0.57–0.79.

## 2026-11-27: hold-out stage 6 (exploratory, seed 0, reported only): strong repulsion and an abundance cut
_Runs `runs/2026_11_26_hold_out/out/{hot_loglik1e5,co2_b0,co2_loglik3e4}_seed0` (04:04–05:20, no crash), same setup as the entry above. Region **co2**: log X_CO2 > −4.5
(n_train 60,970, ood_val 8,488, ood_test 2,073). `checks/evaluate.py` (log `out/checks/evaluate.log`). One seed: no claims._

| run | val member NLL | error grows × (held-out test vs full-data) | error bar grows × | 68 % coverage (held-out test) |
|---|---|---|---|---|
| hot, β = 0 (3 seeds, above) | −27.79 | 8.5, 10.1, 6.6, 10.5, 10.7, 8.9 | 3.2, 2.8, 2.0, 3.4, 2.2, 2.6 | 0.44, 0.42, 0.48, 0.41, 0.25, 0.42 |
| hot, loglik 1e5 | −26.72 | 11.6, 10.6, 10.0, 13.3, 11.2, 10.1 | 4.4, 2.5, 2.6, 2.7, 2.6, 2.3 | 0.61, 0.39, 0.51, 0.31, 0.47, 0.33 |
| co2, β = 0 | −27.36 | 1.5, 3.0, 3.0, 3.1, 2.5, 2.8 | 1.2, 1.5, 1.6, 1.5, 1.5, 1.3 | 0.64, 0.67, 0.69, 0.58, 0.68, 0.63 |
| co2, loglik 3e4 | −27.26 | 1.5, 3.0, 3.5, 3.3, 2.5, 2.9 | 1.2, 1.5, 1.6, 1.5, 1.4, 1.4 | 0.62, 0.67, 0.61, 0.57, 0.69, 0.64 |

- **Strong repulsion (loglik 1e5) in hot:** σ_stat for T on ood_val 2.4× larger (59 vs 24 K) and T coverage 0.42 → 0.61, but the price is as in slice 005: val NLL +1.07,
  one broken output on normal spectra (val RMSE CO 2.06 dex instead of 0.014), and larger errors off the data (T ×11.6 instead of ×8.5). The error bars are still
  2.6–4.9× too small. Not a fix.
- **Abundance cut (co2):** milder than the T cuts. All targets get harder off the data (errors ×1.5–3.1; the held-out abundance itself ×3.0), error bars grow ×1.2–1.6, so they
  are 1.3–2.1× too small; coverage 0.58–0.69 instead of 0.77–0.91. Rule O0 (RMSE-based) marks the held-out label as not hard (val RMSE 0.022 vs 0.016 on ood_val; the
  per-spectrum comparison above says ×3). Repulsion: no effect. Input distance of the held-out spectra to the training spectra: median 0.58 vs 0.46 (hot 0.70, band 0.54).

## 2026-12-02: hold-out per spectrum (slice 006 C, re-analysis, no new runs): off the data a typical error bar is ~2× too small for every target (hot), ~4× for T (band); repulsion barely moves the spread anywhere
_Runs `runs/2026_11_26_hold_out/out/{hot,band}_{b0,loglik3e4,mu1e3}_seed{0,1,2}` (`predictions_{val,ood_val}.npz`), ensemble combined by moment matching (σ_tot² = Var_i μ_i + mean_i σ_i²),
original units. Notebook `notebooks/slice_006_repulsion_hold_out.py` sections 3–3d (same computation, curves along T); σ_stat ratios from `out/checks/hold_out.json`._

**Metric.** Per spectrum the pull = (μ − truth) / σ_tot; "typical factor" = median |pull| / 0.6745 (= 1 for honest Gaussian error bars; 2 = a typical error bar is half the right size;
< 1 = too wide). Chosen because off the data σ_tot is very uneven (hot, T: median 33 K, 99th percentile 1,830 K; CO2: median 0.018 dex, 99th percentile 4.0 dex), so bin
averages are set by a few spectra: RMSE / median σ overstates the over-confidence (abundances look 10–20× over-confident even on validation spectra), RMSE / RMS σ can say
"too wide" while most spectra are over-confident (hot CO2: 0.21). Mean of 3 seeds.

| typical factor (T, H2O, CO2, CH4, CO, NH3) | β = 0 | loglik β = 3e4 | μ β = 1e3 |
|---|---|---|---|
| hot, validation spectra | 0.78, 0.57, 0.57, 0.58, 0.54, 0.60 | | |
| hot, held-out (ood_val) | 1.79, 2.08, 1.79, 1.97, 3.15, 2.13 | 1.91, 2.08, 1.75, 1.90, 3.00, 1.94 | 1.78, 2.01, 1.82, 1.91, 3.04, 2.00 |
| band, validation spectra | 0.76, 0.55, 0.55, 0.56, 0.54, 0.61 | | |
| band, held-out (ood_val) | 3.82, 0.68, 0.55, 0.53, 0.61, 0.58 | 3.94, 0.69, 0.57, 0.54, 0.64, 0.62 | 4.26, 0.68, 0.56, 0.56, 0.61, 0.60 |

- **Hot:** every target becomes over-confident, not only the cut label: a typical error bar is ~2× too small (CO ~3×), against 0.54–0.78 (too wide) on validation spectra.
  Pulls are biased: T low (median pull down to −2.5 at the hottest bins), CO high (+2). **Band:** only T is affected (3.8–4.3×; all networks ≈ 5–12 K too high,
  error bars ≈ 3 K); the abundances keep their validation values.
- **Repulsion moves the spread little even where it acts:** σ_stat (median) relative to β = 0, per target: on *validation* spectra loglik 3e4 ×1.02–1.04, μ 1e3 ×0.99–1.02;
  on held-out spectra loglik ×0.90–1.14, μ ×0.91–1.09 (within the seed scatter). So "no effect off the data" is first of all "almost no effect at these β": the strongest β
  that keep validation intact (slice 005) barely spread the members at the training points either.

## 2026-12-02: WASP-39b with the TauREx-binned files in the right order: the 2025 jumps of up to 4.5 dex were the ordering; linear interpolation vs bin averages still moves CO by up to 3.9 dex
_Old 2025 PyTorch ensembles (dropout era, 51 bins, ensemble means of 10 members): `runs/2025_09_10/out/ensemble/ensemble_3` (noise-free) and
`runs/2025_09_15_InputNoise/out/ensemble/ensemble_2` (input noise 0.05). Inputs: `data/wasp_39b_rebinning/obs_wasp39b_rebinned_taurex_{simple,flux}.npy`
put on our ascending bins (the files are in TauREx's order, descending wavelength; read ascending in 2025, slice 007). Script `docs/plans/predict_wasp39b.py` (same pipeline
as `notebooks/WASP39b_rebinning.ipynb`; reproduces the stored `wasp39b_predictions*.npy` to 1e-4); output
`docs/plans/figures/wasp39b_predictions_2026_12_02.json`; Table 1 of `docs/plans/BinningIndependent.pdf`._

| ensemble, input | T | H2O | CO2 | CH4 | CO | NH3 |
|---|---|---|---|---|---|---|
| noise-free, linear interp. | 1771 | -2.6 | -4.1 | -9.8 | -6.4 | -16.9 |
| noise-free, Spectres | 1680 | -2.9 | -4.8 | -10.7 | -2.5 | -15.8 |
| noise-free, TauREx simple | 1573 | -3.3 | -5.1 | -10.8 | -2.7 | -15.8 |
| noise-free, TauREx flux | 1704 | -3.1 | -5.0 | -11.0 | -2.7 | -16.4 |
| input noise, linear interp. | 1317 | -3.8 | -4.6 | -5.9 | -4.8 | -13.2 |
| input noise, Spectres | 1318 | -3.6 | -4.6 | -5.7 | -2.9 | -12.5 |
| input noise, TauREx simple | 1328 | -3.7 | -4.8 | -5.8 | -3.1 | -12.7 |
| input noise, TauREx flux | 1346 | -3.7 | -4.7 | -5.7 | -3.0 | -12.8 |

- The three bin averages (Spectres, TauREx simple, TauREx flux) agree: noise-free within 130 K and 0.35 dex (NH3 0.7 dex); input noise within 30 K and 0.3 dex.
  With the files read the 2025 way the same networks gave T 880-1290 K and CO2 down to -8.7 (stored in `wasp39b_predictions*.npy`; no longer in the plan).
- Linear interpolation at the bin centres vs the bin averages: CO moves 3.7-3.9 dex (noise-free) / 1.7-1.8 dex (input noise); other abundances up to 1.2 dex.
- Sensitivity of old networks only; not a result about WASP-39b (dropout era, no noise model, no uncertainties of the data).


## 2026-12-03/04: Stage 0a of the binning-independent plan (exact linear toy): one network for any binning is close on random layouts, but NOT PASSED on the fixed Fig. 1 layouts
_Slice 007. Run `runs/2026_12_03_stage0a/` (config `config.toml`, Readme there), code `source_jax/binning/` (`train0a`, `eval0a`), CPU (GPU used by slice 008).
Toy: d(λ) = r + a f(λ), prior r ~ N(1, 0.35²), a ~ N(1, 0.45²); data = exact top-hat bin averages + Gaussian noise σ_i = 0.075 √(0.3/Δλ_i) m, exposure m
log-uniform in [0.5, 2]; the exact posterior is Gaussian (closed form). Network: Deep Sets over tokens (log λ, log Δλ/λ, y, log σ) → Gaussian with full
covariance, Gaussian NLL; ensemble of 5 (seed 0, `eqx.filter_vmap`), fresh simulations every step (n_train = steps × 128; no reuse), batch 128,
AdamW lr 1e-3 → 1e-5 cosine. Training layouts: random (full range or sub-range, R log-uniform in [r_min, 100], jitter, merges, dropped bins, gaps).
Test sets (seeds 101-104, fixed in `eval0a.py`): A 2000 random layouts, R ∈ [1, 100]; B the two layouts of plan Fig. 1 (fine 20 bins, coarse 4 bins),
1000 spectra each; C finer (R ∈ [150, 300]); D one bin; E merge neighbouring pairs of A's noisy spectra.
Metrics per spectrum against the exact posterior, network = moment-matched ensemble mixture, medians over spectra: KL(exact ‖ net) in nats,
|sd_net/sd_exact − 1| for (r, a), |ρ_net − ρ_exact|, joint coverage of the 68.3 / 95.4 % χ² (2 d.o.f.) regions. Pass rule (fixed before the first run,
slice 007 file): C1 KL ≤ 0.05, C2 sd ≤ 0.05, C3 ρ ≤ 0.05 on A, B fine and B coarse; C4 coverage within 2 binomial s.e. on A. Outputs `out*/eval/summary.json`._

| attempt (out dir) | steps, R range | A: KL, sd r / a, cov 68 / 95 | B fine: KL, sd r / a | B coarse: KL, sd r / a | C KL | D KL | E: Δlogdet net (exact 0.342), % narrower | decision |
|---|---|---|---|---|---|---|---|---|
| 1 (`out`) | 30k, [1, 100] | 0.054, 0.058 / 0.061, 0.705 / 0.959 | 0.069, 0.138 / 0.032 | 0.355, 0.458 / 0.470 | 0.43 | 0.53 | 0.438 ± 0.020, 31 % | not passed (C1, C2, C4 on A) |
| 2a (`out_90k`) | 90k, [1, 100] | 0.023, 0.035 / 0.035, 0.696 / 0.956 | 0.038, 0.102 / 0.023 | 0.167, 0.243 / 0.271 | 0.70 | 0.45 | 0.385 ± 0.017, 30 % | not passed (C2 B fine; C1, C2 B coarse) |
| 2b (`out_90k_rmin05`) | 90k, [0.5, 100] | see entry 2026-12-07 | | | | | | |

- Correlation (C3) passes everywhere (|Δρ| ≤ 0.047). Errors concentrate on very wide bins (attempt 1: median R < 2 → KL 0.14, R < 1 → 0.63); the Fig. 1 coarse
  layout has a bin with R ≈ 0.8, outside the training range of attempts 1 / 2a (protocol oversight, recorded before attempt 2).
- More steps (2a) make set A pass all four criteria but leave the fixed Fig. 1 layouts too wide (coarse: σ 24-27 %) and make extrapolation to finer bins worse (C).
- Merging never narrows the exact posterior; the network's posterior gets narrower after merging in 30 % of spectra (by > 5 % in area in 7 % for 2a).


## 2026-12-07: Stage 0a attempt 2b (training bins down to R = 0.5): NOT PASSED on the same criteria as 2a, so Stage 0a is not passed
_Slice 007. Same toy, network, test sets, metrics and pass rule as the entry 2026-12-03/04; `runs/2026_12_03_stage0a/out_90k_rmin05`
(`--set train.steps=90000 --set train.r_min=0.5 --set train.eval_every=5000`), seed 0, ensemble of 5, n_train = 90k × 128 fresh simulations,
**trained on the GPU** (21 min; attempts 1 and 2a ran on the CPU, so not bitwise comparable), evaluated on the CPU. Commit `c928a90`.
The first start of 2b (CPU, 2026-12-04) died in a PC hang at step ≈ 15k; this is a fresh restart with the same settings._

| attempt (out dir) | steps, R range | A: KL, sd r / a, cov 68 / 95 | B fine: KL, sd r / a | B coarse: KL, sd r / a | C KL | D KL | E: Δlogdet net (exact 0.342), % narrower | decision |
|---|---|---|---|---|---|---|---|---|
| 2a (`out_90k`) | 90k, [1, 100] | 0.023, 0.035 / 0.035, 0.696 / 0.956 | 0.038, 0.102 / 0.023 | 0.167, 0.243 / 0.271 | 0.70 | 0.45 | 0.385 ± 0.017, 30 % | not passed (C2 B fine; C1, C2 B coarse) |
| 2b (`out_90k_rmin05`) | 90k, [0.5, 100] | 0.027, 0.036 / 0.035, 0.692 / 0.955 | 0.044, 0.116 / 0.028 | 0.081, 0.130 / 0.130 | 0.91 | 0.011 | 0.329 ± 0.015, 32 % | not passed (C2 B fine; C1, C2 B coarse) |

- **Decision (rule fixed before attempt 2: both fail on the same criteria → 2b decides): Stage 0a NOT PASSED.** By the plan, the encoder is fixed
  before Stage 0b; a further attempt needs a new protocol.
- Wider training bins help where expected: B coarse KL halves, its σ error drops from 24–27 % to 13 %; one bin over everything (D) becomes nearly exact.
- B fine is a systematic error of one layout, not of wide bins: σ_r ratio 1.09–1.19 (10th–90th percentile over its 1000 spectra), median 1.116.
  Set A hides the same kind of error in its median over 2000 layouts: median σ ratio 1.03, but 11–13 % of A's spectra have |σ ratio − 1| > 0.1
  (2a and 2b alike).
- Posteriors are too wide almost everywhere (median σ ratio > 1 on all sets), strongly on finer bins than in training (C: 1.64 / 1.74).
  Merging neighbouring bins narrows the network's posterior in 32 % of spectra (11 % by > 5 % in area); the exact one never narrows.


## 2026-12-07: Stage 0a diagnostics (not attempts): 3× longer training fixes the coarse Fig. 1 layout and shrinks the fine one's error; 2× wider helps little
_Slice 007. As 2b (`out_90k_rmin05`: R ∈ [0.5, 100], seed 0, ensemble of 5, toy, test sets, metrics as in the entry 2026-12-03/04), GPU, commit `96beb9b`,
each run once (one seed). D1 `runs/2026_12_03_stage0a/out_diag_270k`: 270k steps (n_train = 270k × 128 fresh simulations). D2 `out_diag_wide`:
φ width 256, code 128 (2b: 128, 64), 90k steps. These runs look at set B, which therefore cannot be the fixed-layout test of a revised 0a._

| run | A: KL, sd r / a, cov 68 / 95 | A: % with \|σ_r ratio − 1\| > 0.1 | B fine: KL, sd r / a | B coarse: KL, sd r / a | C KL | D KL | E: Δlogdet net (exact 0.342), % narrower |
|---|---|---|---|---|---|---|---|
| 2b (90k) | 0.027, 0.036 / 0.035, 0.692 / 0.955 | 11.3 | 0.044, 0.116 / 0.028 | 0.081, 0.130 / 0.130 | 0.91 | 0.011 | 0.329 ± 0.015, 32 % |
| D1 (270k) | 0.014, 0.023 / 0.029, 0.691 / 0.960 | 3.5 | 0.022, 0.071 / 0.028 | 0.035, 0.036 / 0.040 | 0.61 | 0.006 | 0.334 ± 0.014, 27 % |
| D2 (wide, 90k) | 0.021, 0.035 / 0.032, 0.699 / 0.961 | 11.1 | 0.030, 0.083 / 0.023 | 0.066, 0.121 / 0.127 | 0.50 | 0.005 | 0.325 ± 0.014, 31 % |

- Training length is the main factor: D1 passes every criterion on the coarse layout and on A, cuts A's tail 3×, and leaves only σ_r on the fine layout
  (7.1 %, limit 5 %). Width helps the fine layout a little and finer bins (C) most, the coarse layout hardly.
- D1's validation KL stays at ≈ 0.2 while the cosine learning rate is high and drops only in the decay phase (0.0125 at the end, still falling).
- Posteriors still too wide on average (all median σ ratios > 1); merging still narrows the network's posterior in 27–31 % of spectra.


## 2026-12-08: Stage 0a re-analysis (no new runs): the network is most off where the exact posterior is narrowest; the plotted 1σ ellipses had misled
_Slice 007. Per-spectrum arrays of `runs/2026_12_03_stage0a/{out_90k_rmin05,out_diag_270k}/eval/arrays.npz` (2b and D1; test sets, seeds and metrics as in
the entry 2026-12-03/04), read in `notebooks/slice_007_stage0a_explained.py` (section 5). Width = network sd / exact sd, per spectrum._

| | 2b (90k) | D1 (270k) |
|---|---|---|
| A: share of spectra with width of r / a within ±5 % | 63.7 / 64.6 % | 81.0 / 75.0 % |
| A: median width of r, layouts with median R < 30 / 30–100 | 1.026 / 1.047 | 1.016 / 1.027 |
| C: median width of r, R 150–200 / 200–300 | 1.32 / 2.46 | 1.21 / 1.84 |
| B coarse: median width of r at exposure m < 0.6 / m > 1.6 (σ ∝ m); corr(width, ln m) | 1.36 / 1.01; −0.77 | 1.14 / 0.98; −0.71 |
| B fine: same | 1.17 / 1.10; −0.22 | 1.10 / 1.06; −0.32 |
| E: spectra whose exact posterior widens by < 2 % (in area) on merging: share where the network narrows | 65 % (of 841) | 54 % |
| E: same for 2–5 % / > 5 % | 23 % / ≈ 1 % | 18 % / ≈ 1 % |

- On the fixed layouts the network is most off for the **least noisy** spectra, where the exact posterior is narrowest: it does not get narrow enough.
- Inside the training range the width error grows slowly with R; above it (C) it grows fast: no extrapolation.
- The merge violation sits where merging changes the exact posterior by less than the network's own width error (median |Δ ln area| net − exact 0.035, D1 0.023).
- The four largest KL of A (2b) are spectra with a long, thin exact posterior (correlation −0.70 to −0.98).
- **Plots:** the posterior figures showed the 1σ / 2σ ellipses, which in two dimensions hold 39 / 86 % of the probability, so the true θ looked "off"
  in most of them. The exact posterior is calibrated (20,000 fresh spectra on the fine layout: 39.2 % inside 1σ, 86.6 % inside 2σ, 68.2 % / 95.4 % inside
  the 68.3 / 95.4 % regions). All posterior plots of the notebook now show the 68 % / 95 % regions.


## 2026-12-07: repulsion at unlabeled held-out spectra (slice 008): one kernel per target at β = 50 makes the hot error bars nearly honest at no validation cost; in the band it passes at the edge; the place matters
_Runs `runs/2026_12_02_repulsion_unlabeled/out/` (31 runs, 2026-12-02 – 2026-12-07; config `config.toml`, stages in `queue.sh`). Hold-out setup of slice 006 (regions
**hot** T > 2000 K, n_train 61,034, `ood_test` 2,175; **band** 1000 < T ≤ 1200 K, n_train 58,943, `ood_test` 2,638), cosine with restarts, 123 epochs, M = 10, no dropout,
split by planet, 52 bins. Repulsion in μ space (standardized) at an unlabeled batch of `ood_val` inputs (held-out spectra of other planets than `ood_test`), fixed
bandwidth: per-spectrum kernel (h₀ = 6.94e-4 hot, 9.88e-4 band) or one kernel per target (h₀,d hot = 8.5e-6, 1.4e-5, 1.3e-5, 5.7e-6, 8.7e-5, 1.7e-5). A0 = the same kernel,
β, h at the training batch. **w** = median over spectra of |pull| / 0.6745 per target (1 = honest), on `ood_test`. β = 0 reference: slice 006 `{hot,band}_b0_seed{0,1,2}`.
Rules fixed before the runs (V: member val NLL ≤ β = 0 + 0.3, val RMSE ≤ 1.15×, no broken member; P1 σ_stat up beyond the β = 0 seed range, P2 |log w| ≤ 0.7 |log w(β = 0)|,
both on more than half of the hard targets (hot: all six, band: T), P3 ood RMSE ≤ 1.2×; "helps" = all; slice log). Scripts `checks/evaluate.py` (means over seeds →
`out/checks/evaluate.json`), `checks/per_seed.py`. Report `docs/notes/slice_008_results.pdf`, notes section "Repulsion where we predict"._

| setting (seeds) | val NLL cost | ood_test w (T, H2O, CO2, CH4, CO, NH3) | mean \|log w\| | V / P1 / P2 / P3 |
|---|---|---|---|---|
| hot β = 0 (3) | – | 1.72, 1.85, 1.55, 1.91, 2.92, 1.90 | 0.659 | – |
| hot A, one kernel, β 3e4, h₀ (3) | +0.102 | 0.40, 1.77, 1.47, 1.37, 1.28, 0.84 | 0.437 | ✓ / ✓ / ✗ 3 of 6 / ✓ |
| **hot A, per target, β 5e1 (3)** | +0.018 | 1.42, 1.36, 0.93, 1.12, 1.90, 0.91 | 0.262 | ✓ / ✓ / ✓ 6 / ✓ |
| hot A0, per target, β 5e1 (1) | +0.016 | 1.72, 1.90, 1.67, 2.02, 2.73, 1.95 | 0.678 | ✓ / ✗ / ✗ / ✓ |
| hot A, per target, β 1.5e2 (1) | +0.009 | 0.95, 0.55, 0.40, 0.58, 0.94, 0.99 | 0.364 | ✓ / ✓ / ✗ 3 / ✗ (H2O RMSE ×1.80) |
| band β = 0 (3) | – | T 3.82 | 1.340 | – |
| **band A, β 3e3, h₀ (3)** | +0.215 | T 0.52 (seeds 0.75, 0.47, 0.34) | 0.656 | ✓ / ✓ / ✓ / ✓ |
| band A0, β 3e3, h₀ (1) | −0.021 | T 3.50 | 1.252 | ✓ / ✗ / ✗ / ✓ |
| band A, β 1e3, h₀ (1) | −0.011 | T 2.96 | 1.085 | ✓ / ✓ / ✗ / ✓ |
| band A, β 1e4, h₀ (1) | +1.025 | T 0.26 | 1.331 | ✗ |

- **Hot, per target, β = 5e1 helps (3 seeds):** σ_stat on `ood_test` ×1.5–2.4, ood RMSE ×0.90–1.12; on validation RMSE ×0.98–1.01 and w unchanged. CO stays too narrow
  (1.65–2.35 per seed); seed 1 alone fails P3 (CH4 RMSE ×1.21). The gradient-ratio calibration of β was off ≈ ×100 for this kernel; β = 5e2–5e3 overshoot (w 0.2–0.9, ood RMSE up to ×24).
- **One kernel over all targets** puts the push into T (σ_stat ×13–15, w ≈ 0.4) and one or two random abundances; H2O and CO2 never move (3 seeds). Stronger pushes
  (3e5, 3e6 at 10 h₀) widen the held-out error bars ×20–80, break the accuracy and fail V.
- **Band, β = 3e3 helps, at the edge:** cost +0.215 (V1 ≤ 0.3), T σ_stat ×5.0, T RMSE ×0.57 (the mean improves), abundances unchanged; seed 2 alone fails P2. Steep in β.
- **The place matters (A helps, A0 at the same β, h does not), both regions:** at the training batch the pushes cost nothing and change nothing off the data
  (σ_stat ×0.86–1.08). With the per-spectrum kernel (β 3e4 / 3e5) A0 cost +1.1 / +2.7 nats. A0 seeds 1, 2 not run (cannot change P1).
- **Diversity without repulsion:** bootstrap (B1) does nothing off the data (σ_stat ×0.7–1.2) and costs +1.34; random priors (B2, s = 0.1 / 0.3 / 1 / 3) cost +2.1 / +5.0 / +9.9 / +15.4
  nats and widen more on validation than off the data.
- **Caveat:** β was chosen on `ood_test` at seed 0 and seeds 1, 2 are judged on the same spectra. Noise-free simulated spectra.


## 2026-12-08: Stage 0a model trained 1M steps on bins up to R = 300 (slice 009, step 0): close to exact inside the training range; formally not passed by one criterion on the diagnostic set B fine
_Slice 009. Same toy, network (Deep Sets, φ 128-128-128→64, ρ 256×3, full-covariance Gaussian), loss, AdamW, batch 128, cosine lr 1e-3 → 1e-5, seed 0,
ensemble of 5, test sets A–E, metrics and pass rule as in the entry 2026-12-03/04. New: training layouts R ∈ [0.5, 300] (≤ 884 bins; 2b / D1: [0.5, 100],
≤ 294), 1M steps (n_train = 1M × 128 = 128 M fresh simulations), per-member gradient clipping at norm 100, EMA of the weights (0.9999), validation every 10k
steps on 2048 spectra from the training range, weights with the lowest validation KL kept: **EMA weights of step 990k** (val KL 0.0095).
`runs/2026_12_08_stage0a_long/out`, GPU, 3.8 h; code `b27552b` (training snapshot in `out/code` identical), evaluated on the CPU with `b27552b`.
New test sets (`eval/new_sets.*`, also computed for 2b and D1): **C2** R log-uniform in [300, 1000] (beyond every training range, 1000 spectra, seed 105);
**S** regular full-range layouts with 1–3000 bins, the same 400 (θ, exposure) at every bin number, fresh noise (seed 106).
Width = network sd / exact sd; KL = KL(exact ‖ network). Notebook `notebooks/slice_009_stage0a_long.py`._

| run | A: KL, sd r / a, cov 68 / 95 | A: % \|σ_r ratio − 1\| > 0.1; % within ±5 % (r / a) | B fine: KL, sd r / a | B coarse: KL, sd r / a | C: KL, sd r / a | C2: KL, sd r / a | D KL | E: Δlogdet net (exact 0.342), % narrower (> 5 % in area) |
|---|---|---|---|---|---|---|---|---|
| 2b (90k, R ≤ 100) | 0.027, 0.031 / 0.030, 0.692 / 0.955 | 11.3; 63.7 / 64.6 | 0.044, 0.116 / 0.027 | 0.081, 0.130 / 0.130 | 0.91, 0.64 / 0.74 | 6.1, ×38 / ×19 | 0.011 | 0.329 ± 0.015, 32 % (11 %) |
| D1 (270k, R ≤ 100) | 0.014, 0.019 / 0.027, 0.691 / 0.960 | 3.4; 81.0 / 75.0 | 0.022, 0.071 / 0.028 | 0.035, 0.032 / 0.037 | 0.61, 0.41 / 0.46 | 8.6, ×105 / ×87 | 0.006 | 0.334 ± 0.014, 27 % (5 %) |
| **new (1M, R ≤ 300)** | **0.009, 0.014 / 0.016, 0.683 / 0.960** | **2.0; 88.8 / 86.4** | **0.018, 0.061 / 0.011** | **0.015, 0.013 / 0.015** | **0.021, 0.040 / 0.049** | **0.18, 0.20 / 0.22** | **0.001** | **0.342 ± 0.014, 20 % (0.7 %)** |

(sd columns: median width − 1, signed; all positive = too wide.) Set S, mean KL (= excess NLL over the exact posterior) and median width of r at
1 / 30 / 300 / 500 / 800 / 1200 / 2000 / 3000 bins:
2b 0.026 / 0.013 / 0.075 / 0.41 / 2.5 / 5.1 / 7.4 / 8.9, width 1.01 / 1.02 / 1.09 / 1.28 / 3.4 / 17 / 58 / 149;
D1 0.012 / 0.010 / 0.044 / 0.27 / 2.5 / 6.5 / 10 / 13, width 1.00 / 1.01 / 1.05 / 1.20 / 2.9 / 27 / 174 / 453;
**new 0.003 / 0.004 / 0.010 / 0.017 / 0.026 / 0.067 / 0.62 / 5.1, width 1.00 / 1.01 / 1.01 / 1.02 / 1.04 / 1.09 / 1.42 / 7.5.**

- **Pass rule (C1–C4 on A, B fine, B coarse): NOT PASSED, by one criterion:** σ_r on B fine +6.1 % (limit 5 %; all five members +5.5–6.4 %). A and
  B coarse pass every criterion; a on B fine +1 %. Since slice 009, B is a diagnostic set (looked at by 2b, D1, D2), so this is not a Stage 0a verdict;
  the revised protocol (slice plan, step 5) decides on fresh layouts.
- **Inside the training range the network is close to exact:** C (R 150–300, inside the new range) went from +41 % (D1) to +4 %; on S the width
  stays within 1.5 % up to 300 bins and the excess loss is below D1's at every number of bins (1.1–4.4×).
- **Beyond the training range (884 bins) it degrades gradually, then breaks:** +4 % at 800, +9 % at 1200, +42 % at 2000, ×7.5 at 3000 bins
  (2b and D1 break right after their 294). No generalization in the number of bins; to apply it at R ≈ 1000 the training must reach there.
- **Noise dependence (B, median width of r at m < 0.6 / m > 1.6, corr with ln m):** B fine 1.079 / 1.052, −0.32 (D1 1.102 / 1.060, −0.32): mostly
  a constant offset of that layout, as before. B coarse 1.067 / 0.980, −0.59 (D1 1.137 / 0.979, −0.71): the low-noise excess halves.
  C split by R: 1.033 (150–200), 1.046 (200–300) (D1 1.22, 1.84).
- **Training is slow but keeps improving:** median KL on A 0.027 → 0.014 → 0.009 for 90k → 270k → 1M steps. Validation KL of the raw weights
  falls slowly and noisily while the lr is high (0.06–0.25 between 100k and 500k steps) and steadily in the decay phase (0.053 at 600k, 0.020 at 800k,
  0.010 at 1M); the EMA weights are 2–3× lower mid-run and equal at the end.
- **Loss spikes:** from step 130k to the end, in 47 of 100 windows of 10k steps, one to four members met a batch with an enormous loss
  (window-mean NLL up to 1e12, gradient norms up to 1e18; per 200k steps: 2, 15, 15, 9, 6 windows). Clipping kept training stable; no trace in the
  test sets (largest KL in A 0.67, D1 on the same spectrum 1.31; KL > 0.2 in 0.75 % of A, D1 1.5 %). Cause not yet examined.
- Ensemble vs members on A: median KL 0.009 vs 0.0125–0.014 per member.

## 2026-12-08: Stage 0a, lower peak learning rate (slice 009, lr test): slower, not faster
Run `runs/2026_12_08_stage0a_lr/` (`out_lr3e-4`, `out_lr1e-4`): attempt 2b of slice 007 (R ∈ [0.5, 100], 90k steps, batch 128, seed 0, cosine to 1e-5,
no clipping / EMA) with only the peak lr changed; both on the GPU in parallel, ≈ 16 min; code `2db0124`. Metric: median KL(exact ‖ ensemble) on the
512 validation spectra of 2b and D1 (same seed, same set). Reading rule fixed in the run's Readme before the run.
- At 90k steps: peak 1e-3 (2b) **0.0247**, peak 3e-4 **0.0528**, peak 1e-4 **0.1835** (D1, 1e-3 for 270k steps: 0.0125). Member KLs do not overlap
  (2b 0.032–0.036, 3e-4 0.058–0.068, 1e-4 0.19–0.22). Median σ ratios +3 %, +5 %, +15 %.
- A lower peak lr is worse at every step from 60k on. The high-lr phase is where the progress is made; the low-lr phase removes the lr noise and makes
  it visible (the "most gain at low lr" of D1 and the 1M run). Too high a peak lr is **not** why Stage 0a learns slowly. Untested: a higher peak lr. One seed.

## 2026-12-08: Stage 0a, higher peak learning rate and seed spread (slice 009, lr test batches 1–2): peak lr flat from 1e-3 to 3e-3 on the training distribution; 2e-3 halves the error on the coarse fixed layout
Same run directory and protocol as the entry above (`runs/2026_12_08_stage0a_lr/`, Readme: reading rules fixed before each batch; 2b settings, 90k steps,
4 runs in parallel on the GPU, ≈ 17 min per batch; `eval0a --no-new`, test sets A–E). Higher lr arms with per-member gradient clipping at norm 100
(control: 1e-3 + clip = 2b within seed noise).
- Test set A (2000 random layouts of the training distribution), median KL at 90k: 1e-3 four runs (seeds 0, 0 + clip, 1, 2) 0.025–0.027;
  2e-3 (seeds 0, 1) 0.025, 0.025; 3e-3 (seeds 0, 1) 0.026, 0.027; 5e-3 1.11 (diverged: non-finite gradient norms in 13 of 18 windows). D1 (270k): 0.014.
- B coarse (diagnostic only): 1e-3 0.081–0.088 (σ error 13–16 %), 2e-3 0.058 / 0.053, 3e-3 0.048 / 0.045 (σ error 7–8 %): a real gain (rule:
  both seed-1 runs below all 1e-3 runs). B fine 0.039–0.044 → 0.034–0.038. C (R 150–300): 0.59–1.00 → 0.48–0.56.
- Conclusion with the entry above: **the peak learning rate is not why Stage 0a learns slowly** (flat from 1e-3 to 3e-3 on A, worse below,
  diverges at 5e-3). 2e-3 is the best tested value: same on A, better on the hard fixed layouts. 3e-3 meets non-finite gradients (clipped).

## 2026-12-08: Stage 0a, cosine with warm restarts and decaying peaks (slice 009): worse at the end of training, better at any intermediate step
Run `runs/2026_12_08_stage0a_restarts/` (Readme: schedule, reading rule fixed before the run, tables): base of steps 1–2 (2b settings, R ∈ [0.5, 100],
90k steps, batch 128, peak 2e-3, per-member clipping at 100, seed 0), schedule `train0a.make_schedule` (code `07fa623`): R + 1 equal cycles, cycle k
peaks at 2e-3 · g^k, cosine to 1e-5. Three runs in parallel, ≈ 17 min. Baseline: the cosine runs of the lr test (`out_lr2e-3_clip`, seeds 0 / 1).
Metric: median KL(exact ‖ ensemble) on test set A (2000 spectra) and on the 512 validation spectra.
- A at 90k: R = 2, g = 0.5 **0.0285**; R = 4, g = 0.5 **0.0303**; R = 4, g = 0.7 **0.0301**; cosine 0.0253 / 0.0245 (eight cosine runs at peak 1e-3 to
  3e-3: 0.0245–0.0270). Rule: > 0.028 = worse, for all three (R = 2 at the border). B coarse 0.088 / 0.150 / 0.090 vs 0.058 / 0.053; D 0.016–0.021 vs 0.009.
- Validation KL at the cycle ends is 2–6× below the cosine at the same step up to 60k (e.g. 30k: 0.054 vs 0.30 / 0.34), still lower at 72k (0.035 vs 0.056 / 0.062), higher at 90k.
- Reading: restarts give an anytime model, not a better one at a fixed budget. Marco (2026-12-08): plain cosine for steps 1–2. One seed per arm.

## 2026-12-08: Stage 0a, why it learns slowly (slice 009, steps 1–2): the number of spectra seen is the main brake, the bin physics a part
Run `runs/2026_12_08_stage0a_steps12/` (Readme: settings, table; reading rules fixed beforehand in `docs/slices/009-stage0a-followup.md`).
Base of all arms: 2b settings (R ∈ [0.5, 100], 90k steps, batch 128, plain cosine from peak 2e-3 to 1e-5, per-member clipping at 100), seeds 0 and 1;
baseline = the two lr-test runs at these settings. Four runs in parallel on the shared GPU, code `07fa623` + uncommitted diff (snapshot in the run).
Metric: median KL(exact ‖ ensemble) on test set A (2000 spectra) at 90k; B = the two fixed layouts of plan Fig. 1 (diagnostic).
- **O1, exact bin average as a 25th token feature** (`SetConfig.oracle_fbar`): A **0.0154 / 0.0152** (base 0.0253 / 0.0245) → rule: part of the
  brake. B coarse σ_r +1.0 / +2.5 % (base +8.1 / +7.4 %), B fine +6.7 / +7.1 % (base +11.0 / +10.5 %, between the rule's marks). C (R 150–300,
  beyond training) 0.22 / 0.21 vs 0.51 / 0.56. 20.5 min vs 17.
- **O2, batch 512** (4 micro-batches of 128, `TrainConfig.grad_accum = 4`; a real batch of 512 ran out of GPU memory): A **0.0118 / 0.0118** →
  rule: the main brake. Share of A with σ_r off > 10 %: 3.8 / 3.0 % (base 13.6 / 16.2 %). 70 min, 46 M spectra. D1 (base model, peak 1e-3,
  270k steps, 35 M spectra, 62 min, one seed): A 0.0137. O2 and D1 end close at similar cost: spectra seen matter, not steps; per hour a larger
  batch is not cheaper (profile, one run alone: host 4.4 ms + GPU 2.7 ms per batch of 128, not overlapped).
- Calibration on A unchanged in all arms (coverage 0.69–0.70 / 0.96).

## 2026-12-09: Stage 0a, cheaper spectra and precision features (slice 009, step 3' phase 1): layout pool equivalent, precision features a small gain
Run `runs/2026_12_09_stage0a_pool/` (Readme; rules fixed beforehand in `docs/slices/009-stage0a-followup.md`, "Reading rules for step 3'").
O2 settings (R ∈ [0.5, 100], 90k steps, effective batch 512 as 2 × 256 with gradient accumulation, cosine 2e-3 → 1e-5, clip 100), seeds 0 and 1,
four runs in parallel on the shared GPU, code `6423f8c` + uncommitted diff (snapshot `out_code_p1`). Metric: median KL on test set A at 90k.
- **P, layout pool** (`train.pool_size = 1e6`: layouts drawn once, kept on the GPU, each reused ≈ 46×; θ, exposure, noise fresh on the GPU):
  A **0.0125 / 0.0131** vs O2 with fresh layouts 0.0118 / 0.0118 → rule (≤ 0.0135): equivalent. B fine σ_r +7.2 / +6.9 %, C 0.54 / 0.59.
- **F, pool + precision features** (`model.precision_feats`: w = (σ_ref/σ)², w (y − 1.5)/0.5): A **0.0111 / 0.0113** = 0.87 / 0.88 of the P mean
  → rule: small gain. B fine σ_r +4.8 / +5.1 %, B coarse +2.4 / +4.9 %, C (R 150–300) 0.25 / 0.33. Coverage on A 0.68 / 0.96 in all runs.
  007 pass rule: F seed 0 meets every criterion (first run to do so); seed 1 misses only B fine (median |σ_r ratio − 1| 5.1 % vs 5 %). All
  earlier runs fail on B fine (1M-step run 6.1 %, O2 6.2 / 5.8 %, P 7.2 / 6.9 %).
- Speed: one run alone (3k-step benchmark) fresh batch 128 ≈ 11 ms per step, pool batch 512 ≈ 7.5 ms (≈ 5.5× the spectra per second).
  Four runs in parallel: 46 M spectra in 50 min (O2: 70 min next to the two O1 runs): with several runs the GPU is the limit. Two runs in
  parallel with a real batch of 512 ran ≈ 3× slower than with 2 × 256 (GPU memory nearly full, 21 of 24.5 GB).

## 2026-12-09: Stage 0a at R ≤ 100 passes (slice 009, step 3' phase 2: layout pool + precision features, 512 M spectra)
Run `runs/2026_12_09_stage0a_pool/out_l_s{0,1}` (`config_phase2.toml`; rules fixed beforehand in the slice file). Pool of 4M layouts, precision features,
1M steps of 512 (2 × 256), plain cosine 2e-3 → 1e-5, clip 100, EMA 0.9999, keep_best (by validation KL), seeds 0 and 1 in parallel, 4.5 h each.
- **Both seeds meet every criterion of the 007 rule** (first time for two seeds): A median KL **0.0031 / 0.0032** (1M-step run of step 0: 0.0094),
  B fine σ_r +2.0 / +2.1 % (every earlier run +4.8 to +11 %), B coarse −0.3 / +0.5 %, coverage on A 0.686 / 0.958–0.960. C (R 150–300) 0.12 / 0.13.
- Not levelled off: raw validation KL −74 / −60 % over the last 20 % of the steps. Bin-number scan: KL ≤ 0.006 up to 300 bins, 0.03 at 500,
  ≈ 0.4 at 800; C2 (R 300–1000) 7.4 / 3.2 → the range limit is the training range, as before.
- Loss spikes in about half of the 10k-step member windows (1M run: 65 / 500; 90k runs: none), contained by clipping; cause not examined.

## 2026-12-09: Stage 0a model L: calibration at every level, and the members' disagreement flags the out-of-range failure (slice 010)
Model L (`runs/2026_12_09_stage0a_pool/out_l_s{0,1}`, seed 0 = the chosen one by validation KL); every member's posterior re-predicted on the
CPU on the `eval0a` test sets (`runs/2026_12_09_stage0a_best/`, identical KL to the stored evaluation); notebook `notebooks/slice_010_stage0a_eval.py`, sections 4–5.
- **Calibration curve** (fraction of true θ inside the 2-d credible region of level p, p = 0.02 … 0.98): on A (2000), B fine, B coarse, D (1000 each)
  L follows the exact posterior within ≈ 0.01 at every level (both seeds); per parameter z = (θ − μ_net)/σ_net on A: mean 0.01, sd 1.00.
  C (R 150–300): regions too large in the middle (30 % → 0.35, 50 % → 0.55), z mean −0.29 / +0.22 (r / a).
  Beyond: 30 % region holds 39 % at 800 bins (set S), 81 % at 2000, 69 % on C2; 95 % region 90 % at 1200 bins; the 68 % point stays 0.70–0.74 up to 1200 bins.
- **Accuracy** (RMSE of the estimate against the true θ, prior sd; L s0 vs exact posterior mean): A 0.144 / 0.350 vs 0.144 / 0.349 (r / a),
  B fine 0.066 / 0.148 (same), B coarse 0.170 / 0.501 vs 0.168 / 0.497, D 0.320 / 0.975 vs 0.319 / 0.973; median area of the 68 % region within
  1–3 % of exact. Set S: equal to exact up to 300 bins, +4 % at 500, 1.7 / 4.8 at 800. C (R 150–300): 1.33 / 3.36 vs 0.117 / 0.235 (a few spectra
  far off; median errors +10–30 %). D: calibrated and optimal, but one bin constrains only r + a f̄ (exact correlation −0.99).
- **Member spread vs error** (sd of the 5 member means vs |ensemble mean − exact mean|, exact sd units): A 0.05 vs 0.04 (median), per-spectrum rank
  corr. 0.25; C2 23 / 12 vs 13 / 6.5 (r / a), rank corr. 0.94. The spread is about the size of the error or larger.
- **Member disagreement D** (rms Mahalanobis distance of the member means from the ensemble mean, average member covariance; needs no exact
  posterior), threshold = 95 % quantile on A (0.19 / 0.19): flagged on S 1–3 % at 8–200 bins (6–19 % at 1–3 bins), 10 / 13 % at 300,
  **89 / 91 % at 500 bins where 32 / 29 % have KL > 0.05**, 97–100 % at 800–3000 (s1: 82–88 % at 2000–3000); C2 97.5 / 91 %; C 95 / 97 %;
  B coarse 22 %; single spectra of A with KL > 0.05: 55 / 60 % flagged. → an out-of-range warning that fires before the failure, weak inside the range.

## 2026-12-09: the ballpark generator (slice 011, step 1): grid converged, float32 accurate, ≈ 2 ms per batch of 512 on the GPU
Generator `source_jax/atmo/` (isobaric transit formula, made-up bands "bands-v0", untuned), tests `tests_jax/test_atmo.py`, timing
`runs/2026_12_09_atmo_generator/`. Noise σ in units of the generator's own σ (photon-like, scaled to the planet's scale-height signal).
- **Fine grid:** Δln λ = 4e-4 (6870 points, 0.5–7.8 µm). Binned depths vs a grid 8× finer (400 prior draws, float64): max 0.011 σ (R = 100),
  0.020 σ (R = 300); 2× coarser: 0.041 / 0.078 σ.
- **float32 vs float64:** max 0.0017 σ (R = 10, 100, 300; 2000 draws), after storing cross sections / m_u (in SI units the CIA coefficient
  underflowed float32: errors up to 3.7 σ).
- **Speed:** `simulate` (θ, planet, noise, binning) 1.9–3.8 ms per batch of 512 random layouts (R 1–100, up to 288 bins) on the RTX 4090
  (shared), CPU 16–23 ms; one training step of model L ≈ 16 ms.
- **First ballpark look** (Ariel-like 52 bins; 5000 draws vs our 105,887 spectra; percentiles 5/25/50/75/95): feature size (max − min) / mean
  depth 0.025 / 0.077 / 0.14 / 0.25 / 0.49 vs data 0.026 / 0.082 / 0.16 / 0.29 / 0.66; mean depth 0.0003 / 0.0013 / 0.0047 / 0.018 / 0.083 vs
  0.0003 / 0.0008 / 0.0018 / 0.0077 / 0.019 (too many large planets around small stars; to tune in step 2).

## 2026-12-09: the ballpark generator against our data (slice 011, step 2): in the ballpark, bands frozen (bands-v1)
`runs/2026_12_09_atmo_generator/ballpark.py`: 20,000 generator draws (seed 0) vs our 105,887 spectra on the Ariel-like 52 bins, noise-free;
notebook `notebooks/slice_011_toy_generator.py`, section 2. Shape s = (d − min) / (max − min) per spectrum; signature of a parameter = mean s
of the spectra in the top fifth of its prior range minus the bottom fifth (T: hottest minus coolest fifth).
- **Mean depth** (percentiles 5/25/50/75/95): 0.00034 / 0.00079 / 0.0019 / 0.0078 / 0.018 vs data 0.00033 / 0.00077 / 0.0018 / 0.0077 / 0.019
  (by construction: radius ratio drawn from our data given T).
- **Feature size / mean depth:** 0.023 / 0.070 / 0.13 / 0.23 / 0.45 vs 0.026 / 0.082 / 0.16 / 0.29 / 0.66; below 0.02: 3.9 % vs 3.5 %, above 0.5:
  3 % vs 10 %.
- **Signatures:** correlation with our data H2O 0.81, CO2 0.70, CH4 0.91, CO 0.90, NH3 0.83, T 0.55; peak heights 1.2–1.5× ours (CO 2×).
- **Shape median** at the last bin (7.3 µm): 0.46 vs 0.86 (weaker red continuum).

## 2026-12-09: Deep Sets model L on the ballpark generator, first look (slice 011, step 3; 100k steps, preliminary)
Run `runs/2026_12_09_atmo_deepsets/out_first_{g_s0,g_s1,sp_s0}` (code `6fa9727` + uncommitted fixes in `out_code_first/uncommitted.diff`:
w squash, NaN-safe clipping, bounded covariance head). Model L settings (precision features, 2 × 256, cosine 2e-3 → 1e-5 over 100k steps,
clip 100, EMA 0.9999, keep_best by validation NLL), pool 1M layouts; G = random layouts R ∈ [0.5, 100] (seeds 0, 1), SP = Ariel 52 bins only
(seed 0). Test sets `source_jax/atmo/evaluate.py` (A 5000 random layouts, ariel 5000, merged, C, C2, bin scan S; CPU). Units: prior sd of
each parameter (RMSE / prior sd; NLL of the prior-standardized θ, without (d/2) log 2π). Rules output: `rules_first.txt`.
- **Ariel bins, RMSE / prior sd (T, H2O, CO2, CH4, CO, NH3):** G s0 0.456 / 0.430 / 0.325 / 0.332 / 0.531 / 0.571 (s1 within 0.003);
  SP 0.389 / 0.410 / 0.309 / 0.321 / 0.514 / 0.550. Ratio G / SP 1.17 (T), 1.03–1.05 (molecules). NLL G −4.61 / −4.59, SP −5.38
  (ΔNLL +0.77 / +0.79 → Q2 "large cost" at this budget; SP val NLL −0.035 over the last 20 % of steps).
- **Merged Ariel bins (26 + lone bins):** G NLL −3.94 / −3.96; SP +8.61 (never trained on that binning).
- **Calibration (Q1: miscalibrated, both seeds):** set A, log X: 68 % coverage 0.62–0.65, 95 % 0.97–0.98; T 0.73 / 0.96; joint 68 % 0.75.
  Ariel: log X 68 % 0.68–0.71, 95 % 0.975–0.987; T 0.73; joint 0.80. Pattern: posteriors flatter than a Gaussian (log X), T too wide.
- **Upper limits (lowest third of each log X, set A):** grouped by predicted value: mean pull −0.02 to −0.06, coverage 0.59 (H2O) to 0.67
  (CO) → fail (proposed Q3); grouped by true value (rule as fixed; also fails for an exact posterior): pull −0.7 to −1.0, coverage 0.46–0.58.
- **Beyond the range / D:** NLL vs bins minimal at ≈ 80–300 bins (−5.5), rises from 500 bins (−2.4 at 1200); D flags ≈ 5 % in range, 80–100 %
  from 500 bins; on ariel 32–36 %, C 86 %, C2 97–100 %. Spearman(D, error in standardized units) on A −0.63.
- **Training:** ≈ 28 ms per step each (three runs on one RTX 4090), 48 min; loss spikes in most 5k windows up to 40k steps (gradient norms
  up to 1e13, clipped, no update skipped), none in the last 20k. Two earlier attempts (v0 NaN, v1 dead member) and their fixes: slice 011 log.

## 2026-12-09: pulls of the first-look runs against a unit Gaussian (slice 011, step 3; 100k steps, preliminary)
Same runs and test sets as the entry above (`runs/2026_12_09_atmo_deepsets/out_first_*`, saved `eval/arrays.npz`); computed in
`notebooks/slice_011_toy_generator.py` section 4.6. Pull t = (θ_true − mean) / sd per parameter, moment-matched ensemble Gaussian
(as `evaluate.metrics`). Q3 now grouped by the predicted value (amendment approved by Marco; verdict unchanged: fail).
- **sd / kurtosis of t** (T, H2O, CO2, CH4, CO, NH3; unit Gaussian 1 / 3). G s0 on A: sd 0.97–0.99; kurtosis 6.8 (T), 2.2–2.7 (log X).
  G s0 on ariel: sd 0.94 / 0.94 / 0.90 / 0.92 / 0.93 / 0.92; SP s0 on ariel: 0.97–1.01 (kurtosis of H2O 9–10 on ariel for both: a few outliers).
  G s1 within 0.01 (sd) of G s0.
- **log X:** flat-topped, tails cut off: |t| > 2.5 for 0.3–0.6 % of set A (Gaussian 1.2 %); flattest in the lowest predicted third.
- **T:** right tail, t > 3 for 1.0 % of set A (Gaussian 0.13 %), half of them with T > 3000 K (99 % of the prior below 3300 K). The three
  worst spectra of A by NLL (G s0): #2453 (5 bins, T 5087 K predicted 1365 ± 427), #4715 (1 bin, T 4175 K predicted 1411 ± 486),
  #555 (10 bins, log X_CO2 −8.66 predicted −5.42 ± 0.66).

## 2026-12-10 — slice 011: Deep Sets model L, 1M-step runs diverged (stopped at ≈ 490k)
Run `runs/2026_12_09_atmo_deepsets/out_{g_s0,g_s1,sp_s0}` (tag `step3`, config.toml: lr 2e-3 cosine over 1M, clip 100, min_diag 1e-3,
offdiag_max 10; G seeds 0 / 1, SP seed 0, layout_set ariel). Validation: 2048 spectra per run (seed + 2000), NLL in prior-standardized units
without the constant. Stopped by a Windows Update restart at 494k / 492k / 484k steps; not evaluated.
- Best validation NLL during the run: G s0 −0.94 (EMA, 80k), G s1 −0.87 (EMA, 110k), SP −5.09 (raw, 70k); first look (100k, cosine over
  100k): −1.24 / −1.16 / −5.34. At 480k: +0.47 / +1.00 / +41.7.
- Dead members at 480k (of 5): G s0 1, G s1 2 (collapsed to the prior, NLL 3.0), SP 3 (two frozen with non-finite gradients, NLL 1e19–1e23).
- Diagnosis: slice log 2026-12-10 (`docs/slices/011-realistic-generator.md`), scripts `runs/2026_12_09_atmo_deepsets/diag/`.

## 2026-12-11 — slice 011: decay branches at 200k (250k steps) vs the 100k first look: small gain, calibration unchanged
Runs `runs/2026_12_09_atmo_deepsets/out_dec200_{g_s0,g_s1,sp_s0}`: branched from the 200k checkpoints of the fixed 1M-schedule test
(`out_{g_s0,g_s1,sp_s0}`, lr 1.81e-3; min_diag 1e-2, nll_q_cap 50, rescue) with a linear decay to 1e-5 over 50k steps (`train.branch_from`,
`branch_steps`; code = `7bcbb9e` + branch option, snapshot `out_code_dec200`). No rescue needed. Evaluated with `atmo/evaluate.py` (CPU);
first look = `out_first_*` (100k, cosine). NLL in prior-standardized units without the constant.
| set | G s0 first → 250k | G s1 first → 250k | SP first → 250k |
|---|---|---|---|
| validation NLL | −1.240 → −1.295 | −1.159 → −1.194 | −5.338 → −5.334 |
| A (random layouts) NLL | −1.163 → −1.226 | −1.172 → −1.222 | — |
| Ariel NLL | −4.608 → −4.686 | −4.593 → −4.696 | −5.380 → −5.371 |
| merged Ariel NLL | −3.939 → −4.084 | −3.960 → −4.065 | +8.61 → +17.9 |
| C2 (R 300–1000) NLL | +3.64 → +14.96 | +2.62 → +13.68 | — |
- RMSE / prior sd on A and Ariel: 0.1–3 % lower (T on Ariel G 0.456 → 0.447 / 0.453 → 0.440; SP 0.389 → 0.388).
- Gap G − SP on the Ariel bins (Q2): ΔNLL 0.77 / 0.79 → 0.69 / 0.68; RMSE ratio T 1.17 → 1.15 / 1.13, molecules 1.03–1.04.
- Calibration unchanged: 68 % coverage on A, log X 0.62–0.65, T 0.73 (as at 100k).
- Beyond the training range worse: C2 RMSE 50–120 prior sd (100k: 2–9).
- Reading: 2.5× the steps buy 0.05–0.1 nats; SP is saturated at 100k. More steps are not where the gains are; the Gaussian head is.


## 2026-12-12 — slice 012: input normalization and new encoders (100k): Set Transformer best, −5 % RMSE on Ariel bins
Runs `runs/2026_12_12_model_improvements/out_{base,norm,ds2ab,ds2d,gru,st}_s{0,1}`: generator pool 1M layouts (G), 100k steps, cosine,
5-member ensembles, effective batch 512 (GRU / Set Transformer / 2d as 128 × 4 micro-batches), min_diag 1e-2, q cap 50, rescue; seeds 0, 1.
Code `9eb0d79` (snapshot per run `out_code_*`), evaluated with `atmo/evaluate.py` (CPU). R̄ = mean over the 6 parameters of RMSE(ensemble
mean) / prior sd; Δ vs the mean of the two base seeds (R̄ ariel 0.4403, A 0.7064, merged 0.4687). NLL in prior-standardized units without the constant.
| variant | params | Δ R̄ ariel s0 / s1 | Δ R̄ A s0 / s1 | Δ R̄ merged s0 / s1 | NLL ariel | R̄ C2 |
|---|---|---|---|---|---|---|
| base (011 inputs, Deep Sets) | 200k | −0.2 / +0.2 % | 0.0 / 0.0 % | +0.1 / −0.1 % | −4.61 | 9.3 |
| norm (weighted c, amplitude s, SNR σ) | 200k | −2.5 / −2.6 % | −0.2 / −0.2 % | −2.2 / −2.2 % | −4.93 | 1.7 |
| 2ab (norm + residual MLP + multi pooling) | 566k | −1.9 / −2.1 % | −0.5 / −0.5 % | −2.3 / −2.2 % | −4.76 | 0.62 |
| 2d (norm, wide Deep Sets, control) | 612k | −3.0 / −3.1 % | −0.4 / −0.4 % | −2.8 / −2.9 % | −5.01 | 54.5 |
| GRU (norm, bidirectional, sorted by λ) | 471k | −4.5 / −4.3 % | −0.8 / −0.8 % | −3.7 / −3.8 % | −5.16 | 0.56 |
| **Set Transformer** (norm, 2 blocks, PMA) | 604k | **−5.2 / −5.1 %** | **−1.4 / −1.4 %** | **−5.5 / −5.4 %** | **−5.29** | 0.55 |
- Set Transformer per parameter on ariel (seed mean): T −12.9 %, log X −2.9 to −4.4 %; no parameter worse on any main set.
- Reading rule (≥ 2 % on ariel and A, both seeds): no variant passes (A); seed noise on A 0.01 %.
- C2 (R 300–1000) and S1200 are outside the training range: attention / GRU stay sane (S1200 R̄ 0.42 vs base 0.52).
- Speed with three runs in parallel: Deep Sets 44 ms/step, GRU 105, Set Transformer 127.

## 2026-12-12 — slice 012: new test set F (full range, ≥ 35 bins): all models close, Set Transformer −1.1 %
Set F (`source_jax/atmo/evaluate.py`, seed 206): 5000 layouts of set A's distribution (R log-uniform 0.5–100, jitter, merges) conditioned on
covering 0.5–7.8 µm without holes and on ≥ 35 bins (`layouts.full_layout`, rejection); 35–275 bins, median 92. Same 12 runs as the entry
above (`runs/2026_12_12_model_improvements/out_*_s{0,1}`), evaluated with `--sets F` (CPU); R̄ and NLL as above, Δ vs the base seed mean (0.4125).
| variant | R̄ F s0 / s1 | Δ s0 / s1 | NLL F |
|---|---|---|---|
| base | 0.4125 / 0.4124 | 0.0 / 0.0 % | −5.39 |
| norm | 0.4114 / 0.4118 | −0.3 / −0.2 % | −5.43 |
| 2ab | 0.4149 / 0.4146 | +0.6 / +0.5 % | −5.35 |
| 2d | 0.4113 / 0.4114 | −0.3 / −0.3 % | −5.44 |
| GRU | 0.4079 / 0.4081 | −1.1 / −1.1 % | −5.54 |
| Set Transformer | 0.4081 / 0.4077 | −1.1 / −1.1 % | −5.55 |
- Set Transformer per parameter (seed mean): T 253 K (base 260), log X 0.43–0.78 dex; cov68 0.66–0.71 for all variants.
- 011's Ariel-only SP (`runs/2026_12_09_atmo_deepsets/out_first_sp_s0`) on F: R̄ 1.45, NLL +13.1.
- Reading: the −5 % of the Set Transformer on the Ariel bins does not carry over to generic full-range layouts; there all models are near
  the same level, and the baseline is weaker on the Ariel binning (R̄ 0.440) than on F (0.413).

## 2026-12-13 — slice 012: Set Transformer at 200k + 50k (final model): −4.4 % ariel, −1.3 % A vs 011's runs of record; 250k ≈ 100k
Runs: `runs/2026_12_12_model_improvements/out_dec200_st_s{0,1}` (G, random layouts R 0.5–100) and `out_dec200_stsp_s0` (SP, Ariel bins only);
parents `out_long_*` (cosine over 1M stopped at 200k), branches = 50k linear decay to 1e-5 (011's recipe of record). Set Transformer on the
normalized inputs (`model.encoder = "settransformer"`, c_weighted, amp_norm, snr_sigma), 5 members, effective batch 512 (128 × 4), fresh θ /
noise every batch, pool of 1M layouts; selection by validation NLL (keep_best). Test sets of 011 / 012 (5000 spectra each; C2 2000), CPU evaluation.
References: 011 `runs/2026_12_09_atmo_deepsets/out_dec200_{g_s0,g_s1,sp_s0}` (main checkout; evaluated on set F on 2026-12-12) and the 012
Set Transformer at 100k (`out_st_s{0,1}`). R̄ = mean over the 6 parameters of RMSE(ensemble mean) / prior sd; Δ vs the mean of 011 G s0, s1.
| run | R̄ ariel | R̄ A | R̄ F | R̄ merged | R̄ C2 | NLL ariel |
|---|---|---|---|---|---|---|
| 011 G s0 / s1 | 0.4366 / 0.4361 | 0.7046 / 0.7048 | 0.4120 / 0.4121 | 0.4661 / 0.4658 | 67.7 / 57.2 | −4.69 / −4.70 |
| ST 100k s0 / s1 | 0.4174 / 0.4177 | 0.6965 / 0.6962 | 0.4081 / 0.4077 | 0.4430 / 0.4433 | 0.552 / 0.548 | −5.29 / −5.29 |
| **ST 200k+50k s0 / s1** | **0.4172 / 0.4172** (−4.4 %) | **0.6953 / 0.6950** (−1.3 / −1.4 %) | **0.4074 / 0.4073** (−1.1 %) | **0.4422 / 0.4420** (−5.1 %) | 0.546 / 0.544 | −5.30 / −5.30 |
| 011 SP | 0.4153 | (off its binning) | 179.7 | 4.61 | 1332 | −5.37 |
| ST SP 200k+50k | 0.4147 | 13.5 | 0.900 | 0.769 | 3.54 | −5.38 |
- Per parameter, ariel, RMSE / prior sd (T, H2O, CO2, CH4, CO, NH3): 011 G s0 [0.447, 0.426, 0.322, 0.331, 0.527, 0.567]; ST s0
  [0.393, 0.412, 0.310, 0.322, 0.515, 0.551] (T −12 %, molecules −1.6 to −3.7 %); ST SP [0.387, 0.410, 0.309, 0.320, 0.513, 0.549].
- **250k vs 100k (Set Transformer, seed means): ariel −0.1 %, A −0.2 %, F −0.1 %, merged −0.2 %** (C2 −0.9 %, S1200 −1.3 %): longer training buys
  nothing on the training distribution. Ensemble sizes 1 / 5 / 10 / 20 (100k runs): R̄ ariel 0.4191 / 0.4174 / 0.4174 / 0.4178 (slice log).
- G − SP on the Ariel bins: 0.4172 vs 0.4147 (0.6 %); NLL −5.30 vs −5.38.
- Calibration (side info; pull = (mean − true) / σ of the moment-matched ensemble Gaussian, w = median |pull| / 0.6745): ST ariel w T 0.93,
  molecules 1.04–1.10 (σ ≈ 5–10 % small at the median), cov68 0.66–0.71, |pull| > 3: 0.1–0.7 %; 011 G w 0.90–1.05, cov68 0.69–0.73; SP (both)
  w 0.95–1.11. w > 1 with cov68 ≈ 0.67: the pull distributions are not Gaussian (flat posteriors of undetectable abundances).
- Speed: three Set Transformers in parallel ≈ 140 ms/step (G and SP alike); 200k in ≈ 8 h, branch 50k ≈ 2 h.

## 2026-12-13 — slice 012, step 5b: Ariel-only MLP on the bin values only: R̄ ariel 0.427 (≈ 3 % worse than the Set Transformer SP); the σ variant failed
Runs: `runs/2026_12_12_model_improvements/out_flat_s0`, `out_flat_s1` (input = the 52 Ariel depths as (ln y − LOGC_CENTRE) / LOGC_SCALE),
`out_flatsig_s0` (+ the 52 ln σ, scaled with the same constants). `model.encoder = "flat"` (MLP 52 → 256 ×3 → 128, then ρ 256 ×3 and the
bounded Gaussian head; 350k / 363k parameters), `train.layout_set = "ariel"`, config.toml (100k, cosine with linear decay, lr 2e-3, batch
256 × 2, grad_clip 100, rescue_margin 1), 5 members, fresh θ / noise every batch, selection by validation NLL. Evaluation: the ariel set only
(5000 spectra, seed 202), CPU. Code of the runs: snapshot `out_code_flat` (not committed yet). R̄ as above.
| run | R̄ ariel | members R̄ | NLL ariel | T, H2O, CO2, CH4, CO, NH3 (RMSE / prior sd) |
|---|---|---|---|---|
| flat s0 | 0.4271 | 0.4266–0.4334 | −4.91 | 0.418, 0.419, 0.314, 0.327, 0.526, 0.559 |
| flat s1 | 0.4258 | 0.4266–0.4285 | −4.93 | 0.415, 0.419, 0.312, 0.326, 0.525, 0.558 |
| flat + σ s0 | 0.5894 | 3 live 0.4626–0.4654, 2 dead 1.0017 | −0.21 | 0.614, 0.581, 0.503, 0.506, 0.653, 0.680 |
| ST SP 200k+50k (step 4) | 0.4147 | | −5.38 | 0.387, 0.410, 0.309, 0.320, 0.513, 0.549 |
- **Bin values only vs Set Transformer SP: +3.0 / +2.7 %** (the SP ran 250k, but 250k ≈ 100k, step 4); T +7 to +8 %, molecules +1.0 to +2.5 %. The
  set embedding does not cost accuracy on the fixed Ariel binning. Caveat: the flat runs clip the gradient on 76–96 % of the steps after 50k
  (median norm 120–190 > grad_clip 100); the Set Transformer never clipped.
- **σ variant not interpretable**: ln σ scaled with the depth constants gives inputs with mean −3.3, sd 1.1 (1–99 % −5.8 to −0.8; depth
  inputs mean 0.0, sd 0.95). Members 2 and 3 died before step 5k (gradient spike 6239 at 5k; then gradient norm ≈ 0, prediction = the prior);
  the rescue rolled them back 5 times to their 5k state, already dead. σ's shape over the 52 bins is the same for every Ariel spectrum (sd of
  the scaled ln σ over the bins 0.39 in every spectrum): σ carries one number per spectrum, its level (correlation with ln y per bin 0.77).
  Measured on 500 ariel test spectra (seed 202, `small`).

## 2026-12-14 — slice 012, step 5b follow-up: the 5b gap was the input normalization; a flat MLP on normalized bins matches the Set Transformer SP (R̄ ariel 0.416)
Runs (night 2026-12-13/14, started 22:38, four in parallel, ≈ 70 min each): `runs/2026_12_12_model_improvements/out_flatnorm_s0`, `_s1`
(`model.flat_norm = true`: input = (y_i / c − 1) / s over the 52 Ariel bins, c = mean weighted by bin width in log λ, s = weighted sd (floor
1e-3), plus (ln c + 6.0) / 1.35 and (ln s + 4.0) / 1.33 = the Set Transformer's normalization; 54 inputs) and `out_flatsig2_s0`, `_s1`
(`flat_sigma_scale = "own"`: the 52 ln σ as (ln σ + 10.4) / 1.5, the fix of `out_flatsig_s0`; depths as in flat). Otherwise as step 5b (MLP
→ 128, ρ 256 ×3, bounded head, config.toml 100k, 5 members, ariel set, seed 202, CPU). Code: snapshot `out_code_flat2` (HEAD `1b850d6` +
uncommitted diff). Input scales checked on 1000 ariel test spectra before training (σ block mean −0.06, sd 1.01; r / s block sd 1.05).
| run | R̄ ariel | vs ST SP | members R̄ | NLL ariel | clipped steps ≥ 50k | T, H2O, CO2, CH4, CO, NH3 |
|---|---|---|---|---|---|---|
| flat norm s0 | 0.4163 | +0.4 % | 0.4166–0.4172 | −5.31 | 0 % | 0.389, 0.412, 0.309, 0.322, 0.515, 0.550 |
| flat norm s1 | 0.4160 | +0.3 % | 0.4162–0.4167 | −5.31 | 0 % | 0.389, 0.411, 0.308, 0.323, 0.515, 0.550 |
| flat + σ (fixed) s0 | 0.4387 | +5.8 % | 0.4370–0.4499 | −4.76 | 92 % | 0.436, 0.433, 0.322, 0.329, 0.534, 0.577 |
| flat + σ (fixed) s1 | 0.4365 | +5.3 % | 0.4363–0.4403 | −4.81 | 90 % | 0.433, 0.431, 0.320, 0.328, 0.532, 0.575 |
| flat (5b) s0 / s1 | 0.4271 / 0.4258 | +3.0 / +2.7 % | | −4.91 / −4.93 | 91 % | |
| ST SP 200k+50k (step 4) | 0.4147 | | | −5.38 | 0 % | 0.387, 0.410, 0.309, 0.320, 0.513, 0.549 |
- **Normalization, not embedding**: the same flat MLP gains 2.5 % with the Set Transformer's per-spectrum normalization (0.427 → 0.416, every
  parameter, T −7 %), never clips, and lands within 0.3–0.4 % of the Set Transformer SP (SP ran 250k vs 100k; 250k ≈ 100k in step 4). On the
  fixed Ariel binning the set embedding neither costs nor gains: the 5b gap of ≈ 3 % was the raw (ln y + 6) / 1.35 input.
- **σ (fixed scaling) on raw depths: worse, not better** (+2.7 % vs flat without σ), clipping 90 %; `flatsig2_s0` member 1 dead at 5k–15k
  (NLL 3.0, 3 rescues), recovered later. Since the raw-depth flat model is itself badly conditioned, this does not settle whether σ's level adds
  information; the clean test would be σ / (c s) on the flat-norm inputs (not implemented; would need Marco's OK).

## 2026-12-14 — slice 012: a 4.6× bigger Set Transformer gains nothing (R̄ ariel −0.4 %, A −0.2 %, F 0.0 % vs the 604k one at 100k)
Run: `runs/2026_12_12_model_improvements/out_stbig_s0` (Set Transformer d_model 256, 4 layers, 8 heads, 4 PMA seeds; 2,776,347 parameters vs
604,059; norm inputs as `out_st_s*`; config.toml 100k cosine, micro-batches 64 × 8 = effective 512, seed 0, 5 members). Code snapshot
`out_code_stbig` (HEAD `1b850d6` + uncommitted diff). 6.7 h training (first ≈ 1 h sharing the GPU with four flat runs; ≈ 0.2 s/step alone).
**Member 4 died before step 5k** (val NLL 3.0 = the prior, gradient max 7e3 → 2.6e4; 5 rescues could not revive it). Because of it, the run's
selection by *ensemble* validation NLL picked step 25k (`ensemble.eqx`, `eval/summary.json`: ariel 0.4701 incl. the dead member; not usable).
Reported here: the final weights (`ensemble_last.eqx`, `eval/ensemble_last_summary.json`), ensemble = moment-matched mixture of the
**4 live members** (`eval/ensemble_last_live4.json`). Reference: `out_st_s0`, `_s1` (100k, mean of the two seeds; seeds agree to 0.1 %).
| set | big ST, 4 live | members | ST 100k | Δ | ST 200k+50k (step 4) | NLL big / ST 100k |
|---|---|---|---|---|---|---|
| ariel | 0.4160 | 0.4164–0.4177 | 0.4176 | −0.37 % | 0.4172 | −5.35 / −5.29 |
| A | 0.6950 | 0.6955–0.6960 | 0.6964 | −0.19 % | 0.6953 | −1.47 / −1.43 |
| F | 0.4078 | 0.4079–0.4084 | 0.4079 | −0.04 % | 0.4074 | −5.56 / −5.55 |
| merged | 0.4409 | 0.4416–0.4422 | 0.4432 | −0.52 % | 0.4422 | −4.80 / — |
- Per parameter (ariel): T −1.0 %, molecules −0.1 to −0.4 %. One seed only, but the gains are far below the 2 % bar and at the size of the
  step 4 gain from 250k steps. **Capacity is not the limit**: consistent with the floor reading (ensemble size, steps, width all ≤ 1 %) → slice 013.

## 2026-12-14 — slice 013: overview notebook of the binning-independent models; few new numbers (toy example, attention, D on the realistic models, pull widths per set)
Evaluation only, no training. Notebook `notebooks/slice_013_binning_eval.py` (commit `225d929` + Outcome commit). All numbers below come from stored
evaluations or CPU inference with saved weights. Models: final Set Transformer `runs/2026_12_12_model_improvements/out_dec200_st_s0`, 011 Deep Sets
`runs/2026_12_09_atmo_deepsets/out_dec200_g_s0`, Ariel-only specialist `.../out_dec200_sp_s0` (all 200k + 50k, seed 0); Stage 0a model L s0
`runs/2026_12_09_stage0a_pool/out_l_s0`. Test sets as in slices 010 / 011 (fixed seeds).
- **Toy example (new; L s0, one atmosphere (r, a) = (1.1, 0.9), exposure 1, noise seeds 500–502):** posterior mean / sd of (r, a), exact vs network:
  | binning | exact mean | network mean | exact sd | network sd |
  |---|---|---|---|---|
  | 20 bins (Fig. 1 fine) | 1.090, 0.868 | 1.089, 0.870 | 0.020, 0.058 | 0.020, 0.058 |
  | 4 bins (Fig. 1 coarse) | 1.121, 0.779 | 1.120, 0.789 | 0.056, 0.215 | 0.055, 0.208 |
  | 1 bin | 1.069, 1.029 | 1.064, 1.048 | 0.110, 0.428 | 0.109, 0.425 |
- **Stage 0a D flag (recomputed from `runs/2026_12_09_stage0a_best`, as slice 010):** threshold 0.189 (95 % of set A); flagged 1–3 % at 8–200 bins,
  10 % at 300, 89 % at 500, 97–100 % from 800. Matches slice 010.
- **Member disagreement D on the realistic models (stored `D_frac_flagged`; threshold = 95 % of set A: ST 0.334, DS 0.588):**
  | set | F | ariel | merged | S300 | S500 | S800 | S1200 | C (R 150–300) | C2 (R 300–1000) |
  |---|---|---|---|---|---|---|---|---|---|
  | Set Transformer | 1.1 % | 16.5 % | 22.7 % | 1.2 % | 5.8 % | 28.8 % | 83.2 % | 15.0 % | 77.4 % |
  | Deep Sets (011) | 5.4 % | 33.8 % | 27.6 % | 15.2 % | 67.2 % | 100 % | 99.8 % | 83.5 % | 99.2 % |
  Weaker than in the toy for the Set Transformer, which also degrades far less beyond the range (C2 R̄ 0.55 vs DS 67.7). The Ariel bins are
  flagged more often than random layouts although the error there is small: the threshold from set A does not transfer to a fixed layout.
- **Pull widths w = median |pull| / 0.6745 (ensemble Gaussian), T, H2O, CO2, CH4, CO, NH3:**
  | model, set | w | 
  |---|---|
  | ST, ariel | 0.93, 1.08, 1.04, 1.09, 1.06, 1.10 |
  | ST, A | 0.95, 1.18, 1.15, 1.14, 1.18, 1.20 |
  | ST, F | 0.96, 1.07, 1.02, 1.06, 1.02, 1.09 |
  | DS, ariel | 0.91, 1.00, 0.96, 1.03, 1.02, 1.03 |
  | DS, A | 0.90, 1.17, 1.13, 1.12, 1.17, 1.18 |
  cov95 (ST) ariel 0.955–0.980, A 0.956–0.979 → molecules' σ too small in the core, too large in the tails (non-Gaussian posteriors, Gaussian head).
- **Input normalization (3000 generator spectra, random layouts with ≥ 5 bins):** within-spectrum sd of the depth token, 5 / 50 / 95 %:
  011 ((y/c − 1) / 0.1) 0.054 / 0.33 / 1.23; 012 ((y/c − 1) / s) 0.93 / 1.01 / 1.10.
- **Attention of the final model (member 1, the seed-48 planet of the notebook on the Ariel bins):** effective number of bins a bin attends to
  (exp of the entropy, mean over bins), per head: layer 1 18, 15, 11, 12; layer 2 35, 36, 20, 38 (of 52).
- Merged Ariel bins vs Ariel bins (R̄): DS +6.8 %, ST +6.0 %, specialist +1009 %. Training wall time (shared GPU): DS 1.9 h, ST 10.2 h.

## 2026-12-14 — slice 013 (review): 100k vs 250k steps of the same Set Transformer
Runs `runs/2026_12_12_model_improvements/out_st_s{0,1}` (100k, cosine 2e-3 → 1e-5 within the 100k) vs `out_dec200_st_s{0,1}` (cosine over 1M
stopped at 200k + 50k linear decay = 250k); same model, data and test sets (stored `eval/summary.json`, CPU evaluation). R̄ = mean over the
6 parameters of RMSE(ensemble mean) / prior sd; mean of the two seeds.
| set | 100k | 250k | Δ |
|---|---|---|---|
| ariel | 0.4176 | 0.4172 | −0.1 % |
| A | 0.6964 | 0.6951 | −0.2 % |
| F | 0.4079 | 0.4074 | −0.1 % |
| C | 0.5069 | 0.5048 | −0.4 % |
| C2 (R 300–1000) | 0.5498 | 0.5450 | −0.9 % |
- NLL 250k better by 0.01–0.12 (largest on C2); validation NLL (seed 0) −1.512 (100k) vs −1.537 (250k). Seed-to-seed R̄ differences up to 0.7 %.
- Reading: 2.5× the steps buy ≤ 1 % in R̄; both runs gain most while the lr decays. Not tested: a long low-lr phase or a warm restart → slice 014 step 7.

## 2026-12-14 — slice 014, step 1: warm restarts of the 100k Set Transformer
Runs `runs/2026_12_14_warm_restart/out_s{0,1}` (seeds 0, 1; GPU, both in parallel, ≈ 3.0 h each). Start: final weights of
`runs/2026_12_12_model_improvements/out_st_s{0,1}` (100k), fresh Adam, warmup 500, cosine 1e-3 → 1e-5 over 50k (restart 1), then 5e-4 → 1e-5
over 50k (restart 2); training data on new seeds, same layout pool and validation set. Restart 1 = raw weights at 50k (`out_s*_c1`, lower val
NLL than EMA for both seeds); restart 2 = the trainer's selection (EMA, step 95k / 100k). Test sets of 012 (CPU, `source_jax.atmo.evaluate`).
R̄ = mean over the 6 parameters of RMSE(ensemble mean) / prior sd; mean of the two seeds; Δ vs 100k.
| set | 100k | + restart 1 (150k) | + restart 2 (200k) | 250k (final, 012) |
|---|---|---|---|---|
| ariel | 0.4176 | 0.4173 (−0.1 %) | 0.4172 (−0.1 %) | 0.4172 (−0.1 %) |
| A | 0.6964 | 0.6960 (−0.0 %) | 0.6957 (−0.1 %) | 0.6951 (−0.2 %) |
| F | 0.4079 | 0.4077 (−0.1 %) | 0.4075 (−0.1 %) | 0.4074 (−0.1 %) |
| merged | 0.4432 | 0.4427 (−0.1 %) | 0.4423 (−0.2 %) | 0.4421 (−0.2 %) |
| C | 0.5069 | 0.5061 (−0.2 %) | 0.5054 (−0.3 %) | 0.5048 (−0.4 %) |
| C2 | 0.5498 | 0.5480 (−0.3 %) | 0.5453 (−0.8 %) | 0.5450 (−0.9 %) |
- Test NLL (mean of seeds), 100k / r1 / r2 / 250k: ariel −5.290 / −5.299 / −5.309 / −5.301; A −1.429 / −1.440 / −1.448 / −1.455;
  F −5.551 / −5.555 / −5.560 / −5.562. Validation NLL (best of raw / EMA): s0 −1.512 / −1.521 / −1.528 / −1.537; s1 −1.429 / −1.444 / −1.448 / −1.442.
- Per parameter (A, F): every change ≤ 0.002 in RMSE / prior sd.
- Reading rule (fixed before the runs: gain = R̄ on A and F better by > 1 % than the 100k model): **no gain**. Restart 2 ≈ the 250k model at
  200k steps; each restart first worsens the validation NLL (raw weights −1.52 → −1.44), then recovers as the lr decays.

## 2026-12-14 — slice 014, step 4: integrated gradients of the final Set Transformer
Model `runs/2026_12_12_model_improvements/out_dec200_st_s0` (5 members). Run `runs/2026_12_14_integrated_gradients/` (CPU; code
`source_jax/atmo/attribution.py`). Spectra: the first 1000 of the 012 test sets ariel and A (same seeds as `evaluate.py`).
IG of the 12 outputs (ensemble mixture mean and log sd per parameter, standardized units z) w.r.t. the depths y; σ fixed; baseline = the spectrum
flat at its mean depth c; the model's normalization (c, amplitude s) held at the spectrum's values ("frozen"); 64 trapezoid steps.
- Completeness |Σ_i IG_i − (f(y) − f(b))|: max 5.7e-3 (ariel), 7.2e-3 (A) in z; 99 % of outputs within 0.5 % of max(|f − f0|, 0.1).
- Median |f(y) − f(b)| (ariel, means): T 0.44, H2O 0.88, CO2 0.73, CH4 1.04, CO 0.93, NH3 0.23 z.
- Ariel bins, mean |IG| **per ln λ**, spectra with the true value in the upper third, top 5 bins (µm) and their share of the total:
  T 2.31, 4.31, 3.72, 2.36, 3.30 (0.18); H2O 0.55, 1.41, 2.60, 0.69, 2.65 (0.30); CO2 4.31, 4.03, 0.55, 2.71, 4.60 (0.49);
  CH4 3.30, 3.37, 3.24, 3.44, 3.18 (0.39); CO 4.60, 2.36, 2.31, 4.91, 2.40 (0.53); NH3 2.99, 3.05, 2.93, 3.11, 2.87 (0.41).
  Per bin (not divided by width) the photometers 0.55 / 0.69 / 0.94 µm were in the top 5 of every parameter.
- Set A (median 11 bins), |IG| density per ln λ (80 cells), largest peaks (µm): T 4.28, 3.86, 2.30; H2O 1.33, 1.88, 2.64; CO2 4.28, 0.54;
  CH4 3.36, 1.69; CO 4.58, 2.30; NH3 3.03, 1.53.
- Reading: the network uses each molecule's strongest generator bands (`bands.py`: made-up strengths at real positions); T draws on many bins.
  Check of the method choice (8 ariel spectra): per-bin maps with c, s recomputed along the path ("free", 256 steps) correlate 0.98–0.996
  (median per output) with "frozen".

## 2026-12-15 — slice 014, step 2: long constant low lr after the final 250k Set Transformer
Runs `runs/2026_12_14_constant_lr/out_s{0,1}` (seeds 0, 1; GPU, both in parallel, ≈ 2.9 h). Start: final weights of
`runs/2026_12_12_model_improvements/out_dec200_st_s{0,1}` (250k), fresh Adam, warmup 500 to 1e-4, constant to 80k, linear to 1e-5 at 100k
(`lr_schedule = "hold_decay"`); training data on new seeds, layout pool and validation set the parent's. "+80k" = raw or EMA snapshot at 80k
(lower validation NLL), "+100k" = the trainer's selection. Test sets of 012 (CPU). R̄ = mean over the 6 parameters of RMSE / prior sd; mean of the seeds.
| set | 250k | + 80k constant | + 100k (decay) |
|---|---|---|---|
| ariel | 0.4172 | 0.4169 (−0.1 %) | 0.4169 (−0.1 %) |
| A | 0.6951 | 0.6949 (−0.0 %) | 0.6949 (−0.0 %) |
| F | 0.4074 | 0.4074 (−0.0 %) | 0.4071 (−0.1 %) |
| merged | 0.4421 | 0.4418 (−0.1 %) | 0.4417 (−0.1 %) |
| C | 0.5048 | 0.5042 (−0.1 %) | 0.5041 (−0.1 %) |
| C2 | 0.5450 | 0.5436 (−0.3 %) | 0.5434 (−0.3 %) |
- Test NLL 250k / +80k / +100k: ariel −5.301 / −5.310 / −5.315; A −1.455 / −1.461 / −1.466; F −5.562 / −5.564 / −5.571; C2 −3.259 / −3.281 / −3.296.
  Validation NLL (best of raw / EMA): s0 −1.534 / −1.548 / −1.549; s1 −1.442 / −1.450 / −1.452. Seed scatter of R̄ at 100k ≤ 0.06 % (C2 0.23 %).
- Reading rule (before the runs: gain = R̄ on A and F better by > 1 %): **no gain**. With step 1: the 250k model is converged in accuracy;
  more training only sharpens the NLL slightly.

## 2026-12-15 — slice 014: IG w.r.t. the error bars, and the noise level as planet information
Model `out_dec200_st_s0` (final Set Transformer of 012), simulator = slice 011 generator, first 1000 spectra of the 012 test sets ariel and A.
Code `source_jax/atmo/attribution.py` (`wrt = "log_sigma"`), `runs/2026_12_14_integrated_gradients/run_sigma.sh`, `sigma_scan.py` (GPU).
- IG w.r.t. ln σ (depths fixed). Baseline σ / 4: the members break down at the baseline (worst spectrum: two members predict T at +9.8 and
  +22.3 z), 64 steps miss completeness by up to 2.7 z (512 steps: 0.002). Rerun with σ / 2 and "flat" σ (all bins at the mean ln σ),
  256 steps: completeness ≤ 7.5e-4 z. Member disagreement D (threshold D_flag = 0.334, 95 % on set A) at the baseline / at the real σ:
  ariel σ / 2 926 / 157 of 1000 flagged (median D 0.59 / 0.21); A σ / 2 533 / 58 (0.36 / 0.14); ariel flat 856 / 157 (0.45 / 0.21).
  **Every σ-only baseline is out of range → the σ attribution maps are not used.**
- Direct test (`sigma_scan.py`): scale only σ by k, median shift of the ensemble mean vs k = 1 (z units):
  | k | 0.5 | 0.71 | 1.41 | 2 |
  |---|---|---|---|---|
  | T (ariel / A) | −0.111 / −0.107 | −0.044 / −0.047 | +0.042 / +0.052 | +0.144 / +0.168 |
  | log X CO (ariel / A) | +0.100 / +0.102 | +0.025 / +0.032 | −0.027 / −0.027 | −0.142 / −0.098 |
  | other log X (max abs, both sets) | 0.040 | 0.011 | 0.013 | 0.045 |
  | log sd T (ariel / A) | −0.48 / −0.22 | −0.26 / −0.12 | +0.26 / +0.12 | +0.54 / +0.26 |
  | flagged (ariel / A) | 926 / 533 | 501 / 227 | 49 / 14 | 169 / 61 |
  (k = 1: 157 / 58 flagged.) T: 1 z = 666 K, so −74 … +112 K. Model-free: ln(median σ / c) alone explains R² = 0.075 (ariel) / 0.084 (A)
  of the variance of T (Spearman +0.29 / +0.31).
- Reading: in the generator σ ∝ δ_H (the depth of one scale height) times m in [0.5, 2], and the network uses the noise level as information on
  the scale height (T up, CO down with larger σ, i.e. lower μ). The predicted uncertainty also scales with σ (log sd T ≈ 0.7 ln k on ariel).
  Consequence for real data: see IDEAS (binning section, "noise level carries planet information").

## 2026-12-15 — slice 014, step 2b: smaller batches (first pair; step 2b stopped here)
Runs `runs/2026_12_14_batch_size/out_b128_s0` (batch 128, lr 1e-3, 100k steps, 2410 s) and `out_b512_25k_s0` (batch 512 = 128 × 4,
lr 2e-3, 25k steps, 2776 s); seed 0, both in parallel on the GPU (code `565605c`). Recipe otherwise = `out_st_s0` of 012 (Set Transformer,
5 members, warmup 500, cosine to 1e-5 over each run's steps; lr = 2e-3 · √(B / 512)). Trainer's selection: raw weights in both (b512 25k: EMA
not settled, validation NLL −0.49 vs raw −1.45). Reference: `runs/2026_12_12_model_improvements/out_st_s{0,1}` (b512, 100k).
Test sets of 012 (CPU); R̄ = mean over the 6 parameters of RMSE / prior sd (NLL in brackets).
| set | b512 100k (s0) | b128 100k | b512 25k | b128 vs b512 100k | b128 vs b512 25k | seed scatter b512 100k |
|---|---|---|---|---|---|---|
| ariel | 0.4174 (−5.29) | 0.4202 (−5.17) | 0.4208 (−5.16) | +0.67 % | −0.13 % | 0.07 % |
| A | 0.6965 (−1.43) | 0.6999 (−1.35) | 0.7000 (−1.34) | +0.48 % | −0.01 % | 0.05 % |
| F | 0.4081 (−5.55) | 0.4101 (−5.48) | 0.4101 (−5.49) | +0.49 % | −0.00 % | 0.09 % |
| C | 0.5073 (−3.95) | 0.5144 (−3.79) | 0.5165 (−3.77) | +1.41 % | −0.40 % | 0.13 % |
| C2 | 0.5519 (−3.15) | 0.5592 (−2.89) | 0.5724 (−2.70) | +1.32 % | −2.31 % | 0.79 % |
- Reading rule (before the runs: better / worse = R̄ on A and F lower / higher by > 1 %): **equal** in both groups.
  Same steps: b128 (1/4 of the spectra) is consistently a little worse (+0.5 % on A, F; > 5× the seed scatter; NLL worse by 0.07–0.12).
  Same spectra seen (12.8M): b128 100k = b512 25k on A, F; only C2 favours b128 (−2.3 %, the noisiest set).
- **Smaller batches give no gain.** Step 2b stopped here (Marco, 2026-12-15); b256, b64, b256 50k, b64 200k not run.

## 2026-12-15 — slice 014: WASP-39b, first look (prediction and integrated gradients of the final Set Transformer)
Model `runs/2026_12_12_model_improvements/out_dec200_st_s0` (5 members). Input: `data/observation_wasp39b.npy` cut to 0.5–7.8 µm (217 points),
edges = geometric midpoints (assumed), layouts native (R median 135) and pairs (109 bins, R median 66). **No error bars in the file:** σ from
the generator's formula with WASP-39b's values (T_eq 1116 K, M_p 0.28 M_J, R_⋆ 0.895 R_☉; median 330 ppm native, ≈ 1000 ppm per bin at 4–5 µm),
then σ × k, k = 0.25 … 4. Script `runs/2026_12_15_wasp39b_ig/wasp39b_ig.py` (CPU). Out of the generator's domain: not a retrieval.
| k | D native / pairs (flag 0.334) | T (K), native | log X H2O | CO2 | CH4 | CO | NH3 |
|---|---|---|---|---|---|---|---|
| 0.25 | 4.33 / 4.50 | 1215 ± 417 | −5.28 | −6.68 | −6.56 | −4.92 | −6.24 |
| 0.5 | 0.75 / 0.69 | 1483 ± 270 | −5.40 | −6.75 | −6.64 | −5.17 | −6.37 |
| 1 | 0.334 / 0.289 | 1403 ± 343 | −5.39 ± 0.08 | −6.70 ± 0.22 | −6.65 ± 0.24 | −5.29 ± 0.35 | −6.76 ± 0.69 |
| 2 | 0.22 / 0.17 | 1395 ± 414 | −5.39 | −6.73 | −6.78 | −5.31 | −7.06 |
| 4 | 0.49 / 0.45 | 1797 ± 668 | −5.49 | −6.97 | −6.89 | −5.43 | −7.34 |
- Pairs layout within 0.1 dex (NH3: 0.3 dex) and 50 K of native (T 1449 ± 361 K at k = 1). In range (D < flag) only for k ≈ 1–2; k ≤ 0.71 flagged.
- Abundances nearly independent of the assumed σ; T 1200–1800 K depending on it (section 3 finding: the model reads T from σ).
- IG (posterior mean, k = 1; IG completeness ≤ 1.1e-3 z; maps at k = 0.5 / 2 correlate ≥ 0.93 with k = 1): T and CO2 from the 4.3 µm bins
  (real CO2 feature) + < 1 µm; CO from 4.5–4.8 µm (44–47 % of |IG|); H2O mostly < 1 µm (45 %) and 1–2 µm; CH4 1.6–1.7, 2.2, 3.2 µm; NH3 2.9–3.05 µm.
- **The flat IG baseline is out of range for simulated spectra too** (`baseline_check.py`, first 300 spectra): D0 median 0.86, 100 % flagged
  (ariel); 0.45, 63 % (A); at the spectra themselves 14 % / 7 %. WASP-39b D0 0.61–0.77 (k = 0.5 … 2). Holds for every depth-IG map of slice 014.

## 2026-12-15 — slice 015, step 1a: the ABC noise (ArielRad) vs the planet, and vs our generator
`runs/2026_12_15_abc_noise/analyse.py` on all 105,887 ABC spectra (noise per Ariel bin from `observations.hdf5`, planets from `all_data.csv`)
and 20,000 spectra of our generator (default noise, Ariel layout). σ_ref = σ at 1.5 µm scaled to a 0.1 µm bin; δ_H = 2 h (R_p / R_⋆)², h = H / R_p.
| quantity (1 / 5 / 50 / 95 / 99 %) | ABC | our generator |
|---|---|---|
| σ_ref (ppm) | 0.4 / 1.2 / 7.5 / 38 / 63 | 0.6 / 1.2 / 12 / 151 / 323 |
| σ_ref / c | 0.00024 / 0.00073 / 0.0035 / 0.0090 / 0.013 | 0.00039 / 0.0011 / 0.0063 / 0.022 / 0.031 |
| σ_ref / δ_H | 0.10 / 0.11 / 0.19 / 0.31 / 0.44 | 0.13 / 0.14 / 0.26 / 0.48 / 0.51 |
| corr(ln σ_ref, T / ln h / ln δ_H) | +0.37 / −0.04 / +0.96 | +0.51 / +0.40 / +0.96 |
| R² of T on ln(median σ / c) | 0.000 | 0.100 |
| shape σ √(Δλ / 0.1) / σ_ref at 0.55 / 2.0 / 4.0 / 7.3 µm (median) | 0.83 / 1.96 / 3.87 / 29.9 | 0.64 / 1.31 / 3.08 / 6.90 (fixed) |
- **ABC's noise is tied to the planet as well:** ABC chose the number of transits (3 … 1.4 million, median 261) per planet, so σ_ref ∝ δ_H
  (r = 0.96, σ_ref / δ_H within ≈ 2.8× for 90 % of planets). Our generator copied this (that was its design), but more strongly through h:
  in ABC, σ / c carries no linear T information (R² 0.000, corr with ln h −0.04); in ours R² 0.10, corr +0.40.
- **Shape:** ABC's varies between planets (5–95 % at 0.55 µm: 0.63–2.0; at 7.3 µm: 8.7–76) and rises much more steeply to the red than our
  fixed one (30 vs 6.9 at 7.3 µm). The photon shape with each ABC star's own T explains part; the rest is up to +0.64 dex in the red (sd 0.12 dex).
- For slice 015: noise that is realistic *for ABC* is not planet-independent (SNR targeting). Real single targets (WASP-39b) are not SNR-targeted.

## 2026-12-15 — slice 015, step 1b: the real error bars of our WASP-39b spectrum
`runs/2026_12_15_wasp39b_errors/assemble.py`. Our `observation_wasp39b.npy` is the FIREFLy NIRSpec PRISM spectrum of Rustamkulov et al. 2023
(207 points) + the Tiberius MIRI LRS spectrum of Powell et al. 2024 (26 bins), point by point (depths equal to 5e-8).
- σ per point: PRISM median 99 ppm (40–210), MIRI 255 ppm (120–1170). Per 0.1 µm bin: PRISM 46 ppm, MIRI 404 ppm; σ_ref (1.5 µm) = 51 ppm,
  σ_ref / c = 0.0024: inside the slice 015 training range (0.3–300 ppm, cap 0.03 c).
- **Real σ ≈ 0.27 × the σ assumed in slice 014** (generator formula with WASP-39b's values; 0.42 / 0.50 / 0.22 / 0.22 / 0.26 / 0.32 in
  0.5–1 / 1–2 / 2–3 / 3–4 / 4–5 / 5–7.8 µm). The 014 model at k = 0.25 was out of range (D 4.3): its WASP-39b numbers at k = 1–2 used a σ
  ≈ 4–7× too large.
- **The real noise shape is outside the ABC shapes** (σ √(Δλ / 0.1), 1 at 1.5 µm): within the ABC 5–95 % band in only 6 % of the bins.
  Relative to 1.5 µm it is lower in the blue (0.40 at 0.6 µm) and much flatter in the red (1.15 at 4 µm, 5.3 at 6.9 µm; ABC median ≈ 3.9 and ≈ 20–30).
  The model trained on ABC shapes (slice 015 step 3) will see WASP-39b's shape as new.

## 2026-12-16 — slice 015, steps 3–4: the Set Transformer retrained on planet-independent noise; old vs new model on old vs new noise
Runs `runs/2026_12_15_noise_independent/out/st_s{0,1}` (main checkout): recipe of slice 012 `out_st_s{0,1}` (Set Transformer, 5 members,
100k steps, batch 512, lr 2e-3 cosine, EMA, keep_best), only change `noise = "independent"` (commit `7a08df3`; ≈ 3 h for both in parallel).
Rare NaN steps (≤ 0.06 % per 5k window, skipped). Final val NLL (ensemble, new noise) −2.72 / −2.82. Test evaluation `source_jax.atmo.evaluate`
(GPU, `ATMO_PRED_CHUNK_SCALE=0.25`; 5000 spectra per set, C / C2 2000; `_n` / `_b` = same layouts, θ and planets, noise independent / broad,
`_b` with the per-bin cap of `c931cd5`). RMSE / prior sd, mean of 2 seeds:
| set | old model T / CO | new model T / CO | old flagged | new flagged |
|---|---|---|---|---|
| A | 0.64 / 0.80 | 0.67 / 0.81 | 0.05 | 0.00 |
| ariel | 0.39 / 0.52 | 0.41 / 0.52 | 0.15 | 0.00 |
| A_n | **1.35–1.46** / 1.03–1.67 | **0.62** / 0.80 | 0.56–0.57 | 0.05 |
| ariel_n | **1.15–1.36** / 0.96–1.47 | **0.36** / 0.53 | 0.78–0.81 | 0.23–0.25 |
| F_n | 1.24–1.31 / 0.89–1.48 | 0.35 / 0.51 | 0.78 | 0.03 |
| A_b / ariel_b / F_b | – | 0.63 / 0.37 / 0.38 (T) | – | 0.09 / 0.31–0.33 / 0.18 |
- Old model on the new noise: worse than the prior on T, NLL +0.9…+5.2, and **out of range** (D flags 56–81 %); it had read T from σ (slice 014)
  and the new σ distribution is also new to it.
- New model on the new noise ≈ old model on the old noise; on the old noise almost unchanged (A T 0.64 → 0.67). cov68 0.66–0.72.
  D–error Spearman −0.73…−0.79 on `_n` (old model on A −0.55). D_flag (95 % on A_n) 0.99 / 1.01 (old, on A: 0.36): long D tail on the new noise.
- Broad shapes (not trained on): RMSE +0.01–0.04 vs `_n`, more flagged (F_b 18 % vs 3 %).

## 2026-12-16 — slice 015, step 4: σ × k test, old vs new model (seed 0)
`runs/2026_12_15_noise_independent/sigma_scan.py` (GPU), first 1000 spectra of each set, only σ scaled by k (depths fixed); median shift of
the ensemble mean (z) vs k = 1; flags = D > the model's D_flag. Outputs `runs/2026_12_15_noise_independent/out/sigma_scan_{old,new}_st_s0.npz`
(015 worktree; the old-model scan reproduces the CPU run of 2026-12-15 to 3 decimals). Rule (fixed before the runs): |shift| of T and CO
< 0.03 z at every k and flags ≤ 2 × the k = 1 count.
| model, set | T shift at k = 0.5 / 0.71 / 1.41 / 2 | CO shift at k = 0.5 / 2 | flags at k = 0.5 / 1 / 2 | rule |
|---|---|---|---|---|
| old, ariel | −0.102 / −0.045 / +0.048 / +0.154 | +0.104 / −0.127 | 907 / 139 / 174 | fails |
| old, A | −0.105 / −0.050 / +0.055 / +0.170 | +0.109 / −0.103 | 537 / 53 / 89 | fails |
| old, ariel_n | +0.009 / −0.008 / +0.035 / +0.079 | +0.069 / −0.102 | 967 / 775 / 737 | fails |
| old, A_n | −0.051 / −0.038 / +0.072 / +0.154 | +0.014 / −0.058 | 717 / 536 / 517 | fails |
| **new, ariel_n** | −0.016 / −0.007 / +0.006 / +0.011 | −0.001 / +0.001 | 422 / 272 / 166 | **passes** |
| **new, A_n** | −0.000 / −0.000 / −0.000 / −0.001 | −0.001 / +0.000 | 84 / 53 / 34 | **passes** |
| new, ariel (old noise) | −0.104 / −0.051 / +0.044 / +0.066 | −0.009 / +0.040 | 49 / 0 / 0 | fails |
| new, A (old noise) | −0.003 / −0.001 / +0.000 / −0.001 | −0.001 / +0.000 | 4 / 0 / 0 | fails (flags only) |
- **On its own noise the new model's means no longer move with σ** (T ≤ 0.016 z, CO ≤ 0.001 z); only the predicted sd follows σ
  (ariel_n T log sd −0.29 / +0.37 at k = 0.5 / 2), as it should. Flags fall with k (probably: less noise → narrower member sds → the same disagreement counts more).
- The old model moves T by up to 0.17 z (and CO the other way), on both noises.
- New model on the *old* noise, Ariel layout: T still moves at k = 0.5 (−0.10 z; 49 flagged). The old noise has a bluer shape than the ABC
  shapes it was trained on (notebook, section 1) and at k = 0.5 its lowest levels; not yet looked into. On A (random layouts) no shift.
- **Median |shift|** (added 2026-12-16, from slice 016: the rule's median *signed* shift hides shifts of single spectra in both directions).
  Same scans, median over spectra of |mean(k) − mean(1)| (z), T and CO at k = 0.5 / 0.71 / 1.41 / 2:
  | model, set | T | CO |
  |---|---|---|
  | old, ariel | 0.127 / 0.061 / 0.073 / 0.197 | 0.175 / 0.080 / 0.089 / 0.212 |
  | old, A | 0.160 / 0.075 / 0.084 / 0.206 | 0.169 / 0.079 / 0.070 / 0.157 |
  | old, ariel_n | 0.313 / 0.158 / 0.153 / 0.331 | 0.337 / 0.167 / 0.161 / 0.304 |
  | old, A_n | 0.304 / 0.156 / 0.178 / 0.355 | 0.284 / 0.140 / 0.136 / 0.261 |
  | new, ariel | 0.132 / 0.074 / 0.076 / 0.151 | 0.080 / 0.050 / 0.074 / 0.178 |
  | new, A | 0.065 / 0.035 / 0.039 / 0.078 | 0.061 / 0.034 / 0.040 / 0.093 |
  | **new, ariel_n** | **0.039** / 0.020 / 0.023 / **0.050** | 0.044 / 0.026 / 0.034 / 0.070 |
  | **new, A_n** | 0.022 / 0.011 / 0.014 / 0.030 | 0.026 / 0.014 / 0.016 / 0.033 |
  With |shift| the new model on its own noise is **above 0.03 z** at k = 0.5 and 2 on ariel_n (T 0.039 / 0.050, CO 0.044 / 0.070) and at
  the limit on A_n (k = 2): single spectra still move by a few hundredths of the prior sd, in both directions, while the median stays put.
  That is 6–8× less than the old model on the same sets (0.30–0.36), and against the old model on its own old noise ≈ 3–4× less. The rule's
  "passes" holds only for the signed median.

## 2026-12-16 — slice 015, step 5: WASP-39b with its real error bars; the noise shape decides
`runs/2026_12_16_wasp39b_real_sigma/` (GPU). WASP-39b PRISM (FIREFLy) + MIRI LRS (Tiberius) with the published σ, 0.53–7.75 µm, "native"
216 bins (R median 136) and "pairs" 108 bins (R median 67); median σ / c 0.0049 / 0.0035. Models: old = 012 `out_st_s{0,1}`, new = 015
`st_s{0,1}` (same 100k recipe). D flag = each model's own (old 0.36–0.37, new 0.99–1.01).
| at k = 1 (real σ), native | D (flag) | T (K) | log H2O | log CO2 | log CH4 | log CO | log NH3 |
|---|---|---|---|---|---|---|---|
| old s0 / s1 | 1.63 / 1.64 (0.36) | 1076 / 995 ± 200–260 | −5.25 / −5.24 | −6.52 / −6.46 | −6.46 / −6.49 | −4.73 / −4.74 | −6.12 / −6.16 |
| new s0 / s1 | 1.22 / 1.72 (0.99–1.01) | 1488 / 1480 ± 430–440 | −5.38 / −5.36 | −6.93 / −6.87 | −6.66 / −6.60 | −5.39 / −5.43 | −6.52 / −6.41 |
- **Both models flag WASP-39b at its real σ** (old 4.5× its threshold, new 1.2–1.7×). Pairs: same picture (new D 1.06 / 1.67).
- σ × k (0.25 … 4): the new model's **abundances barely move** (H2O −5.32…−5.39, CO2 −6.47…−7.00, CH4 −6.6, CO −5.3…−5.4 over 16× in k;
  the old model's CO −3.6…−5.2, H2O −4.5…−5.4). **T still moves** with k for the new model (≈ 1970 → 1170 K for s0; 1700 → 1300 K for
  k 0.5 → 2), with its sd *growing* to small k (out of range: on simulated `_n` spectra T does not move, step 4). D stays ≈ flat for k ≤ 1
  and falls below the flag only at k ≥ 2 (s0) / 2.83 (s1).
- IG baseline (flat spectrum at the mean depth) now in range for the new model (D 0.16–0.44; old 0.5–0.9, 014: out of range).
- **Shape check** (`shape_check.py`, native, same depths, real σ level at 1.5 µm): D / flagged / T (K)
  | σ shape | old s0 | old s1 | new s0 | new s1 |
  |---|---|---|---|---|
  | real | 1.63 / yes / 1076 | 1.64 / yes / 995 | 1.22 / yes / 1488 | 1.72 / yes / 1480 |
  | flat (S = 1) | 1.82 / yes / 1138 | 1.79 / yes / 1057 | 0.90 / no / 2348 | 1.13 / yes / 2278 |
  | ABC median | 0.32 / no / 1390 | 0.38 / yes / 1390 | 0.63 / no / 1341 | 0.51 / no / 1250 |
  | 200 ABC shapes: flagged, T 5–95 % | 36 %, 1264–1498 | 61 %, 1279–1462 | **1 %**, 1267–1497 | **4 %**, 1180–1387 |
  With ABC-shaped σ of the same level the new model is **in range** and T ≈ 1250–1360 K; with the real (bluer / flatter) shape it is
  flagged and T ≈ 1480 K; flat: ≈ 2300 K. **The flag on WASP-39b comes from the noise shape, and T depends on it by several 100 K.**
  The spectrum itself (depths) is not what puts the new model out of range.
- Consequence: training shapes must cover real JWST shapes before WASP-39b's T can be read → the broad run (`noise = "broad"`, covers 76 %
  of the PRISM bins). The new model's abundances are already stable against the σ level; their dependence on the shape is not yet checked.

## 2026-12-16 — slice 015, step 3b: the broad run (noise = "broad"); evaluation, σ × k, WASP-39b
Runs `runs/2026_12_15_noise_broad/out/st_s{0,1}` (main checkout): same 100k recipe, only `noise = "broad"` (ABC shape × smooth Legendre
tilt in ln λ × per-spectrum jitter 0.02–0.15 dex, per-bin cap σ ≤ c0; commit `c788429`; ≈ 3 h for both in parallel, from a detached worktree).
NaN steps 0.03 % (skipped; independent run 0.01–0.02 %), no member rescued. Final val NLL (ensemble, broad noise) **−2.80 / −2.82**
(independent run on its own noise −2.72 / −2.82). D_flag (95 % on A_b) 1.02 / 1.03. Evaluation as in steps 3–4 (GPU, `ATMO_PRED_CHUNK_SCALE=0.25`).
| set | T RMSE / prior sd: independent model | broad model | flagged: independent | broad |
|---|---|---|---|---|
| A / ariel (old noise) | 0.67 / 0.41 | 0.67 / 0.41 | 0.00 / 0.00 | 0.00 / 0.00 |
| A_n / ariel_n / F_n | 0.62 / 0.36 / 0.35 | 0.62 / 0.35 / 0.35 | 0.05 / 0.23–0.25 / 0.03 | 0.04 / 0.21–0.22 / 0.02–0.03 |
| A_b / ariel_b / F_b | 0.63 / 0.37 / 0.37–0.39 | 0.62 / 0.35 / 0.34 | 0.09 / 0.31–0.33 / 0.18 | 0.05 / 0.23–0.24 / 0.04 |
- **The broad model costs nothing on the independent noise** (RMSE and NLL equal within 0.01, NLL ariel_n −8.40 vs −8.37) and is better on
  the broad noise (F_b NLL −9.23…−9.24 vs −8.82…−8.89, flagged 4 % vs 18 %). Old noise: unchanged. cov68 (all parameters, `_n` / `_b` sets) 0.64–0.76, as for the independent model.
- **σ × k** (seed 0, 1000 spectra, `sigma_scan_broad_st_s0.npz`; plus the independent model on the `_b` sets, `sigma_scan_new_st_s0_b.npz`;
  main checkout `runs/2026_12_15_noise_independent/out/`). Signed median shift / median |shift| of T (z) at k = 0.5 / 2:
  | model, set | T signed | T median \|shift\| | CO median \|shift\| | flags k = 0.5 / 1 / 2 | rule (signed) |
  |---|---|---|---|---|---|
  | broad, ariel_b | −0.013 / +0.010 | 0.040 / 0.045 | 0.049 / 0.069 | 399 / 241 / 147 | passes |
  | broad, A_b | −0.000 / −0.000 | 0.024 / 0.028 | 0.028 / 0.030 | 79 / 55 / 24 | passes |
  | broad, ariel_n | −0.015 / +0.011 | 0.041 / 0.052 | 0.044 / 0.069 | 360 / 217 / 136 | passes |
  | broad, A_n | −0.000 / +0.001 | 0.023 / 0.032 | 0.027 / 0.033 | 73 / 45 / 25 | passes |
  | broad, ariel (old noise) | −0.102 / +0.080 | 0.141 / 0.153 | 0.093 / 0.178 | 15 / 0 / 0 | fails |
  | independent, ariel_b | −0.011 / +0.008 | 0.044 / 0.048 | 0.052 / 0.069 | 567 / 331 / 209 | passes |
  | independent, A_b | +0.000 / −0.001 | 0.026 / 0.028 | 0.034 / 0.033 | 147 / 84 / 52 | passes |
  Same picture as the independent model: signed median ≈ 0, |shift| 0.02–0.05 z; the T shift on the old noise (ariel, k = 0.5) stays.
- **WASP-39b, real σ** (`runs/2026_12_16_wasp39b_real_sigma/`, broad models added to `MODELS`; first run kept as `out/*_v1.*`). k = 1, native:
  | model | D (flag) | T (K) | log H2O | log CO2 | log CH4 | log CO | log NH3 |
  |---|---|---|---|---|---|---|---|
  | new s0 / s1 | 1.22 / 1.72 (0.99–1.01) | 1488 / 1480 ± 430–440 | −5.38 / −5.36 | −6.93 / −6.87 | −6.66 / −6.60 | −5.39 / −5.43 | −6.52 / −6.41 |
  | broad s0 / s1 | **1.53 / 1.22** (1.02–1.03) | 1443 / 1556 ± 450–510 | −5.31 / −5.30 | −6.82 / −6.85 | −6.63 / −6.56 | −5.44 / −5.36 | −6.45 / −6.36 |
  Pairs: broad D 1.34 / 1.18, T 1482 / 1598 K. σ × k: abundances again stable (H2O −5.3, CO2 −6.8…−7.1 for k ≤ 2), **T still moves with k**
  (broad s0 2040 → 1240 K for k 0.25 → 2); D below the flag only from k = 2.
- **Shape check** (D / flagged / T): broad s0 — real 1.53 / yes / 1443 K, flat 0.86 / no / 2032 K, ABC median 0.44 / no / 1315 K, 200 ABC
  shapes 1 % flagged, T 1217–1448 K; broad s1 — real 1.22 / yes / 1556 K, flat 0.85 / no / 2325 K, ABC median 0.37 / no / 1316 K, ABC 1 %, 1225–1456 K.
- **The broad run did not bring WASP-39b into range.** The flat shape is now in range (new s1 flagged it), but T from a flat σ (2000–2300 K)
  differs from T with ABC shapes (≈ 1300 K) and with the real shape (1440–1560 K): **T on WASP-39b still depends on the σ shape by several 100 K**,
  and the real shape is still outside what the model saw. The covered-bin fraction of the calibration (76 % of PRISM bins inside the 5–95 %
  band per bin) did not mean the *joint* shape is typical. Features of the real σ (log10 σ of a 0.1 µm bin): residual about a deg-4 fit in
  ln λ 0.11 dex (training jitter 0.02–0.15), bin-to-bin sd 0.07 dex, a step of ≈ +0.3 dex from the last PRISM to the first MIRI bins
  (5.6 µm; a smooth tilt cannot make a step). Abundances (H2O, CO2, CH4, CO) agree between all four new models within 0.1 dex.

## 2026-12-16 — slice 015, step 5b: which feature of WASP-39b's real σ puts the models out of range?
`runs/2026_12_16_wasp39b_real_sigma/shape_diag.py` (GPU; `out/shape_diag.{log,npz}`, 015 worktree). Native layout, same depths, k = 1;
σ variants: PRISM only (MIRI dropped); smooth (log10 σ of a 0.1 µm bin fitted in ln λ, PRISM deg 4, MIRI deg 1: no roughness, step kept);
no step (MIRI σ scaled by −0.33 dex to continue PRISM); smooth + no step; PRISM only + smooth. Real σ: step +0.33 dex at 5.6 µm,
roughness 0.11 dex (PRISM) / 0.02 (MIRI). D / D_flag, T (K):
| σ | new s0 | new s1 | broad s0 | broad s1 | old s0 / s1 |
|---|---|---|---|---|---|
| real | 1.23 / 1488 | 1.72 / 1480 | 1.50 / 1443 | 1.19 / 1556 | 4.5 / 4.5 |
| PRISM only | 1.22 / 1408 | 1.82 / 1362 | 1.56 / 1319 | 1.26 / 1462 | 5.3 / 4.3 |
| smooth | 1.30 / 1462 | 1.58 / 1434 | 1.41 / 1426 | 1.10 / 1505 | 5.2 / 4.1 |
| no step | 1.25 / 1766 | 1.54 / 1767 | 1.31 / 1735 | 1.04 / 1829 | 4.7 / 4.4 |
| smooth, no step | 1.31 / 1826 | 1.45 / 1791 | 1.28 / 1808 | **0.98** / 1834 | 5.4 / 4.1 |
| PRISM only, smooth | 1.21 / 1313 | 1.66 / 1272 | 1.42 / 1253 | 1.16 / 1379 | 5.8 / 4.0 |
- **Neither the MIRI step, nor the roughness, nor MIRI at all is the reason:** every variant stays flagged (D / D_flag changes by ≤ 0.2;
  only broad s1 with smooth + no step at 0.98). With the shape check (ABC shapes at the same depths and level → in range) the cause is the
  **large-scale shape of the PRISM σ** itself.
- **T follows the MIRI σ level**: removing the step (MIRI σ ÷ 2.1) raises T by ≈ 300 K (1440–1560 → 1740–1830 K); dropping MIRI lowers it
  by 80–130 K. Abundances move ≤ 0.1 dex (NH3 up to 0.4) in every variant.

## 2026-12-16 — slice 015, step 5c: window-wise swap of WASP-39b's σ shape
`runs/2026_12_16_wasp39b_real_sigma/window_swap.py` (GPU; `out/window_swap.{log,npz}`, 015 worktree). Native layout, same depths, k = 1.
Two σ curves at the same level (0.1 µm bin at 1.5 µm): the real one and the ABC median shape (the 200 shapes of `shape_check.py`).
Per window: "ABC in w" (real elsewhere) and "real in w" (ABC median elsewhere). Real / ABC median σ, mean log10 per window: 0.5–0.8 µm
−0.30, 0.8–1.2 −0.01, 1.2–2 −0.21, **2–3 −0.64, 3–4 −0.74, 4–5.4 −0.59**, 5.4–7.8 (MIRI) −0.65: relative to 1.5 µm the real σ is 4–5×
lower than ABC's from 2 µm on (ABC shapes rise to the red, PRISM's does not). D / D_flag:
| σ | new s0 | new s1 | broad s0 | broad s1 |
|---|---|---|---|---|
| all real | 1.23 | 1.72 | 1.50 | 1.19 |
| all ABC median | 0.64 | 0.50 | 0.43 | 0.36 |
| ABC in 0.5–0.8 / 0.8–1.2 / 1.2–2 | 1.14 / 1.23 / 1.18 | 1.61 / 1.72 / 1.44 | 1.43 / 1.53 / 1.39 | 1.31 / 1.19 / 1.10 |
| ABC in 2–3 / 3–4 / 4–5.4 / 5.4–7.8 | 1.11 / 1.13 / 1.12 / 1.22 | 1.34 / 1.41 / 1.35 / 1.78 | **0.81** / 1.06 / 1.42 / 1.55 | **0.94** / 1.28 / 1.18 / 1.24 |
| real in 0.5–0.8 / 0.8–1.2 / 1.2–2 | 0.55 / 0.68 / 0.74 | 0.56 / 0.54 / 0.58 | 0.64 / 0.45 / 0.45 | 0.63 / 0.38 / 0.41 |
| real in 2–3 / 3–4 / 4–5.4 / 5.4–7.8 | 0.93 / 0.75 / 0.94 / 0.62 | **1.26** / 0.88 / **1.23** / 0.55 | 0.93 / 0.70 / 0.98 / 0.45 | 0.94 / 0.49 / 0.91 / 0.47 |
- **No single window is the cause; it is the 2–5.4 µm range together**, where the real σ is 4–5× below the ABC shape: the real σ in any
  one window alone stays (mostly) in range, with 2–3 and 4–5.4 µm closest to the flag (0.9–1.3); swapping one window back to ABC fixes
  only the broad models, and only at 2–3 µm. The old model: out of range in every variant (4–5× its flag with the real σ anywhere red of 2 µm).
- So the missing training feature is a **flat or falling σ from ≈ 1.5 to 5 µm** (ABC: rising). The broad tilt can make it, but rarely
  (needs a large negative slope over the whole PRISM range).
- **Abundances depend on the σ shape too** (correction to step 5: they were stable under σ × k and the step-5b variants, not under a shape
  change): with the ABC median shape CH4 −7.2…−7.3 (real −6.6), CO2 −6.7 (real −6.8…−6.9), CO −5.2…−5.3 (−5.4); with ABC σ in 3–4 µm only
  CH4 −8.2 (the 3.3 µm band gets 5× larger σ → weaker CH4 constraint). H2O −5.3…−5.4 in all variants.

## 2026-12-16 — slice 017: PLATON 7 installed, checked against ABC, benchmarked; pilot data set
PLATON 7.0 (`d1cff72`), env `exoplanets-jax`, RTX 4090. Code `source_jax/platon_sim/`; runs `runs/2026_12_16_platon_{tests,abc,benchmark,pilot}/` (Readmes).
- PLATON's own tests (CPU): 66 passed, 0 failed, 4 skipped (by its authors).
- **PLATON vs ABC (TauREx)**, 494 planets (50 per T decile, T ≤ 4000 K, seed 0; 6 rejected as unbound), same 52 bins, medians over planets; σ = ABC's noise,
  constant offset removed. Reading rules fixed before the run.

| spectrum | rms difference / σ (95 %) | slope of the features | offset / H | planets where a gas matters: H2O, CO2, CH4, CO, NH3 |
|---|---|---|---|---|
| PLATON | **0.41** (1.62) | **1.002** | +0.08 | 0.41, 0.43, **0.60**, 0.36, 0.32 |
| PLATON, stored at R = 2,500 and binned with our operator | 0.38 (1.54) | 1.002 | | |
| control: no He | 1.25 (4.74) | 1.173 | +1.18 | |
| control: R_p at 1 bar | 0.73 (3.15) | 0.912 | −2.67 | |
| made-up generator of slice 011 (2000 planets, T ≤ 4000 K) | 4.25 (11.9) | 0.418 | −0.03 | 4.3, 4.5, 4.7, 3.5, 4.1 |

- The difference sits in the bins 0.95 µm (CH4; PLATON's CH4 opacity is 0 below ≈ 0.8 µm) and 4.31 µm (CO2 peak too low); without them 0.26 σ. Cause not confirmed.
- **Speed** per spectrum (R = 20,000, 100 layers, five gases): 0.17 ms batched (512 per call), 1.9 ms PLATON's own function, 35 ms on the CPU; 1.1 GB.
- **Pilot**: 10,000 noise-free spectra, ABC setup, 12 s, 267 MB. Feature size median 347 ppm (ABC 368, slice 011 generator 278).

## 2026-12-18: slice 017, our PLATON generator on Gaurav's parameters
`runs/2026_12_18_platon_gaurav/` (98,725 rows of `data/Gaurav/platon7_params.npy`, noise-free, 52 ABC bins). Against his `platon7_binned_spec.npy`:
median |relative difference| per bin 8e-5; per spectrum max over the bins median 0.09 %, 99 % 2.8 %. Larger only for puffy planets (top pressure
1e-4 Pa ours vs 0.1 Pa his). Rejected: his 982 NaN ⊂ our 1625 unbound.
- 2026-12-18, addendum: Gaurav's notebook run unchanged (`runs/2026_12_18_platon_gaurav/gaurav_notebook.py`) reproduces his file when binned over
  edges at the midpoints of the 52 centres (median |rel| 2.5e-7); his bins differ from the ABC bins in 9 of 52, so part of the outliers above is binning.
- 2026-12-20, addendum: with Gaurav's binning (`spectres_numba`) his data set is reproduced bitwise (float32) from his notebook
  (`runs/2026_12_18_platon_gaurav/gaurav_binning.py`).
- 2026-12-21, addendum (`runs/2026_12_18_platon_gaurav/ariel_bins.py`): his spectra on the Ariel bins vs his file: median max |rel| 8.3e-4; 0.9–1.4 σ of typical
  ABC noise at 0.70 / 0.95 / 1.16 µm. Ours vs his on the same (Ariel) bins: median 1.7e-4 (vs his file 9.2e-4), so the typical difference was the bins.

## 2026-12-21: slice 017, nine gases with PLATON (check only, no data set)
`runs/2026_12_21_platon_9gas/check_gases.py`: 200 random planets, clear, isothermal, ranges of the new gases provisional (log X −9 to −3). Share of planets in
which leaving out the gas changes the 52 Ariel bins by > 1 σ rms (ABC noise, constant offset removed): H2O 32 %, CO2 28 %, CH4 38 %, **CO 0 %**, NH3 26 %,
HCN 21 %, SO2 22 %, C2H2 34 %, CS2 24 %. CO on the same planets: alone 34 %, with the five ABC gases 9 %.

## 2026-12-21: slice 018, resolution of the stored nine-gas spectra
`runs/2026_12_21_nine_gas_resolution/` (300 planets of Gaurav's prior, nine gases, 0.2–29 µm, seed 99; shifts for 100 of them, linear estimate, 30 ppm at R = 100).
Share of planets with a parameter shifted by > 0.5 of its uncertainty when spectra are stored at R = 5,000: Ariel 1 %, G141 1 %, SOSS 2 %, PRISM 1 %, **G395H 10 %,
MRS 21 %**; stored at 10,000: 1, 0, 2, 1, 4, 9 %. With bin edges on stored edges: 0 % everywhere. PLATON's own sampling (rough): 7–13 %.

## 2026-12-21: slice 018, top pressure of the nine-gas atmospheres
`runs/2026_12_21_nine_gas_top_pressure/` (Gaurav's prior, nine gases, seed 98; 150 planets, linear estimate, 30 ppm at R = 100). Top at 1e-6 bar (Gaurav) against
1e-9 bar: share of planets with a parameter shifted by > 0.5 of its uncertainty: Ariel **21 %**, G141 0 %, SOSS 4 %, PRISM 13 %, G395H 11 %, MRS 19 %. 100 layers are enough.
Rejected as unbound (20,000 draws): 2.05 % at 1e-6 bar, 2.62 % at 1e-9 bar.

## 2026-12-21: slice 018, from which abundance the nine gases are visible
`runs/2026_12_21_nine_gas_gas_ranges/` (Readme: method, tables). 295 planets of the nine-gas prior (seed 98), 1e-6 bar, S/N > 3, best of Ariel / PRISM / G395H, all else known.
- log X from which 5 % of the planets show the gas, 10 / 30 ppm: H2O -7.6 / -7.0, CO2 -8.9 / -8.3, CH4 -8.3 / -7.5, CO -7.9 / -6.9, NH3 -7.7 / -7.2, HCN -7.6 / -6.9,
  SO2 -7.8 / -7.3, C2H2 -7.9 / -7.3, CS2 -8.6 / -7.9. Same with 1e-9 bar (≤ 3 percentage points, 96 planets).
- PLATON's CS2 opacity loses band strength when hot: 38 % left at 2000 K, 12 % at 3000 K (CO: 108 %, 110 %).

## 2026-12-21: slice 018, pilot of the nine-gas database
`runs/2026_12_21_nine_gas_database/` (`check_pilot.py`): 10,000 spectra (seed 0), R = 5,000, 1e-6 bar, 0.50 GB, 13 s; 1.94 % of the draws rejected. Feature size in the Ariel bins:
median 198 ppm, < 30 ppm for 24 % of the planets.

## 2026-12-21: slice 018, speed of training batches from the stored spectra
`runs/2026_12_21_nine_gas_loader/`: batch of 512 (random planets and layouts with R 0.5-100, 0.2-29 µm, noise) from 300,000 spectra in RAM: 3.3 ms with binning on the CPU, 9.4 ms on the GPU.

## 2026-12-22: slice 018, which planets and gases make the top pressure matter
`runs/2026_12_21_nine_gas_layers/gases.py` (notebook `notebooks/slice_018_gases.py`). 147 random planets (seed 1, nine-gas ranges), Ariel bins, assumed noise 30 ppm at R = 100;
d = depth(1e-9 bar, 143 layers) − depth(1e-6 bar, 100 layers); each gas left out once.
- 41 of 147 planets > 1σ in a bin. Size follows the scale height (log-log correlation 0.90): all 11 with H > 500 km, 10 of 102 below 200 km; largest 17,700 ppm.
- Gas with the largest share: CS2 15, CO2 11, SO2 8, HCN 2, C2H2 2, H2O / CH4 / NH3 1, CO 0. Share > 25 % only for log X ≳ −4.5 (CS2 −5.2).

## 2026-12-22: slice 018, convergence with the top pressure
`runs/2026_12_22_top_pressure_convergence/` (Readme). Same 150 planets, tops 1e-6 → 1e-12 bar (beyond 1e-9 bar cross sections held at the table edge), equally thick layers.
- Twice the layers changes the 1e-6 → 1e-9 bar effect by ≤ 1 % (median 0.6 %, 41 planets). Change per decade shrinks ≈ 6× per decade (min 3.2×, 26 planets).
- Planets > 1σ per decade: 39 (1e-6→1e-7), 17, 8 (1e-8→1e-9), 2 (1e-9→1e-10; H = 1,270 and 3,134 km). 1e-9 vs 1e-12 bar (144 bound planets): median 0.0007σ, max 1.35σ.

## 2026-12-22: slice 018, pilot with 1e-9 bar, 143 layers, max_depth = 1
`runs/2026_12_21_nine_gas_database/` (`check_pilot.py`): 10,000 spectra (seed 0), 22 s GPU; 2.67 % of the draws unbound; 3 spectra with depth > 1 (up to 24) replaced.
Deepest kept 0.43; largest uint16 half-step 2.2 ppm. Feature size in the Ariel bins: median 198 ppm, < 30 ppm for 24 %.

## 2026-12-22: slice 018, step 9: PLATON retrieval timing (nested sampling)
`runs/2026_12_21_nine_gas_retrieval_timing/` (Readme, `out/`). dynesty (bound "multi", 250 live points) on `platon_sim/forward.py`, all 13 parameters free with the database prior,
Ariel bins, 30 ppm per bin of R = 100, one noise draw; pilot planets 8, 11, 2, 0, 1 (1e-9 bar, 143 layers); sampler seeds 0 and 1.
- 9-14 min per planet, five processes side by side on the GPU; 180k-330k likelihoods (2.6-2.9 ms each); 1,550-2,150 effective samples.
- Seeds: medians ≤ 0.4 posterior sd apart (broad one-sided gases up to 1.0); ln Z 0.5-1.0 apart (dynesty's error 0.3-0.4).
- Truth inside the central 68 % / 90 %: 55 / 85 % (seed 0), 62 / 86 % (seed 1) of 65 parameters. Planet 0: R_p, M_p, R_s at quantile 0.00 (degenerate ridge R_p ∝ R_s, M_p ∝ R_s, truth at its end).

## 2026-12-22: slice 018, step 6: nine-gas PLATON database, large set
`runs/2026_12_21_nine_gas_database/` (`make_large.sh`, `config.toml`, Readme; data in `out/{train,val,test}`, ignored). PLATON 7.0, 1e-9 bar, 143 layers, R = 5,000, 0.2-29 µm, uint16.
- 300,000 / 10,000 / 10,000 spectra, seeds 0 / 1 / 2, 16.0 GB, 9 min GPU for training. Unbound draws replaced: 2.9 % in every set; depth > 1 replaced: 17 / 1 / 0.
- Prior after rejections: gases uniform; fewer light planets (M_p < 0.1 M_J: 0.6 % kept against 1.8 % drawn), slightly fewer very hot and very large ones.
- Training set: scale height median 93 km (99 %: 1,930 km); largest depth median 0.008 (max 0.951); feature size median 277 ppm, 22 % below 30 ppm; storage error < 1 ppm for 99.9 % (max 7.1 ppm).
- Notebook `notebooks/slice_018_nine_gas_data.py`.

## 2026-12-22: slice 018, step 8: fixed test sets A-C
`runs/2026_12_22_nine_gas_test_sets/` (`make.py`, Readme; data in `out/`, ignored). Source `runs/2026_12_21_nine_gas_database/out/test` (seed 2), 10,000 planets in every set.
A = training layouts (`mixed_layout`, seed 8018) with edges moved to the stored grid, B = same layouts with exact edges, C = 12 instrument sets (R ≤ 300; Ariel fixed;
SOSS + G395H + LRS combined). Noise σ = L sqrt(R_bin / 100), L = 10 / 30 / 100 ppm, one stored draw (seed 9018).
- A vs B (noise-free, units of σ at 30 ppm): median 0.0004 σ; 713 of 10,000 spectra have a bin > 0.1 σ, 54 > 1 σ, largest 15.5 σ, all very deep spectra (puffy planets).
- 8 % of A / B bins have R > 300 (up to 728); capped instruments reach R 307. Noise checks: (y − y_clean) / σ mean |·| ≤ 0.003, sd 0.998-1.000 in every set.
- Notebook `notebooks/slice_018_test_sets.py`.

## 2026-12-22: slice 018, step 8: test set D inputs; stored resolution against exact instrument bins
`runs/2026_12_22_nine_gas_test_sets/make_d.py` (Readme there; data `out/D_*`, ignored). Planets 0-99 of the test set recomputed at full resolution (R = 20,000), binned exactly
on the bins of C_ariel, C_nirspec_prism, C_soss_g395h_lrs and A_random_snapped, with their σ and noise draw (Marco: network and retrieval both get these y).
- Difference to the source sets (binned from the stored R = 5,000 cells), noise-free, units of σ at 30 ppm, all bins of the 100 planets:
  Ariel median 0.0004, 99 % 0.15, max 0.55; PRISM 0.0005 / 0.24 / 2.7; SOSS+G395H+LRS 0.0006 / 0.31 / 3.0 (deep spectra, several % depth: ≈ ±1 σ scatter over the whole range, single bins up to 3 σ);
  A layouts (edges on stored edges) 0.000005 / 0.0007 / 0.005. Planets with a bin > 0.2 σ: 6 / 14 / 13 of 100 (Ariel / PRISM / combined).
- So the error of the stored spectra comes from cells split by exact edges, not from uint16 (< 1 ppm).

## 2026-12-23: slice 019, before training: posterior shapes and inputs (no network)
`runs/2026_12_23_nine_gas_head_check/`, `runs/2026_12_23_nine_gas_input_stats/` (CPU). Retrievals: 018 set D (Ariel / PRISM / SOSS+G395H+LRS, 100 test planets each, 30 ppm); used for posterior shapes only.
- Ten outputs (T, nine gases): autoregressive mixture head, fitted per planet to retrieval samples, minus the best single Gaussian, mean ln q on held-out samples: +0.85 / +0.83 / +0.66 nats; worse for 10 / 8 / 10 planets.
- 13 parameters: one Gaussian loses 2.37 / 2.39 / 2.24 nats against the exact posterior density (R_p-M_p-R_s ridge).
- Best possible Gaussian, undetected parameters (posterior sd > 0.8 prior sd): 68 % interval covers 57 / 56 / 55 % (retrieval 63 / 61 / 60 %; one entry about ± 5 %).
- Head floor `min_diag` 0.01: 10 / 12 / 14 % of the planets affected, mean loss 0.26 / 0.24 / 0.33 nats; 0.001: ≈ 0.00.
  Follow-up (same day, `head_floor.py`, full KL): these are the minimum under the floor, and the bounded head can reach it; with U kept fixed 0.30 / 0.26 / 0.36 nats (0.001: ≤ 0.005).
- Training-like spectra (10,000 validation planets, `mixed_layout`, 5-500 ppm, half with curve + scatter): feature S/N < 1 / 3 / 10 for 27 / 39 / 54 %; ln c -5.15 ± 1.64, ln s -4.38 ± 1.48.

## 2026-12-23: slice 019, step 1: trainer and tests (CPU, no training)
Code `source_jax/platon_sim/{train,batches,density}.py`, commit `53f7dc0`; `runs/2026_12_23_nine_gas_training/` (`measure.py`, `config.toml`). Details: `docs/slices/019-nine-gas-training.md`, "Step 1".
- Tests P1–P6 and the whole JAX suite pass on the CPU. Three slice 012 checkpoints (Deep Sets, Set Transformer, flat): outputs and gradients bit for bit as before the change of the model file.
- 1,000,000 draws of the training recipe on 10,000 validation planets: 0 non-finite inputs, 131 spectra with mean depth ≤ 0 (expected 128 ± 13 per million).
- Normalization constants, 100,000 spectra of 10,000 training planets (`mixed_layout`, 5–500 ppm, half with curve + scatter): asinh(c / 20 ppm) 6.392 ± 1.604, ln A −9.486 ± 1.646 (A as a fraction),
  median σ / A 0.638 → `snr_sigma_ref` 0.2855; depth tokens mean 0.006, sd 1.017.
- Preparing one step of 512 spectra: 9 ms (8 threads, 5,000 planets in RAM). GPU speed and memory: not measured yet.

## 2026-12-24: slice 019, steps 2-4: GPU probe and first trainings on the nine-gas database
`runs/2026_12_23_nine_gas_training/` (`config.toml`, code `0e6de23`; evaluation `61d9f78`; outputs `out/gauss_*`, ignored). Set Transformer, one Gaussian, one member, 100,000 steps of 512 spectra, cosine lr,
deterministic GPU ops. **Development data only.** Loss = `nll_val`, nats per spectrum per unit prior cube, 10,000 fixed validation spectra (a Gaussian that knows nothing: +1.76).
- Probe: 123 ms per step, peak 1.75 GB, no rejected update; repeated and resumed run bit for bit equal after 80 steps. Real runs: ≈ 138 ms per step, 3.8-3.9 h each.

| run | n_train | seed | nll_val | nll_train | differs from the retrieval (all / visible planets) | detected (retrievals: 826) | detected gases within factor 2 | detected, off by > 4 sd |
|---|---|---|---|---|---|---|---|---|
| gauss_n300k_s0 | 300k | 0 | -2.136 | -2.295 | 11.1 / 17.6 % | 681 | 79.0 % | 0.24 % |
| gauss_n300k_s1 | 300k | 1 | -2.158 | -2.294 | 10.2 / 16.2 % | 685 | 79.7 % | 0.19 % |
| gauss_n75k_s0 | 75k | 0 | -2.041 | -2.186 | 12.1 / 19.2 % | 665 | 78.8 % | 0.07 % |

  Differs = means > 1 retrieval sd apart, 300 spectra (100 planets x Ariel / PRISM / SOSS+G395H+LRS, 30 ppm) x 10 parameters. Detected = posterior sd < 0.3 prior sd. Visible = S/N > 10.
- **Planets:** 75k minus 300k = +0.095 ± 0.012 (seed 0) and +0.116 ± 0.012 (seed 1), paired over the spectra; seeds of 300k differ by 0.022 ± 0.013. At the limit of step 4 (0.1). By S/N (seed 0): < 3 +0.005, 3-30 +0.04, 30-300 +0.21, > 300 +0.39.
  75k seed 1 not run. The gap nll_val - nll_train is the same for 75k and 300k (0.14-0.16), so it is not a sign of memorization.
- **Two 300k seeds as an ensemble (mean density): -2.254**, 0.11 better than one alone.
- **Targets D2 (median of 100 planets), both 300k seeds:** Ariel and PRISM: all ten parameters inside, center and width. SOSS+G395H+LRS: nine of ten; T center 0.37 / 0.33 (limit 0.3), width 1.20 (just above 1.2).
  Visible planets only (seed 0): T center 0.48 / 0.49 / 0.53, width 1.21 / 1.26 / 1.35.
- **Calibration, detected parameters (seed 0):** 68 % interval 66.7-71.5 %, 90 % interval 88.0-93.5 % per parameter.
- **Horizontal line in predicted against true:** spectra without information (39 % have S/N < 3); there the network's sd = prior sd. RMSE over all 300 spectra, network / retrieval: T 442 / 434 K, H2O 1.25 / 1.25, CO2 1.14 / 1.14, CH4 1.20 / 1.17, CO 1.73 / 1.65 dex.
- **Confident misses (seed 0):** 23 of 9,673 detected parameters off by > 4 sd (Gaussian: ≈ 1); 15 are wrong again in most new noise draws. Cause open (network, or a posterior that is not Gaussian).
- **Twins of the sets A-C from 2,000 validation planets, 10 / 30 / 100 ppm (seed 0):** B = A. Overconfident (68 % interval, detected, mean of the levels): MIRI MRS 62 %, MIRI LRS 64 %, G235H 64 %, G395H 65 %, G140H 65 %, WFC3 G141 66 %.
- Notebook `notebooks/slice_019_preliminary.py`; plots per run with `report.sh <run>` (RUNBOOK).

## 2026-12-24: slice 019, seeds 0 and 1 as an ensemble (development data, no training)
`runs/2026_12_23_nine_gas_training/out/ens_n300k_s01` (`compare.json`; script `compare.py`): mean of the two posterior densities. 300k planets, 100k steps each. Order below: seed 0 / seed 1 → ensemble.
- nll_val -2.136 / -2.157 → **-2.254**; gain over the mean single network 0.108 ± 0.005 (S/N < 3: 0.007, 3-30: 0.07, 30-300: 0.23, > 300: 0.37).
- Confident misses (> 4 sd) on the 9,159 parameters detected by both: 18 / 14 → **7**; > 3 sd: 83 / 59 → 33. Detected 9,673 / 9,752 → 9,483.
- 68 % interval on the same parameters (twins of A-C, mean of 10 / 30 / 100 ppm): MIRI MRS 61.9 / 61.1 → 64.0, MIRI LRS 64.2 / 65.6 → 67.1, G140H 64.9 / 63.8 → 65.9, G395H 65.4 / 64.9 → 67.5, G235H 65.1 / 67.7 → 69.2.
  **Now too wide:** random bins 69.2 / 67.9 → 72.7, Ariel 71.0 / 70.4 → 74.2, PRISM 69.2 / 70.0 → 73.8, SOSS 69.4 / 69.2 → 75.1, SOSS+G395H+LRS 68.6 / 66.7 → 73.7.
- T against the retrieval, SOSS+G395H+LRS, all planets: center 0.37 / 0.33 → 0.26 (target 0.3 met), width 1.20 / 1.20 → 1.22 (limit 1.2, just missed). Visible planets: center 0.53 / 0.61 → 0.48, width 1.35 / 1.37 → 1.38.

## 2026-12-24: slice 020, before any run: why is the network less precise than the retrieval?
`runs/2026_12_24_nine_gas_precision/` (`predict.py`, `why.py`, `out/why.txt`; CPU, development data, no training). Networks: 019's 300k seeds 0 and 1, 75k seed 0. Unit: retrieval sd; parameters with retrieval sd < 0.3 prior sd, visible planets, robust sd.
- 24 new noise draws per retrieval planet, S/N 10-1000 (300k seed 0): sd of the network mean over the draws 1.06 ± 0.02, error left after averaging them 1.09 ± 0.08. S/N 300-1000: 1.11 / 1.71 ± 0.41; > 1000: 1.10 / 6.1 ± 1.4. The retrieval's own error on its one draw: 0.97 ± 0.05.
- Distance to the retrieval shared by the two 300k seeds: 71 ± 5 % of the squared error (300k / 75k: 71 ± 4 %). Expected median center for 1 / 2 / 5 / infinitely many networks: 0.45 / 0.42 / 0.40 / 0.38 (measured 0.48 / 0.42).
- Unseen against seen planets (10,000 each, same layouts and noise; difficulty removed with the other training size): +0.020 ± 0.026 nats at 75k, +0.033 ± 0.024 at 300k. 75k minus 300k on planets seen by both: +0.118.
- S/N 30-1000 in a training step: 28 %; half of the spectra from 5-50 ppm: 34 %; all from 5-50 ppm: 41 %.
