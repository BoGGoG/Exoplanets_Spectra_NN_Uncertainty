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
by hand, so it may not match every ensemble (e.g. 2025_09_10/ensemble_5 looks suspicious).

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
