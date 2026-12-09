# Stage 0a, model L: every member's posterior on every test set (slice 010)

Inference only (no training). For sections 4 (calibration) and 5 (member disagreement) of `notebooks/slice_010_stage0a_eval.py`
(Marco, 2026-12-09: "focus this notebook on the best model; do member spread vs error and the calibration curve").
`eval0a` stores per-spectrum metrics of the ensemble only, and for C2 / S no χ² and no member widths. `members.py` regenerates the test
sets A, B fine, B coarse, C, D, C2 and S exactly as `eval0a` (same seeds and call order, `eval0a.run_set`) and stores per spectrum the 5
member means and covariances, the exact posterior, θ, number of bins and exposure.

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_09_stage0a_best/members.py runs/2026_12_09_stage0a_pool/out_l_s0 runs/2026_12_09_stage0a_pool/out_l_s1
```
Run 2026-12-09 on the CPU (≈ 20 s per run). Check (`members.log`): the recomputed ensemble KL equals the stored `eval/arrays.npz` and
`eval/new_sets.npz` exactly on every set. Output (gitignored): `out/<run dir, / → __>.npz`, keys `<set>__<field>`, set S with a leading
bin-number axis (`S__n_bins_scan`).

**Run on the GPU first, by mistake (`out_gpu/`, `members_gpu.log`; kept for the comparison):** same θ, but different predictions (JAX's default
matmul precision on the GPU is TF32; the stored evaluations ran on the CPU). Set A: median |ΔKL| 1.4e-4 (median KL 0.0031), max 0.008–0.014;
mean shift median 0.002 exact sd. Beyond the range much larger (S at 1200 bins: up to 58 % of the KL). Use the CPU for evaluations.
