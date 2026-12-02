# 2026-12-02: repulsion at unlabeled held-out spectra (slice 008)

Does repulsion at *unlabeled* held-out spectra (inputs only) make the error bars there more honest, at a small price on validation?
Plan, arms, rules (fixed before the runs): `docs/slices/008-repulsion-unlabeled.md`.

- `config.toml`: the slice 006 setup (split by planet, 52 bins, no dropout, M = 10, cosine with restarts, 123 epochs, lr 1e-3), per-spectrum kernel in μ space.
  Per run via `--set` (in `queue.sh`): region (`data.holdout`), seed, arm:
  A `train.repulsion_points=unlabeled` (ood_val inputs), A0 `=batch`, `train.beta`, `train.bandwidth` (multiple of h0);
  B1 `train.bootstrap=true`; B2 `model.prior_scale=s`.
- β = 0 references: slice 006 `runs/2026_11_26_hold_out/out/{hot,band}_b0_seed{0,1,2}`.
- `checks/reference.py` → `out/checks/reference.json` (h0, β = 0 numbers of the rules); `checks/calibrate_beta.py` → `out/checks/calibration_{hot,band}.json`
  (β for gradient ratios 1 / 10 / 100 %, on the trained β = 0 ensemble). Both without training, CPU.
- `queue.sh <stage>`: `today` (3 runs, first look), `2a` (hot, seed 0). `PARALLEL=n` runs the jobs of a stage in n lanes.
  `nohup bash runs/2026_12_02_repulsion_unlabeled/queue.sh today >> runs/2026_12_02_repulsion_unlabeled/out/queue.log 2>&1 &`
- `checks/evaluate.py`: rules V and P, choice rule → `out/checks/evaluate.json`.
- Run names: `<region>_<arm>_<setting>_seed<n>`, e.g. `hot_A_b3e5_h10_seed0` (β = 3e5, h = 10 h0).
