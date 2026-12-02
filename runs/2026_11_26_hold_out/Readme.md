# 2026-11-26: hold-out test (slice 006 C) and the 12 h queue

Does the ensemble (with or without function-space repulsion) give honest error bars where there is no training data?
Plan, regions and rules (fixed before the runs): `docs/slices/006-repulsion-hold-out.md`.

- `config.toml`: no dropout, M = 10, new defaults (split by planet, 52 bins). The schedule comes from stage 0 (`runs/2026_11_26_lr_decay/checks/decide.py`).
- Regions (`data.holdout`, removed from train, val and test; scaler fitted without them):
  `hot` T > 2000 K, `band` 1000 K < T ≤ 1200 K. Predictions for `ood_val` (held-out rows of train + val parts, used by the rules)
  and `ood_test` (held-out rows of the test part, reported only) in `predictions_ood_{val,test}.npz`.
- Runs `out/{hot,band}_{b0,loglik3e4,mu1e3}_seed{0,1,2}`; `out/full_b0_seed{1,2}`: the new β = 0 reference on the full data.
- `queue12h.sh`: the whole queue (stages 0–5), restartable:
  `nohup bash runs/2026_11_26_hold_out/queue12h.sh >> runs/2026_11_26_hold_out/out/queue.log 2>&1 &`
- `checks/evaluate.py`: rules O0–O2 → `out/checks/hold_out.json`.
