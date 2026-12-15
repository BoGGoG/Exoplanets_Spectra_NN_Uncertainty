# Long constant low lr after the final Set Transformer (slice 014, step 2)
Parent: `runs/2026_12_12_model_improvements/out_dec200_st_s{0,1}` (the final 250k model: cosine from 2e-3, branch at 200k, linear decay
to 1e-5 over 50k). Question: does the model still gain from a long phase at a low but not tiny lr (the 250k curve still fell at 1e-5)?
- Start from its final weights (`ensemble_last.eqx`, step 250k), fresh Adam (moments not saved), warmup 500 to **1e-4**, **constant up to 80k**,
  linear to 1e-5 at 100k (`lr_schedule = "hold_decay"`, `decay_steps = 20000`; `config.toml`). Training data on new seeds; layout pool
  and validation set the parent's. Snapshots every 20k. Everything else = the parent's `meta.json` (checked: model config equal; at step 0
  the validation NLL equals the parent's last record, −1.53439 / −1.44171).
- Launch (with Marco's OK, from a detached run worktree, RUNBOOK): `launch.sh` (both seeds in parallel, ≈ 3 h, as step 1).
  Evaluation: `evaluate.sh` (CPU, ≈ 45 min): the final selection and the 80k snapshot (end of the constant phase).
- Reading rule (fixed before the runs, as step 1): **gain** = R̄ (mean over the 6 parameters of RMSE / prior sd) on A and F better than the
  250k parent by > 1 % (seed scatter ≤ 0.7 %).
- Outputs `out_s{0,1}/` (gitignored). Results: `docs/slices/014-lr-training.md`, `docs/RESULTS.md`.
