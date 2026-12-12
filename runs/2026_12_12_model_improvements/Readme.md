# 2026_12_12_model_improvements (slice 012)
Ranking runs at 100k steps for slice 012 (input normalization, residual Deep Sets + multi pooling, Set Transformer, GRU).
Plan, reading rules and results: `docs/slices/012-model-improvements.md`.

- `config.toml`: model L of slice 011 after the stability fixes, 100k steps (= the 011 config otherwise). Variants by `--set`.
- `run_batch.sh`, `stop_batch.sh`: copies of the 011 scripts (code snapshot `out_code_TAG`, resume, watchdog, CPU evaluation).
- Set Transformer and GRU runs use `train.batch_size = 128`, `train.grad_accum = 4` (same effective batch 512; GPU memory).
- Probes (`out_probe_*`, `probe/`): 1.5k steps on a 100k pool, for ms/step and memory only.
- Outputs (`out_*`, logs) are not tracked.
- **Step 4** (2026-12-12 12:05): Set Transformer, cosine over 1M stopped at 200k (`out_long_st_s0`, `out_long_st_s1`, `out_long_stsp_s0` = SP on the
  Ariel bins), then 50k linear-decay branches (`out_dec200_st_*`, `out_dec200_stsp_s0`), as 011's results of record. Three chains (slots F1–F3,
  tags f1a/f1b ...; `chain_F*.log`) from the detached worktree `../Exoplanets_Marco_run012` at `7d02a59`, whose run dir is a symlink to this one:
  `cp chain.sh /tmp/s012_chain.sh && nohup bash /tmp/s012_chain.sh <run012 worktree> runs/2026_12_12_model_improvements F1 "f1a|long_st_s0|$ST --set train.seed=0 --stop-at 200000" "f1b|dec200_st_s0|$ST --set train.seed=0 --set train.branch_from=\"<abs>/out_long_st_s0\" --set train.branch_steps=50000"`
  with `ST` = the Set Transformer options of `chain_B.log` + `--set train.steps=1000000 --set train.eval_every=10000` (full commands in `chain_F*.log`).
  Resume after a crash: the same command (finished items are skipped, runs resume from their checkpoint).
