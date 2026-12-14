# 2026_12_12_model_improvements (slice 012)
Ranking runs at 100k steps for slice 012 (input normalization, residual Deep Sets + multi pooling, Set Transformer, GRU).
Plan, reading rules and results: `docs/slices/012-model-improvements.md`.

- `config.toml`: model L of slice 011 after the stability fixes, 100k steps (= the 011 config otherwise). Variants by `--set`.
- `run_batch.sh`, `stop_batch.sh`: copies of the 011 scripts (code snapshot `out_code_TAG`, resume, watchdog, CPU evaluation).
- Set Transformer and GRU runs use `train.batch_size = 128`, `train.grad_accum = 4` (same effective batch 512; GPU memory).
- Probes (`out_probe_*`, `probe/`): 1.5k steps on a 100k pool, for ms/step and memory only.
- Outputs (`out_*`, logs) are not tracked.
- **Step 4** (2026-12-12): Set Transformer, cosine over 1M stopped at 200k (`out_long_st_s0`, `out_long_st_s1`, `out_long_stsp_s0` = SP on the
  Ariel bins), then 50k linear-decay branches (`out_dec200_st_*`, `out_dec200_stsp_s0`), as 011's results of record. Three chains (slots F1–F3,
  tags f1a/f1b ...; `chain_F*.log`) from the detached worktree `../Exoplanets_Marco_run012` at `7d02a59`, whose run dir is a symlink to this one.
  ```bash
  python3 runs/2026_12_12_model_improvements/progress.py      # progress: step, val NLL, R̄, ms/step, ETA, minutes since the last log line
  bash runs/2026_12_12_model_improvements/step4.sh stop       # checkpoint every run and stop (nothing lost)
  bash runs/2026_12_12_model_improvements/step4.sh start      # start / resume after a stop, crash or reboot (≤ 10k steps lost after a crash)
  ```
  Started 12:05 with eval every 10k: the watchdog (20 min without a log line) would have killed healthy runs (10k steps ≈ 21+ min), so
  stopped at 12:15 (steps 1314 / 1266 / 4077, checkpointed) and resumed with eval every 5k and `STALL_MIN=60`.
- **Step 5b** (2026-12-13): Ariel-only MLP on the bin values only (`model.encoder = "flat"`), 100k, config.toml; `out_flat_s0`, `out_flat_s1`
  (52 depths) and `out_flatsig_s0` (+ 52 ln σ; **scaling bug**: σ scaled with the depth constants, 2 of 5 members dead; to be rerun with the fix
  into a new out dir). Tag `flat`, from the slice worktree (snapshot `out_code_flat` = HEAD `574162b` + uncommitted diff):
  ```bash
  cp runs/2026_12_12_model_improvements/run_batch.sh /tmp/flat.sh && nohup bash /tmp/flat.sh $PWD runs/2026_12_12_model_improvements flat \
    'flat_s0|--set model.encoder="flat" --set train.layout_set="ariel" --set train.seed=0' \
    'flat_s1|--set model.encoder="flat" --set train.layout_set="ariel" --set train.seed=1' \
    'flatsig_s0|--set model.encoder="flat" --set model.flat_sigma=true --set train.layout_set="ariel" --set train.seed=0' > /dev/null 2>&1 &
  ```
- **Night 2026-12-13/14** (Marco's OK, 10 h): from the slice worktree, snapshots `out_code_flat2`, `out_code_stbig` (HEAD `1b850d6` + uncommitted diff:
  `flat_sigma_scale`, `flat_norm`). Started 22:38.
  - `flatsig2_s0`, `_s1`: bin values + ln σ, σ scaled with its own constants (`flat_sigma_scale = "own"`, the fix of the `flatsig_s0` bug).
  - `flatnorm_s0`, `_s1`: flat MLP on the Set Transformer's normalization, (y / c − 1) / s plus ln c, ln s (separates normalization from embedding).
  - `stbig_s0`: bigger Set Transformer, d_model 256, 4 layers, 8 heads (2.78M parameters vs 604k), norm inputs, 100k cosine, micro-batches
    64 × 8 (128 × 4 runs out of GPU memory on the longest layouts); `STALL_MIN=90`. Compare with `out_st_s0`, `_s1` (100k).
  ```bash
  R=runs/2026_12_12_model_improvements; cp $R/run_batch.sh /tmp/s012_flat2.sh && nohup bash /tmp/s012_flat2.sh $PWD $R flat2 \
    'flatsig2_s0|--set model.encoder="flat" --set model.flat_sigma=true --set model.flat_sigma_scale="own" --set train.layout_set="ariel" --set train.seed=0' \
    'flatsig2_s1|... --set train.seed=1' 'flatnorm_s0|--set model.encoder="flat" --set model.flat_norm=true --set train.layout_set="ariel" --set train.seed=0' \
    'flatnorm_s1|... --set train.seed=1' > /dev/null 2>&1 &
  cp $R/run_batch.sh /tmp/s012_stbig.sh && STALL_MIN=90 nohup bash /tmp/s012_stbig.sh $PWD $R stbig 'stbig_s0|--set model.c_weighted=true \
    --set model.amp_norm=true --set model.snr_sigma=true --set model.encoder="settransformer" --set model.d_model=256 --set model.n_layers=4 \
    --set model.n_heads=8 --set train.batch_size=64 --set train.grad_accum=8 --set train.seed=0' > /dev/null 2>&1 &
  ```
  Stop / resume: `bash $R/stop_batch.sh $R flat2` (or `stbig`), then the same command again (resumes from the checkpoints).
