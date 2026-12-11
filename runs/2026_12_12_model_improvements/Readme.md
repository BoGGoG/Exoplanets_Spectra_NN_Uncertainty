# 2026_12_12_model_improvements (slice 012)
Ranking runs at 100k steps for slice 012 (input normalization, residual Deep Sets + multi pooling, Set Transformer, GRU).
Plan, reading rules and results: `docs/slices/012-model-improvements.md`.

- `config.toml`: model L of slice 011 after the stability fixes, 100k steps (= the 011 config otherwise). Variants by `--set`.
- `run_batch.sh`, `stop_batch.sh`: copies of the 011 scripts (code snapshot `out_code_TAG`, resume, watchdog, CPU evaluation).
- Set Transformer and GRU runs use `train.batch_size = 128`, `train.grad_accum = 4` (same effective batch 512; GPU memory).
- Probes (`out_probe_*`, `probe/`): 1.5k steps on a 100k pool, for ms/step and memory only.
- Outputs (`out_*`, logs) are not tracked.
