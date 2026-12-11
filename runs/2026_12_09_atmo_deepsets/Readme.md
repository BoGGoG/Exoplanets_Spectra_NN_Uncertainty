# Slice 011, step 3: Deep Sets model L on the ballpark generator

Reading rules: `docs/slices/011-realistic-generator.md` ("Reading rules for step 3"), fixed with Marco before the runs.
Code: `source_jax/atmo/train.py` (training), `source_jax/atmo/evaluate.py` (test sets A, ariel, merged, C, C2, S; CPU).
Config: `config.toml` (model L settings; the script forces d_out = 6, relative depths, the Ariel range 0.5–7.8 µm).

Runs (outputs gitignored):
- `out_g_s0`, `out_g_s1`: general model, random layouts R ∈ [0.5, 100] (seeds 0, 1)
- `out_sp_s0`: specialist, trained on the Ariel 52 bins only (`train.layout_set = "ariel"`)

```bash
cp runs/2026_12_09_atmo_deepsets/run_batch.sh /tmp/atmo_run_batch.sh   # bash reads a script while it runs: run a copy
nohup bash /tmp/atmo_run_batch.sh "$PWD" runs/2026_12_09_atmo_deepsets step3 \
  "g_s0|--set train.seed=0" "g_s1|--set train.seed=1" "sp_s0|--set train.layout_set=\"ariel\"" > /dev/null 2>&1 &
```
First look (Marco, 2026-12-09): the same three with `--set train.steps=100000 --set train.eval_every=5000`, tag `first`, outputs
`out_first_g_s0`, `out_first_g_s1`, `out_first_sp_s0` (48 min for the three in parallel → the 1M runs ≈ 8 h).
`run_batch.sh` trains from a code snapshot (`out_code_<tag>`: `source_jax` + HEAD + uncommitted diff), then evaluates each run on the CPU.
Progress: `batch_<tag>.log`, `out_<name>.log`, `out_<name>/history.jsonl`.

**Stop and resume** (since 2026-12-09 evening; tested end to end on a tiny config: watchdog kill, stop, resume, evaluation):
```bash
bash runs/2026_12_09_atmo_deepsets/stop_batch.sh "$PWD/runs/2026_12_09_atmo_deepsets" step3   # checkpoints the current step, waits
# resume: the same nohup command as above (recreate the /tmp copy after a WSL restart)
```
- every run checkpoints every 10k steps (≈ 8 min) and on stop (SIGTERM / Ctrl-C to a training process: finish the step, checkpoint, exit 3);
  a resumed run gets the same batches as an uninterrupted one (`test_resume_after_crash_and_after_stop_equals_uninterrupted`: bit for bit)
- the resume reuses `out_code_<tag>` (the code of the first start), skips finished runs, evaluates the unevaluated ones; it refuses a checkpoint
  of another train config (the `--set` options must stay the same)
- after a crash (power, WSL): just start the batch again; ≤ 10k steps lost
- watchdog per run: log unchanged for `STALL_MIN` = 20 min (GPU reset, RUNBOOK) → kill and resume (≤ 3 times); a crash → resume after 60 s (≤ 3 times)
- before the start: free GPU memory ≥ ≈ 15 GB (the first look peaked at ≈ 21 GB with 7 GB used by something else)

**2026-12-10:** the first 1M runs diverged from ≈ 80k (dying members; slice log, RESULTS 2026-12-10, `diag/`); their outputs are
`out_diverged_*`. `config.toml` now has the fix (min_diag 1e-2, nll_q_cap 50, member rescue). Test: the same command with
`--stop-at 200000` added to each spec (checkpoint and exit at 200k); if healthy, the same command *without* `--stop-at` continues to 1M.

**2026-12-11, decay branches** (the results of record): from the 200k checkpoints, 50k steps linear decay (tag `dec200`, 23 min):
```bash
P=$PWD/runs/2026_12_09_atmo_deepsets
nohup bash /tmp/atmo_run_batch.sh "$PWD" runs/2026_12_09_atmo_deepsets dec200 \
  "dec200_g_s0|--set train.seed=0 --set train.branch_from=\"$P/out_g_s0\" --set train.branch_steps=50000" \
  "dec200_g_s1|--set train.seed=1 --set train.branch_from=\"$P/out_g_s1\" --set train.branch_steps=50000" \
  "dec200_sp_s0|--set train.layout_set=\"ariel\" --set train.branch_from=\"$P/out_sp_s0\" --set train.branch_steps=50000" > /dev/null 2>&1 &
```

Results: RESULTS 2026-12-11 (250k vs 100k: +0.05–0.1 nats, calibration unchanged); notebook section 4 (dropdown "250k").
