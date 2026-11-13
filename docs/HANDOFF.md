# Handoff: slice 002 (repulsive ensembles in JAX), Phase B scan done

_Written 2026-11-13 (end of session 4). Overwrite at the end of each session._

## Read first
1. `CLAUDE.md`: rules (no commits without approval, JAX for new code, one marimo notebook per slice) and the
   `exoplanets-jax` env + commands.
2. `docs/slices/002-repulsive-ensembles.md`: plan, decisions, and the **Log** (sessions 1–4).
3. `docs/RESULTS.md`, the slice 002 entries from 2026-11-11 on (Phase A, β = 1, gsig, mu β scan,
   space scan + seeds).
4. `notebooks/slice_002_jax_runs.py`: all JAX runs compared, discovers runs automatically; its last cell
   "Findings so far" is the most compact summary.

## State
- **Committed** on `v2-refactor-repulsive` (not pushed): `f81b559` (source_jax + tests_jax) and the following
  commit (runs configs, notebooks, docs). Working tree clean apart from ignored outputs.
- **Code** (`source_jax/`, 38 tests in `tests_jax/`, ~75 s; use `JAX_PLATFORMS=cpu` if the GPU is busy):
  - `run.py`: config-driven training (`--config`, `--set section.key=value`, `--out`).
  - `train.py`: vmap ensemble trainer; `TrainConfig` fields: beta, repulsion_space (mu / mu_logs2 / loglik),
    global_sigma, seed, checkpoint_every (5) …; resumable checkpoints in `<out>/checkpoint/`.
  - `repulsion.py` (fKDE, median bandwidth), `eval/metrics.py`, `eval/report.py` (CLI table of all
    combination variants: a mean, b ivw, a+d scaled, c global head, c+d).
- **Runs** (`runs/2026_11_11_jax_ensemble/out/<name>/`, M = 10, 123 epochs, ~25 min each on the RTX 4090; all
  finished, nothing running): `beta0_seed0`, `beta0_gsig_seed0`, `beta{1,100,1000,1e4,1e5}_mu_seed0`,
  `beta{1000,1e4,1e5}_{loglik,mulogs2}_seed0`, `beta1e4_loglik_seed{1,2}`. Single model: `runs/2026_11_11_jax_single`.
  Crashed partial runs: `out/_crashed_2026_11_11*/` (ignore).

## Key results (test set, seed 0 unless stated)
- JAX β = 0 ensemble reproduces PyTorch ensemble_2: member val NLL −17.746, RMSE T 68.9 K, 68% coverage 0.93–1.00
  (error bars far too wide; per the notebook, each member's own σ is already 2–3.5× too large).
- Global σ_syst head + validation variance scale (c+d): best per-spectrum calibration, ENCE 0.12–0.25 vs 0.20–0.50
  for (a+d), coverage within 0.03 of nominal. Head alone ~1.1–1.5× too wide.
- Repulsion mu / mu_logs2: no effect up to β = 1e3 / 1e4; at β = 1e4 (mu) / 1e5 (both) a few members predict absurd
  values (T ~1e6 K) for a few % of spectra; the median bandwidth h explodes with them.
- **Repulsion loglik β = 1e4: the only setting that helps, in all 3 seeds**: member val NLL −17.890 / −17.875 /
  −17.877 vs −17.746 (runs with negligible repulsion: −17.746 … −17.765); test RMSE T −0.2 to −0.3 K,
  H2O/CH4/NH3 ~−1%, NLL lower on 4–5 of 6 targets. σ_stat unchanged → acts as a regularizer, not as diversity.
- loglik β = 1e5: stable, spread ×2–5 for H2O/CH4/NH3, but accuracy and NLL worse.

## Next steps (proposed, not yet approved)
1. β = 0 seeds 1, 2 (proper baseline scatter for the loglik gain): ~1 h.
2. loglik β = 3e3 and 3e4 (bracket the optimum): ~1 h.
3. Repulsion (loglik 1e4) combined with the global head (`train.global_sigma=true`).
4. Training without dropout to test whether dropout makes the members' σ too wide (notebook finding 2).
5. Later: N_train / noise / M scans with ≥ 3 seeds; then write up for the paper (slice 004).

## How to run a queue
```bash
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
O=runs/2026_11_11_jax_ensemble/out
setsid nohup bash runs/2026_11_11_jax_ensemble/queue.sh \
  "beta0_seed1 train.seed=1" "beta0_seed2 train.seed=2" >> $O/queue.log 2>&1 < /dev/null & disown
tail $O/queue.log; grep "^ep" $O/<name>/train.log | tail -1
JAX_PLATFORMS=cpu $JPY -m source_jax.eval.report $O/beta0_seed0 $O/<name> ... --names a b ...
```
`queue.sh` waits for a running `source_jax.run` with the same config, skips complete runs (non-empty
`predictions_test.npz` + `ensemble.eqx`), retries if WSL blocks CUDA, and an interrupted run resumes from its
checkpoint when the same command is run again. Write the exact queue command into this file while it runs.

## Gotchas
- **The PC loses power under long GPU load** (Windows Kernel-Power 41, BugcheckCode 0; 3× on 2026-11-11, after
  30–65 min at full load). Suspected PSU / 12VHPWR / thermals; Marco has not yet tried a power cap
  (`nvidia-smi -pl 300` in an admin PowerShell). Checkpointing limits the loss to ≤ 5 epochs.
- Not every interruption is a crash: on 2026-11-12 02:29 a Windows Update restart shut WSL down cleanly. Diagnose
  with `journalctl --list-boots` / `journalctl -b -1` and Windows events via
  `powershell.exe -NoProfile -Command "Get-WinEvent -FilterHashtable @{LogName='System'; Id=41,6008,19; ...}"`.
  Pause updates before overnight queues.
- A WSL restart clears `/tmp`.
- WSL intermittently blocks GPU access for **new** processes ("GPU access blocked by the operating system");
  running jobs continue.
- `pkill -f <pattern>` also matches the invoking shell if the pattern appears in the command line; anchor with `^`.
- Float32 outputs differ between frameworks by up to ~3e-3 on nearly flat spectra (ill-conditioned normalization);
  compare in float64.
- `ensemble_3` shares 5 of 10 members' weights with `ensemble_2` (same seeds): not an independent reference.
- Old `ensemble_predictions.npz` member order = `os.listdir` order. Use `jax_repredict/` instead.
- Slicing pulls on the true value of the same target biases edge bins (conditions on noise); slice on another variable.
- Reports on runs with outlier members (mu β ≥ 1e4, mu_logs2 β = 1e5) show huge RMSE; look at per-member RMSE /
  the notebook's outlier section before reading the table.
