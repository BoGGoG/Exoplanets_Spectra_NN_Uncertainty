# Handoff: slice 005 (ensembles and repulsion without dropout), β scan running

_Written 2026-11-24, ~19:50 (end of session 6). Overwrite at the end of each session._

## RUNNING (started 19:15, expected end ~21:50)
Slice 005 steps 3 and 4: loglik β = 1e2 (done 19:45), 1e3 (running), 1e4, 1e5, then β = 0 + global head; all seed 0, no dropout.
Queue log: `runs/2026_11_24_nodropout/out/queue.log`. A watcher existed only in the old Claude session; check by hand:
```bash
O=runs/2026_11_24_nodropout/out; tail -3 $O/queue.log; pgrep -af "^bash runs/2026_11_24"
```
After an interruption, repeat this from the repo root (complete runs are skipped, interrupted ones resume from a checkpoint):
```bash
setsid nohup bash runs/2026_11_24_nodropout/queue.sh \
  "beta100_loglik_seed0 train.seed=0 train.beta=100 train.repulsion_space=loglik" \
  "beta1000_loglik_seed0 train.seed=0 train.beta=1000 train.repulsion_space=loglik" \
  "beta1e4_loglik_seed0 train.seed=0 train.beta=1e4 train.repulsion_space=loglik" \
  "beta1e5_loglik_seed0 train.seed=0 train.beta=1e5 train.repulsion_space=loglik" \
  "beta0_gsig_seed0 train.seed=0 train.global_sigma=true" >> $O/queue.log 2>&1 < /dev/null & disown
```

## Read first
1. `CLAUDE.md`: rules (no commits without approval, JAX for new code, one marimo notebook per slice), env, commands.
2. `docs/slices/005-no-dropout-repulsion.md`: plan, criteria fixed before the results, Log. Slice 002 for the background.
3. `docs/RESULTS.md`, the three 2026-11-24 entries (correction, dropout checks, step 1).
4. `docs/notes/repulsive_ensembles.tex` (PDF next to it): everything explained for a master student.
5. `notebooks/slice_005_no_dropout_repulsion.py`: discovers runs; scan and head sections fill once the runs finish.

## What we know (2026-11-24; simulated, noise-free spectra; test set unless noted)
- **Dropout made σ too wide.** Trained slice 002 members have pull width 0.30–0.52 with dropout off, 0.99–1.00 with dropout on
  (validation). BatchNorm is not the cause. The correction entry in RESULTS withdraws the older "averaging σ²" reading for the dropout runs.
- **The slice 002 repulsion mostly acted on dropout noise** (member spread 7–9×, h 40× / 160× larger in training mode): its β values do
  not carry over.
- **Without dropout (β = 0, 3 seeds):** member val NLL −27.19 / −27.22 / −27.20 (dropout −17.75), member pulls 0.97–1.04, RMSE −15 % (T) to −61 % (CO).
  Ensemble (a) still too wide (pull 0.57–0.78), now because the members' errors are only partly correlated; formula and
  check: `runs/2026_11_24_nodropout/checks/correlated_average.py` (agrees within ~2 %). One factor per target (a+d): coverage 0.67–0.74, ENCE 0.06–0.15.
- Interim, not evaluated further: loglik β = 1e2 has val NLL −27.21, inside the β = 0 range.

## Next steps
1. When the queue ends: `JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_11_24_nodropout/checks/evaluate.py $O/<run> ...`; a β > 0 helps only if its
   member val NLL gain exceeds the spread of the 3 β = 0 seeds (0.04), in 3 seeds. Then seeds 1, 2 for a promising β and refinement.
   Head: is it still needed, still 1.1–1.5× too wide?
2. Add the scan and head to RESULTS, the notebook findings, the slides (deck says "running"; the summary slide too), the notes (Section 5).
3. Step 5: N_train scan 1k, 3k, 10k, 30k. First settle constant epochs vs constant gradient steps (Marco's decision).
4. Later: noisy spectra and labels, WASP-39b, repulsion off the training data, robust bandwidth, M scan. The paper results use dropout: discuss.

## Files of this session
- `docs/slides/repulsive_ensembles/`: deck (15 slides), `make_figures.py` then `build_deck.js` (needs `PPTX_SKILL_DIR`, `NODE_PATH`, see file header).
  `docs/slides/slice_002_jax_runs.pptx` and its sources are an older deck of the same day.
- `runs/2026_11_24_nodropout/checks/`: `dropout_modes`, `kernel_spread` (write `out/checks/*.json`, needed by notebook, slides), `evaluate`, `correlated_average`.
- `notebooks/slice_002_jax_runs.html` is an old export, stale and **not committed** (4 MB).

## Gotchas
- Naming: our notes and code use syst = aleatoric (members' σ), stat = spread (Bahl). The paper draft calls the epistemic part "systematic".
- **Loss spikes without dropout:** single members can spike for one early epoch (β = 0 seed 0, epoch 7: train NLL +29; loglik 1e3, epoch 8:
  +3.4e4) and recover. Look at the history before trusting a run with a spike late in training.
- `train.log` starts with CUDA out-of-memory allocator lines: harmless, also in the slice 002 runs.
- **Do not rebuild the deck while it is open in PowerPoint** (check first; a saved open window overwrites the file). Rendering through COM: attach with
  `GetActiveObject`, open a copy windowless, close only that copy, **never `Quit()`**.
- `queue.sh` waits on `pgrep -f "source_jax.run --config <cfg>"`, which also matches a shell whose command line contains that text.
- **The PC loses power under long GPU load** (Windows Kernel-Power 41, BugcheckCode 0; 3× on 2026-11-11, after
  30–65 min at full load). Suspected PSU / 12VHPWR / thermals; on 2026-11-24 the GPU limit was 409 W (default 450 W), no crash in 2.5 h at ~210 W; no lower cap tried yet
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
