# Handoff: slice 005 (ensembles and repulsion without dropout), β scan and head done

_Written 2026-11-24; updated 2026-11-25 after the runs finished. Overwrite at the end of each session._

## Runs: β = 3e4, μ space and lr schedule RUNNING (chained 2026-11-25)
Head seeds 1, 2 finished 11:34, evaluated (RESULTS 2026-11-25). Deck and notes have the 3-seed head numbers in their sources.
`O=runs/2026_11_24_nodropout/out` below.
Chained behind it (waits for the queue to end): `beta3e4_loglik_seed0` (log in `out/queue.log`); if it did not start:
`setsid nohup bash runs/2026_11_24_nodropout/queue.sh "beta3e4_loglik_seed0 train.seed=0 train.beta=3e4 train.repulsion_space=loglik" >> $O/queue.log 2>&1 < /dev/null & disown`.
Chained behind that: `beta1000_mu_seed0` (`train.beta=1000`) and `beta1e4_mu_seed0` (`train.beta=1e4`), both `train.seed=0 train.repulsion_space=mu`.
Chained behind those: the learning rate schedule tests, own directory `runs/2026_11_25_lr_schedule` (own `queue.sh`, log `out/queue.log`, about 4 h):
```bash
S=runs/2026_11_25_lr_schedule; mkdir -p $S/out
setsid nohup bash $S/queue.sh "lr3e-4_seed0 train.seed=0 train.lr=3e-4" "warmup10_seed0 train.seed=0 train.warmup_epochs=10 train.epochs=130" \
  "cyc5_seed0 train.seed=0 train.epochs=198" "cyc5_seed1 train.seed=1 train.epochs=198" "cyc5_seed2 train.seed=2 train.epochs=198" \
  "onecos198_seed0 train.seed=0 train.epochs=198 train.cycle_epochs=195" >> $S/out/queue.log 2>&1 < /dev/null & disown
```
Judge all of these by the criteria added to slice 005 on 2026-11-25. The notebook picks it up by itself; `make_figures.py` (`SCAN5`) has a fixed list: add it.
When done: RESULTS entry; re-run notebook, `make_figures.py` (`SCAN5` is a fixed list: add 3e4 and μ), `build_deck.js`. The deck (20 slides, with the pull
histograms, built 2026-11-25) says that 3e4, μ space and the schedule tests are running: rebuild after the runs. Check that PowerPoint is closed (`DECK_OUT=<file>` builds
elsewhere). `make_figures.py` needs `out/checks/dropout_pulls.npz` (made by `checks/dropout_modes.py`, CPU, 2 min).
Open finding: mean pull 0.08–0.32 without dropout (RESULTS 2026-11-25), cause unknown.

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
- **β scan (loglik, seed 0):** val NLL −27.21 / −27.18 / −27.19 / −25.96 for 1e2 / 1e3 / 1e4 / 1e5 (β = 0: −27.19 to −27.22): no β helps, 1e5 breaks members.
- **Head (β = 0, 3 seeds):** (c+d) ENCE 0.05–0.13 vs (a+d) 0.07–0.14, lower test NLL in 18/18 pairs; (c) alone still 1.1–1.4× too wide, head only 3–17 % too narrow.

## Next steps
1. The head is answered (3 seeds). The β scan is stopped (Marco, 2026-11-25) except one run at 3e4, two in μ space (1e3, 1e4), and the learning rate schedule tests.
2. Notebook, slide sources and notes have scan and head (3 seeds).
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
