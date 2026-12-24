# Runbook: how to run things, and what bites

Recipes and gotchas collected by the sessions (moved here from the old `docs/HANDOFF.md`, 2026-12-04). Slice-specific notes stay in
`docs/handoff/<NNN>.md` and the slice logs. Add a gotcha here when it can bite another slice too.

## Running training queues
**From a detached worktree** (CLAUDE.md, "Parallel slices and worktrees"), so code edits in the slice worktree cannot reach a running queue:
```bash
git worktree add --detach ../Exoplanets_Marco_run<NNN> <commit>
cd ../Exoplanets_Marco_run<NNN> && ln -s ../Exoplanets_Marco/data data
R=runs/<run>; rm -r $R/out 2>/dev/null; ln -s ../../../Exoplanets_Marco/$R/out $R/out    # outputs land in the main checkout
mkdir -p /tmp/s<NNN> && cp $R/queue.sh /tmp/s<NNN>/queue.sh                              # never run the tracked script
nohup bash /tmp/s<NNN>/queue.sh <stage> >> $R/out/queue.log 2>&1 &
```
Training reads only config, code and `data/` (split indices and caches in `data/cleaned_up_version/`). Complete runs are skipped, interrupted ones
resume from their checkpoint, so after a crash: recreate the `/tmp` copy and restart the same command.
When the queue is done: unlink the two symlinks by hand, then `git worktree remove ../Exoplanets_Marco_run<NNN>` (no `--force` needed then).

- **`PYTHONUNBUFFERED=1` in every launch line** (2026-12-14): under `nohup … >> log`, Python buffers its prints and the log stays empty
  for a long time. Fix on running jobs: SIGTERM (the trainer checkpoints the current step), relaunch with `--resume`.
- **Never edit a queue script while bash runs it**: bash reads it while running and executes garbled lines. Run queues from a copy.
- A WSL restart clears `/tmp` (the queue copies are gone).
- **Stopping a queue whose jobs run under `timeout`** (2026-12-22, slice 018): `timeout` puts its child in a process group of its own, so killing the
  queue's group (`kill -TERM -- -<queue pid>`, queue started with `setsid`) stops only the bash loop; the jobs keep running. Kill the bash first
  (else it starts the retry round), then each job's group: `for g in $(pgrep -f "^timeout .*run.py --set"); do kill -TERM -- -$g; done`. Check with
  `pgrep -af` and `nvidia-smi`. The jobs that were running lose their unfinished work (per-planet retrievals: up to one planet per slot).
- **Stoppable parallel batches** (slice 011, `runs/2026_12_09_atmo_deepsets/run_batch.sh` + `stop_batch.sh`): a stop *flag file* instead of
  killing PIDs (a supervisor per run sends SIGTERM; the trainer finishes the step, checkpoints, exits 3); the resume reuses the first
  code snapshot instead of re-copying `source_jax`; per-run stall watchdog and crash retries. Copy it for other parallel batches.
- Several queues for one GPU: chain them with a waiter (`while kill -0 <pid>; do sleep 30; done; bash queue.sh ...`), not by starting a second `queue.sh`:
  its `pgrep` check runs only once at the start and can slip into the gap between two jobs of the first queue.
- `queue.sh` waits on `pgrep -f "source_jax.run --config <cfg>"`, which also matches a shell whose command line contains that text.
- **Watchers and wait loops:** never `pgrep -f` for a pattern in the watcher's own command line (matches itself, waits forever). Wait on a file
  (`until [ -f ... ]`, `grep -q "^saved to" train.log`) or a PID (`while kill -0 <pid>`). **Every wait loop needs a timeout and a failure check**
  (a crash marker, `Traceback` in the log, or the PID gone without the output): on 2026-12-03 a loop waited a day for a run that had crashed at step 0.
- `pkill -f <pattern>` also matches the invoking shell if the pattern is in its command line; anchor with `^`, or better kill by PID
  (`ps -eo pid,args | grep [t]rain0a`). 2026-12-08: `pkill -f run009.sh` killed the runner *and* the calling shell, leaving the training orphaned.
- **`pkill -f <pattern>` kills its own shell** if the pattern appears in that shell's command line (2026-12-15: the command stopped halfway,
  exit 144). Find the pids first (`ps -eo pid,args | grep "[p]attern"`) and `kill <pid>`.
- **A watchdog on `train.log` needs unbuffered output** (`PYTHONUNBUFFERED=1` or `python -u`): redirected to a file, Python's `print` is
  block-buffered and the log changes only at exit, so the watchdog kills a healthy run (`source_jax.run` flushes; `binning.train0a` does not).
- **zsh does not word-split** `$overrides` (a CPU smoke test silently trained full N with all overrides in one argument). `queue.sh` runs in bash; test
  override strings with `bash -c`.
- `rm` inside `bash -c '...'` is blocked by a Claude Code safety check: write over the target or use paths without variables.
- `train.log` starts with CUDA out-of-memory allocator lines: harmless.
- **Full-covariance Gaussian heads beyond 2-d** (slice 011, 6-d): the free Cholesky factor can degenerate (diag at `min_diag`, off-diagonals
  ~1e3 → NLL = inf on every spectrum). Use `SetConfig.head = "bounded"`. Before 2026-12-09 a non-finite gradient norm also turned into NaN
  weights through the per-member clipping (inf × 0); `train0a.clip_members` now skips that member's update.
- **Token inputs with long tails** (e.g. inverse-variance weights over planets of very different SNR) make training explode: measure the
  quantiles up to the maximum over ~1e5 spectra before using a feature, and bound it.
- **Check every new input block's scale** (mean ≈ 0, sd ≈ 1) on real spectra before training; reusing another feature's constants is a trap
  (slice 012: ln σ with the depth constants, mean −3.3 → 2 of 5 members dead).
- **Member rescue cannot revive a member that is already dead at the first evaluation**: it rolls back to the last healthy evaluation, and the
  first one counts as healthy if the member is within `rescue_margin` of the median. Check `nll_members` / `grad_norm_median` (≈ 0 = dead)
  in `history.jsonl` after the first evaluation.
- **The login shell is zsh:** `$OPTS` holding several `--set a=1 --set b=2` is *not* word-split (one argument → argparse error). Write such
  launch lines inside `bash <<'EOF' ... EOF` (slice 012: probes failed this way).
- **Attention encoders and GPU memory:** memory grows with the longest layout (≈ 288 bins) × 5 members × micro-batch; Set Transformer d 256 /
  4 layers needs micro-batch 64 (64 × 8), d 192 / 4 layers fails at 128 even alone (slice 012). Probe alone, 600 steps, before a night run.

## Nine-gas network: training runs and their standard plots (slice 019)
- **After every finished run, make the standard plots** (Marco, 2026-12-24: keep them and do them for future runs), from the repo root of the slice worktree:
  `bash runs/2026_12_23_nine_gas_training/report.sh <run>` → `notebooks/slice_019_preliminary_<run>.html` (not committed). CPU, ≈ 2 min, low priority, can run next to a training.
  First figure = "does it give usable answers?" (same answer as the retrieval; right when it claims to know). Finished runs only.
- **Ensemble of single networks:** `JAX_PLATFORMS=cpu PYTHONPATH=. $JPY -m source_jax.platon_sim.ensemble $O/<ensemble> $O/<run> $O/<run> ...` (`O=runs/2026_12_23_nine_gas_training/out`; refuses runs that differ in more than the seed),
  then the same `report.sh <ensemble>` (≈ 4 min for two networks). Every single network needs its own report first: `compare.py` puts them next to the ensemble (notebook section 9).
- **Final evaluation (once, only with Marco's OK):** `PYTHONPATH=. $JPY runs/2026_12_23_nine_gas_training/final_eval.py rehearse|freeze|run $O/<ensemble>` (`run` needs `--unseal`). CPU. Commit first, rehearse the final ensemble
  (needs its report), freeze, copy the printed line into the slice log, then run. After the freeze any change in `source_jax/` or the script blocks it.
- `report.sh` reads development data only: validation planets (also as twins of the sets A–C) and D_ariel, D_nirspec_prism, D_soss_g395h_lrs. **Never point it at the sealed sets** (A–C of the test planets, D_random_snapped).
- **Training needs `XLA_FLAGS=--xla_gpu_deterministic_ops=true`**: with it, a repeated and a resumed run are bit for bit equal on the GPU (`probe.py`). `config.json` does not record the flag.
- Queue used on 2026-12-23: `runs/2026_12_23_nine_gas_training/out/queue.sh` (untracked; resume, 20 GB guard, latest start time), run from the detached worktree. Live page: `python3 runs/2026_12_23_nine_gas_training/dashboard.py`
  → http://localhost:8019 (the four runs of that night are listed in `JOBS`).
- Reading the loss: nats per unit prior cube, the flat prior scores 0, but **a Gaussian that knows nothing scores +1.76**, because it cannot be flat.
- The horizontal line in predicted against true = spectra without information (mean = middle of the prior). The retrievals show it too.

## GPU, WSL, power
- **The PC loses power under GPU load** (Windows Kernel-Power 41, BugcheckCode 0): 3× on 2026-11-11 after 30–65 min at full load; 2026-11-25 after ~8 min
  at the 409 W limit; then 9.7 h without a crash. Suspected PSU / 12VHPWR / thermals. No lower cap tried (`nvidia-smi -pl 300`; Marco declined on 2026-11-26).
  Checkpoints limit the loss to ≤ 5 epochs (`checkpoint_every`); written atomically, a truncated `history.jsonl` line is dropped on resume.
- **2026-12-04 18:09: a hang, not a power loss** (picture frozen, forced off by hand; 5 min into a GPU run, CPU also full with a slice 007 job). Kernel-Power 41 with
  Bugcheck 0 / PowerButton 0 looks the same for a hang and a power cut, so the earlier "PSU" reading is a guess: ask Marco whether the screen froze or went black.
  Driver updated to 621.47 the same evening. Since then overnight queues run with a logger (`nvidia-smi` temperature / power / clocks / throttle reasons, load,
  free RAM every 10 s, fsynced, follows the queue PID): script `runs/2026_12_02_repulsion_unlabeled/checks/sysmon.sh` (copy it to `/tmp` before use), output `out/sysmon_<date>.csv`.
- **2026-12-08 ≈ 00:06 (Windows time): a hang at idle**, about 4 h after the last GPU job ended (slice 007 diagnostics, done 20:05); black screen,
  forced off by hand. Kernel-Power 41 has `ConnectedStandbyInProgress = true` (the PC was in a standby / display-off state), Bugcheck 0, no `nvlddmkm`
  or WHEA event. The 2026-11-25 crash has the same flag; the other five (11-11 ×3, 11-23, 12-04) do not. So not every crash is GPU load: at least
  some happen in or on waking from standby. List the flag for all crashes: read `ConnectedStandbyInProgress` / `SleepInProgress` from the event 41 XML
  (`([xml]$e.ToXml()).Event.EventData.Data`). Before leaving runs unattended, consider disabling sleep / standby.
  **Marco (2026-12-08):** when he had turned the screen off for a long run, it did not come back (black, forced off); with the screen on, the picture
  froze. A frozen picture means the machine hung with power on, not a power cut (that would drop the signal). So the crashes are hangs (driver,
  GPU or standby wake), and the PSU reading of 2026-11 is unlikely for those. Cause still open.
- **Who uses the GPU memory** (WSL: `nvidia-smi` lists no processes). Linux side: processes holding `/dev/dxg`
  (`for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q /dev/dxg && echo ${p#/proc/}; done`). Windows side (from WSL, `cd /mnt/c` first):
  `powershell.exe -NoProfile -Command '(Get-Counter "\GPU Process Memory(*)\Dedicated Usage").CounterSamples | sort CookedValue -desc | select -first 12 InstanceName, CookedValue'`
  (instance `pid_<PID>_…`; name it with `Get-CimInstance Win32_Process -Filter "ProcessId=<PID>"`), or Task Manager → Details → column
  "Dedicated GPU memory". 2026-12-09: ≈ 10 GB used by desktop apps alone (Firefox 5 GB, dwm 5, NVIDIA Overlay 3, Chrome, PowerPoint;
  per-process numbers overlap, their sum exceeds nvidia-smi's total). Close browsers / the overlay before big runs.
- **GPU resets** (Windows `nvlddmkm` Event 153; also many Event 13 since 2026-11-23, often without a crash): with driver 621.47 the PC survived one
  (2026-12-04 22:59, at 230 W / 61 °C, far from power and thermal limits), but the CUDA process spun forever on one core (47 h). Slice 008's `queue.sh`
  has a stall watchdog (`train.log` unchanged `STALL_MIN` = 10 min → kill and resume, at most `MAX_STALLS` = 3); copy it into other queues.
  List driver errors: `Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'}`.
- Not every interruption is a crash (2026-11-12: a Windows Update restart). Diagnose with `journalctl --list-boots` / `journalctl -b -1` and
  `powershell.exe -NoProfile -Command "Get-WinEvent -FilterHashtable @{LogName='System'; Id=41,6008,19; StartTime=(Get-Date).AddDays(-1)}"`.
  The WSL clock can be off by tens of minutes after a crash. Pause Windows updates before overnight queues.
- WSL sometimes blocks GPU access for **new** processes ("GPU access blocked by the operating system"); running jobs continue; `queue.sh` retries.
- **Several JAX processes started at the same moment can fail** with "Unable to initialize backend 'cuda': no supported devices found for platform CUDA"
  (2026-12-22, slice 018: one of five started together with `&`; the other four ran). Start them a few seconds apart (`sleep 5` between the `&` lines) and grep
  the logs for `Traceback` right after the start; a restart of the failed one alone works. Move its log out of any glob a queue checks (e.g. `seedS_*.log`).
  A process can also die later with `CUDA_ERROR_UNKNOWN` inside a jitted call (2026-12-22, one of three `platon_sim.generate` runs, 30 s in): rerun it alone;
  `generate` resumes from its finished shards.
- The GPU is shared with processes outside WSL (2026-12-03: 8.7 GB / ≈ 15 %); check `nvidia-smi` before estimating run times.
- **GPU memory near the limit freezes the PC** (2026-12-23, slice 018): five retrieval processes on 0.2-29 µm models (up to 100k wavelengths) asked for 4-8 GB
  each, logged `CUDA_ERROR_OUT_OF_MEMORY` for 40 min and then the screen went black (forced off). With two processes, 11.8 → 19.6 GB in 30 min and the
  desktop almost unusable. Windows draws the screen on the same GPU: keep the total well below 24.5 GB (≤ 20 GB). **JAX keeps freed memory** (BFC
  allocator) even with `XLA_PYTHON_CLIENT_PREALLOCATE=false`; `XLA_PYTHON_CLIENT_ALLOCATOR=platform` returns it after each op (one retrieval process:
  ≈ 3.5 GB; a 100k-wavelength model was ready in 15 s, with five processes it took up to 8 min). For long unattended jobs add a guard that stops the queue above a total (a loop over
  `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`, every 30 s, with an end condition).

## Tests
- **JAX tests on CPU**: `JAX_PLATFORMS=cpu $JPY -m pytest tests_jax -o testpaths=tests_jax`. On the GPU `test_checkpoint_resume_equals_uninterrupted` and
  `test_eval_every_same_training_fewer_evaluations` compare weights bitwise and fail at random by 1 ulp (GPU reductions are not deterministic).
- Float32 outputs differ between frameworks by up to ~3e-3 on nearly flat spectra (ill-conditioned normalization): compare in float64.
- JAX tests in parallel (one process per file, 8 at a time: ≈ 90 s instead of several minutes; bitwise tests are not affected by the number of threads):
  `ls tests_jax/test_*.py | JAX_PLATFORMS=cpu PYTHONPATH=. OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3 xargs -P 8 -I{} sh -c '$JPY -m pytest -q -p no:cacheprovider -o testpaths=tests_jax {} > /tmp/$(basename {}).txt 2>&1 && echo "ok {}" || echo "FAILED {}"'` (`export JPY=...` first)

## Analysis pitfalls
- **Off the data, never compare a bin average of the error with a bin average of σ** (σ is very uneven there): use per-spectrum pulls,
  w = median |pull| / 0.6745. For curves compare RMSE with RMS σ, not with the median σ.
- The RMSE of T is dominated by the ~2 % of spectra with T > 3000 K (≈ 50 K overall vs ≈ 2 K below 2000 K). Region-wise comparisons need median-based
  measures or the same spectra with a full-data model.
- **Comparing runs across N_train or schedules: check where the members were selected** (`meta.json` best epochs, val NLL history); with a stretched
  schedule small-N members are picked at the lr peak and look more diverse for that reason.
- With `train.eval_every > 1`, `history.jsonl` has one record per *evaluated* epoch (use the `epoch` field, not the line number).
- **Loss spikes without dropout:** single members can spike for one epoch, mostly early, and recover; not reproducible between runs of one seed.
  Look at the history before trusting a run with a late spike.
- **float32 underflow of physical constants (slice 011):** a CIA coefficient in SI units (~1e-56 m⁵) or a cross section times a small
  abundance is below float32's smallest normal (1.2e-38) and silently becomes 0 on the device. Fold the constants in on the host in float64
  (e.g. store σ / m_u, k_CIA P / (k_B m_u)) and compare float32 with float64 in a test.
- **Stage 0a inference: CPU, not GPU.** On the GPU JAX multiplies float32 in TF32 by default; `eval0a` ran on the CPU, so GPU predictions do not
  reproduce the stored evaluations (slice 010: per-spectrum KL on A off by up to 0.01, far more beyond the training range). `train0a` does not set
  `jax_default_matmul_precision` (`source_jax.run` sets "highest"): the Stage 0a models were trained in TF32.
- Slicing pulls on the true value of the same target biases edge bins (conditions on noise); slice on another variable.
- Reports on runs with outlier members (μ β ≥ 1e4, mu_logs2 β = 1e5) show huge RMSE; look at per-member RMSE first.
- Old PyTorch ensembles: `ensemble_3` shares 5 of 10 members with `ensemble_2` (not independent); old `ensemble_predictions.npz` member order =
  `os.listdir` order, use `jax_repredict/` instead.
- Naming: notes and code use syst = aleatoric (members' σ), stat = spread (Bahl). The stale paper draft says aleatoric / epistemic.
- **Rebinning WASP-39b:** record bin order, edges and operator with any rebinned array. TauREx binners work in wavenumber (descending wavelength); the
  2025 TauREx files are in that order. A range check must use the same contributing cells as the average. Notes and slides use the correct order only.

## Notebooks (marimo)
- `marimo check --fix` rewrites cell signatures (arguments sorted): edit cell bodies only and let it fix the signatures.
- Altair: a layered chart can only be faceted if all layers share the data: build layers with `alt.Chart()` and pass `data=` to `alt.layer(...)`.
- Reusing a notebook's data in a script: `spec_from_file_location(...)`, `exec_module`, then `_, defs = mod.app.run()` gives every non-underscore name.
- The HTML export puts all paragraphs of one `mo.md` inside `mo.vstack` into one paragraph; split into several `mo.md` if that matters.
- vl_convert: `register_font_directory('/mnt/c/Windows/Fonts')` for Calibri.
- Static HTML export (skill `marimo-to-html`, `--no-code`; run with `PATH=~/miniconda3/envs/exoplanets-jax/bin:$PATH JAX_PLATFORMS=cpu`):
  `mo.ui.table` is dropped (render tables as plain HTML); charts inside `mo.hstack` are shrunk (use `alt.hconcat`); a cell output over ~10 MB is replaced
  by an error (thin the chart data, split the output over several cells). Check the result with a headless-browser screenshot.
  The script does **not** FAIL on such a cell (slice 011: two example blocks silently missing): compare its SVG count with the number of charts.
  Charts inside `mo.vstack` are stored HTML-escaped (≈ 2–3× the JSON); round the chart data (`pl.col(...).round(n)`).
  Legends of a strokeDash-only encoding (solid vs dashed, no colour) render without line symbols in the static SVG: set `legend=None` and say
  "solid = …, dashed = …" in the chart title. Screenshot without installing anything: `~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell
  --headless --no-sandbox --hide-scrollbars --window-size=1500,16000 --screenshot=out.png file:///path.html`, then crop with PIL.
- Altair 6: in a layered chart give every layer the same explicit `scale=`, else the domain is ignored; concatenated charts share colour / shape /
  strokeDash scales unless `resolve_scale(...="independent")` is set at every concat level; `clip=True` on marks keeps points inside the domain;
  avoid field names with spaces in `alt.datum` conditions.
- 2-d Gaussian posterior plots: the 1σ / 2σ ellipses hold only 39 % / 86 %; draw the 68 % / 95 % regions (radius √(−2 ln(1−p)) in σ units).

## Notes and slides
**Marco's wishes.** Notes (`docs/notes/repulsive_ensembles.tex`, the running document): introduction first, then what we did and found; no story arc;
intuitive explanations; captions say how to read a figure; the pulls / coverage / ENCE box stays, with illustrations. Unimportant findings get little space.
Slides (`docs/slides/repulsive_ensembles/`): Marco's notes to pick from, not a talk; informal, educational, like from a physicist; every slide stands alone.
Neither refers to the stale paper draft.

- **Figure scripts** run from the repo root on CPU: `JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python <script>`.
- **Notes build** (from `docs/notes`): `latexmk -pdf -auxdir=/tmp/<name>_aux <name>.tex` (plain `latexmk` leaves aux files that are not gitignored).
  Figures: `docs/notes/make_note_figures.py` → `docs/notes/figures/` (+ `numbers.json`); some panels read `runs/*/out/checks/*.json`.
- **Slides build order:** `toy_models.py` (CPU, 10 min, writes the gitignored `assets/toy.npz`), `make_intro_figures.py` (needs pdflatex), `make_figures.py`
  (needs `dropout_pulls.npz`, `dropout_demo.npz` from `runs/2026_11_24_nodropout/checks/dropout_{modes,demo}.py`), `docs/notes/make_note_figures.py`,
  `make_holdout_figures.py` (runs the slice 006 notebook), then:
  ```bash
  export PPTX_SKILL_DIR=$(ls -d ~/.claude/skills/synced/*/pptx) NODE_PATH=~/.cache/pptx_build/node_modules
  DECK_OUT=/tmp/deck.pptx node docs/slides/repulsive_ensembles/build_deck.js      # without DECK_OUT: overwrites the deck
  python3 $PPTX_SKILL_DIR/scripts/office/validate.py /tmp/deck.pptx                # system python3 (has defusedxml)
  ```
- **`build_deck.js` writes the whole deck.** If Marco edited the pptx by hand, a rebuild loses it: ask first, and port his edits into `build_deck.js`.
  Markup: `[o:..]`, `[b:..]` … = curve colour, `[i:..]` italic key statement, `[y:..]` yellow = the question of the talk, modifier `Y` = yellow highlight, `note()` = grey box.
- **Rendering** (no LibreOffice here): copy to the Windows temp folder; in PowerShell attach with `GetActiveObject` (or `New-Object -ComObject
  PowerPoint.Application`), `Presentations.Open(file,-1,0,0)`, `SaveAs(pdf,32)`, close only that copy, release the COM objects, **never `Quit()`**; then
  `pdftoppm`. **Do not rebuild the deck while it is open in PowerPoint** (a saved open window overwrites the file).
- `docs/slides/slice_002_jax_runs.pptx` and its sources are an older deck (2026-11-24).

## PLATON (simulator, slice 017)
- **Make a data set** (one process of its own, GPU): `XLA_PYTHON_CLIENT_PREALLOCATE=false $JPY -m source_jax.platon_sim.generate --config runs/<run>/config.toml`
  (example: `runs/2026_12_16_platon_pilot/`). Finished shards are skipped on a restart. Read with `generate.load`, bin with `store.rebin`, split by `planet`.
- **Physics settings** (pressures, layers, He / H2, gases and their ranges) are fields of `Config` in `platon_sim/generate.py`: set them in the `config.toml`; all
  are saved in `meta.json`. `[log_x]` replaces the whole gas table, and its order is the order of the theta columns (example: `runs/2026_12_21_platon_9gas/`).
- **Add a gas:** one line in `[log_x]`, if it has a file in `platon/data/Absorption` *and* a row in `platon/data/species_info`. H2CO, HCl, MgH, SH, SiH have only
  the file: add the row (mass, polarizability). Other gases need cross sections on PLATON's grid (40 T x 13 P x 100,213 wavelengths).
- **Never import `platon` in a trainer:** it changes JAX for the whole process (x64 off, matmul precision, XLA flags).
- **Opacities** (14.7 GB) are in `~/Programs/platon/platon/data`. Without them the first calculator starts an 11 GB download that cannot resume; a dropped
  connection ends as "corrupt (wrong md5sum)". Use `runs/2026_12_16_platon_tests/run.sh` (resumes; also runs PLATON's tests).
- Many spectra: `platon_sim/forward.py` with `mode="map"`; `vmap` runs out of memory at 16 spectra. It uses private PLATON functions: after an
  update of PLATON run `tests_jax/test_platon_sim.py`.
- **Retrievals:** not with PLATON's `run_dynesty` (default pressure grid, R_p at 1 bar, no He / H2 = 0.17), but dynesty on `platon_sim/forward.py`:
  `runs/2026_12_21_nine_gas_retrieval_timing/run.py` (slice 018). Several processes side by side cost no speed (2.5 GB of GPU memory each) **for one fixed layout** (C sets, 0.5-14 µm). Random 0.2-29 µm layouts (set A_random_snapped) build a new full-resolution model per planet: run **one** process with `XLA_PYTHON_CLIENT_ALLOCATOR=platform` (see GPU, WSL, power).
- ABC conventions: R_p at 10 bar (`ref_pressure=1e6`; PLATON's default is 1 bar), He / H2 = 0.17, H2 and He passed as gases. T ≤ 4000 K.
- `data/abc`: the columns `planet_mass_kg` and `planet_radius_m` are in Jupiter units; `depth` is noise-free.

## Environments
- The `3.10` conda env has Spectres but not the Carlito font: run `docs/plans/make_binning_figures.py` with `exoplanets-jax` for figures and with `3.10`
  plus `--numbers-only` for the Spectres cross-check.
