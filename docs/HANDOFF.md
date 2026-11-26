# Handoff: slice 005 finished and committed; Marco's review of Claude's choices still open

_Written 2026-11-26, evening. Overwrite at the end of each session._

## 1. Where we stand
Nothing is running. **Everything from slice 005 is committed** (Marco's OK of 2026-11-26 evening) in three commits on `v2-refactor-repulsive` (not pushed, no upstream):
*Add a split by planet to the JAX data loader*, *Add train.eval_every*, *Slice 005 step 5 …* (see `git log`). All 42 JAX tests pass **on CPU** (`JAX_PLATFORMS=cpu`); on the GPU two bitwise tests fail at random (see Gotchas).
Not committed on purpose: `notebooks/slice_002_jax_runs.html` (stale 4 MB export; delete or keep locally). Run outputs (`runs/*/out/`) are gitignored.

Slice 005: all plan steps done, notebook / notes / slides / RESULTS / STATE written. Its status stays "in progress" until Marco has looked at the choices in section 2
(he asked for the commit, not for a verdict on them); then set it to "done" and fill in "Outcome" in the slice file.

History: overnight 2026-11-25/26 the PC lost power once (Kernel-Power 41, 8 min into the grouped run at 409 W); resumed 00:11, then 39 runs until 09:53 without a crash.
Afternoon: notebook, notes, slides for the results. Evening (Marco's requests): explanations of coverage and ENCE in the notebook, and three figures for the extra σ network.

## 2. Still to review by Marco
**Choices Claude made without him** (written into `docs/slices/005-no-dropout-repulsion.md`, Criteria, entries 2026-11-26 00:40, 01:55, 04:40, before the runs they judge):
1. The N_train scan uses the **grouped split** (no test planet in training at any N).
2. Two ways of training: **constant gradient steps** (260k, schedule stretched; the planned main arm) and **constant epochs** (123, the inherited schedule). The second arm was added
   at 01:55 **after seeing the first run** (members selected at the lr peak), with the rule "a statement counts only if it holds in both arms". Honest, but not blind to that run.
3. Repulsion at N = 1k only, loglik β = 1e2, 3e2, 1e3 (β/N_train = 0.1, 0.3, 1). β = 1e2 passed rule R narrowly, so the follow-up fixed in R was run (it fails), adding ~1.5 h.
4. New option `train.eval_every` (default 1 = unchanged behavior).

**Where to read** (~30 min):
1. `docs/RESULTS.md`: the seven entries of 2026-11-26 (grouped seeds 0–2 + conclusion, scan constant steps, scan constant epochs, β = 1e2 follow-up, extra σ network re-analysis).
2. `docs/slices/005-no-dropout-repulsion.md`: criteria entries of 2026-11-26 and the log.
3. Notes `docs/notes/repulsive_ensembles.pdf` (30 pages): Section 10 "An extra network for the error bar" with the new Figs. 22–24 (pp. 20–21), Section 11 "Fewer training
   spectra" (pp. 22–24), the intro bullets (p. 1), "What we do not know yet".
4. Slides `docs/slides/repulsive_ensembles/repulsive_ensembles.pptx` (64 slides): **45 (workflow schematic), 46 (one spectrum)**, 44 (last bullet), **49 (N_train)**, 50 (summary),
   backups **62 (extra network: parts and easy vs. hard)**, **64 (grouped split)**.
5. Notebook `notebooks/slice_005_no_dropout_repulsion.py`: sections 5, 6 (new short explanations of coverage and ENCE), **8.0, 8a, 8b (extra σ network)**, 10, 11, 11b,
   findings 8–10 (`marimo edit` from the repo root, env `exoplanets-jax`).

**The three figures for the extra σ network** (all from `docs/notes/make_note_figures.py`, no new runs):
- `head_workflow`: schematic of the two workflows (ten networks → combination → factor; and the 11th network trained on the residual of the mean, σ_i not used, "one per target").
  Drawn after the code: `source_jax/train.py`, `global_sigma = true` = slot M of the stacked model, same CNN, loss λ·NLL(y | sg(μ̄), σ²_head) with λ = M, only its σ² output is used;
  one σ²_head per spectrum and target, no covariance between targets.
- `head_idea`: one test spectrum (seed 0, CO, the median spectrum by the plain ensemble's σ, picked by rank): members with σ_i, (a) → (a+d); members without σ_i, head → (c) → (c+d).
  For this typical spectrum both give almost the same bar. (Claude looked at the 90th-percentile spectrum first; the median was chosen as the honest default.)
- `head_budget`: A, variance parts relative to (a) per target; B, actual RMSE / claimed σ in 15 groups from easy to hard. Numbers: RESULTS 2026-11-26 (last entry).
In the notebook 8.0 shows the PNG; 8a / 8b are altair versions (8a with dropdowns for run and target and a slider for the spectrum).

## 3. Commits of this session
Three commits as proposed before, with the evening additions in the third: (1) split by planet (`source_jax/data.py`, `run.py`, `tests_jax/test_data.py`,
`runs/2026_11_25_grouped_split/`); (2) `train.eval_every` (`source_jax/train.py`, `tests_jax/test_train.py`); (3) results and write-up (`runs/2026_11_26_ntrain_scan/`, docs, notebook,
notes incl. figures and PDF, slides incl. pptx). `docs/notes/figures/numbers.json`: only new keys (`ntrain`, `head_idea`, `head_budget`); all old numbers identical.

## 4. Results of this session (simulated, noise-free spectra; criteria fixed before the runs)
- **Planets shared between train and test do not matter at full N_train** (grouped split, 3 seeds). On the same 4,297 test spectra (1,142 planets): RMSE ratio unseen / seen
  0.91–1.08 per target and seed, member pulls unchanged. Rules (A), (B) fail in all seeds.
- **N_train scan** (1k, 3k, 10k, 30k; 3 seeds; grouped split; β = 0):
  - **Members over-confident below ~10k spectra** (member pull width 1.1–1.6 in both arms; full N 0.97–1.06). At 1k the ensemble (a) too, for H2O, CH4, CO, NH3 (pull 1.07–1.33).
  - **σ_stat/σ_syst does not grow at small N** (rule S1 holds only with constant steps, ~3× at N ≤ 3k, because members are selected at the lr peak; with 123 epochs the ratio stays at its
    full-N value). The absolute spread grows, but in proportion to σ_syst.
  - **The 123-epoch schedule is better for N ≤ 3k** (member val NLL −11.5 vs −9.3 at 1k), equal at 10k, worse at 30k. Test RMSE about equal in both.
  - Test RMSE (123 epochs), T: 86–95 / 70–73 / 58–59 / 54–55 / 54 K at 1k / 3k / 10k / 30k / all; CO: 0.20 / 0.095 / 0.041 / 0.023 / 0.015 dex.
- **Repulsion does not help at N = 1k either** (loglik β = 1e2, 3e2, 1e3; β = 1e2 follow-up with 3 seeds fails in both arms). With slice 005 step 3: closed for this setup.

## 5. How to continue (Claude's suggestion, not decided)
1. **Noisy spectra (new slice 006).** Every result so far is on noise-free simulations. Two open questions depend on noise: whether "train without dropout" holds, and what the
   paper's WASP-39b error bars mean (the paper ensembles use dropout and are over-conservative: 1σ coverage 93–99.7 %). Add realistic per-bin noise, train β = 0 with and without
   dropout, check calibration on noisy test spectra; criteria fixed beforehand. ~28 min per ensemble at full N.
2. **Then the paper (slice 004):** depending on 1, retrain the paper ensembles and redo WASP-39b. Whether to replace the dropout results is Marco's decision.
3. **Stop work on repulsion.** Untested variants (fixed bandwidth, comparing off the training data) have weak motivation after these results.
4. Smaller: grouped split as the default; `bin_00` (IDEAS "Data and split"); over-confidence at small N (IDEAS); split the 51-slide main part into two talks; slice 003 (QRNN rerun).

## 6. Notes and slides
**Marco's wishes.** Slides: internal group talk, general introduction to uncertainty estimation (NLL and its origin, repulsive ensembles, the kinds of uncertainty with examples),
informal, like from a physicist and not a business deck, educational, need not be perfect. Notes: introduction first, then what we did and found; no story arc (dropout is only a
subsection-like part), intuitive explanations, captions that say how to read a figure, the pulls / coverage / ENCE box stays and has illustrations below it.
2026-11-26: "if the findings are not too important, don't waste many pages / slides" → the scan got one notes section (1.5 pages), one main slide and one backup slide.

- **Notes** `docs/notes/repulsive_ensembles.tex` (+ PDF, 30 pages, status 26 Nov). Part I introduction (toy problem), part II our networks; Section 11 = fewer training spectra,
  Section 12 = dropout. Build from `docs/notes`: `latexmk -pdf -auxdir=/tmp/repulsive_ensembles_aux repulsive_ensembles.tex`.
  Figures: `docs/notes/make_note_figures.py` -> `docs/notes/figures/` (CPU, ~10 s) plus `intro_*.png` of the slides. `res_ntrain` reads
  `runs/2026_11_26_ntrain_scan/out/checks/scan_summary.json` (from that run's `checks/evaluate.py`) and two `history.jsonl`; `res_ntrain_talk` is the same figure, smaller, for slide 49. `head_workflow`, `head_idea`, `head_budget` (extra σ network) are used by slides 45, 46 and 62; the notebook shows `head_workflow.png`.
- **Slides** `docs/slides/repulsive_ensembles/repulsive_ensembles.pptx` (64 slides: 51 main, 13 backup; Marco's PowerPoint edits of 2026-11-25 16:26 are ported into `build_deck.js`, his file:
  `~/.cache/pptx_build/backup/`). Order: `toy_models.py` (CPU, 10 min, writes the gitignored `assets/toy.npz`), `make_intro_figures.py` (needs pdflatex), `make_figures.py` (needs
  `dropout_pulls.npz` and `dropout_demo.npz` in `runs/2026_11_24_nodropout/out/checks/`, made by `checks/dropout_modes.py`, `checks/dropout_demo.py`), `docs/notes/make_note_figures.py`
  (the deck uses `forces_1d`, `check_*`, `res_ntrain_talk`, `head_workflow`, `head_idea`, `head_budget` and the notes' `numbers.json`), then `build_deck.js` (slide 64 reads `runs/2026_11_25_grouped_split/out/checks/grouped_seed{0,1,2}.json`):
  ```bash
  export PPTX_SKILL_DIR=$(ls -d ~/.claude/skills/synced/*/pptx) NODE_PATH=~/.cache/pptx_build/node_modules
  DECK_OUT=/tmp/deck.pptx node docs/slides/repulsive_ensembles/build_deck.js      # without DECK_OUT: overwrites the deck
  python3 $PPTX_SKILL_DIR/scripts/office/validate.py /tmp/deck.pptx                # system python3 (has defusedxml)
  ```
  Render: copy to the Windows temp folder, in PowerShell `New-Object -ComObject PowerPoint.Application` (or `GetActiveObject` if it runs), `Presentations.Open(file,-1,0,0)`,
  `SaveAs(pdf,32)`, `Close()`, release the COM objects, no `Quit()`; then `pdftoppm`. Last full render 2026-11-26 (all 64 slides converted; 45, 46, 62 looked at after adding them; earlier 44, 47, 48, 61 under the old numbering).
- Run all figure scripts from the repo root with `JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python`, so that they do not disturb GPU runs.
- Text markup in `build_deck.js`: `[o:..]`, `[b:..]` … = color of the curve, `[i:..]` italic key statement, `[y:..]` yellow = the question of the talk, `note()` = grey box on a figure.
- **`build_deck.js` writes the whole deck.** If Marco edits the pptx by hand, a rebuild loses it: ask first. (Checked before the 2026-11-26 rebuild: pptx unchanged since its build, PowerPoint closed.)

**Open points in them**
- Slide 8 was changed by a parallel session (`dd49731`): "aleatoric" always means for this input x.
- Slide 11 says that our paper draft calls the epistemic part "systematic"; it mainly says aleatoric / epistemic (notes are right). Not fixed.
- RMSE change without dropout: notes figure CO −62 %, CH₄ −29 % (mean over seeds of the ratio); slides and the notes' older text −61 %, −28 %. Make them equal.
- `intro_info` (slide 10, notes Fig. 16) bins by the *true* value of the same target, which biases the edge bins (see gotchas). The slide (`intro_info2`) says it in the small print,
  the caption of the notes does not.
- The toy statements (repulsion at the data points / everywhere, β = 30) are one seed. "Compared at the training points, so little to repel" is a reading, marked as such.
- Reading list (slide 51): Nix & Weigend, Kendall & Gal, Seitzer et al. are cited from memory, not in `references/`.
- 51 main slides are too many for one hour; parts 1–3 and 4–5 would make two sessions (suggestion, Marco has not answered).
- Slide 49 / notes Fig. `res_ntrain` panel A is one seed (N = 1k, seed 0); the other panels are 3 seeds.

## 7. Read first (new session)
1. `CLAUDE.md`: rules (no commits without approval, JAX for new code, one marimo notebook per slice), env, commands.
2. This file, then `docs/slices/005-no-dropout-repulsion.md` (plan, criteria fixed before the results, log). Slice 002 for the background.
3. `docs/RESULTS.md`, entries 2026-11-24 to 2026-11-26. The notes are the readable version.
4. `notebooks/slice_005_no_dropout_repulsion.py`: sections 1–8 discover runs in `2026_11_24_nodropout/out`; 9 reads `2026_11_25_lr_schedule/out`; 10 and 11 read the json files of
   `runs/2026_11_25_grouped_split/out/checks/` and `runs/2026_11_26_ntrain_scan/out/checks/` (re-run their `checks/evaluate.py` after new runs).

## 8. What we know (simulated, noise-free spectra; test set unless noted)
- **Dropout made σ too wide.** Trained slice 002 members have pull width 0.30–0.52 with dropout off, 0.99–1.00 with dropout on (validation). BatchNorm is not the cause.
- **The slice 002 repulsion mostly acted on dropout noise** (member spread 7–9×, h 40× / 160× larger in training mode): its β values do not carry over.
- **Without dropout (β = 0, 3 seeds):** member val NLL −27.19 / −27.22 / −27.20 (dropout −17.75), member pulls 0.97–1.04, RMSE lower by 15 % (T) to about 61 % (CO).
  Plain ensemble (a) too wide (pull 0.57–0.78) because the members' errors are only partly correlated; the formula agrees within ~2 %
  (`runs/2026_11_24_nodropout/checks/correlated_average.py`). One factor per target (a+d): coverage 0.67–0.74, ENCE 0.06–0.15.
- **Repulsion** fails every rule fixed beforehand: at full N_train (loglik 1e2 … 1e5, μ 1e3 / 1e4, seed 0; 1e5 breaks members, μ 1e4 runs away) and at N = 1k (loglik 1e2 … 1e3, both arms).
- **Extra σ network ("head", β = 0, 3 seeds):** (c+d) ENCE 0.05–0.13 vs (a+d) 0.07–0.14, lower test NLL in 18/18 pairs; (c) alone still 1.1–1.4× too wide, head only 3–17 % too narrow. σ²_head alone is about the size calibration asks for (not NH3), so adding σ_stat² overshoots; the gain is mostly in the hardest 1/15 of the spectra (actual/claimed 1.24 vs 1.42).
- **Learning rate schedule:** 198 epochs gain 0.62–0.73 in val NLL but over-fit a little (member pulls 1.04–1.11); the spread changes little. Lower peak lr / longer warmup: worse RMSE.
- **Planet overlap** between train and test: no measurable effect at full N_train (3 seeds).
- **Fewer training spectra:** members over-confident below ~10k; σ_stat/σ_syst ~constant in N; 123 epochs better than constant steps for N ≤ 3k (section 4).
- **Unexplained:** mean pull 0.08–0.32 without dropout for five targets (all seeds, validation and test). Tails heavier than Gaussian.

## 9. Files
- `runs/2026_11_24_nodropout/checks/`: `dropout_modes`, `kernel_spread` (write `out/checks/*.json`, needed by notebook, notes, slides), `evaluate`, `correlated_average`, `dropout_demo`.
- `runs/2026_11_25_lr_schedule/`: config, `queue.sh`, Readme with the full queue command, `checks/evaluate.py`.
- `runs/2026_11_25_grouped_split/`: config (`[data] split = "grouped"`), `queue.sh`, Readme, `checks/evaluate.py <seed>` (criteria A, B; writes `out/checks/grouped_seed<seed>.json`).
- `runs/2026_11_26_ntrain_scan/`: config, `jobs.sh` (job lists `JOBS` … `JOBS4` with the schedules per N, in queue order, each block commented with when and why it was added),
  `queue.sh`, Readme, `checks/evaluate.py` (rules S1, S2, R and the β = 1e2 follow-up, both arms; writes `out/checks/scan_summary.json`; skips missing runs).
  Run names: `n{1,3,10,30}k_seed*` (constant steps), `e123_n*k_seed*` (constant epochs), `*_loglik*` (repulsion).
- `docs/slides/slice_002_jax_runs.pptx` and its sources are an older deck (2026-11-24).

## Gotchas
- **Run the JAX tests on CPU**: `JAX_PLATFORMS=cpu $JPY -m pytest tests_jax -o testpaths=tests_jax`. On the GPU (default device), `test_checkpoint_resume_equals_uninterrupted`
  and `test_eval_every_same_training_fewer_evaluations` compare weights bitwise and fail at random by 1 ulp (~6e-8), because GPU reductions are not deterministic. Checked
  2026-11-26: the checkpoint test also fails on GPU at `cd9a312` (before this session's `train.py` change); on CPU both pass every time. The command in CLAUDE.md does not say CPU.
- Naming: our notes and code use syst = aleatoric (members' σ), stat = spread (Bahl). The paper draft says aleatoric / epistemic, and once
  "epistemic (or model or systematic)" (`Writeup/LaTeX/main.tex:27`).
- **Comparing runs across N_train or schedules: check where the members were selected** (`meta.json` best epochs, val NLL history). With the stretched schedule, small-N members are
  picked at the lr peak and look more diverse for that reason (2026-11-26).
- With `train.eval_every > 1`, `history.jsonl` has one record per *evaluated* epoch (use the `epoch` field, not the line number). Train NLL of the other epochs is not stored.
- **zsh does not word-split** `$overrides` (a CPU smoke test silently trained full N with all overrides in one argument). `queue.sh` runs in bash, which splits; test override strings with `bash -c`.
- Several queues for one GPU: chain them with a waiter (`while kill -0 <pid>; do sleep 30; done; bash queue.sh ...`), not by starting a second `queue.sh`: its `pgrep` check runs only once
  at the start and can slip into the gap between two jobs of the first queue.
- **Loss spikes without dropout:** single members can spike for one epoch, mostly early, and recover. Not reproducible between runs of the same seed. Look at the history before trusting a
  run with a spike late in training.
- `train.log` starts with CUDA out-of-memory allocator lines: harmless.
- No LibreOffice here: the deck is checked by rendering it in Windows PowerPoint (recipe in section 6).
- **Do not rebuild the deck while it is open in PowerPoint** (check first; a saved open window overwrites the file). Rendering through COM: attach with
  `GetActiveObject`, open a copy windowless, close only that copy, **never `Quit()`**.
- `queue.sh` waits on `pgrep -f "source_jax.run --config <cfg>"`, which also matches a shell whose command line contains that text.
- **The PC loses power under GPU load** (Windows Kernel-Power 41, BugcheckCode 0): 3× on 2026-11-11 after 30–65 min at full load; 2026-11-25 20:08 after only ~8 min at the 409 W limit;
  then 9.7 h without a crash. Suspected PSU / 12VHPWR / thermals. No lower cap tried (`nvidia-smi -pl 300` in an admin PowerShell; Marco declined it on 2026-11-26).
  Checkpointing limits the loss to ≤ 5 epochs (`checkpoint_every`); the checkpoint is written atomically, and a truncated `history.jsonl` line is dropped on resume.
- Not every interruption is a crash: on 2026-11-12 02:29 a Windows Update restart shut WSL down cleanly. Diagnose with `journalctl --list-boots` / `journalctl -b -1` and Windows events via
  `powershell.exe -NoProfile -Command "Get-WinEvent -FilterHashtable @{LogName='System'; Id=41,6008,19; StartTime=(Get-Date).AddDays(-1)}"`. The WSL clock can be off from Windows by
  tens of minutes after a crash (event 6008 said 19:40, the run logs 20:08). Pause updates before overnight queues.
- A WSL restart clears `/tmp`.
- WSL intermittently blocks GPU access for **new** processes ("GPU access blocked by the operating system"); running jobs continue. `queue.sh` retries.
- `pkill -f <pattern>` also matches the invoking shell if the pattern appears in the command line; anchor with `^`.
- Float32 outputs differ between frameworks by up to ~3e-3 on nearly flat spectra (ill-conditioned normalization); compare in float64.
- `ensemble_3` shares 5 of 10 members' weights with `ensemble_2` (same seeds): not an independent reference.
- Old `ensemble_predictions.npz` member order = `os.listdir` order. Use `jax_repredict/` instead.
- Slicing pulls on the true value of the same target biases edge bins (conditions on noise); slice on another variable.
- Reports on runs with outlier members (mu β ≥ 1e4, mu_logs2 β = 1e5) show huge RMSE; look at per-member RMSE / the notebook's outlier section before reading the table.
