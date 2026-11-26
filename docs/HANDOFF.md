# Handoff: slice 005 closed; Marco decides in the next session what comes next

_Written 2026-11-26, late evening. Overwrite at the end of each session._

## 1. Where we stand
Nothing is running. **Slice 005 is closed** (Marco's OK, outcome in the slice file). Repulsion is not closed: it continues in **slice 006** (hold-out test, planned,
draft plan only). Tests: 44 JAX tests pass on CPU (`JAX_PLATFORMS=cpu`), 25 PyTorch tests pass. `marimo check` of the slice 005 notebook is clean.

**Not committed.** Marco approved two commits, but the Claude Code permission classifier blocked `git commit` (twice, also with explicit paths). Everything below
is in the working tree of `v2-refactor-repulsive`. Proposed commits (Marco's OK given for these two; the slice-005 closing and slice 006 go into the second):
1. *Default new runs to the split by planet and 52 bins (fix bin_00)*: `source_jax/data.py`, `source_jax/run.py`, `tests_jax/test_data.py`, the six `runs/2026_11_*/config.toml`.
2. *Record Marco's review of slice 005; close it; update notes, slides and docs*: everything else (`git status`). The commit message drafts are in the conversation of
   2026-11-26; rewrite them if lost (imperative summary + why).
Then, per CLAUDE.md: **merge `v2-refactor-repulsive` into `main` and push** (slice 005 closed) — ask Marco for each step. The branch has no upstream yet; `main` is at Oct 2025.
To unblock: Marco adds a permission rule for `git add` / `git commit` (`/permissions`) or commits himself.

## 2. Decisions of 2026-11-26 (late evening)
- **Constant learning rate from now on** for experiments (comparability between runs). A decaying schedule (cosine or similar) only later, for the best model.
  Not implemented yet: `source_jax/train.py` has only the cosine-with-restarts schedule (IDEAS, "Models / training").
- **Constant-lr control arm of the N_train scan** wanted (Marco's option (b)).
- **Hold-out test for repulsion** wanted → slice 006.
- Noise: yes, later (fixed level → scan of levels → per-bin). Paper draft stale, not referred to; notes = running document; slides = Marco's notes, count irrelevant.
- New runs: split by planet, 52 bins (implemented). Hpopt not rerun (next time select by val loss). Slice 003 parked. Small-N over-confidence: very low priority.
- WASP-39b like a simulated planet: "could, but probably does not". Which ensemble made the old paper figures: unknown.

## 3. For Marco to decide next session: what to continue with
Prerequisite for any new experiment: **A** (and the commits / merge of section 1).

- **A. Constant learning rate: implement and pick the value.** Option `train.lr_schedule = "constant"` (keep a short warmup?), test, default for new configs with the
  old configs pinned to the cosine schedule (as for split / bins). Then a short scan of the value at full N (e.g. 1e-4, 3e-4, 1e-3; β = 0; ~28 min per ensemble),
  judged by validation NLL, RMSE, spikes, member pulls. Known: 1e-3 spikes early; 3e-4 with cosine had a better NLL but a worse RMSE (one seed each).
  Natural to combine with the *loss against learning rate* test of Butter et al. 2026 (IDEAS). Gives the new β = 0 reference (split by planet, 52 bins, constant lr).
- **B. Constant-lr control arm of the N_train scan.** N = 1k, 3k, 30k (+ all) at the chosen lr, 3 seeds. Question: with no schedule effects, does σ_stat/σ_syst stay flat in N,
  and are the members still over-confident at small N? Small N runs are cheap (minutes); the full-N runs ~28 min each. Needs A.
- **C. Slice 006: repulsion away from the data.** First understand what repulsion should do there (toy problem of the notes, Fig. reptoy), then choose the held-out region
  (e.g. hottest planets), fix criteria, train β = 0 and a few β with the region held out (3 seeds). Needs A for the reference. Several hours of GPU.
- **D. Noise (new slice).** One fixed noise level, then a scan of levels, then per-bin noise (e.g. WASP-39b error bars); with and without dropout. Needs A.
- Smaller: a JAX inference for WASP-39b (all 52 bins); `get_best_model_from_trials`; the toy statements of the notes rest on one seed.

Claude's suggestion (not decided): A first (short, needed by all), then B if a quick, clean answer is wanted, C if repulsion is the priority.

## 4. Results so far
See section 8 and the outcome of slice 005 (`docs/slices/005-no-dropout-repulsion.md`). Notes: `docs/notes/repulsive_ensembles.pdf` (Sections 8–12 for our networks).

## 5. Done in this session (2026-11-26, late evening, after the commits of the evening)
- Marco reviewed slice 005; decisions recorded (slice file "Review by Marco", IDEAS, STATE, CLAUDE.md rules: ask before closing a slice; merge + push on closing).
- Code: defaults for new runs (split by planet, 52 bins with `bin_00` from `spectra.csv`), old configs pinned, 2 tests; 2-epoch CPU smoke test with 52 bins.
- Notes: no paper draft; edge-bin caveat (Fig. 16); why the loss explodes with the long schedule (Section 11: σ over-fits; all seeds at 1k and 3k, weakly at 10k);
  what "repulsion did not help" means (Section 9); repulsion not closed. Slides: names table, RMSE −62 / −29 %, summary (rebuilt, validated, 11 / 41 / 50 rendered).
- References: Nix & Weigend (DOI, no PDF), Kendall & Gal, Seitzer et al. (PDFs, gitignored). `notebooks/*.html` gitignored; slice 002 notebook re-exported.
- Slice 005 closed (outcome written), slice 006 created (draft), slices 003 parked / 004 on hold, `docs/slices/README.md` index.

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
- The toy statements (repulsion at the data points / everywhere, β = 30) are one seed. "Compared at the training points, so little to repel" is a reading, marked as such.
- Notes and slides do not refer to the paper draft (Marco, 2026-11-26). Keep it so.
- Number of slides does not matter (Marco, 2026-11-26): the deck is his notes, from which he picks slides to show people, not a talk. So every slide must stand alone.
- Slide 49 / notes Fig. `res_ntrain` panel A is one seed (N = 1k, seed 0); the other panels are 3 seeds.

## 7. Read first (new session)
1. `CLAUDE.md`: rules (no commits without approval, JAX for new code, one marimo notebook per slice), env, commands.
2. This file (section 3: the decision for the session), then `docs/slices/005-no-dropout-repulsion.md` (outcome, review) and `docs/slices/006-repulsion-hold-out.md`.
3. `docs/RESULTS.md`, entries 2026-11-24 to 2026-11-26. The notes are the readable version.
4. `notebooks/slice_005_no_dropout_repulsion.py`: sections 1–8 discover runs in `2026_11_24_nodropout/out`; 9 reads `2026_11_25_lr_schedule/out`; 10 and 11 read the json files of
   `runs/2026_11_25_grouped_split/out/checks/` and `runs/2026_11_26_ntrain_scan/out/checks/` (re-run their `checks/evaluate.py` after new runs).

## 8. What we know (simulated, noise-free spectra; test set unless noted)
- **Dropout made σ too wide.** Trained slice 002 members have pull width 0.30–0.52 with dropout off, 0.99–1.00 with dropout on (validation). BatchNorm is not the cause.
- **The slice 002 repulsion mostly acted on dropout noise** (member spread 7–9×, h 40× / 160× larger in training mode): its β values do not carry over.
- **Without dropout (β = 0, 3 seeds):** member val NLL −27.19 / −27.22 / −27.20 (dropout −17.75), member pulls 0.97–1.04, RMSE lower by 15 % (T) to about 61 % (CO).
  Plain ensemble (a) too wide (pull 0.57–0.78) because the members' errors are only partly correlated; the formula agrees within ~2 %
  (`runs/2026_11_24_nodropout/checks/correlated_average.py`). One factor per target (a+d): coverage 0.67–0.74, ENCE 0.06–0.15.
- **Repulsion** (judged on spectra like the training spectra; away from the data untested → slice 006) fails every rule fixed beforehand: at full N_train (loglik 1e2 … 1e5, μ 1e3 / 1e4, seed 0; 1e5 breaks members, μ 1e4 runs away) and at N = 1k (loglik 1e2 … 1e3, both arms).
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
  2026-11-26: the checkpoint test also fails on GPU at `cd9a312` (before this session's `train.py` change); on CPU both pass every time. CLAUDE.md now says CPU.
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
