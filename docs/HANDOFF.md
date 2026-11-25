# Handoff: full N_train experiments are finished; the split shares planets, to be decided before the N_train scan

_Written 2026-11-25, evening. Overwrite at the end of each session._

## 1. Where we stand, what to do next
Nothing is running, all results so far are in RESULTS, notebook, notes and slides, everything is committed.

**New (2026-11-25, evening; only looked at the data, nothing changed or trained):** the dataset and the split were checked. Numbers: last entry in RESULTS; what to do: IDEAS, "Data and split".
- **The split is by spectrum, not by planet.** Only 6,301 distinct T values in 105,887 spectra; 99.5 % of the test and 99.4 % of the val spectra have their T value in train
  (equal T = same planet is inferred from the transit depths, there is no planet ID). Effect on our networks: not known.
- `bin_00` is dropped by accident (`index_col=0` in `source/IO.py`): 51 instead of 52 bins, consistently also for WASP-39b.
- 599 T values occur only once, reason unknown. The label scaler is fitted on train + val (small).

Marco asked to note these for later. My suggestion, **not decided**: before the scan, one β = 0 ensemble on a second split grouped by T (25–30 min), compared with the current one.

**Next: slice 005 step 5, N_train scan (1k, 3k, 10k, 30k).** To settle before starting, with **Marco**:
0. *Which split?* With the current one, random subsets also change the planet overlap: 15 % of the test spectra have their T in train at N = 1k, 39 % at 3k, 82 % at 10k, 99 % at 30k.
   The scan would mix "fewer spectra" with "fewer planets".
1. *Constant epochs or constant gradient steps?* Batch 32 gives 2,117 steps per epoch at N = 67,768 but only 31 at N = 1,000. The schedule (warmup, cycles) is counted in epochs, so with
   constant epochs a small N gets very few steps. With constant steps the number of epochs must be scaled (123 epochs at full N = 260k steps). β/N_train also changes with N.
2. *Which schedule?* The inherited 123-epoch one is the reference of every slice 005 run. 198 epochs gain NLL but over-fit a little (below), so there is no reason to switch.
3. *Which β?* The plan says "β = 0 and the best β", but no β is better at full N_train. Repulsion at small N is an open question; fix criteria and seeds in the slice file first.

Support exists: `[data] n_train`, `subset_seed` in the run config (`source_jax/run.py`); the subset is drawn from the training part only, validation and test stay the same.
Make a new run directory with config, `queue.sh` and Readme (copy `runs/2026_11_25_lr_schedule`), and fix the criteria in the slice file before starting.

**Later:** noisy spectra and labels, WASP-39b, repulsion off the training data, fixed / robust bandwidth, M scan. The paper results use dropout: to be discussed.

### Learning rate schedule tests (done 2026-11-25 17:05)
`runs/2026_11_25_lr_schedule` (6 runs; β = 0, no dropout, M = 10), judged on validation against criteria fixed beforehand with its `checks/evaluate.py`. Full entry: last one in RESULTS.

| run | epochs | member val NLL | spike epochs (train NLL > 0) | member pull (val) |
|---|---|---|---|---|
| reference `2026_11_24_nodropout/out/beta0_seed{0,1,2}` | 123 | −27.186 / −27.224 / −27.203 | 7 / – / – | 0.96–1.04 |
| `lr3e-4_seed0` | 123 | −27.254 | none | 0.98–1.04 |
| `warmup10_seed0` | 130 | −27.276 | none | 0.99–1.03 |
| `cyc5_seed{0,1,2}` | 198 | −27.920 / −27.844 / −27.825 | 5 / 7 / 19 | 1.04–1.11 |
| `onecos198_seed0` | 198 | −27.594 | 5, 6, 9–13, 16, 23 | 0.97–1.03 |

- **Longer training:** all 3 `cyc5` seeds leave the β = 0 range in 3 of 6 targets (H2O, CO, NH3; same for stat. pull width and σ_stat/σ_syst). The rule needs 4:
  **the schedule does not change the picture, loglik / μ at β = 1e4 are not repeated.** A near miss on one rule, not a proof of no effect: the median σ_stat/σ_syst (not in the rule)
  rises 6–8 % in 5 targets. Part of that can be a smaller σ_syst, because the members over-fit.
- **Spikes:** none with lr 3e-4 or warmup 10, NLL not worse, but test RMSE worse (T 83 and 69 K vs 59 K). One seed each and spikes are not reproducible: weak, not adopted.

## 2. Git
Branch `v2-refactor-repulsive`, not pushed, no upstream. This session: `809df5e` (schedule results), `5a36153` (notebook section 9), `ecc4147` (slides 46 / 47, notes Section 12), then this file;
in between, from the parallel session: `dd49731` (slides 8–10), `c48d719` (notebook text). Then `bb4128f` (handoff) and the commit with the dataset notes (docs only, this file).
Untracked: `notebooks/slice_002_jax_runs.html`, a stale export (4 MB): do not commit.
Two Claude sessions worked here in parallel on 2026-11-25 (runs / slides and notes): check `git status` and file times before editing.
**No commits without Marco's OK, each time.**

## 3. Notes and slides (rewritten 2026-11-25)
**Marco's wishes.** Slides: internal group talk, general introduction to uncertainty estimation (NLL and its origin, repulsive ensembles, the kinds of uncertainty with examples),
informal, like from a physicist and not a business deck, educational, need not be perfect. Notes: introduction first, then what we did and found; no story arc (dropout is only a
subsection-like part), intuitive explanations, captions that say how to read a figure, the pulls / coverage / ENCE box stays and has illustrations below it.

- **Notes** `docs/notes/repulsive_ensembles.tex` (+ PDF, 26 pages). Part I introduction (toy problem), part II our networks, dropout = Section 11.
  Build from `docs/notes`: `latexmk -pdf -auxdir=/tmp/repulsive_ensembles_aux repulsive_ensembles.tex`.
  Figures: `docs/notes/make_note_figures.py` -> `docs/notes/figures/` (CPU, under a minute) plus `intro_*.png` of the slides.
- **Slides** `docs/slides/repulsive_ensembles/repulsive_ensembles.pptx` (59 slides: 48 main, 11 backup; Marco's PowerPoint edits of 2026-11-25 16:26 are ported into `build_deck.js`, his file: `~/.cache/pptx_build/backup/`). Order: `toy_models.py` (CPU, 10 min, writes the gitignored `assets/toy.npz`),
  `make_intro_figures.py` (needs pdflatex), `make_figures.py` (needs `dropout_pulls.npz` and `dropout_demo.npz` in `runs/2026_11_24_nodropout/out/checks/`, made by `checks/dropout_modes.py`, `checks/dropout_demo.py`), `docs/notes/make_note_figures.py` (the deck uses `forces_1d`, `check_*`), then `build_deck.js`:
  ```bash
  export PPTX_SKILL_DIR=$(ls -d ~/.claude/skills/synced/*/pptx) NODE_PATH=~/.cache/pptx_build/node_modules
  DECK_OUT=/tmp/deck.pptx node docs/slides/repulsive_ensembles/build_deck.js      # without DECK_OUT: overwrites the deck
  python3 $PPTX_SKILL_DIR/scripts/office/validate.py /tmp/deck.pptx                # system python3 (has defusedxml)
  ```
  Render: copy to the Windows temp folder, in PowerShell `New-Object -ComObject PowerPoint.Application` (or `GetActiveObject` if it runs), `Presentations.Open(file,-1,0,0)`,
  `SaveAs(pdf,32)`, `Close()`, release the COM objects, no `Quit()`; then `pdftoppm`.
- Run all figure scripts from the repo root with `JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python`, so that they do not disturb the GPU runs.
- Text markup in `build_deck.js`: `[o:..]`, `[b:..]` … = color of the curve, `[i:..]` italic key statement, `[y:..]` yellow = the question of the talk, `note()` = grey box on a figure (Marco's style, 2026-11-25).
- **`build_deck.js` writes the whole deck.** If Marco edits the pptx by hand, a rebuild loses it: ask first.

**Open points in them**
- Slide 46: the first bullet was shortened after the last rendering and the final deck was only validated, not rendered again.
- Slide 8 was changed by the parallel session (`dd49731`): "aleatoric" always means for this input x.
- Slide 11 says that our paper draft calls the epistemic part "systematic"; it mainly says aleatoric / epistemic (notes are right). Not fixed.
- RMSE change without dropout: notes figure CO −62 %, CH₄ −29 % (mean over seeds of the ratio); slides and the notes' older text source −61 %, −28 %. Make them equal.
- `intro_info` (slide 10, notes Fig. 16) bins by the *true* value of the same target, which biases the edge bins (see gotchas). E.g. lowest NH₃ bin: error 0.22, σ_syst 0.17. The slide (now
  `intro_info2`) says it in the small print, the caption of the notes does not.
- Toy text corrected in slides (29) and notes (Fig. `intro_rep_toy2`, Sec. repulsion), 2026-11-25: at β = 30 only 4 of 10 networks run away (x > 2.8); at β = 1 only the right end opens. `intro_rep_toy.png` is now unused.
- The toy statements (repulsion at the data points / everywhere, β = 30) are one seed. The explanation "compared at the training points, so little to repel" is a reading, marked as such.
- Reading list (slide 48): Nix & Weigend, Kendall & Gal, Seitzer et al. are cited from memory, not in `references/`.
- 48 main slides are too many for one hour; parts 1–3 and 4–5 would make two sessions (suggestion, Marco has not answered).

## 4. Read first
1. `CLAUDE.md`: rules (no commits without approval, JAX for new code, one marimo notebook per slice), env, commands.
2. `docs/slices/005-no-dropout-repulsion.md`: plan, criteria fixed before the results, log. Slice 002 for the background.
3. `docs/RESULTS.md`, entries 2026-11-24 and 2026-11-25. The notes are the readable version.
4. `notebooks/slice_005_no_dropout_repulsion.py`: discovers runs in `2026_11_24_nodropout/out`; section 9 reads the schedule tests from `2026_11_25_lr_schedule/out`.

## 5. What we know (simulated, noise-free spectra; test set unless noted)
- **Dropout made σ too wide.** Trained slice 002 members have pull width 0.30–0.52 with dropout off, 0.99–1.00 with dropout on (validation). BatchNorm is not the cause.
- **The slice 002 repulsion mostly acted on dropout noise** (member spread 7–9×, h 40× / 160× larger in training mode): its β values do not carry over.
- **Without dropout (β = 0, 3 seeds):** member val NLL −27.19 / −27.22 / −27.20 (dropout −17.75), member pulls 0.97–1.04, RMSE lower by 15 % (T) to about 61 % (CO).
  Plain ensemble (a) too wide (pull 0.57–0.78) because the members' errors are only partly correlated; the formula agrees within ~2 %
  (`runs/2026_11_24_nodropout/checks/correlated_average.py`). One factor per target (a+d): coverage 0.67–0.74, ENCE 0.06–0.15.
- **Repulsion without dropout (seed 0):** loglik 1e2 … 1e5 and μ 1e3 / 1e4 all fail the rules fixed beforehand; 1e5 breaks members, μ 1e4 runs away. Closed at full N_train.
  Nearest miss: loglik 3e4 (typical spread 7–11 % larger, val NLL 0.04 beyond its limit).
- **Extra σ network ("head", β = 0, 3 seeds):** (c+d) ENCE 0.05–0.13 vs (a+d) 0.07–0.14, lower test NLL in 18/18 pairs; (c) alone still 1.1–1.4× too wide, head only 3–17 % too narrow.
- **Learning rate schedule:** longer training (198 epochs) gains 0.62–0.73 in val NLL but over-fits a little; the spread changes little (section 1).
- **Unexplained:** mean pull 0.08–0.32 without dropout for five targets (all seeds, validation and test). Tails heavier than Gaussian.

## 6. Files
- `runs/2026_11_24_nodropout/checks/`: `dropout_modes`, `kernel_spread` (write `out/checks/*.json`, needed by notebook, notes, slides), `evaluate`, `correlated_average`, `dropout_demo`.
- `runs/2026_11_25_lr_schedule/`: config, `queue.sh`, Readme with the full queue command, `checks/evaluate.py` (criteria of the schedule tests).
- `docs/slides/slice_002_jax_runs.pptx` and its sources are an older deck (2026-11-24).

## Gotchas
- Naming: our notes and code use syst = aleatoric (members' σ), stat = spread (Bahl). The paper draft says aleatoric / epistemic, and once
  "epistemic (or model or systematic)" (`Writeup/LaTeX/main.tex:27`).
- **Loss spikes without dropout:** single members can spike for one epoch, mostly early (β = 0 seed 0, epoch 7: train NLL +29; loglik 1e3, epoch 8:
  +3.4e4; `cyc5_seed2`, epoch 19, after a restart) and recover. Not reproducible between runs of the same seed. Look at the history before trusting a run with a spike late in training.
- `train.log` starts with CUDA out-of-memory allocator lines: harmless, also in the slice 002 runs.
- No LibreOffice here: the deck is checked by rendering it in Windows PowerPoint (recipe under "Notes and slides").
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
