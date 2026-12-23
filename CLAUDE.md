# Exoplanets: atmospheric retrieval with NNs + uncertainty

Predict atmospheric parameters (T, log X_H2O, log X_CO2, log X_CH4, log X_CO, log X_NH3)
from 51-bin transmission spectra with per-target mean and variance (aleatoric) and
deep ensembles (epistemic). Applied to simulated data and to WASP-39b.
Side track: hybrid quantum models (QNN_*, QGRU) and classical ablations.

## Where things are
- `docs/HANDOFF.md`: index of the active slices (worktree, branch, handoff file) and Marco's own to-do. **Read first in a new session**, then
  `docs/handoff/<NNN>.md` of your slice (rewritten at the end of every session, ~60 lines max; format in the index).
- `docs/RUNBOOK.md`: recipes (queues from detached worktrees, notes / slides builds) and gotchas for all slices. Add new general gotchas there.
- `docs/STATE.md`: current state of the project. Update it at the end of a work session.
- `docs/RESULTS.md`: dated log of experimental results (append-only; numbers + where they came from).
- `docs/IDEAS.md`: backlog of ideas and open questions.
- `docs/slices/`: one `.md` per unit of work ("slice"); see `docs/slices/README.md`.
- `source/`: code (see layout below). `tests/`: pytest suite.
- `runs/<date>_<name>/`: one directory per experiment (config `.ini` / train script tracked; outputs ignored).
- `notebooks/`: one marimo notebook per slice (`slice_<NNN>_<name>.py`). `notebooks/legacy/`: the old Jupyter notebooks (PyTorch, 2025;
  outputs kept; paths relative to `notebooks/legacy/`, except `WASP39b.ipynb`, which expects the repo root as working directory).
- `references/`: papers (PDFs, gitignored; subfolders `papers/sbi/` = simulation-based inference, `papers/uq/` = uncertainty quantification) + `references/README.md` index + `references/summaries/<pdf name>.md`
  (one-page summary per paper: read it instead of the PDF; open the PDF only for details).
- `docs/notes/repulsive_ensembles.tex` (+ PDF): **the running document** (introduction + what we did and found). Update it with new findings.
  `docs/slides/repulsive_ensembles/`: slides as Marco's notes to pick from (not a talk; the number of slides does not matter, each must stand alone).
- `Writeup/LaTeX/`: old paper draft (`main.tex`). **Stale** (dropout ensembles); do not refer to it in notes or slides. A new paper comes later.
- `source_jax/` (slice 002): new JAX code (data, Equinox CNN port, repulsion, vmap ensemble trainer, eval). Tests in `tests_jax/`.
- `data/` (ignored): `data/cleaned_up_version/train_test_split/{spectra,labels}_{train,test}.csv`.

## Code layout (`source/`)
- `models/common.py`: ModelOutput, NLLLossMultivariate, shared MLP/head/CNN builders
- `models/classical.py`: CNNTimeSeriesRegressor (main model), ...T (temperature only), Model_01/02/03
- `models/quantum.py`, `models/quantum_layers.py`, `models/QGRU.py`: QNN_* models and circuits
- `models/lit.py`: Lightning wrappers (Model_with_Uncertainty_Lit, Model_without_Uncertainty_Lit, ModelT_Lit)
- `models/registry.py`: model name -> class, default Lit class per model
- `models/Model01.py`, `ModelT.py`, `QNN.py`: **compat shims only, do not delete** (checkpoints pickle these paths)
- `training/`: `hpopt.py` -> `continue.py` -> `train_ensemble.py` (config driven), `common.py`
- `inference/`: ensemble evaluation + plots, WASP-39b inference
- `data.py`, `plotting.py`, `IO.py`, `utils.py` (var_names)

## Environment and commands
Conda env `pennylane` (Python 3.10, torch 2.8 + CUDA, lightning 2.5, pennylane 0.42, optuna).
Run everything from the repo root as modules:
```bash
PY=~/miniconda3/envs/pennylane/bin/python
$PY -m pytest                                              # tests (~10 s)
$PY -m source.training.hpopt          --config runs/<run>/config.ini
$PY -m source.training.continue       --config runs/<run>/config.ini
$PY -m source.training.train_ensemble --config runs/<run>/config.ini
$PY -m source.inference.ensemble_inference --config runs/<run>/config.ini
```
GPU is available (`accelerator = cuda` in configs). Quantum models are slow (circuits are evaluated per sample).

JAX code (`source_jax/`) uses conda env `exoplanets-jax` (Python 3.12, jax 0.11.2 + CUDA 12, equinox 0.13.8,
optax 0.2.8, polars, altair, marimo, pytest, pandas, scikit-learn, CPU-only torch for the equivalence tests).
Created 2026-11-11 by cloning `vaidya-ads` (`conda create -n exoplanets-jax --clone vaidya-ads`), then
`pip install pandas scikit-learn` and `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
Added 2026-11-13: `pip install vl-convert-python nbformat` (static export of altair charts; HTML export of notebooks
with the `marimo-to-html` skill, run with this env first on PATH).
Added 2026-12-18 to 2026-12-20 (slice 017): `pip install h5py spectres numba` (3.16.0, 3.0.0, 0.68.1), needed to reproduce Gaurav's PLATON data and binning.
PLATON 7.0 (commit `d1cff72`) is an editable install from `~/Programs/platon`, opacities (14.7 GB) in `platon/data` there; how to use it: `docs/RUNBOOK.md`.
```bash
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
JAX_PLATFORMS=cpu $JPY -m pytest tests_jax -o testpaths=tests_jax   # JAX tests (~75 s); on the GPU two bitwise tests fail at random
$JPY -m source_jax.data --export-split                          # once: train/val indices (needs torch)
$JPY -m source_jax.run --config runs/<run>/config.toml [--set train.beta=1 ...] [--out DIR]
$JPY -m source_jax.eval.torch_ensemble --ckpt-dir <.../models/ckpt> --out <dir>   # re-predict PyTorch ensembles
```
The GPU is shared: JAX preallocation is disabled (`XLA_PYTHON_CLIENT_PREALLOCATE=false`, set in code).
Defaults of `source_jax.run` for new configs (since 2026-11-26): `[data] split = "grouped"` (by planet) and `n_bins = 52` (with `bin_00`);
configs of older runs pin `split = "random"`, `n_bins = 51`. `[train] lr_schedule` defaults to `"cosine_restarts"` (again since 2026-12-07, Marco); from 2026-11-26
to 2026-12-07 the default was `"constant_decay"` (warmup, constant lr, linear decay over the last `decay_frac` = 25 % of the epochs), and configs of that period pin it.

## Rules
- **Never commit (or push) without Marco's explicit approval.** Prepare changes, show what would be
  committed, and wait for the OK. Approval for one commit does not carry over to the next.
- **Never close a slice (status "done") without Marco's OK.** When a slice is closed, merge its branch into `main` and push
  (each step again only with his OK).
- **Ask before starting a training run** (Marco, 2026-12-13) unless he explicitly said to start that run: say what would run, the GPU
  time and why, and wait for his OK. Approval for one run (or batch) does not carry over to the next.
- **Ask before adding a model or variant** he did not ask for (a new encoder, an extra input variant, a control run): propose it and wait.
- HTML exports of notebooks (`notebooks/*.html`) are never committed (gitignored).
- **Built PDFs and decks** (`docs/notes/*.pdf`, `docs/plans/*.pdf`, the `.pptx`) are tracked, but commit a rebuilt one only at a milestone
  (a slice closes, a version Marco asked for, before sharing), not after every rebuild: each commit stores a full copy (deck 16 MB, notes 6 MB).
  Leave the rebuilt file unstaged otherwise and say so.
- **JAX for all new code** (new package `source_jax/`, see slice 002). The existing PyTorch code in `source/`
  stays PyTorch: keep it working, but do not port or rewrite it unless asked.
- **Every slice has at least one marimo notebook showing its results**
  (`notebooks/slice_<NNN>_<name>.py`; follow the marimo conventions in the global instructions and run
  `marimo check --fix`). A slice is not done without it.
- **American English throughout (Marco, 2026-12-22)**: notebooks, docs, notes, slides, code and comments (color, center, gray, labeled, analyze, ...).
- **Little text in notebooks (Marco, 2026-12-09).** Keep text short; every larger block must be really needed. Default: bullet points, not
  necessarily full sentences, so the information can be read quickly. Long paragraphs only for difficult things or many details, and then
  with the important parts in **bold** / *italic*.
- **Plan first, details after (Marco, 2026-12-23).** Notebooks start with the overall plan; every section starts with what is planned or found, a simple
  illustration and the options (used now, possible later, dropped). Details follow under their own heading and can be skipped. Side topics go into an appendix.
- **No interactive elements in notebooks (Marco, 2026-12-21)**, no sliders or dropdowns: show static figures instead (e.g. ten examples next to each
  other), because the notebooks are exported as HTML, where interactive elements do not work. This overrides the global marimo instructions.
- Papers go into `references/papers/` and get one line in `references/README.md`; write a summary in `references/summaries/` when a paper is read.
- **Checkpoint compatibility:** do not rename model classes, their attributes/submodules, or the
  modules `source.models.{Model01,ModelT,QNN}`. Old checkpoints (in `runs/`) must keep loading.
  If a change alters `state_dict` keys or outputs, say so explicitly and add a load hook/migration.
- **Refactors must not change behavior** unless fixing a bug; document every bug fix in the
  relevant slice and commit message. Use the seeded output comparison approach from slice 001.
- Model selection uses the **validation** loss, never the test set.
- New experiments get their own `runs/<YYYY_MM_DD>_<name>/` with config/script and a short Readme.md;
  record outcomes in `docs/RESULTS.md` (with run path, n_train, seeds, metric definitions).
- Targets are standardized during training; report metrics in original units unless stated otherwise.
- Add new models to `source/models/registry.py`; add tests in `tests/` for new code.
- Commit messages: imperative summary + body explaining why (only after approval, see above).

## Parallel slices and worktrees
- **One git worktree per active slice**, created together with its branch, from the branch the slice actually depends on
  (not from whatever is checked out): `git worktree add ../Exoplanets_Marco_<NNN> -b slice-<NNN>-<name> <base>`, then
  `ln -s ../Exoplanets_Marco/data data` inside it (`data/` is gitignored). `git worktree list` is the list of active slices.
- **At the start of a session** run `git worktree list` and `git branch --show-current`. If the task belongs to a slice whose
  worktree is not the current directory, say so and work in that worktree (read *its* `docs/handoff/<NNN>.md` and files):
  the other branches have outdated copies of the docs.
- **A worktree a training queue runs from is frozen:** no code edits, checkout, stash, rebase or merge there until the queue
  ends (every new run of the queue imports the current `source_jax/`). Better: commit the code (with OK) and run long queues
  from a separate detached worktree, `git worktree add --detach ../Exoplanets_Marco_run<NNN> <commit>`, with its
  `runs/<run>/out` symlinked to the slice worktree's `runs/<run>/out`. Never edit a running queue script
  (bash reads it while running); edit a copy. Recipe: `docs/RUNBOOK.md`.
- **Wait loops** (`until`/`while` waiting for a run) need a timeout and a failure check (crash marker, `Traceback`, PID gone), or they wait forever.
- **Shared docs** while slices run in parallel: progress goes into the slice's own `docs/slices/<NNN>-*.md` log;
  each slice has its own `docs/handoff/<NNN>.md` and edits only its own row of the index `docs/HANDOFF.md`; `docs/RESULTS.md` and
  `docs/STATE.md` get new entries appended, not rewritten. Then merges have trivial conflicts.
- **Merging:** close slices into `main` in dependency order. If a slice branch was based on another unfinished slice,
  rebase it onto that slice's final tip before closing (only when nothing runs from its worktree; each step with OK).
