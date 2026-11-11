# Exoplanets: atmospheric retrieval with NNs + uncertainty

Predict atmospheric parameters (T, log X_H2O, log X_CO2, log X_CH4, log X_CO, log X_NH3)
from 51-bin transmission spectra with per-target mean and variance (aleatoric) and
deep ensembles (epistemic). Applied to simulated data and to WASP-39b.
Side track: hybrid quantum models (QNN_*, QGRU) and classical ablations.

## Where things are
- `docs/STATE.md`: current state of the project. **Read first; update at the end of a work session.**
- `docs/RESULTS.md`: dated log of experimental results (append-only; numbers + where they came from).
- `docs/IDEAS.md`: backlog of ideas and open questions.
- `docs/slices/`: one `.md` per unit of work ("slice"); see `docs/slices/README.md`.
- `source/`: code (see layout below). `tests/`: pytest suite.
- `runs/<date>_<name>/`: one directory per experiment (config `.ini` / train script tracked; outputs ignored).
- `notebooks/`: analysis notebooks (WASP-39b, integrated gradients, data histograms).
- `Writeup/LaTeX/`: paper draft (`main.tex`).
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

## Rules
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
- Commit messages: imperative summary + body explaining why.
