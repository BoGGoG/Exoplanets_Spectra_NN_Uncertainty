"""
Data for the JAX code: same split and label standardization as the PyTorch code.

- CSVs in ``data/cleaned_up_version/train_test_split`` are read once and cached as ``.npy``
  (``cache/`` subdirectory).
- Train/val split: the indices of ``torch.utils.data.random_split(range(84709), [0.8, 0.2],
  generator=torch.Generator().manual_seed(42))`` (= ``source.data.train_val_split``), exported once
  to ``train_val_indices.npz`` by ``python -m source_jax.data --export-split`` (needs torch).
- Label standardization: like ``_SpectraLitBase.setup``: StandardScaler (ddof=0, float64) fitted on
  ALL training rows (train + val) before splitting; labels cast to float32 after scaling.
- ``load_dataset(split="grouped")``: second split, by planet instead of by spectrum. Whole values of
  ``planet_temp`` (equal T = same planet, inferred) go to train, val or test. Not comparable to the first split row by row;
  rows index the concatenation [train CSV, test CSV] (84,709 + 21,178 rows).
- ``n_bins=52``: the split CSVs lack ``bin_00`` (0.55 um), which ``source/IO.py`` dropped by accident (``index_col=0``).
  It is taken from ``data/cleaned_up_version/spectra.csv``: the split CSVs are sklearn ``train_test_split(test_size=0.2,
  random_state=42)`` of its rows (checked against bins 01-51 and the labels on first use, then cached).
  The library default stays 51 (old runs and checkpoints); ``source_jax.run`` uses 52 for configs that do not set it.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path("data/cleaned_up_version/train_test_split")
FULL_SPECTRA = "spectra.csv"  # in DATA_DIR.parent, with bin_00
FULL_LABELS = "labels.csv"
SPLIT_FILE = "train_val_indices.npz"
TRAIN_VAL_SPLIT_SEED = 42
N_TRAIN_ROWS = 84_709
LABEL_NAMES = [
    "planet_temp",
    "log(X_H2O)",
    "log(X_CO2)",
    "log(X_CH4)",
    "log(X_CO)",
    "log(X_NH3)",
]


def _cached_csv(path: Path) -> np.ndarray:
    """Read a CSV (with header) as float64, caching it as .npy next to it in ``cache/``."""
    cache = path.parent / "cache" / (path.stem + ".npy")
    if cache.exists():
        return np.load(cache)
    import pandas as pd

    arr = pd.read_csv(path).values.astype(np.float64)
    cache.parent.mkdir(exist_ok=True)
    np.save(cache, arr)
    return arr


def _bin00(split: str, data_dir: Path) -> np.ndarray:
    """``bin_00`` [n] of the rows of ``spectra_{split}.csv``, from the full ``spectra.csv`` (cached as .npy)."""
    cache = data_dir / "cache" / f"bin00_{split}.npy"
    if cache.exists():
        return np.load(cache)
    from sklearn.model_selection import train_test_split

    full_x = _cached_csv(data_dir.parent / FULL_SPECTRA)
    full_y = _cached_csv(data_dir.parent / FULL_LABELS)
    rows = dict(zip(("train", "test"), train_test_split(np.arange(len(full_x)), test_size=0.2, random_state=42)))[split]
    x = _cached_csv(data_dir / f"spectra_{split}.csv")
    y = _cached_csv(data_dir / f"labels_{split}.csv")
    # the split CSVs were written from the same values; they agree to ~1e-16 (CSV rounding), not bitwise
    if not (np.allclose(full_x[rows, 1:], x, rtol=1e-12, atol=0) and np.allclose(full_y[rows], y, rtol=1e-12, atol=0)):
        raise RuntimeError(f"rows of {FULL_SPECTRA} do not match spectra_{split}.csv: cannot recover bin_00")
    b0 = full_x[rows, 0]
    cache.parent.mkdir(exist_ok=True)
    np.save(cache, b0)
    return b0


def read_split(split: str, data_dir: Path = DATA_DIR, n_bins: int = 51) -> tuple[np.ndarray, np.ndarray]:
    """(spectra [n, n_bins], labels [n, 6]) of ``split`` in {"train", "test"}, float64. ``n_bins=52`` adds ``bin_00`` in front."""
    data_dir = Path(data_dir)
    if n_bins not in (51, 52):
        raise ValueError(f"n_bins must be 51 or 52, got {n_bins!r}")
    x = _cached_csv(data_dir / f"spectra_{split}.csv")
    if n_bins == 52:
        x = np.concatenate([_bin00(split, data_dir)[:, None], x], axis=1)
    return x, _cached_csv(data_dir / f"labels_{split}.csv")


def export_split_indices(data_dir: Path = DATA_DIR) -> Path:
    """Write the PyTorch train/val split indices to ``train_val_indices.npz`` (needs torch)."""
    import torch
    from torch.utils.data import random_split

    gen = torch.Generator().manual_seed(TRAIN_VAL_SPLIT_SEED)
    train, val = random_split(range(N_TRAIN_ROWS), [0.8, 0.2], generator=gen)
    out = Path(data_dir) / SPLIT_FILE
    np.savez(out, train=np.asarray(train.indices), val=np.asarray(val.indices))
    return out


def load_split_indices(data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    f = np.load(Path(data_dir) / SPLIT_FILE)
    return f["train"], f["val"]


def grouped_split_indices(
    groups: np.ndarray, n_test: int, n_val: int, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    (train, val, test) row indices, sorted, such that no value of ``groups`` is in two parts. The distinct values
    are shuffled (``seed``) and whole groups are added to test until it has >= ``n_test`` rows, then to val until
    >= ``n_val`` rows; the rest is train.
    """
    values, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(values))
    cum = np.cumsum(counts[order])
    k_test = int(np.searchsorted(cum, n_test)) + 1
    k_val = int(np.searchsorted(cum, cum[k_test - 1] + n_val)) + 1
    part = np.empty(len(values), dtype=int)  # 0 train, 1 val, 2 test
    part[order] = 0
    part[order[:k_test]] = 2
    part[order[k_test:k_val]] = 1
    row_part = part[inverse]
    return tuple(np.flatnonzero(row_part == i) for i in (0, 1, 2))


def load_grouped_split(
    data_dir: Path = DATA_DIR, seed: int = 42, n_bins: int = 51
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(x, y, train, val, test): all 105,887 rows ([train CSV, test CSV]) and the split by T (same sizes as the default split, +- one group)."""
    x_tr, y_tr = read_split("train", data_dir, n_bins)
    x_te, y_te = read_split("test", data_dir, n_bins)
    x, y = np.concatenate([x_tr, x_te]), np.concatenate([y_tr, y_te])
    n_val = len(x_tr) - int(0.8 * len(x_tr))
    train, val, test = grouped_split_indices(np.round(y[:, 0], 6), len(x_te), n_val, seed)
    return x, y, train, val, test


@dataclass
class LabelScaler:
    """StandardScaler equivalent (population variance), float64 statistics."""

    mean: np.ndarray
    var: np.ndarray

    @classmethod
    def fit(cls, y: np.ndarray) -> "LabelScaler":
        return cls(mean=y.mean(axis=0), var=y.var(axis=0))

    @property
    def scale(self) -> np.ndarray:
        return np.sqrt(self.var)

    def transform(self, y):
        return (y - self.mean) / self.scale

    def inverse_mu(self, mu):
        return mu * self.scale + self.mean

    def inverse_sigma2(self, sigma2):
        return sigma2 * self.var


@dataclass
class Dataset:
    """All splits as float32 numpy arrays; labels standardized with ``scaler``."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    scaler: LabelScaler
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray | None = None  # only split="grouped": rows of [train CSV, test CSV]


def _load_grouped(data_dir: Path, n_train: int | None, subset_seed: int, split_seed: int, n_bins: int) -> Dataset:
    """``load_dataset(split="grouped")``; the scaler is fitted on the train + val rows of this split."""
    x, y, train_idx, val_idx, test_idx = load_grouped_split(data_dir, split_seed, n_bins)
    scaler = LabelScaler.fit(y[np.concatenate([train_idx, val_idx])])
    if n_train is not None and n_train < len(train_idx):
        rng = np.random.default_rng(subset_seed)
        train_idx = np.sort(rng.choice(train_idx, size=n_train, replace=False))
    xs, ys = x.astype(np.float32), scaler.transform(y).astype(np.float32)
    return Dataset(
        x_train=xs[train_idx], y_train=ys[train_idx], x_val=xs[val_idx], y_val=ys[val_idx],
        x_test=xs[test_idx], y_test=ys[test_idx], scaler=scaler,
        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
    )


def load_dataset(
    data_dir: Path = DATA_DIR, n_train: int | None = None, subset_seed: int = 0,
    split: str = "random", split_seed: int = 42, n_bins: int = 51,
) -> Dataset:
    """
    Load train/val/test with the shared split. ``n_train`` (optional) keeps a random subset of the
    training part (seeded by ``subset_seed``; for N_train scans). Validation and test are never
    subsampled, and the scaler always uses all 84,709 rows (as in PyTorch).
    ``split="grouped"``: split by planet (T value), see ``grouped_split_indices``; ``split_seed`` only applies there.
    ``n_bins=52``: with ``bin_00`` (see module docstring). The defaults are those of the old runs; new runs get
    ``split="grouped"``, ``n_bins=52`` from ``source_jax.run`` (``DATA_DEFAULTS``).
    """
    if split == "grouped":
        return _load_grouped(Path(data_dir), n_train, subset_seed, split_seed, n_bins)
    if split != "random":
        raise ValueError(f"split must be 'random' or 'grouped', got {split!r}")
    x_all, y_all = read_split("train", data_dir, n_bins)
    assert len(x_all) == N_TRAIN_ROWS, len(x_all)
    x_test, y_test = read_split("test", data_dir, n_bins)
    scaler = LabelScaler.fit(y_all)
    y_all_s = scaler.transform(y_all).astype(np.float32)
    x_all = x_all.astype(np.float32)
    train_idx, val_idx = load_split_indices(data_dir)
    if n_train is not None and n_train < len(train_idx):
        rng = np.random.default_rng(subset_seed)
        train_idx = np.sort(rng.choice(train_idx, size=n_train, replace=False))
    return Dataset(
        x_train=x_all[train_idx],
        y_train=y_all_s[train_idx],
        x_val=x_all[val_idx],
        y_val=y_all_s[val_idx],
        x_test=x_test.astype(np.float32),
        y_test=scaler.transform(y_test).astype(np.float32),
        scaler=scaler,
        train_idx=train_idx,
        val_idx=val_idx,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-split", action="store_true")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    args = parser.parse_args()
    if args.export_split:
        path = export_split_indices(Path(args.data_dir))
        tr, va = load_split_indices(Path(args.data_dir))
        print(f"wrote {path}: train {len(tr)}, val {len(va)}, first train {tr[:5].tolist()}")
    # build caches
    for s in ("train", "test"):
        x, y = read_split(s, Path(args.data_dir))
        print(s, x.shape, y.shape)
