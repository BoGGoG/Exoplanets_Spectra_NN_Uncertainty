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
- ``holdout={"label": name, "low": a, "high": b}`` (only with ``split="grouped"``; slice 006): rows with a < label <= b are removed
  from train, val and test before anything else (the scaler is fitted on the remaining train + val). They are returned as
  ``x_ood_val`` (held-out rows of the train + val parts) and ``x_ood_test`` (held-out rows of the test part). A cut on T holds out
  whole planets, so the split by planet is kept.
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
    # only with a holdout: held-out rows of the train + val parts (ood_val) and of the test part (ood_test), same row numbering
    x_ood_val: np.ndarray | None = None
    y_ood_val: np.ndarray | None = None
    x_ood_test: np.ndarray | None = None
    y_ood_test: np.ndarray | None = None
    ood_val_idx: np.ndarray | None = None
    ood_test_idx: np.ndarray | None = None

    def eval_splits(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """{name: (x, y)} of the splits to predict after training: val, test and, with a holdout, ood_val and ood_test."""
        out = {"val": (self.x_val, self.y_val), "test": (self.x_test, self.y_test)}
        if self.x_ood_val is not None:
            out |= {"ood_val": (self.x_ood_val, self.y_ood_val), "ood_test": (self.x_ood_test, self.y_ood_test)}
        return out


def holdout_mask(y: np.ndarray, holdout: dict) -> np.ndarray:
    """Rows of labels ``y`` [n, 6] (original units) inside the held-out region ``low < y[label] <= high``."""
    unknown = set(holdout) - {"label", "low", "high"}
    if unknown or "label" not in holdout:
        raise ValueError(f"holdout needs keys label, low, high; got {sorted(holdout)}")
    j = LABEL_NAMES.index(holdout["label"])
    low, high = float(holdout.get("low", -np.inf)), float(holdout.get("high", np.inf))
    if not low < high:
        raise ValueError(f"holdout: need low < high, got {low}, {high}")
    return (y[:, j] > low) & (y[:, j] <= high)


def _load_grouped(
    data_dir: Path, n_train: int | None, subset_seed: int, split_seed: int, n_bins: int, holdout: dict | None = None
) -> Dataset:
    """``load_dataset(split="grouped")``; the scaler is fitted on the train + val rows of this split (without held-out rows)."""
    x, y, train_idx, val_idx, test_idx = load_grouped_split(data_dir, split_seed, n_bins)
    ood = {}
    if holdout is not None:
        out = holdout_mask(y, holdout)
        ood_val_idx = np.sort(np.concatenate([train_idx[out[train_idx]], val_idx[out[val_idx]]]))
        ood_test_idx = test_idx[out[test_idx]]
        train_idx, val_idx, test_idx = (i[~out[i]] for i in (train_idx, val_idx, test_idx))
    scaler = LabelScaler.fit(y[np.concatenate([train_idx, val_idx])])
    if n_train is not None and n_train < len(train_idx):
        rng = np.random.default_rng(subset_seed)
        train_idx = np.sort(rng.choice(train_idx, size=n_train, replace=False))
    xs, ys = x.astype(np.float32), scaler.transform(y).astype(np.float32)
    if holdout is not None:
        ood = dict(x_ood_val=xs[ood_val_idx], y_ood_val=ys[ood_val_idx], x_ood_test=xs[ood_test_idx], y_ood_test=ys[ood_test_idx],
                   ood_val_idx=ood_val_idx, ood_test_idx=ood_test_idx)
    return Dataset(
        x_train=xs[train_idx], y_train=ys[train_idx], x_val=xs[val_idx], y_val=ys[val_idx],
        x_test=xs[test_idx], y_test=ys[test_idx], scaler=scaler,
        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx, **ood,
    )


def load_dataset(
    data_dir: Path = DATA_DIR, n_train: int | None = None, subset_seed: int = 0,
    split: str = "random", split_seed: int = 42, n_bins: int = 51, holdout: dict | None = None,
) -> Dataset:
    """
    Load train/val/test with the shared split. ``n_train`` (optional) keeps a random subset of the
    training part (seeded by ``subset_seed``; for N_train scans). Validation and test are never
    subsampled, and the scaler always uses all 84,709 rows (as in PyTorch).
    ``split="grouped"``: split by planet (T value), see ``grouped_split_indices``; ``split_seed`` only applies there.
    ``n_bins=52``: with ``bin_00`` (see module docstring). ``holdout``: region removed from training (module docstring). The defaults are those of the old runs; new runs get
    ``split="grouped"``, ``n_bins=52`` from ``source_jax.run`` (``DATA_DEFAULTS``).
    """
    if split == "grouped":
        return _load_grouped(Path(data_dir), n_train, subset_seed, split_seed, n_bins, holdout)
    if holdout is not None:
        raise ValueError("holdout needs split='grouped'")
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
