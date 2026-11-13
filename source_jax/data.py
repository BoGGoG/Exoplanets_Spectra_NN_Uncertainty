"""
Data for the JAX code: same split and label standardization as the PyTorch code.

- CSVs in ``data/cleaned_up_version/train_test_split`` are read once and cached as ``.npy``
  (``cache/`` subdirectory).
- Train/val split: the indices of ``torch.utils.data.random_split(range(84709), [0.8, 0.2],
  generator=torch.Generator().manual_seed(42))`` (= ``source.data.train_val_split``), exported once
  to ``train_val_indices.npz`` by ``python -m source_jax.data --export-split`` (needs torch).
- Label standardization: like ``_SpectraLitBase.setup``: StandardScaler (ddof=0, float64) fitted on
  ALL training rows (train + val) before splitting; labels cast to float32 after scaling.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path("data/cleaned_up_version/train_test_split")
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


def read_split(split: str, data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """(spectra [n, 51], labels [n, 6]) of ``split`` in {"train", "test"}, float64."""
    data_dir = Path(data_dir)
    return (
        _cached_csv(data_dir / f"spectra_{split}.csv"),
        _cached_csv(data_dir / f"labels_{split}.csv"),
    )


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


def load_dataset(
    data_dir: Path = DATA_DIR, n_train: int | None = None, subset_seed: int = 0
) -> Dataset:
    """
    Load train/val/test with the shared split. ``n_train`` (optional) keeps a random subset of the
    training part (seeded by ``subset_seed``; for N_train scans). Validation and test are never
    subsampled, and the scaler always uses all 84,709 rows (as in PyTorch).
    """
    x_all, y_all = read_split("train", data_dir)
    assert len(x_all) == N_TRAIN_ROWS, len(x_all)
    x_test, y_test = read_split("test", data_dir)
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
