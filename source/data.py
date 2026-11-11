"""
Data loading for the train/test split in ``data/cleaned_up_version/train_test_split``
(created by ``source/train_test_split.py``).

Files: spectra_{train,test}.csv (one spectrum per row, 51 bins) and
labels_{train,test}.csv (planet_temp, log(X_H2O), log(X_CO2), log(X_CH4), log(X_CO), log(X_NH3)).
"""

from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

# Fixed seed for the train/val split so that all models see the same validation set.
TRAIN_VAL_SPLIT_SEED = 42
TRAIN_VAL_FRACTIONS = [0.8, 0.2]
NUM_WORKERS = 4


def read_split(
    data_dir: Path,
    split: str,
    nrows: Optional[int] = None,
    label_columns: slice = slice(None),
):
    """
    Read spectra and labels of ``split`` ("train" or "test").
    Returns (spectra [n, L] np.ndarray, labels pd.DataFrame restricted to label_columns).
    """
    data_dir = Path(data_dir)
    spectra = pd.read_csv(data_dir / f"spectra_{split}.csv", nrows=nrows).values
    labels = pd.read_csv(data_dir / f"labels_{split}.csv", nrows=nrows)
    labels = labels.iloc[:, label_columns]
    return spectra, labels


def to_tensor(a) -> torch.Tensor:
    return torch.tensor(a, dtype=torch.float32)


def train_val_split(dataset, seed: int = TRAIN_VAL_SPLIT_SEED):
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, TRAIN_VAL_FRACTIONS, generator=generator)


def make_loader(dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=NUM_WORKERS,
    )


def tensor_dataset(x, y) -> TensorDataset:
    return TensorDataset(to_tensor(x), to_tensor(y))
