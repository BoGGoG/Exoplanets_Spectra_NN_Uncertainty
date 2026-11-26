"""Splits of source_jax.data."""

import numpy as np
import pytest

from source_jax.data import DATA_DIR, grouped_split_indices, load_dataset, load_split_indices

needs_data = pytest.mark.skipif(not (DATA_DIR / "labels_train.csv").exists(), reason="data not available")


def test_grouped_split_partitions_whole_groups():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 200, size=3000).astype(float)
    train, val, test = grouped_split_indices(groups, n_test=600, n_val=480, seed=1)
    rows = np.concatenate([train, val, test])
    np.testing.assert_array_equal(np.sort(rows), np.arange(3000))
    parts = [set(groups[i]) for i in (train, val, test)]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    biggest = np.bincount(groups.astype(int)).max()
    assert 600 <= len(test) < 600 + biggest and 480 <= len(val) < 480 + biggest
    again = grouped_split_indices(groups, n_test=600, n_val=480, seed=1)
    np.testing.assert_array_equal(again[2], test)
    assert not np.array_equal(grouped_split_indices(groups, 600, 480, seed=2)[2], test)


@needs_data
def test_load_dataset_grouped_shares_no_planet():
    d = load_dataset(split="grouped")
    from source_jax.data import read_split

    T = np.round(np.concatenate([read_split("train")[1][:, 0], read_split("test")[1][:, 0]]), 6)
    g = [set(T[i]) for i in (d.train_idx, d.val_idx, d.test_idx)]
    assert not (g[0] & g[1] or g[0] & g[2] or g[1] & g[2])
    assert sum(map(len, (d.x_train, d.x_val, d.x_test))) == 105_887
    for n, ref in ((len(d.x_train), 67_768), (len(d.x_val), 16_941), (len(d.x_test), 21_178)):
        assert abs(n - ref) < 40
    np.testing.assert_allclose(d.y_train.mean(0), 0, atol=0.03)


@needs_data
def test_load_dataset_default_is_unchanged_random_split():
    d = load_dataset()
    np.testing.assert_array_equal(d.train_idx, load_split_indices()[0])
    assert len(d.x_train) == 67_768 and d.test_idx is None
    with pytest.raises(ValueError, match="split must be"):
        load_dataset(split="planet")
