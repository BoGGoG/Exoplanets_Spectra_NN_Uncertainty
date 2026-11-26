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


@needs_data
def test_n_bins_52_adds_bin00_in_front():
    from source_jax.data import read_split

    for split in ("train", "test"):
        x51, y51 = read_split(split)
        x52, y52 = read_split(split, n_bins=52)
        assert x52.shape == (len(x51), 52)
        np.testing.assert_array_equal(x52[:, 1:], x51)
        np.testing.assert_array_equal(y52, y51)
        # bin_00 is the neighbor of bin_01 (correlation 0.99996 in RESULTS 2026-11-25), not a copy of it
        assert np.corrcoef(x52[:, 0], x52[:, 1])[0, 1] > 0.999
        assert not np.allclose(x52[:, 0], x52[:, 1])
    d51, d52 = load_dataset(split="grouped"), load_dataset(split="grouped", n_bins=52)
    np.testing.assert_array_equal(d52.x_train[:, 1:], d51.x_train)
    np.testing.assert_array_equal(d52.y_test, d51.y_test)
    with pytest.raises(ValueError, match="n_bins"):
        read_split("train", n_bins=50)


def test_run_defaults_for_new_configs_and_pinned_old_ones():
    from pathlib import Path

    from source_jax.run import load_config, resolve_data_model

    d, m = resolve_data_model({})
    assert d["split"] == "grouped" and d["n_bins"] == 52 and m["in_length"] == 52
    d, m = resolve_data_model({"data": {"n_bins": 51}, "model": {"dropout": 0.0}})
    assert m == {"dropout": 0.0, "in_length": 51}
    with pytest.raises(ValueError, match="in_length"):
        resolve_data_model({"data": {"n_bins": 52}, "model": {"in_length": 51}})
    # runs before 2026-11-26 must reproduce: their configs pin the old input
    for cfg in sorted(Path("runs").glob("2026_11_2[0-6]*/config.toml")) + sorted(Path("runs").glob("2026_11_1*/config.toml")):
        d, m = resolve_data_model(load_config(cfg))
        assert d["n_bins"] == 51 and m["in_length"] == 51, cfg
