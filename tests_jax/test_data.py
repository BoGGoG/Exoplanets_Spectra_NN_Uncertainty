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

    from source_jax.run import load_config, resolve_data_model, resolve_train

    d, m = resolve_data_model({})
    assert d["split"] == "grouped" and d["n_bins"] == 52 and m["in_length"] == 52
    d, m = resolve_data_model({"data": {"n_bins": 51}, "model": {"dropout": 0.0}})
    assert m == {"dropout": 0.0, "in_length": 51}
    with pytest.raises(ValueError, match="in_length"):
        resolve_data_model({"data": {"n_bins": 52}, "model": {"in_length": 51}})
    # runs before 2026-11-26 must reproduce: their configs pin the old input
    old = ["2026_11_24_nodropout", "2026_11_25_grouped_split", "2026_11_25_lr_schedule", "2026_11_26_ntrain_scan"]
    for cfg in [Path("runs") / r / "config.toml" for r in old] + sorted(Path("runs").glob("2026_11_1*/config.toml")):
        d, m = resolve_data_model(load_config(cfg))
        assert d["n_bins"] == 51 and m["in_length"] == 51, cfg
        assert resolve_train(load_config(cfg))["lr_schedule"] == "cosine_restarts", cfg
    assert resolve_train(load_config(Path("runs/2026_11_26_constant_lr/config.toml")))["lr_schedule"] == "constant"
    # learning rate: cosine with restarts for new configs (again since 2026-12-07), an explicit value wins
    assert resolve_train({}) == {"lr_schedule": "cosine_restarts"}
    assert resolve_train({"train": {"lr_schedule": "constant_decay", "lr": 3e-4}})["lr_schedule"] == "constant_decay"
    # configs of 2026-11-26 that relied on the constant_decay default pin it
    for r in ("2026_11_26_hold_out", "2026_11_26_ntrain_wsd"):
        assert resolve_train(load_config(Path("runs") / r / "config.toml"))["lr_schedule"] == "constant_decay", r


def test_holdout_mask():
    from source_jax.data import holdout_mask

    y = np.zeros((5, 6))
    y[:, 0] = [900, 1000, 1100, 1200, 2500]
    np.testing.assert_array_equal(holdout_mask(y, {"label": "planet_temp", "low": 1000, "high": 1200}), [0, 0, 1, 1, 0])
    np.testing.assert_array_equal(holdout_mask(y, {"label": "planet_temp", "low": 2000}), [0, 0, 0, 0, 1])
    with pytest.raises(ValueError):
        holdout_mask(y, {"label": "planet_temp", "low": 5, "high": 1})
    with pytest.raises(ValueError):
        holdout_mask(y, {"label": "planet_temp", "lo": 5})


@needs_data
def test_load_dataset_holdout_removes_region_everywhere():
    from source_jax.data import read_split

    region = {"label": "planet_temp", "low": 1000.0, "high": 1200.0}
    d = load_dataset(split="grouped", n_bins=52, holdout=region)
    full = load_dataset(split="grouped", n_bins=52)
    y_all = np.concatenate([read_split("train")[1], read_split("test")[1]])
    inside = (y_all[:, 0] > 1000) & (y_all[:, 0] <= 1200)
    # normal splits = the full splits without the region; ood_val from train + val, ood_test from test
    for idx, ref in ((d.train_idx, full.train_idx), (d.val_idx, full.val_idx), (d.test_idx, full.test_idx)):
        np.testing.assert_array_equal(idx, ref[~inside[ref]])
    np.testing.assert_array_equal(d.ood_val_idx, np.sort(np.concatenate([full.train_idx, full.val_idx]))[inside[np.sort(np.concatenate([full.train_idx, full.val_idx]))]])
    np.testing.assert_array_equal(d.ood_test_idx, full.test_idx[inside[full.test_idx]])
    assert len(d.ood_val_idx) + len(d.ood_test_idx) == inside.sum()
    # scaler on train + val without the region; labels round-trip to original units
    np.testing.assert_allclose(d.scaler.mean, y_all[np.concatenate([d.train_idx, d.val_idx])].mean(0))
    np.testing.assert_allclose(d.scaler.inverse_mu(d.y_ood_test.astype(np.float64)), y_all[d.ood_test_idx], rtol=1e-5, atol=1e-4)
    assert set(d.eval_splits()) == {"val", "test", "ood_val", "ood_test"} and set(full.eval_splits()) == {"val", "test"}
    with pytest.raises(ValueError, match="grouped"):
        load_dataset(holdout=region)


@needs_data
def test_run_with_holdout_writes_ood_predictions(tmp_path):
    """End to end on CPU: tiny network, 256 training spectra, 1 epoch."""
    import json

    from source_jax.run import main

    cfg = tmp_path / "config.toml"
    cfg.write_text(
        '[data]\nn_train = 256\nholdout = {label = "planet_temp", low = 2000.0, high = 1e9}\n'
        "[model]\nbase_channels = 4\nfc_enc_hidden_dims = [8]\nfeature_heads_dims = [8]\ndropout = 0.0\n"
        "[train]\nn_members = 2\nepochs = 1\nwarmup_epochs = 1\nbatch_size = 64\n"
    )
    main(["--config", str(cfg), "--out", str(tmp_path / "out")])
    out = tmp_path / "out"
    res = json.loads((out / "config_resolved.json").read_text())
    assert res["data"]["holdout"]["low"] == 2000.0 and res["n_train"] == 256
    for split in ("val", "test", "ood_val", "ood_test"):
        z = np.load(out / f"predictions_{split}.npz")
        assert z["predictions"].shape == (2, res["n_eval"][split], 6, 2)
        assert (split.startswith("ood")) == bool((z["labels"][:, 0] > 2000).all())
    assert not (out / "checkpoint").exists()
