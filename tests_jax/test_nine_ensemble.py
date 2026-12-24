"""Slice 019: single networks combined into an ensemble; moments and quantiles of the mixture."""

import json
from dataclasses import replace

import numpy as np
import pytest

from source_jax.platon_sim import batches as B
from source_jax.platon_sim import density, ensemble
from source_jax.platon_sim import train as T

from . import nine

TINY = T.TrainConfig(n_train=60, n_val=24, n_members=1, steps=4, batch_size=20, classes=((64, 16), (2048, 4)), pool_size=300, warmup=2, eval_every=2, checkpoint_every=2, ema_decay=0.9)


def test_combined_equals_single_networks(tmp_path):
    dbs, noise = (nine.database(60, 0), nine.database(24, 1)), B.NoiseConfig()
    for name, kw in (("a", {}), ("b", dict(seed=1)), ("same_seed", {}), ("other_lr", dict(seed=2, lr=1e-3))):
        T.train(nine.model_config("settransformer"), replace(TINY, **kw), noise, tmp_path / name, dbs=dbs, log=lambda *_: None)
    ensemble.combine(tmp_path / "ab", [tmp_path / "a", tmp_path / "b"])
    models, config = T.load(tmp_path / "ab")
    assert config["train"]["n_members"] == 2 and json.loads((tmp_path / "ab/members.json").read_text()) == ["a", "b"]
    micro = B.fixed_set(dbs[1], 24, T.VAL_SEED, noise, TINY.classes)
    mu, L = T.predict(models, micro, 24)
    for k, name in enumerate("ab"):
        m, c = T.predict(T.load(tmp_path / name)[0], micro, 24)
        np.testing.assert_allclose(mu[k], m[0], atol=1e-5)
        np.testing.assert_allclose(L[k], c[0], atol=1e-5)
    assert np.abs(mu[0] - mu[1]).max() > 1e-3
    for bad in (["a", "a"], ["a"], ["a", "same_seed"], ["a", "other_lr"]):
        with pytest.raises(ValueError):
            ensemble.combine(tmp_path / "bad", [tmp_path / n for n in bad])
    for old in ("a", "ab"):                                    # never over a trained network or an evaluated ensemble
        with pytest.raises(FileExistsError):
            ensemble.combine(tmp_path / old, [tmp_path / "a", tmp_path / "b"])


def test_moments_and_pit_against_samples():
    rng = np.random.default_rng(3)
    mu, L = rng.normal(size=(3, 2, 4)), np.tril(rng.normal(size=(3, 2, 4, 4))) + 2 * np.eye(4)
    x, z = density.sample(rng, mu, L, 200_000), rng.normal(size=(2, 4))
    m, sd = density.moments(mu, L)
    np.testing.assert_allclose(m, x.mean(0), atol=0.03)
    np.testing.assert_allclose(sd, x.std(0), rtol=0.01)
    np.testing.assert_allclose(density.pit(mu, L, z), (x < z).mean(0), atol=0.005)
    m1, sd1 = density.moments(mu[:1], L[:1])
    np.testing.assert_allclose(m1, mu[0])
    np.testing.assert_allclose(sd1, np.sqrt((L[0] ** 2).sum(-1)))
