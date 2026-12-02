"""Trainer: schedule equals PyTorch, beta=0 gives no repulsion gradient, a tiny run learns."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from source.training.optimizers import compute_cosine_decay
from source_jax.data import Dataset, LabelScaler
from source_jax.models.cnn import CNNConfig
from source_jax.train import (
    TrainConfig,
    cosine_decay_factor,
    init_ensemble,
    loss_fn,
    predict,
    train,
)

SMALL = CNNConfig(base_channels=8, fc_enc_hidden_dims=(16,), feature_heads_dims=(12,), dropout=0.0)


def test_schedule_matches_pytorch():
    for e in range(160):
        a = cosine_decay_factor(e, 3, 130, 15, 1.5, 0.6)
        b = compute_cosine_decay(e, 3, 130, 15, 1.5, 0.6)
        assert abs(a - b) <= 1e-12 * max(1.0, abs(b)), (e, a, b)


def _batch(b=16, seed=0):
    rng = np.random.default_rng(seed)
    x = (1 + 0.3 * rng.standard_normal((b, 51))).astype(np.float32)
    y = rng.standard_normal((b, 6)).astype(np.float32)
    return jnp.asarray(x), jnp.asarray(y)


def _grads(beta, space="mu", m=4):
    cfg = TrainConfig(n_members=m, beta=beta, repulsion_space=space)
    models, states = init_ensemble(SMALL, m, jax.random.PRNGKey(0))
    params, static = eqx.partition(models, eqx.is_inexact_array)
    x, y = _batch()
    keys = jax.random.split(jax.random.PRNGKey(1), m)
    return jax.grad(lambda p: loss_fn(p, static, states, x, y, keys, cfg, 100)[0])(params)


def test_beta_zero_equals_independent_members():
    """beta = 0: the stacked gradient of member i equals the gradient of its own NLL."""
    g0 = _grads(0.0)
    models, states = init_ensemble(SMALL, 4, jax.random.PRNGKey(0))
    x, y = _batch()
    keys = jax.random.split(jax.random.PRNGKey(1), 4)
    from source_jax.losses import gaussian_nll

    i = 2
    mi = jax.tree_util.tree_map(lambda a: a[i] if eqx.is_array(a) else a, models)
    si = jax.tree_util.tree_map(lambda a: a[i], states)

    def lone(m):
        (mu, s2), _ = m(x, si, key=keys[i], inference=False)
        return gaussian_nll(mu, s2, y)

    gi = eqx.filter_grad(lone)(mi)
    np.testing.assert_allclose(g0.heads[0][0].weight[i], gi.heads[0][0].weight, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(g0.convs[1].weight[i], gi.convs[1].weight, rtol=1e-4, atol=1e-6)


def test_beta_positive_changes_gradients():
    for space in ("mu", "mu_logs2", "loglik"):
        g0, g1 = _grads(0.0, space), _grads(1e3, space)
        assert not np.allclose(g0.heads[0][-1].weight, g1.heads[0][-1].weight)


def _toy_dataset(n=512, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.standard_normal((n, 6)).astype(np.float32)
    base = np.linspace(0, 1, 51, dtype=np.float32)
    x = 1 + 0.1 * (y[:, :1] * base + y[:, 1:2] * base**2) + 0.01 * rng.standard_normal((n, 51))
    x = x.astype(np.float32)
    sc = LabelScaler(mean=np.zeros(6), var=np.ones(6))
    return Dataset(x[:384], y[:384], x[384:], y[384:], x[384:], y[384:], sc,
                   np.arange(384), np.arange(384, n))


def test_tiny_ensemble_training_runs_and_learns():
    data = _toy_dataset()
    cfg = TrainConfig(n_members=3, epochs=6, batch_size=32, warmup_epochs=1, beta=1.0)
    res = train(data, SMALL, cfg, verbose=False)
    h = res.history
    assert np.mean(h[-1]["val_nll"]) < np.mean(h[0]["val_nll"])
    mu, s2 = predict(res.models, res.states, data.x_test)
    assert mu.shape == (3, 128, 6) and (s2 > 0).all()
    assert (res.best_epoch >= 0).all()


def test_global_sigma_head_does_not_change_member_gradients():
    """The head's loss uses sg(mu_bar): member gradients equal those without the head; the head gets gradients."""
    m = 3
    models, states = init_ensemble(SMALL, m + 1, jax.random.PRNGKey(0))
    params, static = eqx.partition(models, eqx.is_inexact_array)
    x, y = _batch()
    keys = jax.random.split(jax.random.PRNGKey(1), m + 1)
    cfg_head = TrainConfig(n_members=m, global_sigma=True)
    g_head = jax.grad(lambda p: loss_fn(p, static, states, x, y, keys, cfg_head, 100)[0])(params)

    take = lambda t: jax.tree_util.tree_map(lambda a: a[:m] if eqx.is_array(a) else a, t)  # noqa: E731
    p_m, s_m = take(params), take(states)
    g_plain = jax.grad(lambda p: loss_fn(p, static, s_m, x, y, keys[:m], TrainConfig(n_members=m), 100)[0])(p_m)
    np.testing.assert_allclose(g_head.heads[1][0].weight[:m], g_plain.heads[1][0].weight, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(g_head.convs[0].weight[:m], g_plain.convs[0].weight, rtol=1e-4, atol=1e-5)
    assert float(jnp.abs(g_head.heads[1][-1].weight[m]).max()) > 0
    # the head's mu output gets no gradient (row 0 of the last layer), its sigma output does (row 1)
    assert float(jnp.abs(g_head.heads[1][-1].weight[m, 0]).max()) == 0.0


def test_tiny_run_with_global_sigma_head():
    data = _toy_dataset()
    cfg = TrainConfig(n_members=2, epochs=3, batch_size=32, warmup_epochs=1, global_sigma=True)
    res = train(data, SMALL, cfg, verbose=False)
    assert len(res.history[-1]["val_nll"]) == 3 and len(res.best_epoch) == 3
    mu, s2 = predict(res.models, res.states, data.x_test)
    assert mu.shape == (3, 128, 6) and (s2 > 0).all()


def test_fsync_paths(tmp_path):
    from source_jax.train import fsync_paths

    a, b = tmp_path / "a.txt", tmp_path / "sub" / "b.npz"
    b.parent.mkdir()
    a.write_text("x")
    b.write_bytes(b"y")
    fsync_paths(a, b)  # must not raise; directories are synced too
    assert a.read_text() == "x" and b.read_bytes() == b"y"


def _leaves_equal(a, b):
    la = [x for x in jax.tree_util.tree_leaves(a) if eqx.is_array(x)]
    lb = [x for x in jax.tree_util.tree_leaves(b) if eqx.is_array(x)]
    assert len(la) == len(lb)
    for x, y in zip(la, lb):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_checkpoint_resume_equals_uninterrupted(tmp_path):
    """Crash after epoch 3 (checkpoint after epoch 1 and 3), resume: same models, best epochs and history."""
    import json

    from source_jax.train import find_checkpoint

    data = _toy_dataset()
    cfg = TrainConfig(n_members=2, epochs=6, batch_size=32, warmup_epochs=1, beta=1.0, global_sigma=True,
                      checkpoint_every=2)
    ref = train(data, SMALL, cfg, verbose=False)

    ck, log = tmp_path / "ckpt", tmp_path / "history.jsonl"
    train(data, SMALL, cfg, verbose=False, ckpt_dir=ck, log_path=log, stop_after=5)  # "dies" during epoch 5
    assert json.loads((ck / "state.json").read_text())["epoch"] == 3
    with open(log, "a") as f:
        f.write('{"epoch": 4, "trunc')  # a crash can truncate the last line
    res = train(data, SMALL, cfg, verbose=False, ckpt_dir=ck, log_path=log)
    _leaves_equal((ref.models, ref.states), (res.models, res.states))
    np.testing.assert_array_equal(ref.best_epoch, res.best_epoch)
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["epoch"] for r in recs] == list(range(6))
    np.testing.assert_allclose([r["val_nll"] for r in recs], [r["val_nll"] for r in ref.history])

    # crash between the two renames of save_checkpoint: only <ckpt>.old is complete
    ck.rename(tmp_path / "ckpt.old")
    assert find_checkpoint(ck) == tmp_path / "ckpt.old"
    res2 = train(data, SMALL, cfg, verbose=False, ckpt_dir=ck)
    _leaves_equal((ref.models, ref.states), (res2.models, res2.states))


def test_checkpoint_rejects_other_config(tmp_path):
    import pytest

    data = _toy_dataset()
    cfg = TrainConfig(n_members=2, epochs=4, batch_size=32, warmup_epochs=1, checkpoint_every=1)
    train(data, SMALL, cfg, verbose=False, ckpt_dir=tmp_path / "ck", stop_after=2)
    with pytest.raises(ValueError, match="different train config"):
        train(data, SMALL, TrainConfig(**{**cfg.__dict__, "beta": 5.0}), verbose=False, ckpt_dir=tmp_path / "ck")


def test_eval_every_same_training_fewer_evaluations(tmp_path):
    """eval_every only thins out validation: same final weights (selection 'last'), records at the evaluated epochs,
    best epochs among them, and resume from a checkpoint taken between evaluations gives the same result."""
    import json

    from source_jax.train import _ckpt_cfg

    data = _toy_dataset()
    base = dict(n_members=2, epochs=7, batch_size=32, warmup_epochs=1, beta=1.0)
    every = TrainConfig(**base, eval_every=3, checkpoint_every=2)
    ref_last = train(data, SMALL, TrainConfig(**base, selection="last"), verbose=False)
    res_last = train(data, SMALL, TrainConfig(**base, selection="last", eval_every=3), verbose=False)
    _leaves_equal((ref_last.models, ref_last.states), (res_last.models, res_last.states))

    res = train(data, SMALL, every, verbose=False)
    assert [r["epoch"] for r in res.history] == [2, 5, 6]
    assert set(res.best_epoch.tolist()) <= {2, 5, 6}

    ck, log = tmp_path / "ckpt", tmp_path / "history.jsonl"
    train(data, SMALL, every, verbose=False, ckpt_dir=ck, log_path=log, stop_after=4)  # checkpoint after epoch 3
    assert json.loads((ck / "state.json").read_text())["epoch"] == 3
    res2 = train(data, SMALL, every, verbose=False, ckpt_dir=ck, log_path=log)
    _leaves_equal((res.models, res.states), (res2.models, res2.states))
    assert [json.loads(line)["epoch"] for line in log.read_text().splitlines()] == [2, 5, 6]

    # checkpoints written before eval_every existed (no such key) still resume at the default
    assert "eval_every" not in _ckpt_cfg(TrainConfig(**base)) and _ckpt_cfg(every)["eval_every"] == 3


def test_constant_lr_schedule(tmp_path):
    """lr_schedule = "constant": the cosine warmup (epoch 0 -> 0), then lr. The cosine default is unchanged, old checkpoints
    (no lr_schedule key) still resume, a cosine checkpoint does not resume a constant run, and an unknown name fails before training."""
    import pytest

    from source_jax.train import _ckpt_cfg, lr_for_epoch

    const = TrainConfig(lr=3e-4, warmup_epochs=3, epochs=50, lr_schedule="constant")
    assert [lr_for_epoch(const, e) for e in range(6)] == pytest.approx([0.0, 1e-4, 2e-4, 3e-4, 3e-4, 3e-4])
    assert lr_for_epoch(const, 49) == 3e-4
    cos = TrainConfig(lr=1e-3, epochs=130)
    assert cos.lr_schedule == "cosine_restarts"
    for e in range(140):
        assert lr_for_epoch(cos, e) == 1e-3 * cosine_decay_factor(e, 3, 130, 15, 1.5, 0.6)

    assert "lr_schedule" not in _ckpt_cfg(cos) and _ckpt_cfg(const)["lr_schedule"] == "constant"
    data = _toy_dataset()
    base = dict(n_members=2, epochs=4, batch_size=32, warmup_epochs=1, checkpoint_every=1)
    train(data, SMALL, TrainConfig(**base), verbose=False, ckpt_dir=tmp_path / "ck", stop_after=2)
    with pytest.raises(ValueError, match="different train config"):
        train(data, SMALL, TrainConfig(**base, lr_schedule="constant"), verbose=False, ckpt_dir=tmp_path / "ck")
    with pytest.raises(ValueError, match="lr_schedule"):
        train(data, SMALL, TrainConfig(**base, lr_schedule="cosine"), verbose=False)


def test_constant_lr_run_learns():
    data = _toy_dataset()
    cfg = TrainConfig(n_members=2, epochs=6, batch_size=32, warmup_epochs=1, lr_schedule="constant", selection="last")
    res = train(data, SMALL, cfg, verbose=False)
    assert [r["lr"] for r in res.history] == [0.0] + [cfg.lr] * 5
    assert np.mean(res.history[-1]["val_nll"]) < np.mean(res.history[0]["val_nll"])


def test_constant_decay_schedule():
    """Warmup, constant, then linear decay over round(decay_frac * epochs) epochs to lr / (D + 1) at the last epoch."""
    import pytest

    from source_jax.train import _ckpt_cfg, lr_for_epoch

    cfg = TrainConfig(lr=1e-4, warmup_epochs=3, epochs=150, lr_schedule="constant_decay", decay_frac=0.25)  # D = 38: decay from epoch 112
    lrs = np.array([lr_for_epoch(cfg, e) for e in range(150)])
    np.testing.assert_allclose(lrs[:3], [0.0, 1e-4 / 3, 2e-4 / 3])
    np.testing.assert_allclose(lrs[3:112], 1e-4)
    np.testing.assert_allclose(lrs[112:], 1e-4 * np.arange(38, 0, -1) / 39)
    assert np.all(np.diff(lrs[111:]) < 0) and lrs[-1] == pytest.approx(1e-4 / 39)
    assert _ckpt_cfg(cfg)["decay_frac"] == 0.25
    assert "decay_frac" not in _ckpt_cfg(TrainConfig(lr_schedule="constant", decay_frac=0.1))
    assert "decay_frac" not in _ckpt_cfg(TrainConfig())
