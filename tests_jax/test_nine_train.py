"""Slice 019: rejected updates (P3), ways to continue a run (P4), resume = uninterrupted run (P6), rescue."""

import json
import shutil
import tomllib
from dataclasses import asdict, fields, replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from source_jax.binning.model import SetConfig
from source_jax.platon_sim import batches as B
from source_jax.platon_sim import train as T

from . import nine
from .conftest import REPO

NOISE = B.NoiseConfig()
TINY = T.TrainConfig(n_train=60, n_val=24, n_members=2, steps=12, batch_size=20, classes=((64, 16), (2048, 4)), pool_size=300, warmup=2, eval_every=4, checkpoint_every=3, ema_decay=0.9)
MODEL = nine.model_config("deepsets")
DBS = nine.database(60, 0), nine.database(24, 1)


def run(out, tcfg=TINY, model=MODEL, noise=NOISE, log=lambda *_: None, **kw):
    return T.train(model, tcfg, noise, out, dbs=DBS, log=log, **kw)


def leaves(t):
    return [np.asarray(a) for a in jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_array))]


def equal(a, b):
    return len(leaves(a)) == len(leaves(b)) and all(np.array_equal(x, y) for x, y in zip(leaves(a), leaves(b)))


def state(out):
    """Last checkpoint: (step, bytes of the state file)."""
    st = json.loads((out / "ckpt/state.json").read_text())
    return st["step"], (out / f"ckpt/state_{st['step']}.eqx").read_bytes()


def history(out):
    return [{k: v for k, v in json.loads(x).items() if k != "time_s"} for x in (out / "history.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def parent(tmp_path_factory):
    out = tmp_path_factory.mktemp("parent") / "out"
    assert run(out) is not None
    return out


# ------------------------------------------------------------------------------------------------ P3

@pytest.mark.parametrize("members", (1, 2))
def test_p3_rejected_update_changes_nothing(members):
    models = T.init_ensemble(MODEL, members, jax.random.PRNGKey(0))
    params = lambda m: eqx.filter(m, eqx.is_inexact_array)  # noqa: E731
    opt = optax.adamw(1e-2, weight_decay=1e-2)
    f = T.make_apply_fn(opt, 1.0, 0.9)

    def grads(k):
        keys = iter(jax.random.split(jax.random.PRNGKey(k), 200))
        return jax.tree_util.tree_map(lambda a: 0.01 * jax.random.normal(next(keys), a.shape), params(models))

    fine = jnp.zeros(members)
    s = models, opt.init(params(models)), params(models)
    for k in (1, 2):
        *s, _, ok = f(*s, grads(k), fine)
        assert ok.all()
    member = lambda t, k: [a[k] for a in leaves(t) if a.ndim]  # noqa: E731
    nan = jax.tree_util.tree_map(lambda a: a.at[0].set(jnp.nan), grads(3))
    one = grads(3)                                                             # a single bad number is enough
    one = eqx.tree_at(lambda g: g.rho.layers[0].bias, one, one.rho.layers[0].bias.at[0, 0].set(jnp.inf))
    clean = f(*s, grads(3), fine)
    for g, loss in ((nan, fine), (one, fine), (grads(3), fine.at[0].set(jnp.nan))):
        *new, _, ok = f(*s, g, loss)
        assert ok.tolist() == [False, True][:members]
        assert all(np.array_equal(a, b) for a, b in zip(member(new, 0), member(s, 0)))
        if members == 2:
            assert all(np.array_equal(a, b) for a, b in zip(member(new, 1), member(clean[:3], 1)))
        assert all(int(a) == int(b) for a, b in zip([a for a in leaves(new) if not a.ndim], [a for a in leaves(clean[:3]) if not a.ndim]))   # the step count goes on
    *after, _, ok = f(*new, grads(4), fine)
    assert ok.all() and all(np.isfinite(a).all() for a in leaves(after)) and not np.array_equal(member(after, 0)[0], member(new, 0)[0])


class BadStep(B.Steps):
    """One spectrum with NaN in one micro-batch of step 6."""
    def step(self, s):
        m = super().step(s)
        if s == 6:
            m[0]["y"][0, 0] = np.nan
        return m


def test_p3_one_bad_micro_batch(tmp_path):
    with pytest.raises(RuntimeError, match="rejected since step 5"):
        run(tmp_path / "a", make_steps=BadStep)
    assert history(tmp_path / "a")[-1]["rejected"] == [[6, 0], [6, 1]]
    seen = {}
    for name, kw in (("ok", {}), ("bad", dict(make_steps=BadStep))):
        t = replace(TINY, max_rejected=1.0, eval_every=6, checkpoint_every=1)
        for stop in (5, 6):
            run(tmp_path / f"{name}{stop}", t, stop_at=stop, **kw)
            st = json.loads((tmp_path / f"{name}{stop}/ckpt/state.json").read_text())
            models = T.init_ensemble(MODEL, 2, jax.random.PRNGKey(0))
            seen[name, stop] = leaves(eqx.tree_deserialise_leaves(tmp_path / f"{name}{stop}/ckpt/state_{st['step']}.eqx", (models,))[0])
    same = lambda a, b: all(np.array_equal(x, y) for x, y in zip(seen[a], seen[b]))  # noqa: E731
    assert same(("ok", 5), ("bad", 5)) and same(("bad", 5), ("bad", 6)) and not same(("ok", 5), ("ok", 6))


# ------------------------------------------------------------------------------------------------ P4, P6

def test_resume_is_the_uninterrupted_run(parent, tmp_path):
    """Stopped between two evaluations, crashed after a checkpoint, stopped again: files, history and result bit for bit."""
    out = tmp_path / "out"
    assert run(out, stop_at=5) is None and state(out)[0] == 5
    assert run(out, resume=True, stop_after=8) is None and state(out)[0] == 6
    with (out / "history.jsonl").open("a") as f:
        f.write('{"step": 8, "val')
    final = run(out, resume=True)
    assert state(out) == state(parent) and history(out) == history(parent)
    assert equal(final, T.load(parent)[0]) and (out / "ensemble_last.eqx").read_bytes() == (parent / "ensemble_last.eqx").read_bytes()
    with pytest.raises(FileExistsError):
        run(out)
    h = history(parent)
    assert [r["step"] for r in h] == [4, 8, 12] and all(set(r["val"]) == set(r["train_ema"]) for r in h)
    r = json.loads((parent / "result.json").read_text())
    assert r["best"][r["selected"]]["nll"] == min(x[k]["nll"] for x in h for k in ("val", "val_ema"))


def other(v):
    if isinstance(v, bool):
        return not v
    if isinstance(v, (int, float)):
        return v + 1
    return v + "x" if isinstance(v, str) else [*v, 1]


def test_p4_every_field_is_compared(parent):
    """Each field changed on its own, or missing, for the three ways to continue."""
    c = json.loads((parent / "config.json").read_text())
    assert set(c["model"]) == {f.name for f in fields(MODEL)} and set(c["train"]) == {f.name for f in fields(TINY)} and set(c["noise"]) == set(asdict(NOISE))
    assert json.loads((parent / "ckpt/state.json").read_text())["config"] == c
    parts = ("model", "train", "noise", "outputs", "data")
    changed = lambda p, k, v: json.loads(json.dumps(c)) | {p: {**c[p], k: v}}  # noqa: E731
    n = 0
    for p in parts:
        for k, v in c[p].items():
            new = changed(p, k, other(v) if not isinstance(v, dict) else {**v, "extra": 1})
            missing = json.loads(json.dumps(c))
            del missing[p][k]
            name = f"{p}.{k}"
            for free in (T.RESUME_FREE, T.BRANCH_FREE):
                assert (name in T.differences(c, new, free)[0]) == (name not in free) and name in T.differences(missing, c, free)[0]
            assert (name in T.differences(c, new, parts=("model", "outputs"))[0]) == (p in ("model", "outputs"))
            n += 1
    assert n > 80 and T.differences(c, c) == ({}, {}) and "fixed_seeds" in T.differences(c, c | dict(fixed_seeds=[1]))[0]
    assert T.RESUME_FREE == {"train.checkpoint_every"}


def test_p4_resume_refuses(parent, tmp_path):
    out = tmp_path / "moved"
    shutil.copytree(parent, out)
    for kw in (dict(tcfg=replace(TINY, eval_every=6)), dict(tcfg=replace(TINY, lr=1e-3)), dict(model=replace(MODEL, asinhc_centre=5.0)), dict(model=replace(MODEL, min_diag=0.01)),
               dict(noise=replace(NOISE, p_shaped=0.4))):
        with pytest.raises(ValueError, match="resume: these settings differ"):
            run(out, resume=True, **kw)
    assert state(out) == state(parent)
    assert run(out, replace(TINY, checkpoint_every=5), resume=True) is not None      # another directory and interval are fine
    st = json.loads((out / "ckpt/state.json").read_text())
    del st["config"]["model"]["c_ref"]
    (out / "ckpt/state.json").write_text(json.dumps(st))
    with pytest.raises(ValueError, match="c_ref.*MISSING"):
        run(out, resume=True)


def test_p4_init_from(parent, tmp_path):
    t = replace(TINY, init_from=str(parent), lr=1e-3, seed=5, batch_size=16)
    seen = []

    class Spy(B.Steps):
        def __init__(self, *a):
            super().__init__(*a)
            seen.append(self.stream)

    out = tmp_path / "a"
    assert run(out, t, stop_at=1, make_steps=Spy) is None and seen == [1]             # other batches than the parent's
    c = json.loads((out / "config.json").read_text())["parent"]
    assert c["kind"] == "init_from" and c["changes"]["train.lr"] == [2e-3, 1e-3] and set(c["changes"]) == {f"train.{k}" for k in ("lr", "seed", "batch_size", "init_from")}
    models, start = T.init_ensemble(MODEL, 2, jax.random.PRNGKey(0)), T.load(parent)[0]
    opt = optax.adamw(T.schedule(t), weight_decay=t.weight_decay)
    p = eqx.filter(models, eqx.is_inexact_array)
    like = (models, opt.init(p), p, (models, opt.init(p), p))
    good = eqx.tree_deserialise_leaves(out / "ckpt/state_1.eqx", like)[3]             # rescue snapshot = the state before step 1
    assert equal(good[0], start) and equal(good[2], eqx.filter(start, eqx.is_inexact_array)) and equal(good[1], opt.init(eqx.filter(start, eqx.is_inexact_array)))
    assert run(out, t, resume=True, make_steps=Spy) is not None and seen == [1, 1]
    for name, tc, mc in (("m", t, replace(MODEL, loga_scale=3.0)), ("d", t, replace(MODEL, min_diag=0.01)), ("n", replace(t, n_members=1), MODEL)):
        with pytest.raises(ValueError, match="init_from: these settings differ"):
            run(tmp_path / name, tc, mc)
        assert not (tmp_path / name).exists()
    (tmp_path / "old").mkdir()
    (tmp_path / "old/ensemble.eqx").write_bytes((parent / "ensemble.eqx").read_bytes())
    with pytest.raises(ValueError, match="no saved configuration"):
        run(tmp_path / "x", replace(t, init_from=str(tmp_path / "old")))
    with pytest.raises(ValueError, match="exclude"):
        replace(t, branch_from="x", branch_steps=1)


def test_p4_branch_from(parent, tmp_path):
    src = tmp_path / "src"
    assert run(src, stop_at=7) is None
    t = replace(TINY, branch_from=str(src), branch_steps=6, lr_final=1e-6, eval_every=3)
    lr = T.branch_schedule(TINY, 7, 6, 1e-6)
    assert float(lr(7)) == float(T.schedule(TINY)(7)) and float(lr(13)) == pytest.approx(1e-6, rel=1e-4) and float(lr(3)) == float(T.schedule(TINY)(3))
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    assert run(whole, t) is not None
    assert (whole / "branch_origin/state_7.eqx").read_bytes() == (src / "ckpt/state_7.eqx").read_bytes()      # the full state, bit for bit
    c = json.loads((whole / "config.json").read_text())
    assert c["parent"]["step"] == 7 and set(c["parent"]["changes"]) == {f"train.{k}" for k in ("branch_from", "branch_steps", "lr_final", "eval_every")} and c["stream"] == 0
    assert [r["step"] for r in history(whole)] == [9, 12, 13]
    assert run(parts, t, stop_at=10) is None
    run(src, resume=True)                                                             # the parent goes on, the branch keeps its copy
    assert run(parts, t, resume=True) is not None
    assert state(parts) == state(whole) and history(parts) == history(whole)
    for name, tc, kw in (("wd", replace(t, weight_decay=0.0), {}), ("lr", replace(t, lr=1e-3), {}), ("ema", replace(t, ema_decay=0.5), {}), ("seed", replace(t, seed=1), {}),
                         ("cap", replace(t, nll_q_cap=20.0), {}), ("batch", replace(t, batch_size=21), {}), ("noise", t, dict(noise=replace(NOISE, curve_sd=0.5))), ("model", t, dict(model=replace(MODEL, a_abs=1e-6)))):
        with pytest.raises(ValueError, match="branch_from: these settings differ"):
            run(tmp_path / name, tc, **kw)
    with pytest.raises(ValueError, match="branch of a branch"):
        run(tmp_path / "bb", replace(t, branch_from=str(whole), eval_every=3))


# ------------------------------------------------------------------------------------------------ rescue

def test_rescue_with_one_member(tmp_path, monkeypatch):
    assert T.sick_members([1.0], [0.5], 1.0).tolist() == [False] and T.sick_members([1.6], [0.5], 1.0).tolist() == [True]
    assert T.sick_members([np.nan, 3.0], [0.0, np.inf], 1.0).tolist() == [True, False]
    real, calls = T.score, []

    def score(models, micro):
        r = real(models, micro)
        calls.append(leaves(models))
        if len(calls) == 5:                                                           # first score of the second evaluation: pretend the member broke down
            r = r | dict(nll=1e9, nll_members=[1e9])
        return r

    monkeypatch.setattr(T, "score", score)
    run(tmp_path / "a", replace(TINY, n_members=1, checkpoint_every=0))
    h = history(tmp_path / "a")
    assert "rescue" not in h[0] and h[1]["rescue"]["members"] == [0] and h[1]["val"]["nll"] == h[0]["val"]["nll"] and "rescue" not in h[2]
    assert all(np.array_equal(a, b) for a, b in zip(calls[5], calls[0])) and not all(np.array_equal(a, b) for a, b in zip(calls[4], calls[0]))
    assert json.loads((tmp_path / "a/result.json").read_text())["rescues"] == [1]


def test_one_run_per_directory(parent, tmp_path):
    """Slice 020: a second training on the same directory is refused, a leftover checkpoint too; a refused start leaves nothing behind."""
    out = tmp_path / "out"
    with T._locked(out):
        with pytest.raises(RuntimeError, match="another training"):
            run(out)
        assert [p.name for p in out.iterdir()] == [".lock"]
    assert not out.exists()
    shutil.copytree(parent / "ckpt", out / "ckpt")             # config.json lost: refused, and with --resume still compared with the checkpoint
    with pytest.raises(FileExistsError):
        run(out)
    with pytest.raises(ValueError, match="resume: these settings differ"):
        run(out, replace(TINY, lr=1e-3), resume=True)
    assert state(out) == state(parent)
    with pytest.raises(ValueError):
        run(tmp_path / "new", replace(TINY, n_train=61))
    assert not (tmp_path / "new").exists()


class LateBadStep(B.Steps):
    def step(self, s):
        out = super().step(s)
        if s == 10:
            out[0]["y"] = np.full_like(out[0]["y"], np.nan)
        return out


def test_rejected_limit_in_a_short_last_window(tmp_path):
    """Slice 020: 12 steps, evaluation every 9: one bad step (2 members) in the last window of 3 is below the limit of 0.12 x 9 x 2 = 2.16 updates (before: 2 of 6 = 33 % stopped it)."""
    t = replace(TINY, eval_every=9, max_rejected=0.12)
    assert run(tmp_path / "a", t, make_steps=LateBadStep) is not None
    assert history(tmp_path / "a")[-1]["rejected"] == [[10, 0], [10, 1]]
    with pytest.raises(RuntimeError, match="rejected since step 10"):
        run(tmp_path / "b", replace(t, max_rejected=0.1), make_steps=LateBadStep)


def test_loss_falls(tmp_path):
    """It learns: from the untrained network to below the prior's score would take longer; here the validation score must drop clearly."""
    run(tmp_path / "a", replace(TINY, n_members=1, steps=150, eval_every=50, checkpoint_every=0, batch_size=40, warmup=10))
    h = history(tmp_path / "a")
    assert h[-1]["val"]["nll"] < h[0]["val"]["nll"] and not any(r["rejected"] for r in h)


def test_command_line(tmp_path):
    """Files as written by ``generate`` -> config.toml -> stop, resume -> the same result as from memory."""
    for name, db, sizes in (("train", DBS[0], (35, 25)), ("val", DBS[1], (24,))):
        d, a = tmp_path / name, 0
        d.mkdir()
        for i, n in enumerate(sizes):
            np.savez(d / f"shard_{i:05d}.npz", depth=db.packed[a:a + n], offset=db.offset[a:a + n], step=db.step[a:a + n], theta=db.theta[a:a + n])
            a += n
        (d / "meta.json").write_text(json.dumps(dict(config=dict(planet_ranges=dict(T=[300, 3000]), log_x={g[4:]: [-9, -3] for g in nine.NAMES[1:]}), platon_commit="test",
                                                     param_names=nine.NAMES, edges_um=db.edges.tolist())))
    small = B.Database.load(tmp_path / "train", 40)
    assert np.array_equal(small.packed, DBS[0].packed[:40]) and np.array_equal(small.low, DBS[0].low) and np.array_equal(small.high, DBS[0].high)
    with pytest.raises(ValueError, match="only 60"):
        B.Database.load(tmp_path / "train", 61)
    show = lambda v: json.dumps(v)  # noqa: E731
    text = "[model]\n" + "".join(f"{k} = {show(v)}\n" for k, v in nine.SMALL.items()) + "[train]\n"
    text += "".join(f"{k} = {show(v)}\n" for k, v in asdict(TINY).items() if k not in ("train_data", "val_data", "eval_every"))
    text += f'train_data = "{tmp_path}/train"\nval_data = "{tmp_path}/val"\n[noise]\np_shaped = 0.5\n'
    (tmp_path / "config.toml").write_text(text)
    args = ["--config", str(tmp_path / "config.toml"), "--set", "train.eval_every=4"]
    with pytest.raises(SystemExit) as e:
        T.main([*args, "--stop-at", "5"])
    assert e.value.code == 3
    T.main([*args, "--resume"])
    whole = run(tmp_path / "memory")
    assert equal(T.load(tmp_path / "out")[0], whole) and history(tmp_path / "out") == history(tmp_path / "memory")


def test_config_of_the_run():
    """The config of slice 019: only known fields, the measured constants, padding for all lengths."""
    c = tomllib.loads((REPO / "runs/2026_12_23_nine_gas_training/config.toml").read_text())
    m = T.set_config(SetConfig(**c["model"]), 10, (0.2, 29.01))
    assert T.TrainConfig(**c["train"]).batch_size == 512 and B.NoiseConfig(**c["noise"]) == NOISE
    assert m.signed_norm and m.safe_padding and m.min_diag == 0.001 and m.asinhc_centre != 0 and m.loga_centre != 0 and m.snr_sigma_ref != SetConfig().snr_sigma_ref
