"""Train the binning-independent network on the nine-gas database (slice 019): T and nine gases, one Gaussian per member.

    PYTHONPATH=. $JPY -m source_jax.platon_sim.train --config runs/<run>/config.toml [--out DIR] [--set train.steps=100] [--resume] [--stop-at N]

config.toml: [model] = fields of ``SetConfig`` (encoder, sizes, normalization constants), [train] = ``TrainConfig``, [noise] = ``batches.NoiseConfig``.
Forced here (``set_config``): ten outputs, signed normalization, safe padding, bounded head, wavelength range of the database.

Data: ``batches.Steps`` (planets, layouts and noise new in every step, micro-batches by length). Warmup, cosine lr, AdamW, clipping per member, EMA.

Scores (R9; densities of ``density.py``, nats per unit prior cube, so the prior scores 0):
- ``loss_opt``: loss of the optimizer (capped above ``nll_q_cap``, weights that change during the window). Only to watch the optimization.
- ``nll_val``: uncapped, mixture of the members, the same ``n_val`` validation spectra for every run. The only score for keep_best and rescue.
- ``nll_train``: the same function on ``n_val`` fixed training planets. nll_train against nll_val shows memorized planets, nothing else.

Rejected updates (R3): if the gradient norm, the loss or a new weight of a member is not finite, its weights, Adam moments and EMA stay bit for bit;
the other members and the step count go on. Logged with the step; more than ``max_rejected`` x ``eval_every`` x members of them between two evaluations stop the run
(the same number in a shorter last window).
One training per OUT: ``OUT/.lock``. OUT with a config.json or a ckpt/ is refused without ``--resume``.
Rescue: a member whose nll_val is not finite or more than ``rescue_margin`` above its own best goes back to its last healthy evaluation.

Ways to continue (R4). config.json is written at the start and stored in every checkpoint:
- ``--resume``: the same run goes on from OUT/ckpt, bit for bit. Every field must be equal (``RESUME_FREE`` may differ; another commit only warns).
- ``init_from`` = OUT of a parent (its ensemble.eqx) or a weights file next to its config.json: only the weights, new optimizer, own schedule and batches.
  Model, outputs and number of members must be equal.
- ``branch_from`` = OUT of a parent with a checkpoint: its full state; the lr falls linearly from its value there to ``lr_final`` in ``branch_steps`` steps.
  Only ``BRANCH_FREE`` may differ. The parent's checkpoint is copied to OUT/branch_origin first. A branch of a branch is refused.
What differs from the parent is written to config.json (``parent``).

Writes OUT/config.json, history.jsonl, ckpt/, best_{raw,ema}.eqx, ensemble_last.eqx, ensemble.eqx (the best by nll_val), result.json."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import lru_cache, partial
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

jax.config.update("jax_default_matmul_precision", "highest")

from ..binning.model import SetConfig, gaussian_nll  # noqa: E402
from ..binning.train0a import _apply_set, ensemble_apply, init_ensemble, member_grad_norm, with_params  # noqa: E402
from . import batches, density  # noqa: E402
from .loader import Prefetch  # noqa: E402

RESUME_FREE = {"train.checkpoint_every"}
BRANCH_FREE = {f"train.{k}" for k in ("checkpoint_every", "eval_every", "lr_final", "branch_from", "branch_steps", "init_from")}
VAL_SEED, MEMORY_SEED = 19_001, 19_002            # layouts and noise of the fixed spectra, the same for every run


@dataclass(frozen=True)
class TrainConfig:
    train_data: str = "runs/2026_12_21_nine_gas_database/out/train"
    val_data: str = "runs/2026_12_21_nine_gas_database/out/val"
    n_train: int = 300_000                        # the first n planets of the training set
    n_val: int = 10_000                           # also the number of training planets for nll_train (the first ones)
    seed: int = 0
    n_members: int = 1
    steps: int = 100_000
    batch_size: int = 512
    classes: tuple = ((64, 256), (128, 128), (256, 64), (512, 16), (2048, 4))   # (bins up to, micro-batch); the last goes up to the longest layout
    pool_size: int = 1_000_000                    # layouts
    lr: float = 2e-3
    lr_final: float = 1e-5
    warmup: int = 500
    weight_decay: float = 1e-4
    grad_clip: float = 100.0
    ema_decay: float = 0.9999
    nll_q_cap: float = 50.0
    rescue_margin: float = 1.0
    max_rescues: int = 5                          # per member
    max_rejected: float = 1e-3
    eval_every: int = 5000
    checkpoint_every: int = 5000
    init_from: str = ""
    branch_from: str = ""
    branch_steps: int = 0

    def __post_init__(self):
        object.__setattr__(self, "classes", tuple(tuple(int(v) for v in c) for c in self.classes))
        if self.init_from and self.branch_from:
            raise ValueError("init_from and branch_from exclude each other")
        if bool(self.branch_from) != (self.branch_steps > 0):
            raise ValueError("a branch needs branch_from and branch_steps >= 1")
        if not 0 < self.warmup < self.steps or min(self.eval_every, self.n_members, self.batch_size) < 1 or self.grad_clip <= 0:
            raise ValueError("need 0 < warmup < steps, grad_clip > 0 and eval_every, n_members, batch_size >= 1")


def set_config(scfg: SetConfig, n_out: int, lam_range) -> SetConfig:
    return replace(scfg, d_out=n_out, y_mode="relative", c_weighted=True, amp_norm=True, snr_sigma=True, signed_norm=True, safe_padding=True,
                   head="bounded", oracle_fbar=False, lam_min=float(lam_range[0]), lam_max=float(lam_range[1]))


# ------------------------------------------------------------------------------------------------------------------------ configuration

def _plain(x):
    return json.loads(json.dumps(x))              # tuples as lists, as in a file


def _commit():
    git = lambda *a: subprocess.run(["git", "-C", str(Path(__file__).parent), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    return dict(commit=git("rev-parse", "HEAD"), changed_files=bool(git("status", "--porcelain", "--untracked-files=no")))


def make_config(scfg, tcfg, noise, train_db, val_db):
    """Everything that defines a run. ``code`` and ``parent`` are not compared."""
    return _plain(dict(model=asdict(scfg), train=asdict(tcfg), noise=asdict(noise),
                       outputs=dict(names=train_db.names, low=train_db.low.tolist(), high=train_db.high.tolist(), units="prior sd: (u - 1/2) sqrt(12)"),
                       data=dict(train=train_db.info, val=val_db.info), fixed_seeds=[VAL_SEED, MEMORY_SEED],
                       code=_commit() | dict(jax=jax.__version__, backend=jax.default_backend()), parent=None))


def differences(old, new, free=(), parts=("model", "train", "noise", "outputs", "data", "fixed_seeds")):
    """({field: [old, new]} not allowed, the same for allowed ones). A field that only one side has counts as different, also if it is in free."""
    def flat(c):
        out = {}
        for p in parts:
            v = c.get(p, "MISSING")
            out |= {f"{p}.{k}": w for k, w in v.items()} if isinstance(v, dict) else {p: v}
        return out
    a, b = flat(old), flat(new)
    diff = {k: [a.get(k, "MISSING"), b.get(k, "MISSING")] for k in a.keys() | b.keys() if a.get(k, "MISSING") != b.get(k, "MISSING")}
    ok = {k: v for k, v in diff.items() if k in free and "MISSING" not in v}
    return {k: v for k, v in diff.items() if k not in ok}, ok


def _refuse(bad, what):
    if bad:
        raise ValueError(f"{what}: these settings differ (there, here): {dict(sorted(bad.items()))}")


def _parent_config(path):
    if not path.exists():
        raise ValueError(f"the parent has no saved configuration ({path})")
    return json.loads(path.read_text())


# ------------------------------------------------------------------------------------------------------------------------ steps

@lru_cache(maxsize=None)                          # one compilation per process
def make_grad_fn(q_cap):
    """grad_fn(models, micro-batch) -> (gradient, loss [M]) of the *sum* of w * loss over the rows."""
    nll1 = partial(gaussian_nll, q_cap=q_cap or None)

    @eqx.filter_jit
    def grad_fn(models, b):
        def loss_fn(ms):
            mu, L = ensemble_apply(ms, b["lo"], b["hi"], b["y"], b["sigma"], b["mask"])
            nll = jax.vmap(jax.vmap(nll1), in_axes=(0, 0, None))(mu, L, b["z"]) + density.constant(b["z"].shape[-1])
            per_member = (b["w"] * nll).sum(1)
            return per_member.sum(), per_member
        (_, per_member), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(models)
        return eqx.filter(grads, eqx.is_inexact_array), per_member

    return grad_fn


def _member_where(take, a, b):
    """Leaves with the member axis from a where take [M], else from b; scalars (step counts) from a."""
    return jax.tree_util.tree_map(lambda x, y: jnp.where(take.reshape((-1,) + (1,) * (x.ndim - 1)), x, y) if eqx.is_array(x) and x.ndim else x, a, b)


def make_apply_fn(optimizer, grad_clip, ema_decay):
    """apply_fn(models, opt_state, ema, gradient, loss [M]) -> (models, opt_state, ema, gradient norm [M], accepted [M]); see R3 above."""
    @eqx.filter_jit
    def apply_fn(models, opt_state, ema, grads, loss):
        gnorm = member_grad_norm(grads)
        scale = jnp.minimum(1.0, grad_clip / (gnorm + 1e-12))
        grads = jax.tree_util.tree_map(lambda g: g * scale.reshape((-1,) + (1,) * (g.ndim - 1)), grads)
        params = eqx.filter(models, eqx.is_inexact_array)
        updates, new_opt = optimizer.update(grads, opt_state, params)
        new = eqx.apply_updates(params, updates)
        finite = jnp.stack([jnp.isfinite(a).reshape(a.shape[0], -1).all(1) for a in jax.tree_util.tree_leaves(new)]).all(0)
        ok = jnp.isfinite(gnorm) & jnp.isfinite(loss) & finite
        new_ema = jax.tree_util.tree_map(lambda e, p: ema_decay * e + (1.0 - ema_decay) * p, ema, new)
        new, new_opt, new_ema = (_member_where(ok, a, b) for a, b in ((new, params), (new_opt, opt_state), (new_ema, ema)))
        return with_params(models, new), new_opt, new_ema, gnorm, ok

    return apply_fn


ARRAYS = ("lo", "hi", "y", "sigma", "mask", "z", "w")


def step_gradient(grad_fn, models, micro):
    """Gradient and loss [M] of one step: the sum over its micro-batches."""
    total = None
    for b in micro:
        one = grad_fn(models, {k: jnp.asarray(b[k]) for k in ARRAYS})
        total = one if total is None else jax.tree_util.tree_map(jnp.add, total, one)
    return total


def schedule(tcfg: TrainConfig):
    cos = optax.cosine_decay_schedule(tcfg.lr, tcfg.steps - tcfg.warmup, alpha=tcfg.lr_final / tcfg.lr)
    return optax.join_schedules([optax.linear_schedule(0.0, tcfg.lr, tcfg.warmup), cos], [tcfg.warmup])


def branch_schedule(parent: TrainConfig, s0, n, lr_final):
    base = schedule(parent)
    lr0 = float(base(s0))
    return lambda c: jnp.where(c <= s0, base(c), lr0 + (lr_final - lr0) * jnp.clip((c - s0) / n, 0.0, 1.0))


# ------------------------------------------------------------------------------------------------------------------------ scores

@eqx.filter_jit
def _apply(models, lo, hi, y, sigma, mask):
    return ensemble_apply(models, lo, hi, y, sigma, mask)


def predict(models, micro, n):
    """(mu [M, n, d], L [M, n, d, d]) in prior-sd units, float64, in the order of the draw; dummy rows are dropped."""
    M, d = jax.tree_util.tree_leaves(eqx.filter(models, eqx.is_array))[0].shape[0], models.cfg.d_out
    mu, L = np.full((M, n, d), np.nan), np.full((M, n, d, d), np.nan)
    for b in micro:
        m, l = _apply(models, *(jnp.asarray(b[k]) for k in ARRAYS[:5]))
        r = b["real"]
        mu[:, b["rows"][r]], L[:, b["rows"][r]] = np.asarray(m)[:, r], np.asarray(l)[:, r]
    return mu, L


def score(models, micro):
    """Scores of a fixed set (``batches.fixed_set``); lower is better, the prior scores 0. ``nll`` is the selection score."""
    n = sum(int(b["real"].sum()) for b in micro)
    z, shaped = np.empty((n, micro[0]["z"].shape[1])), np.empty(n, bool)
    for b in micro:
        z[b["rows"][b["real"]]], shaped[b["rows"][b["real"]]] = b["z"][b["real"]], b["shaped"][b["real"]]
    mu, L = predict(models, micro, n)
    with np.errstate(all="ignore"):                # NaN from a member that broke down stays NaN: never the best, seen by the rescue
        nll, q = -density.log_prob(mu, L, z), density.mahalanobis2(mu, L, z)
        members = -density.log_prob_members(mu, L, z).mean(1)
        try:
            matched = float(-density.log_prob_matched(mu, L, z).mean())
        except np.linalg.LinAlgError:
            matched = float("nan")
    mean = lambda v: float(v.mean()) if len(v) else None  # noqa: E731
    return dict(nll=float(nll.mean()), nll_members=members.tolist(), nll_median=float(np.median(nll)), nll_plain=mean(nll[~shaped]), nll_shaped=mean(nll[shaped]),
                error=float(nll.std() / np.sqrt(n)), q_above_50=float((q > 50).mean()), nll_matched=matched, rmse=np.sqrt(((mu.mean(0) - z) ** 2).mean(0)).tolist())


def sick_members(nll, best, margin):
    """bool [M]: not finite, or more than margin above the member's own best (works for one member)."""
    nll = np.asarray(nll, float)
    return ~np.isfinite(nll) | (nll > np.asarray(best) + margin)


# ------------------------------------------------------------------------------------------------------------------------ checkpoints

def _write(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _save_weights(path, tree):
    tmp = path.with_name(path.name + ".tmp")
    eqx.tree_serialise_leaves(tmp, tree)
    os.replace(tmp, path)


def save_state(out, s, state, window, meta, config):
    """OUT/ckpt: state_<s>.eqx, then state.json (names it) replaced, then the older files removed: a crash leaves a complete checkpoint."""
    ck = out / "ckpt"
    ck.mkdir(exist_ok=True)
    name = f"state_{s}.eqx"
    _save_weights(ck / name, state)
    np.save(ck / f"window_{s}.npy", np.asarray(window, np.float32))
    _write(ck / "state.json", json.dumps(dict(step=s, config=config, **meta)))
    for f in ck.iterdir():
        if f.name not in (name, f"window_{s}.npy", "state.json"):
            f.unlink()


def _copy_origin(out, parent):
    """OUT/branch_origin = copy of the parent's checkpoint, state.json last (complete if it exists)."""
    dest = out / "branch_origin"
    if not (dest / "state.json").exists():
        st = json.loads((parent / "ckpt/state.json").read_text())
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent / f"ckpt/state_{st['step']}.eqx", dest / f"state_{st['step']}.eqx")
        _write(dest / "state.json", json.dumps(st))
    return dest


# ------------------------------------------------------------------------------------------------------------------------ train

@contextmanager
def _locked(out):
    """Only one training per output directory: OUT/.lock is locked until the end of the process (also after a crash). A start that is refused leaves no directory behind."""
    out.mkdir(parents=True, exist_ok=True)
    f = (out / ".lock").open("w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        raise RuntimeError(f"another training is writing to {out}") from None
    try:
        yield
    finally:
        if [p.name for p in out.iterdir()] == [".lock"]:
            (out / ".lock").unlink()
            out.rmdir()
        f.close()


def train(scfg: SetConfig, tcfg: TrainConfig, noise: batches.NoiseConfig, out: Path, **kw):
    """Returns the selected ensemble, or None if stopped (``stop_at`` step or ``should_stop()``: with a checkpoint; ``stop_after``: without, a crash in tests).
    dbs = (training, validation) ``Database`` instead of the paths of tcfg. Options: see ``_train``."""
    with _locked(Path(out)):
        return _train(scfg, tcfg, noise, Path(out), **kw)


def _train(scfg, tcfg, noise, out, *, dbs=None, log=print, resume=False, stop_at=None, should_stop=None, stop_after=None, make_steps=batches.Steps):
    if not resume and ((out / "config.json").exists() or (out / "ckpt").exists()):
        raise FileExistsError(f"{out} already holds a run (config.json or ckpt/): use --resume or another directory")
    t_load = time.time()
    tdb, vdb = dbs if dbs else (batches.Database.load(tcfg.train_data, tcfg.n_train), batches.Database.load(tcfg.val_data, tcfg.n_val))
    if len(tdb.theta) < tcfg.n_train or min(tcfg.n_train, len(vdb.theta)) < tcfg.n_val:
        raise ValueError(f"need {tcfg.n_train} training and {tcfg.n_val} validation planets, and n_train >= n_val")
    if tdb.names != vdb.names or not (np.array_equal(tdb.low, vdb.low) and np.array_equal(tdb.high, vdb.high) and np.array_equal(tdb.edges, vdb.edges)):
        raise ValueError("training and validation set have other parameters, limits or stored edges")
    scfg = set_config(scfg, len(tdb.names), (tdb.edges[0], tdb.edges[-1]))
    config = make_config(scfg, tcfg, noise, tdb, vdb)

    # what the run starts from: nothing, a parent, or its own checkpoint
    own = json.loads((out / "ckpt/state.json").read_text()) if (out / "ckpt/state.json").exists() else None
    if resume and (own or (out / "config.json").exists()):
        saved = own["config"] if own else _parent_config(out / "config.json")
        _refuse(differences(saved, config, RESUME_FREE)[0], "resume")
        config["parent"] = saved["parent"]
        if saved["code"] != config["code"]:
            log(f"WARNING: other code or backend than at the checkpoint: {saved['code']} -> {config['code']}")
    start, stream, origin, weights = 1, 0, None, None
    if tcfg.init_from and own:                     # the parent is no longer needed
        stream = own["config"]["stream"]
    elif tcfg.init_from:
        weights = Path(tcfg.init_from)
        weights = weights / "ensemble.eqx" if weights.is_dir() else weights
        parent = _parent_config(weights.parent / "config.json")
        must = differences(parent, config, parts=("model", "outputs"))[0]
        if parent["train"]["n_members"] != tcfg.n_members:
            must["train.n_members"] = [parent["train"]["n_members"], tcfg.n_members]
        _refuse(must, "init_from")
        stream = 1 + parent.get("stream", 0)      # other batches than the parent saw, also with its seed
        config["parent"] = config["parent"] or dict(kind="init_from", path=str(weights), changes=differences(parent, config, parts=("train", "noise", "data"))[0])
    out.mkdir(parents=True, exist_ok=True)
    if tcfg.branch_from:
        src = Path(tcfg.branch_from)
        have = (out / "branch_origin/state.json").exists()
        if not have and not (src / "ckpt/state.json").exists():
            raise ValueError(f"branch_from: {src} has no checkpoint with a saved configuration")
        st = json.loads(((out / "branch_origin" if have else src / "ckpt") / "state.json").read_text())
        if "config" not in st:
            raise ValueError(f"the parent has no saved configuration ({src})")
        bad, changed = differences(st["config"], config, BRANCH_FREE)
        _refuse(bad, "branch_from")
        if st["config"]["train"]["branch_from"]:
            raise ValueError("a branch of a branch is not implemented")
        origin = _copy_origin(out, src)
        stream = st["config"].get("stream", 0)
        config["parent"] = config["parent"] or dict(kind="branch_from", path=str(src), step=st["step"], changes=changed)
        s0, end = st["step"], st["step"] + tcfg.branch_steps
        sched = branch_schedule(TrainConfig(**st["config"]["train"]), s0, tcfg.branch_steps, tcfg.lr_final)
    else:
        end, sched = tcfg.steps, schedule(tcfg)
    config["stream"] = stream
    _write(out / "config.json", json.dumps(config, indent=1))

    optimizer = optax.adamw(sched, weight_decay=tcfg.weight_decay)
    models = init_ensemble(scfg, tcfg.n_members, jax.random.PRNGKey(tcfg.seed))
    if weights is not None:
        models = eqx.tree_deserialise_leaves(weights, models)
    ema = eqx.filter(models, eqx.is_inexact_array)
    opt_state = optimizer.init(ema)
    good = (models, opt_state, ema)
    member_best, rescues = [float("inf")] * tcfg.n_members, [0] * tcfg.n_members
    best = {k: dict(nll=float("inf"), step=0) for k in ("raw", "ema")}
    window, elapsed, lines = [], 0.0, []          # window: per step [loss, gradient norm, accepted] of every member since the last evaluation
    if own or origin:
        d, st = (out / "ckpt", own) if own else (origin, st)
        models, opt_state, ema, good = eqx.tree_deserialise_leaves(d / f"state_{st['step']}.eqx", (models, opt_state, ema, good))
        member_best, rescues, start = st["member_best"], st["rescues"], st["step"] + 1
        if own:
            best, elapsed = st["best"], st["elapsed_s"]
            window = list(np.load(d / f"window_{st['step']}.npy"))
            for text in (out / "history.jsonl").read_text().splitlines() if (out / "history.jsonl").exists() else []:
                try:
                    rec = json.loads(text)
                except json.JSONDecodeError:      # cut off by a crash
                    continue
                if rec["step"] <= st["step"]:
                    lines.append(text)
        log(f"{'resumed' if own else 'branch'} after step {st['step']}")
    _write(out / "history.jsonl", "".join(t + "\n" for t in lines))

    lay = batches.Layouts.draw(tdb.edges, tcfg.pool_size, (tcfg.seed, batches.LAYOUT_STREAM))
    tops = batches.class_tops(tcfg.classes, lay.n.max())
    steps = make_steps(tdb, lay, noise, tops, tcfg.batch_size, tcfg.seed, stream, tcfg.n_train)
    val = batches.fixed_set(vdb, tcfg.n_val, VAL_SEED, noise, tcfg.classes)
    memory = batches.fixed_set(tdb, tcfg.n_val, MEMORY_SEED, noise, tcfg.classes)
    log(f"data ready in {time.time() - t_load:.0f} s; length classes (bins, micro-batch) {tops}")
    grad_fn, apply_fn = make_grad_fn(tcfg.nll_q_cap), make_apply_fn(optimizer, tcfg.grad_clip, tcfg.ema_decay)
    t0 = time.time() - elapsed

    def host(w):
        return np.asarray(jax.device_get(w), np.float32).reshape(len(w), 3, tcfg.n_members)

    def checkpoint(s):
        save_state(out, s, (models, opt_state, ema, good), host(window), dict(member_best=member_best, rescues=rescues, best=best, elapsed_s=time.time() - t0), config)

    feed = Prefetch(lambda i: steps.step(start + i))
    try:
        for s in range(start, end + 1):
            grads, loss = step_gradient(grad_fn, models, next(feed))
            models, opt_state, ema, gnorm, ok = apply_fn(models, opt_state, ema, grads, loss)
            window.append(jnp.stack([loss, gnorm, ok.astype(jnp.float32)]))
            if s % tcfg.eval_every == 0 or s == end:
                w = host(window)
                first, bad = s - len(w) + 1, w[:, 2] == 0
                rec = dict(step=s, time_s=round(time.time() - t0, 1), lr=float(sched(s)), loss_opt=_nanmean(w[:, 0]), grad_norm_median=np.median(w[:, 1], 0).tolist(),
                           grad_norm_max=w[:, 1].max(0).tolist(), clipped=float((w[:, 1] > tcfg.grad_clip).mean()),
                           rejected=[[int(first + i), int(k)] for i, k in np.argwhere(bad)])
                window = []
                if bad.sum() > tcfg.max_rejected * tcfg.eval_every * tcfg.n_members:       # a count, so one rejected update cannot stop a run in a short last window
                    _append(out, rec)
                    raise RuntimeError(f"step {s}: {bad.sum()} of {bad.size} updates rejected since step {first} (limit {tcfg.max_rejected:.1%} of {tcfg.eval_every} steps); [step, member]: {rec['rejected'][:20]}")
                rec["val"] = score(models, val)
                if tcfg.rescue_margin > 0:
                    sick = sick_members(rec["val"]["nll_members"], member_best, tcfg.rescue_margin)
                    good = _member_where(jnp.asarray(~sick), (models, opt_state, ema), good)
                    todo = sick & (np.asarray(rescues) < tcfg.max_rescues)
                    if todo.any():
                        rec["rescue"] = dict(members=np.flatnonzero(todo).tolist(), before=rec["val"]["nll_members"])
                        models, opt_state, ema = _member_where(jnp.asarray(~todo), (models, opt_state, ema), good)
                        rescues = [r + int(t) for r, t in zip(rescues, todo)]
                        rec["val"] = score(models, val)
                        log(f"step {s}: members {rec['rescue']['members']} rolled back; nll_val before {rec['rescue']['before']}")
                    now = np.where(np.isfinite(rec["val"]["nll_members"]), rec["val"]["nll_members"], np.inf)
                    member_best = np.minimum(member_best, now).tolist()
                averaged = with_params(models, ema)
                rec |= dict(val_ema=score(averaged, val), train=score(models, memory), train_ema=score(averaged, memory))
                for k, m, r in (("raw", models, rec["val"]), ("ema", averaged, rec["val_ema"])):
                    if r["nll"] < best[k]["nll"]:
                        best[k] = dict(nll=r["nll"], step=s)
                        _save_weights(out / f"best_{k}.eqx", m)
                _append(out, rec)
                log(f"step {s:7d} {rec['time_s']:7.0f} s  loss_opt {np.round(rec['loss_opt'], 3).tolist()}  nll_val {rec['val']['nll']:+.4f} (EMA {rec['val_ema']['nll']:+.4f})  "
                    f"nll_train {rec['train']['nll']:+.4f}  rejected {int(bad.sum())}  grad max {w[:, 1].max():.3g}")
            asked = s < end and ((stop_at is not None and s >= stop_at) or (should_stop is not None and should_stop()))
            if asked or (tcfg.checkpoint_every and s % tcfg.checkpoint_every == 0) or s == end:
                checkpoint(s)
            if asked or (stop_after is not None and s >= stop_after and s < end):
                log(f"stopped after step {s}" + (" (checkpoint written; continue with --resume)" if asked else ""))
                return None
    finally:
        feed.close()
    _save_weights(out / "ensemble_last.eqx", models)
    k = min(best, key=lambda v: best[v]["nll"])
    if not np.isfinite(best[k]["nll"]):
        raise RuntimeError("no evaluation with a finite nll_val")
    final = eqx.tree_deserialise_leaves(out / f"best_{k}.eqx", models)
    _save_weights(out / "ensemble.eqx", final)
    _write(out / "result.json", json.dumps(dict(selected=k, best=best, seconds=round(time.time() - t0, 1), rescues=rescues), indent=1))
    return final


def _nanmean(a):
    n = np.isfinite(a).sum(0)
    return (np.where(np.isfinite(a), a, 0).sum(0) / np.maximum(n, 1)).tolist()


def _append(out, rec):
    with (out / "history.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")


def load(out, which="ensemble.eqx"):
    """(ensemble, config) of a run; the model is built from its own config.json."""
    out = Path(out)
    config = json.loads((out / "config.json").read_text())
    return eqx.tree_deserialise_leaves(out / which, init_ensemble(SetConfig(**config["model"]), config["train"]["n_members"], jax.random.PRNGKey(0))), config


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out")
    p.add_argument("--set", action="append", default=[], help="e.g. train.steps=100")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-at", type=int, help="checkpoint after this step and exit with code 3")
    a = p.parse_args(argv)
    cfg = tomllib.loads(Path(a.config).read_text())
    for item in a.set:
        _apply_set(cfg, item)
    stop = []
    for sig in (signal.SIGTERM, signal.SIGINT):   # finish the step, write a checkpoint, exit
        signal.signal(sig, lambda n, _: stop.append(n))
    out = Path(a.out) if a.out else Path(a.config).parent / "out"
    print(f"backend {jax.default_backend()}; out {out}", flush=True)
    done = train(SetConfig(**cfg.get("model", {})), TrainConfig(**cfg.get("train", {})), batches.NoiseConfig(**cfg.get("noise", {})), out, log=partial(print, flush=True),
                 resume=a.resume, stop_at=a.stop_at, should_stop=lambda: bool(stop))
    if done is None:
        sys.exit(3)


if __name__ == "__main__":
    main()
