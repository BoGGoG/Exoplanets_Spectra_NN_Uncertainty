"""
Train the Stage 0a ensemble (Deep Sets + full-covariance Gaussian) on the exact linear toy, on the fly (fresh theta, layout and noise
per example), and save it.

    JAX_PLATFORMS=cpu $JPY -m source_jax.binning.train0a --config runs/2026_12_03_stage0a/config.toml [--out DIR] [--set train.steps=100] [--resume]

Writes to OUT (default: <config dir>/out): ``ensemble.eqx`` (stacked members), ``meta.json`` (configs, timing), ``history.jsonl``.
Members share the batches and differ in their initialization.

Options added 2026-12-08 (slice 009; all off by default, so older configs train exactly as before):
- ``grad_clip``: clip the gradient of each member to this global norm (per member, so a spike in one member does not slow the others).
- ``ema_decay``: keep an exponential moving average of the weights (evaluated on validation next to the raw weights).
- ``checkpoint_every``: save the full training state (weights, optimizer, EMA, numpy RNG) to OUT/ckpt every this many steps; ``--resume``
  continues from it bit for bit (must be a multiple of ``bucket_batches``, so the layout queue is empty at a checkpoint).
- ``keep_best``: keep the weights with the lowest validation KL (raw and EMA separately); at the end ``ensemble.eqx`` holds the better of the
  two (by validation KL), ``ensemble_last.eqx`` the raw weights of the last step, and ``meta.json`` says which was selected.
Option added 2026-12-08 (slice 009; off by default):
- ``restarts`` R and ``restart_decay`` g: cosine with warm restarts whose peaks decay exponentially (``make_schedule``). The steps are split into
  R + 1 cycles of equal length (the first starts with the linear warmup); cycle k starts at lr * g**k and decays (cosine) to lr_final.
  R = 0 is the plain warmup + cosine schedule.
Option added 2026-12-08 (slice 009, step 2; off by default):
- ``grad_accum`` k: each optimizer step averages the gradients of k micro-batches of ``batch_size`` (effective batch k * batch_size), then
  clips and updates once (``make_accum_steps``). The same update as one batch of k * batch_size (the loss is a mean over equal-size batches),
  with the memory of one micro-batch: a batch of 512 at R <= 100 does not fit next to other jobs on the shared GPU.
Option added 2026-12-09 (slice 009, option (a) "cheaper spectra"; off by default):
- ``pool_size`` N > 0: draw N layouts once (``pool.LayoutPool``, numpy RNG seed + 4000) and keep them on the device; every batch takes random
  layouts of one length group and fresh theta, exposure and noise drawn on the device (jax key from seed + 3000, folded with the batch number,
  so ``--resume`` continues the same stream). The validation set is unchanged (fresh layouts, as before).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import tomllib
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .gauss import compare, mixture_moments, to_theta_units
from .layouts import bucketed_batches, pad, random_layout
from .model import DeepSetsGaussian, SetConfig, gaussian_nll
from .pool import LayoutPool
from .toy import PRIOR_MEAN, PRIOR_SD, Toy, exact_posterior, simulate_np


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    n_members: int = 5
    steps: int = 12000
    batch_size: int = 128
    lr: float = 1e-3
    lr_final: float = 1e-5
    warmup: int = 500
    weight_decay: float = 1e-4
    r_min: float = 1.0
    r_max: float = 100.0
    bucket_batches: int = 50   # layouts for this many batches are drawn at once and sorted by length
    eval_every: int = 1000
    n_val: int = 512
    grad_clip: float = 0.0     # per-member global-norm clipping; 0 = off
    ema_decay: float = 0.0     # EMA of the weights; 0 = off
    checkpoint_every: int = 0  # full-state checkpoint for --resume; 0 = off
    keep_best: bool = False    # keep the weights with the lowest validation KL
    restarts: int = 0          # cosine restarts after the first cycle (make_schedule); 0 = one cosine
    restart_decay: float = 1.0 # peak of cycle k = lr * restart_decay**k
    grad_accum: int = 1        # micro-batches per optimizer step (effective batch grad_accum * batch_size); 1 = off
    pool_size: int = 0         # layouts drawn once and reused with fresh theta and noise, simulated on the device; 0 = fresh layouts (host)


def init_ensemble(cfg: SetConfig, n: int, key):
    keys = jax.random.split(key, n)
    return eqx.filter_vmap(lambda k: DeepSetsGaussian(cfg, key=k))(keys)


def ensemble_apply(models, LO, HI, Y, S, M):
    """(mu [M, B, d], L [M, B, d, d])."""
    def one(model):
        return jax.vmap(model)(LO, HI, Y, S, M)
    return eqx.filter_vmap(one)(models)


def make_step(optimizer):
    @eqx.filter_jit
    def step(models, opt_state, LO, HI, Y, S, M, Z):
        def loss_fn(ms):
            mu, L = ensemble_apply(ms, LO, HI, Y, S, M)
            nll = jax.vmap(jax.vmap(gaussian_nll), in_axes=(0, 0, None))(mu, L, Z)  # [M, B]
            per_member = nll.mean(1)
            return per_member.sum(), per_member
        (loss, per_member), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(models)
        params = eqx.filter(models, eqx.is_inexact_array)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        models = eqx.apply_updates(models, updates)
        return models, opt_state, per_member
    return step


def member_grad_norm(grads):
    """Global gradient norm of each member [M] (every array leaf has the member axis first)."""
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_inexact_array))
    return jnp.sqrt(sum(jnp.sum(g.reshape(g.shape[0], -1) ** 2, axis=1) for g in leaves))


def clip_members(grads, gnorm, grad_clip: float):
    """Clip each member's gradient to the global norm grad_clip (gnorm [M] from ``member_grad_norm``). A member whose gradient is not finite
    gets a zero gradient instead. Its update is NOT skipped: Adam's momentum and the weight decay still move the weights, and the moments and the EMA change
    (found in slice 019; kept as it is so that older configs train as before; ``platon_sim.train`` leaves such a member unchanged). Bug fix 2026-12-09 (slice 011): before, a non-finite norm gave scale 0 and
    inf * 0 = NaN reached the weights. For finite gradients the result is unchanged (bit for bit)."""
    ok = jnp.isfinite(gnorm)
    scale = jnp.minimum(1.0, grad_clip / (gnorm + 1e-12))

    def one(g):
        shape = (-1,) + (1,) * (g.ndim - 1)
        return jnp.where(ok.reshape(shape), g * scale.reshape(shape), 0.0)

    return jax.tree_util.tree_map(one, grads)


def make_step_v2(optimizer, grad_clip: float, ema_decay: float, q_cap: float | None = None):
    """As make_step, plus per-member gradient clipping and an EMA of the weights. Returns (models, opt_state, ema, per_member, grad_norm).
    q_cap: robust tail of the training loss (``model.gaussian_nll``; slice 011), default off."""
    nll1 = partial(gaussian_nll, q_cap=q_cap)

    @eqx.filter_jit
    def step(models, opt_state, ema, LO, HI, Y, S, M, Z):
        def loss_fn(ms):
            mu, L = ensemble_apply(ms, LO, HI, Y, S, M)
            nll = jax.vmap(jax.vmap(nll1), in_axes=(0, 0, None))(mu, L, Z)
            per_member = nll.mean(1)
            return per_member.sum(), per_member
        (loss, per_member), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(models)
        gnorm = member_grad_norm(grads)
        if grad_clip > 0:
            grads = clip_members(eqx.filter(grads, eqx.is_inexact_array), gnorm, grad_clip)
        params = eqx.filter(models, eqx.is_inexact_array)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        models = eqx.apply_updates(models, updates)
        if ema_decay > 0:
            new = eqx.filter(models, eqx.is_inexact_array)
            ema = jax.tree_util.tree_map(lambda e, p: ema_decay * e + (1.0 - ema_decay) * p, ema, new)
        return models, opt_state, ema, per_member, gnorm
    return step


def make_accum_steps(optimizer, grad_clip: float, ema_decay: float, q_cap: float | None = None):
    """For grad_accum > 1: (grad_fn, apply_fn). grad_fn(models, *batch) -> (grads, per_member) of one micro-batch; apply_fn(models, opt_state,
    ema, grads) -> (models, opt_state, ema, grad_norm) clips (per member) and applies the averaged gradient, as make_step_v2 does for one batch."""
    nll1 = partial(gaussian_nll, q_cap=q_cap)

    @eqx.filter_jit
    def grad_fn(models, LO, HI, Y, S, M, Z):
        def loss_fn(ms):
            mu, L = ensemble_apply(ms, LO, HI, Y, S, M)
            per_member = jax.vmap(jax.vmap(nll1), in_axes=(0, 0, None))(mu, L, Z).mean(1)
            return per_member.sum(), per_member
        (_, per_member), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(models)
        return eqx.filter(grads, eqx.is_inexact_array), per_member

    @eqx.filter_jit
    def apply_fn(models, opt_state, ema, grads):
        gnorm = member_grad_norm(grads)
        if grad_clip > 0:
            grads = clip_members(grads, gnorm, grad_clip)
        params = eqx.filter(models, eqx.is_inexact_array)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        models = eqx.apply_updates(models, updates)
        if ema_decay > 0:
            new = eqx.filter(models, eqx.is_inexact_array)
            ema = jax.tree_util.tree_map(lambda e, p: ema_decay * e + (1.0 - ema_decay) * p, ema, new)
        return models, opt_state, ema, gnorm

    return grad_fn, apply_fn


def with_params(models, params):
    """models with their array leaves replaced by params (e.g. the EMA)."""
    return eqx.combine(params, eqx.filter(models, eqx.is_inexact_array, inverse=True))


@eqx.filter_jit
def _predict(models, LO, HI, Y, S, M):
    return ensemble_apply(models, LO, HI, Y, S, M)


def predict(models, LO, HI, Y, S, M, chunk: int = 512):
    """Network posteriors in theta units: member means [M, B, d], covs [M, B, d, d] (float64 numpy)."""
    mus, Ls = [], []
    for i in range(0, LO.shape[0], chunk):
        sl = slice(i, i + chunk)
        mu, L = _predict(models, *(jnp.asarray(a, dtype=jnp.float32 if a.dtype != bool else bool) for a in
                                   (LO[sl], HI[sl], Y[sl], S[sl], M[sl])))
        mus.append(np.asarray(mu, np.float64)); Ls.append(np.asarray(L, np.float64))
    mu, L = np.concatenate(mus, 1), np.concatenate(Ls, 1)
    return to_theta_units(mu, L)


def batch_arrays(toy: Toy, LO, HI, M, rng):
    sim = simulate_np(toy, LO, HI, M, rng)
    Z = (sim["theta"] - PRIOR_MEAN) / PRIOR_SD
    return sim, tuple(jnp.asarray(a, dtype=jnp.float32) for a in (LO, HI, sim["y"], sim["sigma"])) + (jnp.asarray(M),
                                                                                                         jnp.asarray(Z, jnp.float32))


def validation_set(toy: Toy, tcfg: TrainConfig, seed: int):
    rng = np.random.default_rng(seed)
    lays = [random_layout(rng, r_range=(tcfg.r_min, tcfg.r_max)) for _ in range(tcfg.n_val)]
    LO, HI, M = pad(lays)
    sim = simulate_np(toy, LO, HI, M, rng)
    return LO, HI, M, sim


def evaluate_val(models, val):
    LO, HI, M, sim = val
    means, covs = predict(models, LO, HI, sim["y"], sim["sigma"], M)
    em, ec = exact_posterior(sim["fbar"], sim["y"], sim["sigma"], M)
    mm, mc = mixture_moments(means, covs)
    ens = compare(sim["theta"], em, ec, mm, mc)
    member_kl = [float(np.median(compare(sim["theta"], em, ec, means[k], covs[k])["kl"])) for k in range(means.shape[0])]
    return dict(kl_median_ensemble=float(np.median(ens["kl"])), kl_median_members=member_kl,
                sd_ratio_median=[float(v) for v in np.median(ens["sd_ratio"], 0)],
                rho_err_absmedian=float(np.median(np.abs(ens["rho_err"]))))


def _save_state(out: Path, s: int, models, opt_state, ema, rng, best: dict, elapsed: float):
    """Full training state after step s (atomic: write to temporaries, then rename)."""
    ck = out / "ckpt"
    ck.mkdir(exist_ok=True)
    eqx.tree_serialise_leaves(ck / "state.eqx.tmp", (models, opt_state, ema))
    (ck / "state.json.tmp").write_text(json.dumps(dict(step=s, rng=rng.bit_generator.state, best=best, elapsed_s=elapsed)))
    os.replace(ck / "state.eqx.tmp", ck / "state.eqx")
    os.replace(ck / "state.json.tmp", ck / "state.json")


def make_schedule(tcfg: TrainConfig):
    """Learning rate per optimizer step: linear warmup 0 -> lr, then cosine to lr_final. With restarts = R > 0: R + 1 cycles of equal
    length (boundaries at round(k * steps / (R + 1))); the first holds the warmup; cycle k starts at lr * restart_decay**k and decays to lr_final."""
    warm = optax.linear_schedule(0.0, tcfg.lr, tcfg.warmup)
    if tcfg.restarts == 0:
        return optax.join_schedules(
            [warm, optax.cosine_decay_schedule(tcfg.lr, tcfg.steps - tcfg.warmup, alpha=tcfg.lr_final / tcfg.lr)], [tcfg.warmup])
    n = tcfg.restarts + 1
    edges = [0] + [round(k * tcfg.steps / n) for k in range(1, n)] + [tcfg.steps]
    if edges[1] <= tcfg.warmup:
        raise ValueError("the first cycle must be longer than the warmup")
    parts = [warm]
    for k in range(n):
        peak = tcfg.lr * tcfg.restart_decay**k
        length = edges[k + 1] - edges[k] - (tcfg.warmup if k == 0 else 0)
        parts.append(optax.cosine_decay_schedule(peak, length, alpha=min(1.0, tcfg.lr_final / peak)))
    return optax.join_schedules(parts, [tcfg.warmup] + edges[1:-1])


def train(scfg: SetConfig, tcfg: TrainConfig, out: Path, log=print, resume: bool = False):
    out.mkdir(parents=True, exist_ok=True)
    toy = Toy.make()
    key = jax.random.PRNGKey(tcfg.seed)
    models = init_ensemble(scfg, tcfg.n_members, key)
    sched = make_schedule(tcfg)
    optimizer = optax.adamw(sched, weight_decay=tcfg.weight_decay)
    opt_state = optimizer.init(eqx.filter(models, eqx.is_inexact_array))
    accum = tcfg.grad_accum
    if accum < 1:
        raise ValueError("grad_accum must be >= 1")
    v2 = tcfg.grad_clip > 0 or tcfg.ema_decay > 0 or tcfg.checkpoint_every > 0 or tcfg.keep_best or accum > 1
    if tcfg.checkpoint_every and not tcfg.pool_size and (tcfg.checkpoint_every * accum) % tcfg.bucket_batches:
        raise ValueError("checkpoint_every * grad_accum must be a multiple of bucket_batches")
    if accum > 1:
        grad_fn, apply_fn = make_accum_steps(optimizer, tcfg.grad_clip, tcfg.ema_decay)
    else:
        step = make_step_v2(optimizer, tcfg.grad_clip, tcfg.ema_decay) if v2 else make_step(optimizer)
    ema = eqx.filter(models, eqx.is_inexact_array) if tcfg.ema_decay > 0 else None
    rng = np.random.default_rng(tcfg.seed + 1000)
    val = validation_set(toy, tcfg, seed=tcfg.seed + 2000)
    start, elapsed0 = 1, 0.0
    best = {"raw": dict(kl=float("inf"), step=0), "ema": dict(kl=float("inf"), step=0)}
    if resume and (out / "ckpt" / "state.json").exists():
        st = json.loads((out / "ckpt" / "state.json").read_text())
        models, opt_state, ema = eqx.tree_deserialise_leaves(out / "ckpt" / "state.eqx", (models, opt_state, ema))
        rng.bit_generator.state = st["rng"]
        start, best, elapsed0 = st["step"] + 1, st["best"], st["elapsed_s"]
        lines = [l for l in (out / "history.jsonl").read_text().splitlines() if json.loads(l)["step"] <= st["step"]]
        (out / "history.jsonl").write_text("".join(l + "\n" for l in lines))
        log(f"resumed after step {st['step']}")
    pool = None
    if tcfg.pool_size:
        tp = time.time()
        pool = LayoutPool.build(toy, np.random.default_rng(tcfg.seed + 4000), tcfg.pool_size, r_range=(tcfg.r_min, tcfg.r_max))
        log(f"layout pool: {tcfg.pool_size} layouts in {len(pool.groups)} length groups, {time.time() - tp:.0f}s")
        pool_key = jax.random.PRNGKey(tcfg.seed + 3000)
    hist = open(out / "history.jsonl", "a" if start > 1 else "w")
    t0 = time.time() - elapsed0
    queue: list = []
    n_batch = (start - 1) * accum  # micro-batches drawn so far (the pool's jax key is folded with it)
    running, gnorms = [], []
    def next_batch():
        nonlocal queue, n_batch
        if pool is not None:
            n_batch += 1
            return pool.batch(pool.choose(rng), jax.random.fold_in(pool_key, n_batch), tcfg.batch_size)
        if not queue:
            queue = bucketed_batches(rng, tcfg.bucket_batches, tcfg.batch_size, r_range=(tcfg.r_min, tcfg.r_max))
        LO, HI, M = queue.pop()
        return batch_arrays(toy, LO, HI, M, rng)[1]

    for s in range(start, tcfg.steps + 1):
        if accum > 1:
            gsum, psum = None, 0.0
            for _ in range(accum):
                g, pm = grad_fn(models, *next_batch())
                gsum = g if gsum is None else jax.tree_util.tree_map(jnp.add, gsum, g)
                psum = psum + pm
            grads = jax.tree_util.tree_map(lambda x: x / accum, gsum)
            models, opt_state, ema, gnorm = apply_fn(models, opt_state, ema, grads)
            per_member = psum / accum
            gnorms.append(gnorm)
        elif v2:
            models, opt_state, ema, per_member, gnorm = step(models, opt_state, ema, *next_batch())
            gnorms.append(gnorm)
        else:
            models, opt_state, per_member = step(models, opt_state, *next_batch())
        running.append(per_member)
        if s % tcfg.eval_every == 0 or s == tcfg.steps:
            rec = dict(step=s, time_s=round(time.time() - t0, 1), lr=float(sched(s)),
                       train_nll_members=[float(v) for v in np.mean(np.asarray(running), 0)], **evaluate_val(models, val))
            if v2:
                g = np.asarray(gnorms)
                rec.update(grad_norm_median=[float(v) for v in np.median(g, 0)], grad_norm_max=[float(v) for v in g.max(0)],
                           frac_clipped=float(np.mean(g > tcfg.grad_clip)) if tcfg.grad_clip > 0 else 0.0)
            if ema is not None:
                rec["ema"] = evaluate_val(with_params(models, ema), val)
            if tcfg.keep_best:
                for var, m_, r_ in (("raw", models, rec), ("ema", with_params(models, ema) if ema is not None else None, rec.get("ema"))):
                    if m_ is not None and r_["kl_median_ensemble"] < best[var]["kl"]:
                        best[var] = dict(kl=r_["kl_median_ensemble"], step=s)
                        eqx.tree_serialise_leaves(out / f"best_{var}.eqx", m_)
            running, gnorms = [], []
            hist.write(json.dumps(rec) + "\n"); hist.flush()
            log(f"step {s:7d}  {rec['time_s']:7.0f}s  train nll {np.mean(rec['train_nll_members']):+.4f}  "
                f"val KL median ens {rec['kl_median_ensemble']:.4f}" + (f" (EMA {rec['ema']['kl_median_ensemble']:.4f})" if 'ema' in rec else "")
                + f"  sd ratio {np.round(rec['sd_ratio_median'], 4).tolist()}")
        if tcfg.checkpoint_every and s % tcfg.checkpoint_every == 0 and s < tcfg.steps:
            _save_state(out, s, models, opt_state, ema, rng, best, time.time() - t0)
    selected = dict(variant="last", step=tcfg.steps)
    final = models
    if tcfg.keep_best:
        eqx.tree_serialise_leaves(out / "ensemble_last.eqx", models)
        var = min(best, key=lambda k: best[k]["kl"])
        selected = dict(variant=var, step=best[var]["step"], val_kl_median=best[var]["kl"], best=best)
        final = eqx.tree_deserialise_leaves(out / f"best_{var}.eqx", models)
    elif ema is not None:
        eqx.tree_serialise_leaves(out / "ensemble_ema.eqx", with_params(models, ema))
    eqx.tree_serialise_leaves(out / "ensemble.eqx", final)
    meta = dict(set_config=asdict(scfg), train_config=asdict(tcfg), train_time_s=round(time.time() - t0, 1),
                jax_version=jax.__version__, backend=jax.default_backend(), selected=selected)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return final


def load(out: Path):
    meta = json.loads((out / "meta.json").read_text())
    scfg, tcfg = SetConfig(**meta["set_config"]), TrainConfig(**meta["train_config"])
    like = init_ensemble(scfg, tcfg.n_members, jax.random.PRNGKey(0))
    return eqx.tree_deserialise_leaves(out / "ensemble.eqx", like), scfg, tcfg


def _apply_set(d: dict, item: str):
    k, v = item.split("=", 1)
    sec, name = k.split(".")
    d.setdefault(sec, {})[name] = json.loads(v)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--resume", action="store_true", help="continue from OUT/ckpt if it exists")
    a = p.parse_args(argv)
    cfg = tomllib.loads(Path(a.config).read_text())
    for item in a.set:
        _apply_set(cfg, item)
    scfg = SetConfig(**cfg.get("model", {}))
    tcfg = TrainConfig(**cfg.get("train", {}))
    out = Path(a.out) if a.out else Path(a.config).parent / "out"
    print(f"backend {jax.default_backend()}; out {out}")
    train(scfg, tcfg, out, resume=a.resume)


if __name__ == "__main__":
    main()
