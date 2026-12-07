"""
Train the Stage 0a ensemble (Deep Sets + full-covariance Gaussian) on the exact linear toy, on the fly (fresh theta, layout and noise
per example), and save it.

    JAX_PLATFORMS=cpu $JPY -m source_jax.binning.train0a --config runs/2026_12_03_stage0a/config.toml [--out DIR] [--set train.steps=100]

Writes to OUT (default: <config dir>/out): ``ensemble.eqx`` (stacked members), ``meta.json`` (configs, timing), ``history.jsonl``.
Members share the batches and differ in their initialization.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import tomllib
from dataclasses import asdict, dataclass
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


def train(scfg: SetConfig, tcfg: TrainConfig, out: Path, log=print):
    out.mkdir(parents=True, exist_ok=True)
    toy = Toy.make()
    key = jax.random.PRNGKey(tcfg.seed)
    models = init_ensemble(scfg, tcfg.n_members, key)
    sched = optax.join_schedules(
        [optax.linear_schedule(0.0, tcfg.lr, tcfg.warmup),
         optax.cosine_decay_schedule(tcfg.lr, tcfg.steps - tcfg.warmup, alpha=tcfg.lr_final / tcfg.lr)],
        [tcfg.warmup])
    optimizer = optax.adamw(sched, weight_decay=tcfg.weight_decay)
    opt_state = optimizer.init(eqx.filter(models, eqx.is_inexact_array))
    step = make_step(optimizer)
    rng = np.random.default_rng(tcfg.seed + 1000)
    val = validation_set(toy, tcfg, seed=tcfg.seed + 2000)
    hist = open(out / "history.jsonl", "w")
    t0 = time.time()
    queue: list = []
    running = []
    for s in range(1, tcfg.steps + 1):
        if not queue:
            queue = bucketed_batches(rng, tcfg.bucket_batches, tcfg.batch_size, r_range=(tcfg.r_min, tcfg.r_max))
        LO, HI, M = queue.pop()
        _, arrs = batch_arrays(toy, LO, HI, M, rng)
        models, opt_state, per_member = step(models, opt_state, *arrs)
        running.append(np.asarray(per_member))
        if s % tcfg.eval_every == 0 or s == tcfg.steps:
            rec = dict(step=s, time_s=round(time.time() - t0, 1), lr=float(sched(s)),
                       train_nll_members=[float(v) for v in np.mean(running, 0)], **evaluate_val(models, val))
            running = []
            hist.write(json.dumps(rec) + "\n"); hist.flush()
            log(f"step {s:6d}  {rec['time_s']:7.0f}s  train nll {np.mean(rec['train_nll_members']):+.4f}  "
                f"val KL median ens {rec['kl_median_ensemble']:.4f}  sd ratio {rec['sd_ratio_median']}")
    eqx.tree_serialise_leaves(out / "ensemble.eqx", models)
    meta = dict(set_config=asdict(scfg), train_config=asdict(tcfg), train_time_s=round(time.time() - t0, 1),
                jax_version=jax.__version__, backend=jax.default_backend())
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return models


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
    a = p.parse_args(argv)
    cfg = tomllib.loads(Path(a.config).read_text())
    for item in a.set:
        _apply_set(cfg, item)
    scfg = SetConfig(**cfg.get("model", {}))
    tcfg = TrainConfig(**cfg.get("train", {}))
    out = Path(a.out) if a.out else Path(a.config).parent / "out"
    print(f"backend {jax.default_backend()}; out {out}")
    train(scfg, tcfg, out)


if __name__ == "__main__":
    main()
