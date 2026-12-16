"""
Train a Deep Sets ensemble (model L of slice 009: full-covariance Gaussian head, precision features) on the ballpark generator (slice 011, step 3).

    PYTHONPATH=. $JPY -m source_jax.atmo.train --config runs/<run>/config.toml [--out DIR] [--set train.steps=100] [--resume]

Same training machinery as ``binning.train0a`` (per-member clipping, EMA, keep_best, checkpoints / --resume, cosine with optional restarts,
gradient accumulation), with:
- data: a pool of ``pool_size`` random layouts in Ariel's range 0.5-7.8 um (R log-uniform in [r_min, r_max]), drawn once (numpy seed + 4000)
  and kept on the device, grouped by padded length; every micro-batch takes random layouts of one group and fresh theta, nuisance (planet,
  star, exposure) and noise from ``generator.simulate`` (jax key seed + 3000 folded with the micro-batch number).
- targets: the six parameters (T, log X of H2O, CO2, CH4, CO, NH3), standardized with the prior moments (``generator.prior_moments``).
- model: ``SetConfig`` with y_mode "relative", the Ariel range and the bounded covariance head (forced here; d_out = 6).
- validation (no exact posterior): ``n_val`` spectra on fresh layouts (numpy seed + 2000, jax key seed + 2000), fixed for the run. Metrics:
  NLL of the true theta under the moment-matched ensemble Gaussian (standardized units, without the constant; the selection metric of keep_best),
  per-member NLL, RMSE per parameter relative to the prior sd.
- ``layout_set = "ariel"`` (default "random"): the *specialist*, trained and validated on the Ariel 52-bin layout only (the pool holds that
  one layout). The reference for the general model on the Ariel bins: the gap between them is the cost of binning independence.
- matmul precision "highest" (no TF32 on the GPU; slice 010 found TF32 changes predictions).

Writes OUT/ensemble.eqx, meta.json, history.jsonl (as train0a). ``load`` restores the ensemble with its configs.

Against the divergence of the 1M runs (2026-12-10, slice log; both off by default, so older configs train as before):
- ``nll_q_cap`` > 0: robust tail of the training loss above the squared Mahalanobis distance q_cap (``binning.model.gaussian_nll``);
  validation, selection and evaluation keep the exact Gaussian NLL.
- ``rescue_margin`` > 0: member rescue. At every evaluation a member is *sick* if its validation NLL is not finite or exceeds the median
  of the members by more than rescue_margin; a sick member is rolled back to its state (weights, Adam moments, EMA) at the last evaluation
  where it was healthy; the healthy members' snapshots are updated. At most ``max_rescues`` per member (then it is left as it is). Logged in
  history.jsonl (``rescue``) and the log. The record's metrics are those after the rescue.

Decay branch (2026-12-11): ``branch_from`` = OUT of another run, ``branch_steps`` = N. The branch starts from that run's last checkpoint
(weights, Adam moments, EMA, rescue snapshot, data stream: as a resume) at its step s0 and lowers the lr linearly from the parent's lr at s0
to ``lr_final`` over N steps (steps s0 + 1 ... s0 + N). The parent checkpoint is copied to OUT/branch_origin at the start, so the parent
can go on training. keep_best only among the branch's evaluations. Purpose: what is a stable-phase checkpoint worth after a short decay.

Warm restart (2026-12-14, slice 014): ``init_from`` = an ensemble file (e.g. OUT/ensemble_last.eqx of a finished run, same model config and
n_members). Training starts from these weights with a fresh optimizer (Adam moments zero, so keep the warmup) and the EMA set to them; steps
count from 1 under this run's own schedule (e.g. lr 1e-3, restarts = 1, restart_decay = 0.5: cosine 1e-3 -> lr_final, then 5e-4 -> lr_final).
The training data stream gets other seeds (numpy seed + 5000, jax key seed + 6000) so the batches are not those the parent saw; the layout pool
and the validation set are the parent's (same seed). ``snapshot_every`` = N > 0: raw and EMA weights after every N steps go to
OUT/snap_raw_<step>.eqx and snap_ema_<step>.eqx (e.g. the end of each cycle, for test evaluations of the intermediate models).
``lr_schedule = "hold_decay"`` (slice 014, step 2; default "cosine" = as before): warmup, constant lr, linear decay to lr_final over the
last ``decay_steps`` steps (``atmo_schedule``); e.g. with ``init_from``: a long low-lr phase after a finished run.

Stop and resume: every ``checkpoint_every`` steps the full state (models, optimizer, EMA, numpy rng, best-so-far) goes to OUT/ckpt
(``state_<step>.eqx`` + ``state.json``, which names it; the json is replaced last, so a crash during a save leaves the previous checkpoint).
SIGTERM / SIGINT: finish the current step, checkpoint it, exit with code 3 (no meta.json). ``--resume`` continues from OUT/ckpt with the
same batches (the micro-batch counter and the rng state are restored); it refuses a checkpoint of another train config (except the
eval / checkpoint intervals) and drops history lines after the checkpoint (and a truncated last line).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

jax.config.update("jax_default_matmul_precision", "highest")

from ..binning.layouts import pad, random_layout  # noqa: E402
from ..binning.model import SetConfig  # noqa: E402
from ..binning.train0a import (_apply_set, ensemble_apply, init_ensemble, make_accum_steps, make_schedule, make_step_v2,  # noqa: E402
                               with_params)
from . import generator as G  # noqa: E402

D_OUT = len(G.PARAM_NAMES)
LAM_RANGE = (G.LAM_MIN, G.LAM_MAX)


@dataclass(frozen=True)
class AtmoTrainConfig:
    seed: int = 0
    n_members: int = 5
    steps: int = 100000
    batch_size: int = 256
    grad_accum: int = 2
    pool_size: int = 1000000
    lr: float = 2e-3
    lr_final: float = 1e-5
    warmup: int = 500
    weight_decay: float = 1e-4
    r_min: float = 0.5
    r_max: float = 100.0
    eval_every: int = 5000
    n_val: int = 2048
    grad_clip: float = 100.0
    ema_decay: float = 0.0
    checkpoint_every: int = 0
    keep_best: bool = False
    restarts: int = 0
    restart_decay: float = 1.0
    layout_set: str = "random"  # "random" (random layouts, R in [r_min, r_max]) or "ariel" (the specialist: the Ariel 52 bins only)
    nll_q_cap: float = 0.0       # > 0: robust loss tail above this squared Mahalanobis distance (2026-12-10: 50)
    rescue_margin: float = 0.0   # > 0: member rescue (sick = val NLL > median of the members + margin, or not finite) (2026-12-10: 1.0)
    max_rescues: int = 5         # per member
    branch_from: str = ""        # decay branch: OUT of the parent run (module docstring)
    branch_steps: int = 0        # decay branch: length of the linear decay
    init_from: str = ""          # warm restart: ensemble file to start from (module docstring)
    snapshot_every: int = 0      # > 0: save raw and EMA weights every N steps (OUT/snap_{raw,ema}_<step>.eqx)
    lr_schedule: str = "cosine"  # "cosine" (make_schedule: warmup, cosine, restarts) or "hold_decay" (atmo_schedule; slice 014, step 2)
    decay_steps: int = 0         # hold_decay: length of the final linear decay lr -> lr_final
    noise: str = "scale_height"  # generator noise model (generator.NOISE_MODES; "independent": slice 015)


def atmo_set_config(scfg: SetConfig) -> SetConfig:
    """The model settings this problem needs (d_out, relative depths, Ariel range), on top of the config's network sizes."""
    return replace(scfg, d_out=D_OUT, y_mode="relative", lam_min=G.LAM_MIN, lam_max=G.LAM_MAX, oracle_fbar=False, head="bounded")


def prior_moments_f32():
    m0, s0 = G.prior_moments()
    return m0.astype(np.float32), s0.astype(np.float32)


# ------------------------------------------------------------------------------------------------------------------------ data

class AtmoPool:
    """Layouts drawn once, grouped by padded length (multiples of 32): device arrays lo, hi [N_g, n_pad_g] (float32), n [N_g]."""

    def __init__(self, groups: list[dict]):
        self.groups = groups
        sizes = np.array([g["lo"].shape[0] for g in groups], dtype=np.float64)
        self.p = sizes / sizes.sum()

    @classmethod
    def build(cls, rng: np.random.Generator, n: int, r_range, multiple: int = 32, layout_set: str = "random"):
        lays = draw_layouts(rng, n, r_range, layout_set)
        lens = np.array([lo.size for lo, _ in lays])
        n_pad = (np.ceil(lens / multiple) * multiple).astype(int)
        groups = []
        for npad in np.unique(n_pad):
            idx = np.flatnonzero(n_pad == npad)
            LO, HI, _ = pad([lays[i] for i in idx], n_pad=int(npad))
            groups.append(dict(lo=jnp.asarray(LO, jnp.float32), hi=jnp.asarray(HI, jnp.float32), n=jnp.asarray(lens[idx].astype(np.int32))))
        return cls(groups)

    def choose(self, rng: np.random.Generator) -> int:
        return int(rng.choice(len(self.groups), p=self.p))

    def batch(self, gen: G.Gen, g: int, key, batch_size: int, m0, s0, noise: str = "scale_height"):
        gr = self.groups[g]
        return _sample(key, gen, gr["lo"], gr["hi"], gr["n"], m0, s0, batch_size=batch_size, noise=noise)


@partial(jax.jit, static_argnames=("batch_size", "noise"))
def _sample(key, gen, lo, hi, n, m0, s0, batch_size: int, noise: str = "scale_height"):
    """(LO, HI, Y, S, M, Z) for batch_size random rows of one pool group, fresh theta / nuisance / noise."""
    k_idx, k_sim = jax.random.split(key)
    idx = jax.random.randint(k_idx, (batch_size,), 0, lo.shape[0])
    lo, hi, n = lo[idx], hi[idx], n[idx]
    mask = jnp.arange(lo.shape[1])[None, :] < n[:, None]
    sim = G.simulate(k_sim, gen, lo, hi, mask, noise=noise)
    return lo, hi, sim["y"], sim["sigma"], mask, (sim["theta"] - m0) / s0


def draw_layouts(rng: np.random.Generator, n: int, r_range, layout_set: str = "random"):
    if layout_set == "ariel":
        return [G.ariel_layout()]  # one layout: every batch is the Ariel 52 bins
    if layout_set != "random":
        raise ValueError(f"unknown layout_set {layout_set!r}")
    return [random_layout(rng, r_range=r_range, lam_range=LAM_RANGE) for _ in range(n)]


def simulate_layouts(gen: G.Gen, lays, key, chunk: int = 256, noise: str = "scale_height"):
    """Spectra for a list of layouts (host numpy, float64 copies of the float32 results). Returns dict LO, HI, M, theta, y, sigma, mu."""
    LO, HI, M = pad(lays)
    parts = []
    for i in range(0, LO.shape[0], chunk):
        sl = slice(i, i + chunk)
        sim = G.simulate(jax.random.fold_in(key, i), gen, jnp.asarray(LO[sl], jnp.float32), jnp.asarray(HI[sl], jnp.float32),
                         jnp.asarray(M[sl]), noise=noise)
        parts.append({k: np.asarray(sim[k], np.float64) for k in ("theta", "y", "sigma", "mu")})
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return dict(LO=LO.astype(np.float32).astype(np.float64), HI=HI.astype(np.float32).astype(np.float64), M=M, **out)


# ------------------------------------------------------------------------------------------------------------------------ predict

@eqx.filter_jit
def _predict(models, LO, HI, Y, S, M):
    return ensemble_apply(models, LO, HI, Y, S, M)


def pred_chunk(models, n_pad: int, default: int = 512) -> int:
    """Prediction chunk size: ``default`` for Deep Sets (as before); for the slice 012 encoders (attention: memory ~ n^2) about
    64 spectra at 288 bins, scaled by (288 / n_pad)^2, between 4 and 512. Env ATMO_PRED_CHUNK_SCALE (default 1) scales the attention
    chunk (e.g. 0.25 on a shared GPU; slice 015: the default ran out of memory with 10 GB of the 24 GB taken). Results do not depend on it."""
    if getattr(models, "cfg", None) is None or models.cfg.encoder == "deepsets":
        return default
    scale = float(os.environ.get("ATMO_PRED_CHUNK_SCALE", "1"))
    return int(np.clip(64 * scale * (288 / n_pad) ** 2, 4 if scale >= 1 else 1, 512))


def predict_z(models, LO, HI, Y, S, M, chunk: int = 512):
    """Member outputs in standardized units: mu [M, B, d], L [M, B, d, d] (float64 numpy)."""
    chunk = min(chunk, pred_chunk(models, LO.shape[1], chunk))
    mus, Ls = [], []
    for i in range(0, LO.shape[0], chunk):
        sl = slice(i, i + chunk)
        mu, L = _predict(models, *(jnp.asarray(a[sl], jnp.float32) for a in (LO, HI, Y, S)), jnp.asarray(M[sl]))
        mus.append(np.asarray(mu, np.float64)); Ls.append(np.asarray(L, np.float64))
    return np.concatenate(mus, 1), np.concatenate(Ls, 1)


def mixture_z(mu, L):
    """Moment-matched Gaussian of the equal-weight member mixture (standardized units): mean [B, d], cov [B, d, d]."""
    covs = L @ np.swapaxes(L, -1, -2)
    m = mu.mean(0)
    dev = mu - m
    return m, covs.mean(0) + np.einsum("mbi,mbj->bij", dev, dev) / mu.shape[0]


def nll_z(z, mean, cov):
    """Gaussian NLL of z [B, d] without the constant (d/2) log 2 pi."""
    diff = z - mean
    _, logdet = np.linalg.slogdet(cov)
    return 0.5 * np.einsum("bi,bij,bj->b", diff, np.linalg.inv(cov), diff) + 0.5 * logdet


def evaluate_val(models, val, m0, s0):
    z = (val["theta"] - m0) / s0
    mu, L = predict_z(models, val["LO"], val["HI"], val["y"], val["sigma"], val["M"])
    mm, mc = mixture_z(mu, L)
    covs = L @ np.swapaxes(L, -1, -2)
    return dict(nll_ensemble=float(np.mean(nll_z(z, mm, mc))),
                nll_members=[float(np.mean(nll_z(z, mu[k], covs[k]))) for k in range(mu.shape[0])],
                rmse_rel_prior=[float(v) for v in np.sqrt(np.mean((mm - z) ** 2, 0))])


# ------------------------------------------------------------------------------------------------------------------------ train

RESUME_FREE = ("eval_every", "checkpoint_every")  # train-config fields that may differ between a checkpoint and the resumed run


def _save_state(out: Path, s: int, models, opt_state, ema, rng, best: dict, elapsed: float, tcfg: AtmoTrainConfig, good, rescues):
    """Checkpoint after step s: state_<s>.eqx (models, opt_state, ema, good = the rescue snapshot), then state.json (names the file)
    replaced atomically, then the older state files removed."""
    ck = out / "ckpt"
    ck.mkdir(exist_ok=True)
    name = f"state_{s}.eqx"
    eqx.tree_serialise_leaves(ck / (name + ".tmp"), (models, opt_state, ema, good))
    os.replace(ck / (name + ".tmp"), ck / name)
    (ck / "state.json.tmp").write_text(json.dumps(dict(step=s, file=name, rng=rng.bit_generator.state, best=best, elapsed_s=elapsed,
                                                       train_config=asdict(tcfg), with_good=True, rescues=rescues)))
    os.replace(ck / "state.json.tmp", ck / "state.json")
    for f in ck.glob("state*.eqx"):
        if f.name != name:
            f.unlink()


def _check_resume_config(st: dict, tcfg: AtmoTrainConfig):
    old = st.get("train_config")
    if old is None:  # checkpoints written before 2026-12-09 evening carry no config
        return
    dflt = asdict(AtmoTrainConfig())  # fields newer than the checkpoint count with their default
    diff = {k: (old.get(k, dflt[k]), v) for k, v in asdict(tcfg).items() if k not in RESUME_FREE and old.get(k, dflt[k]) != v}
    if diff:
        raise ValueError(f"checkpoint has a different train config (checkpoint, now): {diff}")


def merge_members(new, old, take_old):
    """Pytree like ``new`` with member k taken from ``old`` where take_old[k] (bool [M]). Every array leaf with the member axis first
    (weights, Adam moments, EMA) is merged; scalars (the Adam step count) stay as in ``new``."""
    take = jnp.asarray(take_old)
    n = take.shape[0]

    def f(a, b):
        if eqx.is_array(a) and a.ndim >= 1 and a.shape[0] == n:
            return jnp.where(take.reshape((-1,) + (1,) * (a.ndim - 1)), b, a)
        return a

    return jax.tree_util.tree_map(f, new, old)


def sick_members(nll_members, margin: float) -> np.ndarray:
    """bool [M]: validation NLL not finite, or above the median of the finite ones by more than margin."""
    v = np.asarray(nll_members, np.float64)
    fin = np.isfinite(v)
    med = np.median(v[fin]) if fin.any() else np.inf
    return ~fin | (v > med + margin)


def branch_origin(out: Path, parent_out: Path) -> Path:
    """OUT/branch_origin: a copy of the parent's last checkpoint (made once; the eqx file before the json, so a copy with a json is complete)."""
    dest = out / "branch_origin"
    if not (dest / "state.json").exists():
        dest.mkdir(parents=True, exist_ok=True)
        st = json.loads((parent_out / "ckpt" / "state.json").read_text())
        shutil.copyfile(parent_out / "ckpt" / st["file"], dest / st["file"])
        (dest / "state.json").write_text(json.dumps({**st, "parent": str(parent_out)}))
    return dest


def branch_schedule(parent_tcfg: AtmoTrainConfig, s0: int, n: int, lr_final: float):
    """The parent's schedule up to step s0, then linear from its lr at s0 to lr_final over n steps."""
    psched = atmo_schedule(parent_tcfg)
    lr0 = float(psched(s0))

    def sched(c):
        return jnp.where(c <= s0, psched(c), lr0 + (lr_final - lr0) * jnp.clip((c - s0) / n, 0.0, 1.0))

    return sched


def atmo_schedule(tcfg: AtmoTrainConfig):
    """lr per optimizer step. "cosine": ``make_schedule`` (as before). "hold_decay" (slice 014, step 2): linear warmup 0 -> lr over
    ``warmup`` steps, lr held constant up to step steps - decay_steps, then linear to lr_final at step ``steps``."""
    if tcfg.lr_schedule == "cosine":
        return make_schedule(tcfg)
    if tcfg.lr_schedule != "hold_decay":
        raise ValueError(f"unknown lr_schedule {tcfg.lr_schedule!r}")
    if tcfg.restarts:
        raise ValueError("hold_decay has no restarts")
    hold_end = tcfg.steps - tcfg.decay_steps
    if tcfg.decay_steps < 1 or hold_end < tcfg.warmup:
        raise ValueError("hold_decay needs 1 <= decay_steps <= steps - warmup")
    return optax.join_schedules(
        [optax.linear_schedule(0.0, tcfg.lr, tcfg.warmup), optax.constant_schedule(tcfg.lr),
         optax.linear_schedule(tcfg.lr, tcfg.lr_final, tcfg.decay_steps)],
        [tcfg.warmup, hold_end])


def validation_set(gen: G.Gen, tcfg: AtmoTrainConfig):
    rng = np.random.default_rng(tcfg.seed + 2000)
    if tcfg.layout_set == "ariel":
        lays = [G.ariel_layout()] * tcfg.n_val
    else:
        lays = draw_layouts(rng, tcfg.n_val, (tcfg.r_min, tcfg.r_max))
    return simulate_layouts(gen, lays, jax.random.PRNGKey(tcfg.seed + 2000), noise=tcfg.noise)


def train(scfg: SetConfig, tcfg: AtmoTrainConfig, out: Path, log=print, resume: bool = False, stop_after: int | None = None,
          should_stop=None, stop_at: int | None = None):
    """Train (see the module docstring). Returns the selected ensemble, or None if stopped early:
    ``should_stop()`` true after a step (main: SIGTERM / SIGINT) or step ``stop_at`` reached → checkpoint that step and return;
    ``stop_after`` = step after which to return *without* a checkpoint (tests: simulates a crash)."""
    if scfg.encoder == "flat" and tcfg.layout_set != "ariel":
        raise ValueError("encoder 'flat' needs a fixed binning: train.layout_set = 'ariel'")
    out.mkdir(parents=True, exist_ok=True)
    scfg = atmo_set_config(scfg)
    gen = G.make()
    m0, s0 = prior_moments_f32()
    m0_d, s0_d = jnp.asarray(m0), jnp.asarray(s0)
    models = init_ensemble(scfg, tcfg.n_members, jax.random.PRNGKey(tcfg.seed))
    if tcfg.init_from:
        if tcfg.branch_from:
            raise ValueError("init_from and branch_from exclude each other")
        models = eqx.tree_deserialise_leaves(Path(tcfg.init_from), models)
    end, origin = tcfg.steps, None
    if tcfg.branch_from:
        if tcfg.branch_steps < 1:
            raise ValueError("a branch needs branch_steps >= 1")
        origin = branch_origin(out, Path(tcfg.branch_from))
        ost = json.loads((origin / "state.json").read_text())
        ptcfg = AtmoTrainConfig(**ost["train_config"])
        if (ptcfg.n_members, ptcfg.layout_set, ptcfg.seed) != (tcfg.n_members, tcfg.layout_set, tcfg.seed):
            raise ValueError("branch: n_members, layout_set and seed must be those of the parent")
        end = ost["step"] + tcfg.branch_steps
        sched = branch_schedule(ptcfg, ost["step"], tcfg.branch_steps, tcfg.lr_final)
    else:
        sched = atmo_schedule(tcfg)
    optimizer = optax.adamw(sched, weight_decay=tcfg.weight_decay)
    opt_state = optimizer.init(eqx.filter(models, eqx.is_inexact_array))
    accum = tcfg.grad_accum
    if accum < 1:
        raise ValueError("grad_accum must be >= 1")
    if accum > 1:
        grad_fn, apply_fn = make_accum_steps(optimizer, tcfg.grad_clip, tcfg.ema_decay, q_cap=tcfg.nll_q_cap or None)
    else:
        step = make_step_v2(optimizer, tcfg.grad_clip, tcfg.ema_decay, q_cap=tcfg.nll_q_cap or None)
    ema = eqx.filter(models, eqx.is_inexact_array) if tcfg.ema_decay > 0 else None
    rng = np.random.default_rng(tcfg.seed + (5000 if tcfg.init_from else 1000))
    val = validation_set(gen, tcfg)
    good = (models, opt_state, ema)  # rescue snapshot: each member's state at its last healthy evaluation
    rescues = [0] * tcfg.n_members
    start, elapsed0 = 1, 0.0
    best = {"raw": dict(nll=float("inf"), step=0), "ema": dict(nll=float("inf"), step=0)}
    own = resume and (out / "ckpt" / "state.json").exists()
    if own or origin is not None:
        ckdir = out / "ckpt" if own else origin
        st = json.loads((ckdir / "state.json").read_text())
        if own:
            _check_resume_config(st, tcfg)
        if st.get("with_good"):
            models, opt_state, ema, good = eqx.tree_deserialise_leaves(ckdir / st["file"], (models, opt_state, ema, good))
            rescues = st["rescues"]
        else:  # checkpoints before 2026-12-10
            models, opt_state, ema = eqx.tree_deserialise_leaves(ckdir / st.get("file", "state.eqx"), (models, opt_state, ema))
            good = (models, opt_state, ema)
        rng.bit_generator.state = st["rng"]
        start = st["step"] + 1
        if own:
            best, elapsed0 = st["best"], st["elapsed_s"]
        lines = []
        hist_path = out / "history.jsonl"
        for l in (hist_path.read_text().splitlines() if hist_path.exists() else []):
            try:
                rec = json.loads(l)
            except json.JSONDecodeError:  # a line truncated by a crash
                continue
            if rec["step"] <= st["step"]:
                lines.append(l)
        hist_path.write_text("".join(l + "\n" for l in lines) if own else "")
        log(f"resumed after step {st['step']}" if own else f"branch from {st['parent']} at step {st['step']}: lr "
            f"{float(sched(st['step'])):.2e} -> {tcfg.lr_final:.0e} over {tcfg.branch_steps} steps")
    tp = time.time()
    pool = AtmoPool.build(np.random.default_rng(tcfg.seed + 4000), tcfg.pool_size, r_range=(tcfg.r_min, tcfg.r_max),
                          layout_set=tcfg.layout_set)
    log(f"layout pool: {tcfg.pool_size} layouts in {len(pool.groups)} length groups, {time.time() - tp:.0f}s")
    pool_key = jax.random.PRNGKey(tcfg.seed + (6000 if tcfg.init_from else 3000))
    hist = open(out / "history.jsonl", "a" if own else "w")
    t0 = time.time() - elapsed0
    n_batch = (start - 1) * accum
    running, gnorms = [], []

    def next_batch():
        nonlocal n_batch
        n_batch += 1
        return pool.batch(gen, pool.choose(rng), jax.random.fold_in(pool_key, n_batch), tcfg.batch_size, m0_d, s0_d, noise=tcfg.noise)

    for s in range(start, end + 1):
        if accum > 1:
            gsum, psum = None, 0.0
            for _ in range(accum):
                g, pm = grad_fn(models, *next_batch())
                gsum = g if gsum is None else jax.tree_util.tree_map(jnp.add, gsum, g)
                psum = psum + pm
            grads = jax.tree_util.tree_map(lambda x: x / accum, gsum)
            models, opt_state, ema, gnorm = apply_fn(models, opt_state, ema, grads)
            per_member = psum / accum
        else:
            models, opt_state, ema, per_member, gnorm = step(models, opt_state, ema, *next_batch())
        running.append(per_member)
        gnorms.append(gnorm)
        if s % tcfg.eval_every == 0 or s == end:
            g_ = np.asarray(gnorms)
            rec = dict(step=s, time_s=round(time.time() - t0, 1), lr=float(sched(s)),
                       train_nll_members=[float(v) for v in np.mean(np.asarray(running), 0)], **evaluate_val(models, val, m0, s0),
                       grad_norm_median=[float(v) for v in np.median(g_, 0)], grad_norm_max=[float(v) for v in g_.max(0)],
                       frac_clipped=float(np.mean(g_ > tcfg.grad_clip)) if tcfg.grad_clip > 0 else 0.0,
                       frac_skipped=float(np.mean(~np.isfinite(g_))))  # member updates skipped (non-finite gradient, train0a.clip_members)
            if tcfg.rescue_margin > 0:
                sick = sick_members(rec["nll_members"], tcfg.rescue_margin)
                todo = sick & (np.asarray(rescues) < tcfg.max_rescues)
                good = merge_members((models, opt_state, ema), good, sick)  # snapshot: healthy members now, sick ones keep their old state
                if todo.any():
                    models, opt_state, ema = merge_members((models, opt_state, ema), good, todo)
                    for k in np.flatnonzero(todo):
                        rescues[k] += 1
                    before = rec["nll_members"]
                    rec.update(evaluate_val(models, val, m0, s0))
                    rec["rescue"] = dict(members=[int(k) for k in np.flatnonzero(todo)], nll_members_before=before, counts=list(rescues))
                    log(f"step {s:7d}  rescue: members {rec['rescue']['members']} rolled back to their last healthy state "
                        f"(val NLL before {np.round(before, 3).tolist()}; rescues so far {rescues})")
            if ema is not None:
                rec["ema"] = evaluate_val(with_params(models, ema), val, m0, s0)
            if tcfg.keep_best:
                for var, m_, r_ in (("raw", models, rec), ("ema", with_params(models, ema) if ema is not None else None, rec.get("ema"))):
                    if m_ is not None and r_["nll_ensemble"] < best[var]["nll"]:
                        best[var] = dict(nll=r_["nll_ensemble"], step=s)
                        eqx.tree_serialise_leaves(out / f"best_{var}.eqx", m_)
            if tcfg.snapshot_every and s % tcfg.snapshot_every == 0:
                eqx.tree_serialise_leaves(out / f"snap_raw_{s}.eqx", models)
                if ema is not None:
                    eqx.tree_serialise_leaves(out / f"snap_ema_{s}.eqx", with_params(models, ema))
            running, gnorms = [], []
            hist.write(json.dumps(rec) + "\n"); hist.flush()
            log(f"step {s:7d}  {rec['time_s']:7.0f}s  train nll {np.mean(rec['train_nll_members']):+.4f}  "
                f"val nll ens {rec['nll_ensemble']:+.4f}" + (f" (EMA {rec['ema']['nll_ensemble']:+.4f})" if 'ema' in rec else "")
                + f"  rmse/prior sd {np.round(rec['rmse_rel_prior'], 3).tolist()}  clipped {rec['frac_clipped']:.4f}"
                + f"  skipped {rec['frac_skipped']:.5f}  grad max {max(rec['grad_norm_max']):.3g}")
        requested = s < end and ((stop_at is not None and s >= stop_at) or (should_stop is not None and should_stop()))
        if (tcfg.checkpoint_every and s % tcfg.checkpoint_every == 0 and s < end) or requested:
            _save_state(out, s, models, opt_state, ema, rng, best, time.time() - t0, tcfg, good, rescues)
        if requested or (stop_after is not None and s >= stop_after and s < end):
            hist.close()
            log(f"stopped after step {s}" + (" (checkpoint written; continue with --resume)" if requested else ""))
            return None
    hist.close()
    selected = dict(variant="last", step=end)
    final = models
    if tcfg.keep_best:
        eqx.tree_serialise_leaves(out / "ensemble_last.eqx", models)
        var = min(best, key=lambda k: best[k]["nll"])
        selected = dict(variant=var, step=best[var]["step"], val_nll=best[var]["nll"], best=best)
        final = eqx.tree_deserialise_leaves(out / f"best_{var}.eqx", models)
    elif ema is not None:
        eqx.tree_serialise_leaves(out / "ensemble_ema.eqx", with_params(models, ema))
    eqx.tree_serialise_leaves(out / "ensemble.eqx", final)
    meta = dict(set_config=asdict(scfg), train_config=asdict(tcfg), train_time_s=round(time.time() - t0, 1), generator_bands=G.BD.VERSION,
                prior_mean=m0.tolist(), prior_sd=s0.tolist(), jax_version=jax.__version__, backend=jax.default_backend(), selected=selected)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return final


def load(out: Path, which: str = "ensemble.eqx"):
    meta = json.loads((out / "meta.json").read_text())
    scfg, tcfg = SetConfig(**meta["set_config"]), AtmoTrainConfig(**meta["train_config"])
    like = init_ensemble(scfg, tcfg.n_members, jax.random.PRNGKey(0))
    return eqx.tree_deserialise_leaves(out / which, like), scfg, tcfg


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--resume", action="store_true", help="continue from OUT/ckpt if it exists")
    p.add_argument("--stop-at", type=int, default=None, help="checkpoint after this step and exit with code 3 (continue later with --resume)")
    a = p.parse_args(argv)
    cfg = tomllib.loads(Path(a.config).read_text())
    for item in a.set:
        _apply_set(cfg, item)
    scfg = SetConfig(**cfg.get("model", {}))
    tcfg = AtmoTrainConfig(**cfg.get("train", {}))
    out = Path(a.out) if a.out else Path(a.config).parent / "out"
    print(f"backend {jax.default_backend()}; out {out}")
    stop = {"signal": None}

    def _on_signal(signum, _frame):  # finish the current step, checkpoint it, exit
        stop["signal"] = signum
        print(f"signal {signum}: stopping after the current step", flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _on_signal)
    if train(scfg, tcfg, out, resume=a.resume, should_stop=lambda: stop["signal"] is not None, stop_at=a.stop_at) is None:
        sys.exit(3)  # stopped: continue with --resume


if __name__ == "__main__":
    main()
