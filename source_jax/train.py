"""
Joint training of an ensemble of M CNNRegressors (M = 1: a single model) with optional
function-space repulsion.

All members are stacked into one pytree (``eqx.filter_vmap`` over the init keys) and see the SAME
batches; dropout keys differ per member. Loss per step (targets standardized):

    sum_i NLL_i(batch)  +  (beta / N_train) * sum_i logsumexp_j(-|f_i - sg f_j|^2 / h)

with NLL_i the batch-mean Gaussian NLL of member i (``source_jax.losses.gaussian_nll``).
Gradients are clipped per member (global norm over that member's parameters), then AdamW.

Optimizer / schedule replicate ``source.training.common.attach_external_optimizer``:
AdamW(lr, wd=0.01), learning rate set per EPOCH by the cosine-with-restarts schedule
(warmup 3, cycle 15, stretch 1.5, decay 0.6). Note: as in PyTorch, epoch 0 has lr = 0 (warmup
factor 0/3), so the first epoch only updates the BatchNorm running statistics.
No SWA (slice 002 decision); the schedule runs over ``schedule_epochs`` (default: all epochs).
``lr_schedule = "constant"`` (slice 006): the same linear warmup, then lr constant (cycle_* and schedule_epochs unused).
``lr_schedule = "constant_decay"`` (slice 006; warmup-stable-decay): warmup, constant, then a linear decay over the last
``round(decay_frac * epochs)`` epochs towards 0 (last epoch: lr / (D + 1)). The default is cosine with restarts, also for new configs
in ``source_jax.run`` (since 2026-12-07; it was "constant_decay" from 2026-11-26, see RESULTS 2026-11-26).

Model selection uses the validation loss: by default each member keeps its own best epoch
(as each PyTorch member kept its best checkpoint).

Optional global sigma_syst head (Bahl et al. 2026, Eqs. 36-37; ``global_sigma = true``): one extra network
(same architecture, stored as slot M of the stack; only its sigma^2 outputs are used) trained jointly with

    lambda_sigma * NLL(sg(mu_bar), sigma2_global, y),   mu_bar = mean of the M members' mu,

lambda_sigma = M by default. It is excluded from the repulsion, the ensemble mean and sigma_stat.

Slice 008 (all off by default; the defaults run exactly the code path of before, checked bitwise by a test):
- ``repulsion_kernel = "per_spectrum"``: the kernel of ``source_jax.repulsion.per_spectrum_repulsion`` (mu space only).
- ``repulsion_kernel = "per_target"``: one kernel per target, ``source_jax.repulsion.per_target_repulsion`` (mu space, fixed bandwidth:
  a float or a list of one float per target).
- ``repulsion_points = "unlabeled"``: the repulsion is evaluated on a batch of unlabeled spectra (``data.x_ood_val``, inputs only)
  drawn each step from its own RNG stream (fold_in of the seed and the epoch), so the batches of the NLL stay the same.
  With either option the repulsion features come from a separate *inference-mode* forward pass (BatchNorm running statistics; the
  running statistics are not updated by these spectra), on the unlabeled batch or on the same training batch (the control A0).
- ``bandwidth``: "median" (heuristic) or a fixed float (standardized units squared); per_target also takes a list (one per target).
- ``bootstrap = true``: member i weights training spectrum n by a fixed Poisson(1) count w_in (drawn once from the seed):
  NLL_i = (1/B) sum_b w_ib l_ib. BatchNorm still sees every spectrum of the batch.
- ``model.prior_scale > 0``: random prior networks (``source_jax.models.cnn.PriorNet``), never trained.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from source_jax.data import Dataset
from source_jax.losses import gaussian_nll
from source_jax.models.cnn import CNNConfig, make_model, trainable_filter
from source_jax.repulsion import (
    REPULSION_KERNELS,
    REPULSION_POINTS,
    per_spectrum_repulsion,
    per_target_repulsion,
    repulsion_features,
    repulsion_term,
)


@dataclass
class TrainConfig:
    n_members: int = 1
    epochs: int = 150
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    alpha: float = 1.0
    warmup_epochs: int = 3
    cycle_epochs: int = 15
    cycle_stretch: float = 1.5
    cycle_decay: float = 0.6
    schedule_epochs: int | None = None  # None -> epochs
    lr_schedule: str = "cosine_restarts"  # or "constant", "constant_decay" (slice 006)
    decay_frac: float = 0.25  # constant_decay: fraction of the epochs with the final linear decay
    beta: float = 0.0  # repulsion strength; 0 = plain (jointly trained) deep ensemble
    repulsion_space: str = "mu"
    repulsion_kernel: str = "batch"  # or "per_spectrum", "per_target" (slice 008)
    repulsion_points: str = "batch"  # or "unlabeled" (data.x_ood_val inputs; slice 008)
    bandwidth: str | float | list = "median"  # or a fixed float, or a list per target (per_target only; slice 008)
    bootstrap: bool = False  # Poisson(1) weights per member and training spectrum (slice 008)
    selection: str = "per_member"  # "per_member" (best val epoch per member) or "last"
    global_sigma: bool = False  # train a global sigma_syst head (extra slot M of the stack)
    lambda_sigma: float | None = None  # None -> n_members
    seed: int = 0
    eval_batch_size: int = 4096
    eval_every: int = 1  # validate (best-epoch selection + history record) every n epochs and after the last;
    # for small N_train with many short epochs (N_train scan at constant steps)
    checkpoint_every: int = 5  # epochs between resumable checkpoints (needs ckpt_dir in train()); 0 = off


def cosine_decay_factor(
    step: int, warmup: int, total: int, per_cycle: int, stretch: float, decay: float,
    min_lr: float = 1e-8,
) -> float:
    """Same as ``source.training.optimizers.compute_cosine_decay``."""
    if step < warmup:
        return step / max(1, warmup)
    if (step - warmup) / max(1, total - warmup) >= 1.0:
        return 0.0
    remaining, cycle, this = step - warmup, 0, per_cycle
    while remaining >= this:
        remaining -= this
        cycle += 1
        this = int(per_cycle * stretch**cycle)
    cos = 0.5 * (1.0 + math.cos(math.pi * remaining / this))
    return max(min_lr, cos * decay**cycle)


LR_SCHEDULES = ("cosine_restarts", "constant", "constant_decay")


def constant_factor(step: int, warmup: int) -> float:
    """Linear warmup as in ``cosine_decay_factor`` (epoch 0 -> 0), then 1."""
    return step / warmup if step < warmup else 1.0


def constant_decay_factor(step: int, warmup: int, total: int, decay_epochs: int) -> float:
    """Warmup, 1, then linear decay over the last ``decay_epochs`` epochs: (total - step) / (decay_epochs + 1)."""
    if step < warmup:
        return step / warmup
    start = total - decay_epochs
    if step < start:
        return 1.0
    return max(0.0, (total - step) / (decay_epochs + 1))


def lr_for_epoch(cfg: TrainConfig, epoch: int) -> float:
    if cfg.lr_schedule == "constant":
        return cfg.lr * constant_factor(epoch, cfg.warmup_epochs)
    if cfg.lr_schedule == "constant_decay":
        return cfg.lr * constant_decay_factor(epoch, cfg.warmup_epochs, cfg.epochs, round(cfg.decay_frac * cfg.epochs))
    if cfg.lr_schedule == "cosine_restarts":
        return cfg.lr * cosine_decay_factor(
            epoch, cfg.warmup_epochs, cfg.schedule_epochs or cfg.epochs, cfg.cycle_epochs,
            cfg.cycle_stretch, cfg.cycle_decay,
        )
    raise ValueError(f"unknown train.lr_schedule {cfg.lr_schedule!r}; one of {LR_SCHEDULES}")


# ----------------------------------------------------------------------------- ensemble
def init_ensemble(model_cfg: CNNConfig, n_members: int, key):
    """Stacked (models, states) with a leading member axis."""
    keys = jax.random.split(key, n_members)
    make = lambda k: eqx.nn.make_with_state(make_model)(model_cfg, key=k)  # noqa: E731
    return eqx.filter_vmap(make)(keys)


def ensemble_forward(models, states, x, keys=None, inference=False):
    """mus, sigmas2: [M, B, T]; new states."""
    if inference:
        f = lambda m, s: m(x, s, inference=True)  # noqa: E731
        (mu, s2), states = eqx.filter_vmap(f)(models, states)
    else:
        f = lambda m, s, k: m(x, s, key=k, inference=False)  # noqa: E731
        (mu, s2), states = eqx.filter_vmap(f)(models, states, keys)
    return mu, s2, states


def make_optimizer(cfg: TrainConfig):
    """AdamW with the learning rate injected per epoch. Clipping is done per member outside."""
    return optax.inject_hyperparams(optax.adamw)(
        learning_rate=cfg.lr, weight_decay=cfg.weight_decay
    )


def _clip_per_member(grads, max_norm):
    def clip(g):
        norm = optax.global_norm(g)
        scale = jnp.minimum(1.0, max_norm / (norm + 1e-6))
        return jax.tree_util.tree_map(lambda a: a * scale, g), norm

    return jax.vmap(clip)(grads)


def n_slots(cfg: TrainConfig) -> int:
    """Size of the stacked model: members + optional global sigma head."""
    return cfg.n_members + int(cfg.global_sigma)


def uses_rep_forward(cfg: TrainConfig) -> bool:
    """Slice 008 options that evaluate the repulsion on a separate inference-mode forward pass."""
    return cfg.repulsion_kernel != "batch" or cfg.repulsion_points != "batch"


def check_config(cfg: TrainConfig):
    if cfg.repulsion_kernel not in REPULSION_KERNELS:
        raise ValueError(f"unknown train.repulsion_kernel {cfg.repulsion_kernel!r}; one of {REPULSION_KERNELS}")
    if cfg.repulsion_points not in REPULSION_POINTS:
        raise ValueError(f"unknown train.repulsion_points {cfg.repulsion_points!r}; one of {REPULSION_POINTS}")
    if isinstance(cfg.bandwidth, str) and cfg.bandwidth != "median":
        raise ValueError(f"train.bandwidth must be a float or 'median', got {cfg.bandwidth!r}")
    if uses_rep_forward(cfg) and cfg.repulsion_space == "loglik":
        raise ValueError("loglik repulsion needs labels: not with repulsion_kernel=per_spectrum or repulsion_points=unlabeled")
    if cfg.repulsion_kernel in ("per_spectrum", "per_target") and cfg.repulsion_space != "mu":
        raise ValueError(f"repulsion_kernel={cfg.repulsion_kernel} works in mu space only")
    if cfg.repulsion_kernel == "per_target" and isinstance(cfg.bandwidth, str):
        raise ValueError("repulsion_kernel=per_target needs a fixed bandwidth (a float or a list of one float per target)")
    if isinstance(cfg.bandwidth, (list, tuple)):
        if cfg.repulsion_kernel != "per_target":
            raise ValueError("a list bandwidth (one per target) needs repulsion_kernel=per_target")
        if not all(isinstance(b, (int, float)) and b > 0 for b in cfg.bandwidth):
            raise ValueError(f"train.bandwidth entries must be positive numbers, got {cfg.bandwidth!r}")


def repulsion_value(models, states, x, y, mu, s2, cfg: TrainConfig, x_rep=None):
    """
    (R, h, sigma_stat at the repulsion points) without the beta / N_train factor. mu, s2: the members' outputs on the training batch
    (used by the default path). With a slice 008 option, ``x_rep`` (the unlabeled batch, or None = the training batch x) goes through
    an inference-mode forward pass.
    """
    m = cfg.n_members
    h_fixed = None if isinstance(cfg.bandwidth, str) else cfg.bandwidth
    if not uses_rep_forward(cfg):
        feats = repulsion_features(mu, s2, y, cfg.repulsion_space)
        rep, h = repulsion_term(feats, h_fixed)
        return rep, h, jnp.std(mu, axis=0).mean()
    xr = x if x_rep is None else x_rep
    mu_r, s2_r, _ = ensemble_forward(models, states, xr, inference=True)  # running statistics stay untouched
    mu_r, s2_r = mu_r[:m], s2_r[:m]
    if cfg.repulsion_kernel == "per_spectrum":
        rep, h = per_spectrum_repulsion(mu_r, cfg.bandwidth)
    elif cfg.repulsion_kernel == "per_target":
        if isinstance(cfg.bandwidth, (list, tuple)) and len(cfg.bandwidth) != mu_r.shape[-1]:
            raise ValueError(f"train.bandwidth has {len(cfg.bandwidth)} entries, the model {mu_r.shape[-1]} targets")
        rep, h = per_target_repulsion(mu_r, cfg.bandwidth)
    else:
        rep, h = repulsion_term(repulsion_features(mu_r, s2_r, None, cfg.repulsion_space), h_fixed)
    return rep, h, jnp.std(mu_r, axis=0).mean()


def member_nll(mu, s2, y, cfg: TrainConfig, w=None):
    """[M] batch NLL per member; with bootstrap weights w [M, B]: (1/B) sum_b w_ib l_ib."""
    if w is None:
        return jax.vmap(lambda a, b: gaussian_nll(a, b, y, alpha=cfg.alpha))(mu, s2)
    per = jax.vmap(lambda a, b: gaussian_nll(a, b, y, alpha=cfg.alpha, reduction="per_sample"))(mu, s2)  # [M, B]
    return (w * per).mean(axis=1)


def loss_fn(params, static, states, x, y, keys, cfg: TrainConfig, n_train: int, x_rep=None, w=None):
    models = eqx.combine(params, static)
    mu_all, s2_all, new_states = ensemble_forward(models, states, x, keys)
    m = cfg.n_members
    mu, s2 = mu_all[:m], s2_all[:m]
    nll = member_nll(mu, s2, y, cfg, w)  # [M]
    sig_rep = None
    if cfg.beta > 0 and m > 1:
        rep, h, sig_rep = repulsion_value(models, states, x, y, mu, s2, cfg, x_rep)
    else:
        rep, h = jnp.zeros(()), jnp.ones(())
    states = new_states
    loss = nll.sum() + cfg.beta / n_train * rep
    if cfg.global_sigma:
        lam = cfg.lambda_sigma if cfg.lambda_sigma is not None else float(m)
        mu_bar = jax.lax.stop_gradient(mu.mean(0))
        l_sig = gaussian_nll(mu_bar, s2_all[m], y)
        loss = loss + lam * l_sig
        nll = jnp.concatenate([nll, l_sig[None]])  # logged as the last entry
    aux = dict(nll=nll, rep=rep, h=h, sigma_stat=jnp.std(mu, axis=0).mean(), states=states)
    if sig_rep is not None and uses_rep_forward(cfg):
        aux["sigma_stat_rep"] = sig_rep
    return loss, aux


def gradient_norms(params, static, states, x, y, keys, cfg: TrainConfig, x_rep=None, w=None):
    """
    Calibration of beta (slice 008): per member, the global norm of the gradient of its NLL and of the repulsion term R
    (without beta / N_train), before clipping. Returns (nll_norm [M], rep_norm [M]).
    """
    m = cfg.n_members

    def nll_part(p):
        models = eqx.combine(p, static)
        mu, s2, _ = ensemble_forward(models, states, x, keys)
        return member_nll(mu[:m], s2[:m], y, cfg, w).sum()

    def rep_part(p):
        models = eqx.combine(p, static)
        mu, s2, _ = ensemble_forward(models, states, x, keys)
        return repulsion_value(models, states, x, y, mu[:m], s2[:m], cfg, x_rep)[0]

    norm = lambda g: jax.vmap(optax.global_norm)(g)[:m]  # noqa: E731
    return norm(jax.grad(nll_part)(params)), norm(jax.grad(rep_part)(params))


def make_train_epoch(cfg: TrainConfig, static, optimizer, n_train: int):
    """
    jit-compiled function running one epoch (scan over the full batches, then the remainder).
    ``extra`` (slice 008) = (x_unlabeled or None, bootstrap weights [M, N_train] or None); with unlabeled points, each batch entry is
    (idx, rep_idx) instead of idx.
    """

    def step(carry, idx, x_all, y_all, extra=(None, None)):
        params, states, opt_state, key = carry
        key, sub = jax.random.split(key)
        keys = jax.random.split(sub, n_slots(cfg))
        x_unl, w_all = extra
        x_rep = None
        if x_unl is not None:
            idx, rep_idx = idx
            x_rep = x_unl[rep_idx]
        w = None if w_all is None else w_all[:, idx]
        x, y = x_all[idx], y_all[idx]
        (loss, aux), grads = jax.value_and_grad(
            lambda p: loss_fn(p, static, states, x, y, keys, cfg, n_train, x_rep, w), has_aux=True
        )(params)
        grads, gnorm = _clip_per_member(grads, cfg.clip_norm)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        metrics = dict(loss=loss, nll=aux["nll"], rep=aux["rep"], h=aux["h"],
                       sigma_stat=aux["sigma_stat"], gnorm=gnorm)
        if "sigma_stat_rep" in aux:
            metrics["sigma_stat_rep"] = aux["sigma_stat_rep"]
        return (params, aux["states"], opt_state, key), metrics

    @eqx.filter_jit
    def run_full(params, states, opt_state, key, batch_idx, x_all, y_all, extra):
        carry, metrics = jax.lax.scan(
            lambda c, i: step(c, i, x_all, y_all, extra), (params, states, opt_state, key), batch_idx
        )
        return carry, jax.tree_util.tree_map(lambda a: a.mean(0), metrics)

    @eqx.filter_jit
    def run_one(params, states, opt_state, key, idx, x_all, y_all, extra):
        return step((params, states, opt_state, key), idx, x_all, y_all, extra)

    def epoch(params, states, opt_state, key, perm, x_all, y_all, extra=(None, None), rep_idx=None):
        """``rep_idx`` [len(perm)]: indices into the unlabeled spectra, one per training spectrum (only with unlabeled points)."""
        n_full = len(perm) // cfg.batch_size
        full = perm[: n_full * cfg.batch_size].reshape(n_full, cfg.batch_size)
        rest = perm[n_full * cfg.batch_size :]
        if rep_idx is not None:
            full = (full, rep_idx[: n_full * cfg.batch_size].reshape(n_full, cfg.batch_size))
            rest = (rest, rep_idx[n_full * cfg.batch_size :])
        carry, metrics = run_full(params, states, opt_state, key, full, x_all, y_all, extra)
        if len(perm) - n_full * cfg.batch_size > 1:  # drop_last=False as in PyTorch (a batch of 1 would break BatchNorm)
            carry, _ = run_one(*carry, rest, x_all, y_all, extra)
        return carry, metrics

    return epoch


@eqx.filter_jit
def _predict_chunk(models, states, x):
    mu, s2, _ = ensemble_forward(models, states, x, inference=True)
    return mu, s2


def predict(models, states, x: np.ndarray, batch_size: int = 4096):
    """Inference-mode predictions in standardized units: mus, sigmas2 [M, N, T] (numpy)."""
    mus, s2s = [], []
    for i in range(0, len(x), batch_size):
        mu, s2 = _predict_chunk(models, states, jnp.asarray(x[i : i + batch_size]))
        mus.append(np.asarray(mu))
        s2s.append(np.asarray(s2))
    return np.concatenate(mus, axis=1), np.concatenate(s2s, axis=1)


def member_val_nll(mus, s2s, y, alpha=1.0, n_members: int | None = None):
    """
    Per-slot validation NLL (mean over samples, standardized units): [n_slots]. Slots >= n_members (the global
    sigma head) are scored with the ensemble mean of the first n_members as their mu.
    """
    if n_members is not None and mus.shape[0] > n_members:
        mu_bar = mus[:n_members].mean(0, keepdims=True)
        mus = np.concatenate([mus[:n_members], np.repeat(mu_bar, mus.shape[0] - n_members, 0)])
    s2 = s2s + 1e-8
    l = 0.5 * np.log(s2) + alpha * 0.5 * (y[None] - mus) ** 2 / s2
    return l.sum(axis=2).mean(axis=1)


def _select(mask, new, old):
    """Per-member select on stacked pytrees (mask [M])."""

    def sel(a, b):
        if not eqx.is_array(a):
            return a
        m = mask.reshape((-1,) + (1,) * (a.ndim - 1))
        return jnp.where(m, a, b)

    return jax.tree_util.tree_map(sel, new, old)


# ----------------------------------------------------------------------------- slice 008 helpers
def unlabeled_indices(cfg: TrainConfig, epoch: int, n_train: int, n_unlabeled: int):
    """Indices of the unlabeled spectra for one epoch (one per training spectrum, i.e. a batch of the same size per step).
    Own RNG stream from (seed, epoch): the key chain of the training batches is untouched, and a resumed run draws the same."""
    k = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(cfg.seed), 8008), epoch)
    return jax.random.randint(k, (n_train,), 0, n_unlabeled)


def bootstrap_weights(cfg: TrainConfig, n_train: int) -> np.ndarray:
    """Fixed Poisson(1) count per member and training spectrum, [n_members, n_train] float32, from the seed alone."""
    k = jax.random.fold_in(jax.random.PRNGKey(cfg.seed), 9009)
    return np.asarray(jax.random.poisson(k, 1.0, (cfg.n_members, n_train))).astype(np.float32)


def standardize_priors(models, states, x: np.ndarray, n: int = 4096):
    """Set prior_mean / prior_std of stacked PriorNets to the per-target mean / std of the raw prior output on (up to) the
    first ``n`` spectra of ``x`` (inference mode)."""
    xs = jnp.asarray(x[:n])
    raw = eqx.filter_vmap(lambda mdl, st: mdl.prior_raw(xs, st))(models, states)  # [M, n, T]
    return eqx.tree_at(lambda mdl: (mdl.prior_mean, mdl.prior_std), models,
                       (raw.mean(axis=1), raw.std(axis=1) + 1e-6))


# ----------------------------------------------------------------------------- driver
@dataclass
class TrainResult:
    models: object
    states: object
    history: list = field(default_factory=list)
    best_epoch: np.ndarray | None = None
    best_val_nll: np.ndarray | None = None
    train_seconds: float = 0.0


def train(
    data: Dataset,
    model_cfg: CNNConfig,
    cfg: TrainConfig,
    log_path: Path | None = None,
    verbose: bool = True,
    ckpt_dir: Path | None = None,
    stop_after: int | None = None,
) -> TrainResult:
    """
    With ``ckpt_dir``, the full training state is saved there every ``cfg.checkpoint_every`` epochs and an
    existing checkpoint is resumed from (same result as an uninterrupted run: the RNG key is part of the state).
    ``stop_after`` (testing only) returns after that many epochs in total, as if the process had died.
    """
    lr_for_epoch(cfg, 0)  # fails early on an unknown lr_schedule
    check_config(cfg)
    key = jax.random.PRNGKey(cfg.seed)
    k_init, k_train = jax.random.split(key)
    models, states = init_ensemble(model_cfg, n_slots(cfg), k_init)
    if model_cfg.prior_scale > 0:
        models = standardize_priors(models, states, data.x_train)
    params, static = eqx.partition(models, trainable_filter(models))
    optimizer = make_optimizer(cfg)
    opt_state = optimizer.init(params)

    x_tr, y_tr = jnp.asarray(data.x_train), jnp.asarray(data.y_train)
    n_train = len(data.x_train)
    epoch_fn = make_train_epoch(cfg, static, optimizer, n_train)
    x_unl = None
    if cfg.beta > 0 and cfg.repulsion_points == "unlabeled":
        if data.x_ood_val is None:
            raise ValueError("repulsion_points=unlabeled needs a holdout (data.x_ood_val)")
        x_unl = jnp.asarray(data.x_ood_val)
    w_boot = bootstrap_weights(cfg, n_train) if cfg.bootstrap else None
    extra = (x_unl, None if w_boot is None else jnp.asarray(w_boot))

    best_params, best_states = params, states
    best_val = np.full(n_slots(cfg), np.inf)
    best_epoch = np.full(n_slots(cfg), -1)
    history = []
    start_epoch, t_prev = 0, 0.0
    found = find_checkpoint(ckpt_dir) if ckpt_dir is not None else None
    if found is not None:
        like = TrainState(params, states, opt_state, best_params, best_states, k_train)
        st, info = load_checkpoint(found, like, cfg)
        params, states, opt_state = st.params, st.states, st.opt_state
        best_params, best_states, k_train = st.best_params, st.best_states, st.key
        start_epoch, t_prev = info["epoch"] + 1, info["time"]
        best_val, best_epoch = np.asarray(info["best_val"]), np.asarray(info["best_epoch"])
        history = info["history"]
        if verbose:
            print(f"resumed from checkpoint after epoch {info['epoch']} ({found})", flush=True)
    log_f = None
    if log_path:  # rewrite: drops records after the checkpoint and a line truncated by a crash
        log_f = open(log_path, "w")
        for rec in history:
            log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
    t0 = time.time() - t_prev
    for ep in range(start_epoch, cfg.epochs):
        if stop_after is not None and ep >= stop_after:
            break
        lr = lr_for_epoch(cfg, ep)
        opt_state.hyperparams["learning_rate"] = jnp.asarray(lr)
        k_train, k_perm, k_ep = jax.random.split(k_train, 3)
        perm = jax.random.permutation(k_perm, n_train)
        rep_idx = None if x_unl is None else unlabeled_indices(cfg, ep, n_train, len(x_unl))
        (params, states, opt_state, _), m = epoch_fn(
            params, states, opt_state, k_ep, perm, x_tr, y_tr, extra, rep_idx
        )
        if (ep + 1) % cfg.eval_every != 0 and ep + 1 < cfg.epochs:
            _maybe_checkpoint(ckpt_dir, cfg, ep, params, states, opt_state, best_params, best_states, k_train,
                              time.time() - t0, best_val, best_epoch, history)
            continue
        models = eqx.combine(params, static)
        mu_v, s2_v = predict(models, states, data.x_val, cfg.eval_batch_size)
        val_nll = member_val_nll(mu_v, s2_v, data.y_val, cfg.alpha, cfg.n_members)
        mu_v = mu_v[: cfg.n_members]
        ens_rmse = np.sqrt(((mu_v.mean(0) - data.y_val) ** 2).mean(0))
        improved = val_nll < best_val
        if cfg.selection == "per_member" and improved.any():
            mask = jnp.asarray(improved)
            best_params = _select(mask, params, best_params)
            best_states = _select(mask, states, best_states)
            best_val = np.where(improved, val_nll, best_val)
            best_epoch = np.where(improved, ep, best_epoch)
        rec = dict(
            epoch=ep, lr=lr, time=time.time() - t0,
            train_nll=np.asarray(m["nll"]).tolist(), rep=float(m["rep"]), h=float(m["h"]),
            sigma_stat_train=float(m["sigma_stat"]), gnorm=np.asarray(m["gnorm"]).tolist(),
            val_nll=val_nll.tolist(), val_rmse_ensmean=ens_rmse.tolist(),
            val_sigma_stat=float(mu_v.std(0).mean()),
        )
        if "sigma_stat_rep" in m:
            rec["sigma_stat_rep"] = float(m["sigma_stat_rep"])
        history.append(rec)
        if log_f:
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
        if verbose:
            print(
                f"ep {ep:3d} lr {lr:.2e} train_nll {np.mean(rec['train_nll'][: cfg.n_members]):+.4f} "
                f"val_nll {val_nll[: cfg.n_members].mean():+.4f} "
                f"(best {np.mean(best_val[: cfg.n_members]):+.4f}) "
                + (f"sigma_head {val_nll[-1]:+.4f} " if cfg.global_sigma else "")
                + f"rep {rec['rep']:.3g} h {rec['h']:.3g} sig_stat {rec['val_sigma_stat']:.4f} "
                f"[{rec['time']:.0f}s]",
                flush=True,
            )
        _maybe_checkpoint(ckpt_dir, cfg, ep, params, states, opt_state, best_params, best_states, k_train,
                          rec["time"], best_val, best_epoch, history)
    if log_f:
        log_f.close()
    if cfg.selection == "last":
        best_params, best_states = params, states
        best_epoch = np.full(n_slots(cfg), cfg.epochs - 1)
    return TrainResult(
        models=eqx.combine(best_params, static), states=best_states, history=history,
        best_epoch=best_epoch, best_val_nll=best_val, train_seconds=time.time() - t0,
    )


# ----------------------------------------------------------------------------- checkpoints
def _maybe_checkpoint(ckpt_dir, cfg, ep, params, states, opt_state, best_params, best_states, key, t, best_val,
                      best_epoch, history):
    if ckpt_dir is not None and cfg.checkpoint_every > 0 and (ep + 1) % cfg.checkpoint_every == 0 \
            and ep + 1 < cfg.epochs:
        save_checkpoint(
            ckpt_dir, TrainState(params, states, opt_state, best_params, best_states, key), cfg,
            dict(epoch=ep, time=t, best_val=best_val.tolist(), best_epoch=best_epoch.tolist(), history=history),
        )


class TrainState(eqx.Module):
    """Everything needed to continue training bit-for-bit (besides the config and the data)."""

    params: object
    states: object
    opt_state: object
    best_params: object
    best_states: object
    key: object


def _ckpt_cfg(cfg: TrainConfig) -> dict:
    """Config fields that must match for a resume (checkpoint_every / eval_batch_size may change).
    eval_every (at its default 1) and lr_schedule (at "cosine_restarts") are left out, so checkpoints written before
    they existed still resume."""
    d = asdict(cfg)
    d.pop("checkpoint_every")
    d.pop("eval_batch_size")
    if d["eval_every"] == 1:
        d.pop("eval_every")
    if d["lr_schedule"] == "cosine_restarts":
        d.pop("lr_schedule")
    if d.get("lr_schedule") != "constant_decay":
        d.pop("decay_frac")  # unused by the other schedules; keeps checkpoints written before it existed resumable
    for k, default in (("repulsion_kernel", "batch"), ("repulsion_points", "batch"), ("bandwidth", "median"),
                       ("bootstrap", False)):  # slice 008: at their defaults, older checkpoints still resume
        if d[k] == default:
            d.pop(k)
    return d


def save_checkpoint(ckpt_dir: Path, st: TrainState, cfg: TrainConfig, info: dict):
    """
    Atomic: written into ``<ckpt_dir>.tmp``, fsynced, then swapped in by rename, so a crash at any point
    leaves either the previous or the new complete checkpoint.
    """
    ckpt_dir = Path(ckpt_dir)
    tmp, old = ckpt_dir.with_name(ckpt_dir.name + ".tmp"), ckpt_dir.with_name(ckpt_dir.name + ".old")
    _rmdir(tmp)
    if ckpt_dir.exists():  # else .old may be the only complete checkpoint (crash between the renames): keep it
        _rmdir(old)
    tmp.mkdir(parents=True)
    eqx.tree_serialise_leaves(tmp / "state.eqx", st)
    (tmp / "state.json").write_text(json.dumps(dict(info, train_cfg=_ckpt_cfg(cfg))))
    fsync_paths(tmp / "state.eqx", tmp / "state.json")
    if ckpt_dir.exists():
        ckpt_dir.rename(old)
    tmp.rename(ckpt_dir)  # from here on ckpt_dir is complete
    fsync_paths(ckpt_dir / "state.json")  # also syncs the parent directory entry of the files
    fd = os.open(ckpt_dir.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    _rmdir(old)


def _rmdir(d: Path):
    if d.exists():
        for f in d.iterdir():
            f.unlink()
        d.rmdir()


def find_checkpoint(ckpt_dir: Path) -> Path | None:
    """The complete checkpoint to resume from: ``ckpt_dir``, or ``<ckpt_dir>.old`` if a crash hit between the
    two renames of ``save_checkpoint``. ``.tmp`` is never used (it may be incomplete)."""
    for d in (Path(ckpt_dir), Path(str(ckpt_dir) + ".old")):
        if (d / "state.json").exists() and (d / "state.eqx").exists():
            return d
    return None


def load_checkpoint(ckpt_dir: Path, like: TrainState, cfg: TrainConfig):
    """(TrainState, info dict). Raises if the checkpoint was written with a different training config."""
    ckpt_dir = Path(ckpt_dir)
    info = json.loads((ckpt_dir / "state.json").read_text())
    if info["train_cfg"] != _ckpt_cfg(cfg):
        raise ValueError(f"checkpoint {ckpt_dir} has a different train config: {info['train_cfg']} vs "
                         f"{_ckpt_cfg(cfg)}; delete it to start over")
    return eqx.tree_deserialise_leaves(ckpt_dir / "state.eqx", like), info


def remove_checkpoint(ckpt_dir: Path):
    for d in (Path(ckpt_dir), Path(str(ckpt_dir) + ".tmp"), Path(str(ckpt_dir) + ".old")):
        _rmdir(d)


# ----------------------------------------------------------------------------- I/O
def fsync_paths(*paths: Path):
    """Force files (and their directories) to disk. A crash right after a write otherwise leaves 0-byte files
    (happened 2026-11-11 under WSL: training finished, all outputs empty)."""
    dirs = set()
    for p in map(Path, paths):
        with open(p, "rb") as f:
            os.fsync(f.fileno())
        dirs.add(p.parent)
    for d in dirs:
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def save_ensemble(path: Path, result: TrainResult, model_cfg: CNNConfig, cfg: TrainConfig):
    """``<path>/ensemble.eqx`` (stacked models + states) and ``<path>/meta.json``."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(path / "ensemble.eqx", (result.models, result.states))
    meta = dict(
        model_cfg=asdict(model_cfg), train_cfg=asdict(cfg),
        best_epoch=np.asarray(result.best_epoch).tolist(),
        best_val_nll=np.asarray(result.best_val_nll).tolist(),
        train_seconds=result.train_seconds,
    )
    (path / "meta.json").write_text(json.dumps(meta, indent=2))
    fsync_paths(path / "ensemble.eqx", path / "meta.json")


def load_ensemble(path: Path):
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    mc = meta["model_cfg"]
    mc = {k: tuple(v) if isinstance(v, list) else v for k, v in mc.items()}
    model_cfg = CNNConfig(**mc)
    tc = meta["train_cfg"]
    like = init_ensemble(model_cfg, tc["n_members"] + int(tc.get("global_sigma", False)), jax.random.PRNGKey(0))
    models, states = eqx.tree_deserialise_leaves(path / "ensemble.eqx", like)
    return models, states, meta


def predictions_original_units(mus, s2s, scaler) -> np.ndarray:
    """[M, N, T, 2] (mu, sigma^2) in original units: the format of ensemble_predictions.npz."""
    mu = scaler.inverse_mu(mus.astype(np.float64))
    s2 = scaler.inverse_sigma2(s2s.astype(np.float64))
    return np.stack([mu, s2], axis=-1).astype(np.float32)
