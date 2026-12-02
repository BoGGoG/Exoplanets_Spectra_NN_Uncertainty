"""
Equinox port of ``source.models.classical.CNNTimeSeriesRegressor``.

Unlike the usual Equinox convention, the model works on a whole batch ``x: [B, L]`` (BatchNorm needs
the batch), and the layers are vmapped over the batch internally. BatchNorm state (running mean/var)
lives in an ``eqx.nn.State``; build with ``eqx.nn.make_with_state(CNNRegressor)(cfg, key=key)``.

Architecture (see the PyTorch class for the reference):
    x -> per-spectrum (x - mean) / (std_unbiased + 1e-8)
      -> [Conv1d(k, stride, pad=3*dil, dil=2^i, C=base*2^i) -> BatchNorm1d -> SiLU -> Dropout] x num_blocks
         -> concat(global avg pool, global max pool)                       (2C)
      +  [Linear -> ELU -> Dropout]* -> Linear                              (2C)
      -> per target: [Linear -> ELU -> Dropout]* -> Linear(2) -> (mu, softplus(raw))
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import equinox as eqx
import jax
import jax.numpy as jnp

NORMALIZER_EPS = 1e-8


@dataclass(frozen=True)
class CNNConfig:
    """Hyperparameters; defaults = the baseline runs/2025_09_10 ensemble_2."""

    in_length: int = 51
    n_out_features: int = 6
    in_channels: int = 1
    num_blocks: int = 3
    base_channels: int = 64
    kernel_size: int = 7
    stride: int = 2
    fc_enc_hidden_dims: tuple[int, ...] = (450,)
    feature_heads_dims: tuple[int, ...] = (300, 500, 400)
    dropout: float = 0.1
    bn_eps: float = 1e-5
    bn_momentum: float = 0.1  # PyTorch convention: new = (1-m)*old + m*batch
    prior_scale: float = 0.0  # > 0: add a frozen random prior network (``PriorNet``, slice 008); 0 = plain CNNRegressor

    @classmethod
    def from_dict(cls, d: dict) -> "CNNConfig":
        """Accepts PyTorch-style hparams (``cnn_enc_kernel_size`` etc.)."""
        m = dict(d)
        ren = {"cnn_enc_kernel_size": "kernel_size", "cnn_enc_stride": "stride"}
        m = {ren.get(k, k): v for k, v in m.items()}
        names = cls.__dataclass_fields__.keys()
        m = {k: (tuple(v) if isinstance(v, list) else v) for k, v in m.items() if k in names}
        return cls(**m)


def _softplus_torch(x, threshold: float = 20.0):
    """torch.nn.Softplus(beta=1, threshold=20): linear above the threshold."""
    return jnp.where(x > threshold, x, jnp.log1p(jnp.exp(jnp.minimum(x, threshold))))


def _dropout(x, p: float, key, inference: bool):
    if inference or p == 0.0:
        return x
    keep = jax.random.bernoulli(key, 1.0 - p, x.shape)
    return jnp.where(keep, x / (1.0 - p), 0.0)


def _linear(key, d_in: int, d_out: int) -> eqx.nn.Linear:
    """Linear with Xavier-uniform weights and zero bias (``reset_weights_default``)."""
    lin = eqx.nn.Linear(d_in, d_out, key=key)
    bound = math.sqrt(6.0 / (d_in + d_out))
    w = jax.random.uniform(key, (d_out, d_in), minval=-bound, maxval=bound)
    return eqx.tree_at(lambda l: (l.weight, l.bias), lin, (w, jnp.zeros(d_out)))


def _conv(key, c_in, c_out, k, stride, dilation, padding) -> eqx.nn.Conv1d:
    """Conv1d with Kaiming-uniform (a=0, relu) weights and zero bias."""
    conv = eqx.nn.Conv1d(
        c_in, c_out, k, stride=stride, padding=padding, dilation=dilation, key=key
    )
    bound = math.sqrt(6.0 / (c_in * k))
    w = jax.random.uniform(key, (c_out, c_in, k), minval=-bound, maxval=bound)
    # note: eqx Conv1d bias has shape [C, 1]
    return eqx.tree_at(lambda c: (c.weight, c.bias), conv, (w, jnp.zeros((c_out, 1))))


class BatchNorm1d(eqx.Module):
    """
    torch.nn.BatchNorm1d semantics on [B, C, L]:
    training normalizes with the biased batch variance and updates the running variance with the
    unbiased one; inference uses the running statistics.
    """

    weight: jax.Array
    bias: jax.Array
    state_index: eqx.nn.StateIndex
    eps: float = eqx.field(static=True)
    momentum: float = eqx.field(static=True)

    def __init__(self, channels: int, eps: float = 1e-5, momentum: float = 0.1):
        self.weight = jnp.ones(channels)
        self.bias = jnp.zeros(channels)
        self.state_index = eqx.nn.StateIndex(
            (jnp.zeros(channels), jnp.ones(channels))
        )
        self.eps = eps
        self.momentum = momentum

    def __call__(self, x, state: eqx.nn.State, inference: bool):
        if inference:
            mean, var = state.get(self.state_index)
        else:
            mean = x.mean(axis=(0, 2))
            var = x.var(axis=(0, 2))
            n = x.shape[0] * x.shape[2]
            run_mean, run_var = state.get(self.state_index)
            m = self.momentum
            run_mean = (1 - m) * run_mean + m * mean
            run_var = (1 - m) * run_var + m * var * (n / max(n - 1, 1))
            state = state.set(
                self.state_index,
                (jax.lax.stop_gradient(run_mean), jax.lax.stop_gradient(run_var)),
            )
        inv = jax.lax.rsqrt(var + self.eps)
        y = (x - mean[None, :, None]) * (inv * self.weight)[None, :, None]
        return y + self.bias[None, :, None], state


class CNNRegressor(eqx.Module):
    convs: list[eqx.nn.Conv1d]
    bns: list[BatchNorm1d]
    fc_encoder: list[eqx.nn.Linear]  # hidden layers + last
    heads: list[list[eqx.nn.Linear]]  # per target: hidden layers + last (2 outputs)
    dropout: float = eqx.field(static=True)

    def __init__(self, cfg: CNNConfig = CNNConfig(), *, key):
        k_cnn, k_fc, k_heads = jax.random.split(key, 3)
        convs, bns = [], []
        channels = cfg.in_channels
        for i, k in enumerate(jax.random.split(k_cnn, cfg.num_blocks)):
            out_ch, dil = cfg.base_channels * 2**i, 2**i
            convs.append(_conv(k, channels, out_ch, cfg.kernel_size, cfg.stride, dil, 3 * dil))
            bns.append(BatchNorm1d(out_ch, cfg.bn_eps, cfg.bn_momentum))
            channels = out_ch
        enc_dim = 2 * channels
        self.convs, self.bns = convs, bns

        dims = [cfg.in_length, *cfg.fc_enc_hidden_dims, enc_dim]
        keys = jax.random.split(k_fc, len(dims) - 1)
        self.fc_encoder = [_linear(k, a, b) for k, a, b in zip(keys, dims[:-1], dims[1:])]

        heads = []
        dims = [enc_dim, *cfg.feature_heads_dims, 2]
        for kh in jax.random.split(k_heads, cfg.n_out_features):
            keys = jax.random.split(kh, len(dims) - 1)
            heads.append([_linear(k, a, b) for k, a, b in zip(keys, dims[:-1], dims[1:])])
        self.heads = heads
        self.dropout = cfg.dropout

    def __call__(self, x, state: eqx.nn.State, *, key=None, inference: bool = False):
        """
        x: [B, L] raw spectra. Returns ((mus [B, T], sigmas2 [B, T]), state).
        ``key`` is required when ``inference=False`` (dropout).
        """
        n_drop = len(self.convs) + len(self.fc_encoder) + sum(len(h) for h in self.heads)
        keys = list(jax.random.split(key, n_drop)) if not inference else [None] * n_drop
        p = self.dropout

        mean = x.mean(axis=1, keepdims=True)
        std = x.std(axis=1, keepdims=True, ddof=1)
        x = (x - mean) / (std + NORMALIZER_EPS)

        z = x[:, None, :]  # [B, 1, L]
        for conv, bn in zip(self.convs, self.bns):
            z = jax.vmap(conv)(z)
            z, state = bn(z, state, inference)
            z = _dropout(jax.nn.silu(z), p, keys.pop(), inference)
        cnn_enc = jnp.concatenate([z.mean(axis=-1), z.max(axis=-1)], axis=1)

        h = x
        for lin in self.fc_encoder[:-1]:
            h = _dropout(jax.nn.elu(jax.vmap(lin)(h)), p, keys.pop(), inference)
        enc = cnn_enc + jax.vmap(self.fc_encoder[-1])(h)

        mus, s2 = [], []
        for head in self.heads:
            h = enc
            for lin in head[:-1]:
                h = _dropout(jax.nn.elu(jax.vmap(lin)(h)), p, keys.pop(), inference)
            o = jax.vmap(head[-1])(h)
            mus.append(o[:, 0])
            s2.append(_softplus_torch(o[:, 1]))
        return (jnp.stack(mus, axis=1), jnp.stack(s2, axis=1)), state


class PriorNet(eqx.Module):
    """
    Random prior network (Osband et al. 2018; slice 008): mu(x) = g(x) + s * (p(x) - prior_mean) / prior_std, sigma^2 from g alone.
    ``p`` is a randomly initialised CNNRegressor that is never trained (excluded from the optimizer by ``trainable_filter``; its output
    is under stop-gradient) and always runs in inference mode (BatchNorm with its initial statistics). ``prior_mean`` / ``prior_std``
    (per target) standardize p on the training spectra (``standardize_priors``), so ``scale`` is in standardized label units.
    """

    net: CNNRegressor
    prior: CNNRegressor
    prior_mean: jax.Array
    prior_std: jax.Array
    scale: float = eqx.field(static=True)

    def __init__(self, cfg: CNNConfig, *, key):
        self.net = CNNRegressor(cfg, key=key)  # same init as without prior
        self.prior = CNNRegressor(cfg, key=jax.random.fold_in(key, 1))
        self.prior_mean = jnp.zeros(cfg.n_out_features)
        self.prior_std = jnp.ones(cfg.n_out_features)
        self.scale = float(cfg.prior_scale)

    def prior_raw(self, x, state):
        (p, _), _ = self.prior(x, state, inference=True)
        return p

    def __call__(self, x, state: eqx.nn.State, *, key=None, inference: bool = False):
        (mu, s2), state = self.net(x, state, key=key, inference=inference)
        p = jax.lax.stop_gradient((self.prior_raw(x, state) - self.prior_mean) / self.prior_std)
        return (mu + self.scale * p, s2), state


def make_model(cfg: CNNConfig, *, key):
    """CNNRegressor, or PriorNet if ``cfg.prior_scale > 0``."""
    return PriorNet(cfg, key=key) if cfg.prior_scale > 0 else CNNRegressor(cfg, key=key)


def trainable_filter(models):
    """Filter spec for ``eqx.partition``: inexact arrays, except the frozen prior parts of a PriorNet."""
    spec = jax.tree_util.tree_map(eqx.is_inexact_array, models)
    if isinstance(models, PriorNet):
        frozen = lambda t: jax.tree_util.tree_map(lambda _: False, t)  # noqa: E731
        spec = eqx.tree_at(lambda m: (m.prior, m.prior_mean, m.prior_std), spec,
                           (frozen(models.prior), False, False))
    return spec


def n_params(model) -> int:
    """Trainable parameters (a PriorNet's frozen prior is not counted)."""
    return sum(a.size for a in jax.tree_util.tree_leaves(eqx.filter(model, trainable_filter(model))))
