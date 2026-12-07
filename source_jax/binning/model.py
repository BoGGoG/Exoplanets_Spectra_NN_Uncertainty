"""
Deep Sets encoder with a full-covariance Gaussian output (plan Sec. 5, Fig. 5 c1 + e).

Token per bin (plan Sec. 5): position u = normalized log lambda (with a positional encoding: sin/cos(2 pi k u), k = 1, 2, 4, ..., 2^(n_freq-1)),
relative width log(dlambda/lambda), depth y, error bar log sigma; each in fixed units.
    h = rho( slog( sum_i mask_i phi(t_i) ) ),   slog(x) = sign(x) log(1 + |x|)   (a fixed elementwise map of the sum)
Output: mean mu (d) and a lower-triangular Cholesky factor L of the covariance (positive diagonal via softplus) in prior-standardized units
z = (theta - m0) / s0. Loss: Gaussian NLL  0.5 |L^-1 (z - mu)|^2 + sum log diag L  (+ const).
"""

from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .toy import LAM_MAX, LAM_MIN, SIGMA_REF

LOG_RANGE = float(np.log(LAM_MAX / LAM_MIN))
Y_CENTRE, Y_SCALE = 1.5, 0.5


@dataclass(frozen=True)
class SetConfig:
    d_out: int = 2
    n_freq: int = 10          # positional encoding frequencies 1 .. 2^(n_freq-1) (in units of the full log-lambda range)
    phi_width: int = 128
    phi_depth: int = 3
    code_dim: int = 64
    rho_width: int = 256
    rho_depth: int = 3
    min_diag: float = 1e-3

    @property
    def n_tril(self) -> int:
        return self.d_out * (self.d_out + 1) // 2


def tokens(lo, hi, y, sigma, n_freq: int):
    """Token features [..., n, 4 + 2 n_freq] (jnp)."""
    lam = 0.5 * (lo + hi)
    width = hi - lo
    u = (jnp.log(lam) - np.log(LAM_MIN)) / LOG_RANGE
    k = 2.0 ** jnp.arange(n_freq)
    ang = 2 * jnp.pi * u[..., None] * k
    feats = [
        (u - 0.5)[..., None] * 2.0,
        ((jnp.log(width / lam) + 3.0) / 2.0)[..., None],
        ((y - Y_CENTRE) / Y_SCALE)[..., None],
        (jnp.log(sigma / SIGMA_REF))[..., None],
        jnp.sin(ang),
        jnp.cos(ang),
    ]
    return jnp.concatenate(feats, -1)


def _mlp(in_dim, width, depth, out_dim, key):
    return eqx.nn.MLP(in_dim, out_dim, width, depth, activation=jax.nn.gelu, key=key)


class DeepSetsGaussian(eqx.Module):
    phi: eqx.nn.MLP
    rho: eqx.nn.MLP
    cfg: SetConfig = eqx.field(static=True)

    def __init__(self, cfg: SetConfig, *, key):
        k1, k2 = jax.random.split(key)
        self.cfg = cfg
        self.phi = _mlp(4 + 2 * cfg.n_freq, cfg.phi_width, cfg.phi_depth, cfg.code_dim, k1)
        self.rho = _mlp(cfg.code_dim, cfg.rho_width, cfg.rho_depth, cfg.d_out + cfg.n_tril, k2)

    def summary(self, lo, hi, y, sigma, mask):
        """h-input for one spectrum: slog(sum of codes). Shapes [n]."""
        t = tokens(lo, hi, y, sigma, self.cfg.n_freq)
        codes = jax.vmap(self.phi)(t)
        s = jnp.sum(jnp.where(mask[:, None], codes, 0.0), axis=0)
        return jnp.sign(s) * jnp.log1p(jnp.abs(s))

    def __call__(self, lo, hi, y, sigma, mask):
        """(mu [d], L [d, d]) for one spectrum."""
        out = self.rho(self.summary(lo, hi, y, sigma, mask))
        d = self.cfg.d_out
        mu = out[:d]
        raw = out[d:]
        rows, cols = np.tril_indices(d)
        L = jnp.zeros((d, d)).at[rows, cols].set(raw)
        diag = jax.nn.softplus(jnp.diag(L)) + self.cfg.min_diag
        L = L.at[np.arange(d), np.arange(d)].set(diag)
        return mu, L


def gaussian_nll(mu, L, z):
    """NLL of z under N(mu, L L^T), without the constant (d/2) log 2 pi."""
    v = jax.scipy.linalg.solve_triangular(L, z - mu, lower=True)
    return 0.5 * jnp.sum(v * v) + jnp.sum(jnp.log(jnp.diag(L)))
