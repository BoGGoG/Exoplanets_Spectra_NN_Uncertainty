"""
Deep Sets encoder with a full-covariance Gaussian output (plan Sec. 5, Fig. 5 c1 + e).

Token per bin (plan Sec. 5): position u = normalized log lambda (with a positional encoding: sin/cos(2 pi k u), k = 1, 2, 4, ..., 2^(n_freq-1)),
relative width log(dlambda/lambda), depth y, error bar log sigma; each in fixed units.
    h = rho( slog( sum_i mask_i phi(t_i) ) ),   slog(x) = sign(x) log(1 + |x|)   (a fixed elementwise map of the sum)
Oracle option (slice 009, step 1; ``SetConfig.oracle_fbar``, off by default): the token also gets the exact bin average fbar_i of the toy
template as a 25th feature, computed inside the model from (lo, hi). Diagnostic only (a real spectrum has no known template): it tells apart
"learning the bin physics fbar(lambda, dlambda) is slow" from "pooling / head / optimization is slow".
Precision option (slice 009, option (b); ``SetConfig.precision_feats``, off by default): two more token features that every real spectrum has,
the inverse-variance weight w = (SIGMA_REF / sigma)^2 and w * (y - Y_CENTRE) / Y_SCALE. The exact posterior is built from sums of
w h h^T and w h y over the bins (h = (1, fbar)); with w and w y as inputs, phi needs not learn exp(-2 log sigma) and its products.
Output: mean mu (d) and a lower-triangular Cholesky factor L of the covariance (positive diagonal via softplus) in prior-standardized units
z = (theta - m0) / s0. Loss: Gaussian NLL  0.5 |L^-1 (z - mu)|^2 + sum log diag L  (+ const).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .operator import bin_average
from .toy import LAM_MAX, LAM_MIN, SIGMA_REF, Toy

LOG_RANGE = float(np.log(LAM_MAX / LAM_MIN))
Y_CENTRE, Y_SCALE = 1.5, 0.5
FBAR_CENTRE, FBAR_SCALE = 0.25, 0.3   # mean and sd of fbar over random layouts with R in [0.5, 100]


@lru_cache(maxsize=1)
def _toy_arrays():
    """(grid, f, cum) of the toy as numpy float64 (become jit constants; not model parameters, so not trained or saved)."""
    toy = Toy.make()
    return toy.grid, toy.f, toy.cum


def exact_fbar(lo, hi):
    """Exact top-hat bin average of the toy template (jnp; float32 inside jit: largest absolute error 1.3e-5 at R <= 100, 2e-4 at R 300-1000)."""
    g, f, c = (jnp.asarray(a, dtype=lo.dtype) for a in _toy_arrays())
    return bin_average(g, f, c, lo, hi, xp=jnp)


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
    oracle_fbar: bool = False  # slice 009 step 1: exact bin average as an extra token feature (diagnostic)
    precision_feats: bool = False  # slice 009 option (b): w = (SIGMA_REF / sigma)^2 and w (y - Y_CENTRE) / Y_SCALE as token features

    @property
    def n_tril(self) -> int:
        return self.d_out * (self.d_out + 1) // 2

    @property
    def n_token(self) -> int:
        return 4 + 2 * self.n_freq + (1 if self.oracle_fbar else 0) + (2 if self.precision_feats else 0)


def tokens(lo, hi, y, sigma, n_freq: int, oracle_fbar: bool = False, precision_feats: bool = False):
    """Token features [..., n, 4 + 2 n_freq (+ 1 with oracle_fbar) (+ 2 with precision_feats)] (jnp)."""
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
    if oracle_fbar:
        feats.append(((exact_fbar(lo, hi) - FBAR_CENTRE) / FBAR_SCALE)[..., None])
    if precision_feats:  # w: median 0.2, 99 % below 11 over the bins of random layouts with R in [0.5, 100]
        w = (SIGMA_REF / sigma) ** 2
        feats += [w[..., None], (w * (y - Y_CENTRE) / Y_SCALE)[..., None]]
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
        self.phi = _mlp(cfg.n_token, cfg.phi_width, cfg.phi_depth, cfg.code_dim, k1)
        self.rho = _mlp(cfg.code_dim, cfg.rho_width, cfg.rho_depth, cfg.d_out + cfg.n_tril, k2)

    def summary(self, lo, hi, y, sigma, mask):
        """h-input for one spectrum: slog(sum of codes). Shapes [n]."""
        t = tokens(lo, hi, y, sigma, self.cfg.n_freq, self.cfg.oracle_fbar, self.cfg.precision_feats)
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
