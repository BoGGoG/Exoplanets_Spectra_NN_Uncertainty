"""
Function-space KDE repulsion (D'Angelo & Fortuin 2021; Bahl et al. 2025, Eq. 24).

Loss term for an ensemble with member outputs f_i (on the current batch, flattened):

    R = (beta / N_train) * sum_i  sum_j k(f_i, sg f_j) / sg(sum_j k(f_i, f_j))

Its gradient w.r.t. f_i equals that of the form used here,

    R' = (beta / N_train) * sum_i logsumexp_j( -|f_i - sg f_j|^2 / h ),

(RBF kernel k = exp(-d^2/h)), whose value is better behaved (log of a sum >= 1 term).
Bandwidth: median heuristic on the off-diagonal squared distances, h = med(d^2) / log M, under
stop-gradient. Squared distances are computed explicitly (no sqrt), so the gradient at d = 0 is finite.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

REPULSION_SPACES = ("mu", "mu_logs2", "loglik")


def repulsion_features(mus, sigmas2, y, space: str):
    """
    Member outputs used for the kernel, flattened per member: [M, D].
    mus, sigmas2: [M, B, T] (standardized units); y: [B, T].
    """
    m = mus.shape[0]
    if space == "mu":
        f = mus
    elif space == "mu_logs2":
        f = jnp.concatenate([mus, jnp.log(sigmas2 + 1e-8)], axis=-1)
    elif space == "loglik":
        # per-sample, per-target Gaussian log-likelihood (up to constants)
        s2 = sigmas2 + 1e-8
        f = -0.5 * jnp.log(s2) - 0.5 * (y[None] - mus) ** 2 / s2
    else:
        raise ValueError(f"unknown repulsion space {space!r}; use one of {REPULSION_SPACES}")
    return f.reshape(m, -1)


def pairwise_sq_dists(f, g):
    """|f_i - g_j|^2 for f [M, D], g [M, D] -> [M, M], without sqrt."""
    diff = f[:, None, :] - g[None, :, :]
    return jnp.sum(diff * diff, axis=-1)


def median_bandwidth(d2):
    """h = median of off-diagonal d^2 / log M (stop-gradient). Falls back to 1 for degenerate cases."""
    m = d2.shape[0]
    iu = np.triu_indices(m, 1)  # d2 is symmetric: median over i<j = median over i!=j
    h = jnp.median(jax.lax.stop_gradient(d2)[iu]) / np.log(m)
    return jnp.where(h > 0, h, 1.0)


def repulsion_term(f, h=None):
    """
    sum_i logsumexp_j(-|f_i - sg f_j|^2 / h)  (without the beta/N factor).
    f: [M, D]. Returns (value, h).
    """
    m = f.shape[0]
    if m < 2:
        return jnp.zeros((), f.dtype), jnp.ones((), f.dtype)
    d2_sg = pairwise_sq_dists(jax.lax.stop_gradient(f), jax.lax.stop_gradient(f))
    if h is None:
        h = median_bandwidth(d2_sg)
    h = jax.lax.stop_gradient(h)
    d2 = pairwise_sq_dists(f, jax.lax.stop_gradient(f))
    return jnp.sum(jax.nn.logsumexp(-d2 / h, axis=1)), h
