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


# ----------------------------------------------------------------------------- per-spectrum kernel (slice 008)
REPULSION_KERNELS = ("batch", "per_spectrum", "per_target")
REPULSION_POINTS = ("batch", "unlabeled")


def per_target_repulsion(mus, h):
    """
    Kernel per spectrum *and per target* (slice 008): mean over the spectra b of the batch of

        sum_d sum_i logsumexp_j(-(mu_id(b) - sg mu_jd(b))^2 / h_d),     mus: [M, B, T] (standardized units),

    i.e. one one-dimensional kernel per target d, each with its own fixed bandwidth h_d. With a single kernel over all targets
    (``per_spectrum_repulsion``) the members spread along the targets that are cheap to move; here every target gets its own push,
    which fades once |mu_id - mu_jd|^2 >> h_d. ``h``: a float (same for all targets) or a sequence of T floats.
    For T = 1 this equals ``per_spectrum_repulsion`` with the same fixed h. Returns (value, mean of h_d).
    """
    m = mus.shape[0]
    if m < 2:
        return jnp.zeros((), mus.dtype), jnp.ones((), mus.dtype)
    hs = jax.lax.stop_gradient(jnp.broadcast_to(jnp.asarray(h, mus.dtype), mus.shape[-1:]))  # [T]
    f = jnp.swapaxes(mus, 0, 1)  # [B, M, T]
    d2 = (f[:, :, None, :] - jax.lax.stop_gradient(f)[:, None, :, :]) ** 2  # [B, M(i), M(j), T]
    val = jnp.sum(jax.nn.logsumexp(-d2 / hs, axis=2), axis=(1, 2))  # [B]
    return val.mean(), hs.mean()


def per_spectrum_repulsion(mus, h="median"):
    """
    Kernel per spectrum (slice 008): mean over the spectra b of the batch of

        sum_i logsumexp_j(-|mu_i(b) - sg mu_j(b)|^2 / h),     mu_i(b) in R^T (standardized units),

    i.e. the members are asked to disagree on each single spectrum (the ``batch`` kernel of ``repulsion_term`` sees the whole
    batch as one vector). The mean over spectra matches the batch mean of the NLL. mus: [M, B, T].
    ``h``: a fixed bandwidth (float, the target spread; the push fades once |mu_i - mu_j|^2 >> h) or "median" (median heuristic
    per spectrum, as ``median_bandwidth``). Returns (value, mean h over the batch).
    """
    m = mus.shape[0]
    if m < 2:
        return jnp.zeros((), mus.dtype), jnp.ones((), mus.dtype)
    f = jnp.swapaxes(mus, 0, 1)  # [B, M, T]
    if isinstance(h, str):
        if h != "median":
            raise ValueError(f"bandwidth must be a float or 'median', got {h!r}")
        hs = jax.vmap(lambda g: median_bandwidth(pairwise_sq_dists(g, g)))(jax.lax.stop_gradient(f))  # [B]
    else:
        hs = jnp.full(f.shape[0], float(h), f.dtype)
    hs = jax.lax.stop_gradient(hs)
    d2 = jax.vmap(lambda g: pairwise_sq_dists(g, jax.lax.stop_gradient(g)))(f)  # [B, M, M]
    val = jnp.sum(jax.nn.logsumexp(-d2 / hs[:, None, None], axis=2), axis=1)  # [B]
    return val.mean(), hs.mean()
