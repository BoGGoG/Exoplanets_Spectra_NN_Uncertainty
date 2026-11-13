"""Losses. Same formulas as the PyTorch code in ``source/models/common.py``."""

import jax.numpy as jnp

NLL_EPS = 1e-8


def gaussian_nll(mus, sigmas2, y, alpha: float = 1.0, reduction: str | None = "mean"):
    """
    Gaussian NLL up to constants, diagonal covariance (= ``NLLLossMultivariate``):

        0.5 * log(sigma^2 + eps) + alpha * 0.5 * (y - mu)^2 / (sigma^2 + eps)

    Shapes [batch, n_targets]. reduction: "mean" (sum over targets, mean over batch),
    "sum" (sum over both), "per_sample" (sum over targets, shape [batch]), None (elementwise).
    """
    s2 = sigmas2 + NLL_EPS
    losses = 0.5 * jnp.log(s2) + alpha * 0.5 * (y - mus) ** 2 / s2
    if reduction == "mean":
        return losses.sum(axis=1).mean()
    if reduction == "sum":
        return losses.sum()
    if reduction == "per_sample":
        return losses.sum(axis=1)
    return losses
