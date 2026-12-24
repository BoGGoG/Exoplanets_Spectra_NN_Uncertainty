"""Posterior densities of the network's Gaussian head and scores from them (slice 019, R7 and R9). numpy, float64.

Members give mu [M, B, d] and L [M, B, d, d] (covariance L L^T) in prior-sd units z = (theta - prior mean) / prior sd. All log densities here are
normalized, with every constant, in nats *per unit prior cube* u = (theta - low) / (high - low): the prior itself has ln q = 0, so -ln q is
the loss against the prior. The ensemble is the mean of the member densities, not one Gaussian with matched moments."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, ndtr

LN_SD_CUBE = 0.5 * np.log(12.0)   # z = (u - 1/2) sqrt(12), so ln q(u) = ln q(z) + d ln sqrt(12)


def constant(d):
    """What ``binning.model.gaussian_nll`` leaves out: -ln q(u) = gaussian_nll + constant(d)."""
    return 0.5 * d * np.log(2 * np.pi) - d * LN_SD_CUBE


def mahalanobis2(mu, L, z):
    """|L^-1 (z - mu)|^2 [M, B]; z [B, d]."""
    v = np.linalg.solve(np.asarray(L, np.float64), (np.asarray(z, np.float64) - np.asarray(mu, np.float64))[..., None])[..., 0]
    return (v**2).sum(-1)


def log_prob_members(mu, L, z):
    """ln q_m(u) of every member [M, B]."""
    ld = np.log(np.diagonal(np.asarray(L, np.float64), axis1=-2, axis2=-1)).sum(-1)
    return -(0.5 * mahalanobis2(mu, L, z) + ld + constant(np.shape(mu)[-1]))


def log_prob(mu, L, z):
    """ln of the mean of the member densities [B]."""
    lp = log_prob_members(mu, L, z)
    return logsumexp(lp, axis=0) - np.log(len(lp))


def log_prob_matched(mu, L, z):
    """ln density of the one Gaussian with the mixture's mean and covariance [B] (only to compare with slices before 019)."""
    mu, L = np.asarray(mu, np.float64), np.asarray(L, np.float64)
    m = mu.mean(0)
    cov = (L @ np.swapaxes(L, -1, -2)).mean(0) + np.einsum("mbi,mbj->bij", mu - m, mu - m) / len(mu)
    return log_prob_members(m[None], np.linalg.cholesky(cov)[None], z)[0]


def sample(rng, mu, L, n):
    """n draws of z per spectrum from the mixture [n, B, d]."""
    M, B, d = np.shape(mu)
    k, b = rng.integers(M, size=(n, B)), np.arange(B)
    return np.asarray(mu)[k, b] + np.einsum("nbij,nbj->nbi", np.asarray(L)[k, b], rng.standard_normal((n, B, d)))


def moments(mu, L):
    """Mean and sd of every parameter of the mixture [B, d]; with one member its own."""
    mu, L = np.asarray(mu, np.float64), np.asarray(L, np.float64)
    m = mu.mean(0)
    return m, np.sqrt(((L**2).sum(-1) + (mu - m) ** 2).mean(0))


def pit(mu, L, z):
    """Quantile of the truth in the mixture's one-parameter posteriors [B, d]. The truth is inside the central interval of content p if |pit - 1/2| < p / 2."""
    return ndtr((np.asarray(z, np.float64) - mu) / np.sqrt((np.asarray(L, np.float64) ** 2).sum(-1))).mean(0)
