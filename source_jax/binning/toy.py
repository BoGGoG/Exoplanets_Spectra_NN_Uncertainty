"""
Stage 0a of the binning-independent plan: the exact linear toy (plan Sec. 6, "0a"; slice 007 protocol).

    d(lambda) = r + a f(lambda),   theta = (r, a),   prior N(m0, diag(s0^2)),
    y_i = r + a fbar_i + eps_i,    eps_i ~ N(0, sigma_i^2),   fbar_i = top-hat average of f over bin i,
    sigma_i = SIGMA_REF sqrt(WIDTH_REF / dlambda_i) * m,   m = exposure factor (one per spectrum, independent of theta).

The template f is the one of plan Fig. 1 (docs/plans/make_concept_figure.py): two bands with unresolved line structure.
The posterior is Gaussian and exact:  P = (S^-1 + sum_i h_i h_i^T / sigma_i^2)^-1,  mean = P (S^-1 m0 + sum_i h_i y_i / sigma_i^2),  h_i = (1, fbar_i).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .operator import bin_average, check_inside, cumulative_integral

LAM_MIN, LAM_MAX, N_FINE = 0.5, 9.5, 18001
PRIOR_MEAN = np.array([1.0, 1.0])
PRIOR_SD = np.array([0.35, 0.45])
SIGMA_REF, WIDTH_REF = 0.075, 0.3
EXPOSURE_RANGE = (0.5, 2.0)  # sigma multiplier m, log-uniform
PARAM_NAMES = ("r", "a")


def _gauss(x, mu, s):
    return np.exp(-0.5 * ((x - mu) / s) ** 2)


def template(lam: np.ndarray) -> np.ndarray:
    """f(lambda) of plan Fig. 1: band 1 at 2.05 (height 1), band 2 at 6.5 (height 0.5, wider), lines of period 0.11 (±28 %)."""
    lines = 1 + 0.28 * np.cos(2 * np.pi * lam / 0.11)
    return (1.0 * _gauss(lam, 2.05, 0.32) + 0.5 * _gauss(lam, 6.5, 1.2)) * lines


@dataclass(frozen=True)
class Toy:
    """Fine grid, template and its cumulative integral (float64 numpy)."""

    grid: np.ndarray
    f: np.ndarray
    cum: np.ndarray

    @classmethod
    def make(cls) -> "Toy":
        grid = np.linspace(LAM_MIN, LAM_MAX, N_FINE)
        f = template(grid)
        return cls(grid=grid, f=f, cum=cumulative_integral(grid, f))

    def fbar(self, lo, hi, xp=np, arrays=None):
        """Bin averages of f. ``arrays`` = (grid, f, cum) already converted for ``xp`` (e.g. jnp arrays inside jit)."""
        g, f, c = arrays if arrays is not None else (self.grid, self.f, self.cum)
        return bin_average(g, f, c, lo, hi, xp=xp)

    def check(self, lo, hi):
        check_inside(lo, hi, self.grid)


def noise_sd(width, exposure):
    """sigma_i = SIGMA_REF sqrt(WIDTH_REF / width) * m (photon-noise scaling with the bin width)."""
    return SIGMA_REF * np.sqrt(WIDTH_REF / width) * exposure


def exact_posterior(fbar: np.ndarray, y: np.ndarray, sigma: np.ndarray, mask: np.ndarray | None = None):
    """Exact posterior (mean [B, 2], cov [B, 2, 2]) for padded batches [B, n] (float64)."""
    fbar, y, sigma = (np.asarray(v, dtype=np.float64) for v in (fbar, y, sigma))
    w = 1.0 / sigma**2
    if mask is not None:
        w = np.where(mask, w, 0.0)
        fbar = np.where(mask, fbar, 0.0)
        y = np.where(mask, y, 0.0)
    s_inv = np.diag(1.0 / PRIOR_SD**2)
    prec = np.empty(fbar.shape[:-1] + (2, 2))
    prec[..., 0, 0] = w.sum(-1)
    prec[..., 0, 1] = prec[..., 1, 0] = (w * fbar).sum(-1)
    prec[..., 1, 1] = (w * fbar**2).sum(-1)
    prec = prec + s_inv
    rhs = np.stack([(w * y).sum(-1), (w * fbar * y).sum(-1)], -1) + s_inv @ PRIOR_MEAN
    cov = np.linalg.inv(prec)
    mean = np.einsum("...ij,...j->...i", cov, rhs)
    return mean, cov


def simulate_np(toy: Toy, lo, hi, mask, rng: np.random.Generator, theta=None, exposure=None):
    """Noisy binned spectra for padded layouts [B, n] (numpy, float64). Returns dict with theta, y, sigma, fbar, exposure."""
    lo, hi, mask = np.asarray(lo), np.asarray(hi), np.asarray(mask, dtype=bool)
    lo_s = np.where(mask, lo, LAM_MIN)
    hi_s = np.where(mask, hi, LAM_MIN + 1.0)
    toy.check(lo_s, hi_s)
    b = lo.shape[0]
    if theta is None:
        theta = PRIOR_MEAN + PRIOR_SD * rng.standard_normal((b, 2))
    if exposure is None:
        exposure = np.exp(rng.uniform(*np.log(EXPOSURE_RANGE), size=b))
    fbar = np.where(mask, toy.fbar(lo_s, hi_s), 0.0)
    sigma = np.where(mask, noise_sd(hi_s - lo_s, exposure[:, None]), 1.0)
    y = theta[:, :1] + theta[:, 1:] * fbar + sigma * rng.standard_normal(lo.shape)
    y = np.where(mask, y, 0.0)
    return dict(theta=theta, y=y, sigma=sigma, fbar=fbar, exposure=exposure)
