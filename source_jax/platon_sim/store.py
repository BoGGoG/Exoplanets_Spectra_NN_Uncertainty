"""Stored spectra (slice 017, step 7): averages of k neighbouring points of PLATON's R = 20,000 grid, so R_stored = 20,000 / k, and their
binning to any layout: exact average of the piecewise-constant stored spectrum over [lo, hi]. numpy only, no PLATON import."""

from __future__ import annotations

import numpy as np


def coarse_edges(lam, k: int):
    """Edges (um) of the stored cells for the fine grid ``lam`` (points beyond a multiple of k are dropped at the red end)."""
    g = np.sqrt(lam[1:] * lam[:-1])
    e = np.concatenate([[lam[0] ** 2 / g[0]], g, [lam[-1] ** 2 / g[-1]]])
    return e[: len(lam) // k * k + 1 : k]


def coarsen(depth, k: int):
    """[..., N] -> [..., N // k], plain averages (works for numpy and JAX arrays)."""
    n = depth.shape[-1] // k * k
    return depth[..., :n].reshape(*depth.shape[:-1], n // k, k).mean(-1)


def rebin(edges, values, lo, hi):
    """Averages of stored spectra ``values`` [b, M] over the bins lo, hi [n] (same layout for all b), float64."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if lo.min() < edges[0] or hi.max() > edges[-1]:
        raise ValueError("bin outside the stored range")
    v = np.asarray(values, float)
    cum = np.concatenate([np.zeros((len(v), 1)), np.cumsum(v * np.diff(edges), 1)], 1)

    def primitive(x):
        j = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
        return cum[:, j] + v[:, j] * (x - edges[j])

    return (primitive(hi) - primitive(lo)) / (hi - lo)
