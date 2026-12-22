"""Helpers for test set D and its PLATON retrievals (slice 018, step 8). numpy only; PLATON is imported only by ``full_resolution``.

- ``bin_gather``: exact binning of a full-resolution spectrum as a small gather (index and weight per bin and point), so a JAX likelihood bins
  any layout without a dense [bins, wavelengths] matrix (up to 999 bins x 100k points = 400 MB in float32 for the random layouts of set A).
  Same result as ``store.rebin`` (overlap of every bin with every cell, cells split by the fraction in the bin).
- ``full_resolution``: the database's forward model, unbinned (R = 20,000), on a wavelength range, and its cell edges (as ``generate.py``).
- ``signal_to_noise``: size of the features in units of the noise, as the planet rule of step 9 (offset removed, weighted by sigma^-2)."""

from __future__ import annotations

import numpy as np

from . import single as S, store


def full_resolution(atm, lo_um, hi_um):
    """(unbinned model, cell edges [M + 1] in um) covering [lo_um, hi_um]; the first cell stretched to 0.2 um as in ``generate.py``."""
    from . import forward as F

    key = (max(lo_um * 0.999, S.LAM_GRID_MIN), min(hi_um * 1.001, 30.0))
    calc = F.range_calculator(*key, atm.gases, ref_pressure=atm.p_bottom)
    model = F.unbinned(F.make(calc=calc, atm=atm), calc)
    edges = store.coarse_edges(model.lam, 1)
    if key[0] <= S.LAM_GRID_MIN:             # PLATON never returns its first point (0.2 um): stretch the first cell by 1/2 point to start there
        edges[0] = S.LAM_GRID_MIN
    return model, edges


def bin_gather(edges, lo, hi):
    """(idx [n, m], w [n, m]) with value_b = sum_k w[b, k] * d[idx[b, k]] = average of d over [lo_b, hi_b].

    ``edges`` [M + 1] are the cell edges of d [M]; m is the largest number of cells a bin touches; padding has weight 0 (index 0)."""
    edges, lo, hi = (np.asarray(a, float) for a in (edges, lo, hi))
    if lo.min() < edges[0] or hi.max() > edges[-1]:
        raise ValueError("bin outside the range of the spectrum")
    j0 = np.clip(np.searchsorted(edges, lo, side="right") - 1, 0, len(edges) - 2)   # first cell of each bin
    j1 = np.clip(np.searchsorted(edges, hi, side="left"), 1, len(edges) - 1)        # one past the last cell
    m = int((j1 - j0).max())
    idx = j0[:, None] + np.arange(m)[None]
    valid = idx < j1[:, None]
    idx = np.where(valid, idx, 0)
    over = np.clip(np.minimum(edges[idx + 1], hi[:, None]) - np.maximum(edges[idx], lo[:, None]), 0, None) * valid
    return idx, over / (hi - lo)[:, None]


def signal_to_noise(values, sigma):
    """sqrt(sum(((v - weighted mean) / sigma)^2)) per spectrum; values, sigma [n] or [b, n]."""
    v, s = np.atleast_2d(values), np.atleast_2d(sigma)
    w = s ** -2 / (s ** -2).sum(-1, keepdims=True)
    return np.sqrt((((v - (v * w).sum(-1, keepdims=True)) / s) ** 2).sum(-1))
