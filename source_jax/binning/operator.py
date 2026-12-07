"""
Binning operator of the binning-independent plan (docs/plans/BinningIndependent.tex, Sec. 4).

A binned depth is the average of the fine spectrum over the bin, mu_i = int_lo^hi d(lambda) dlambda / (hi - lo) (top-hat response).
The fine spectrum is taken as **piecewise linear** between the points of the fine grid, and the average is computed exactly from its
cumulative integral (quadratic inside a cell). Constant and linear spectra are therefore reproduced to rounding error.

Two forms:
- ``bin_average(grid, values, cum, lo, hi, xp)``: vectorized over bins (and batches), for numpy (float64) or jax.numpy (inside jit).
- ``overlap_matrix(cell_edges, bin_edges)``: the matrix A_G for piecewise-*constant* cells (row i = overlap of every cell with bin i
  divided by the bin width), for spectra stored as cell averages.
"""

from __future__ import annotations

import numpy as np


def cumulative_integral(grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    """F_k = int_{grid_0}^{grid_k} d (trapezoid rule = exact for the piecewise-linear interpolant). Shape like ``grid``."""
    grid = np.asarray(grid, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    seg = 0.5 * (values[1:] + values[:-1]) * np.diff(grid)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _primitive(grid, values, cum, x, xp):
    """Exact int_{grid_0}^{x} of the piecewise-linear interpolant, for x inside [grid_0, grid_-1]."""
    k = xp.clip(xp.searchsorted(grid, x, side="right") - 1, 0, grid.shape[0] - 2)
    g0, g1 = grid[k], grid[k + 1]
    f0, f1 = values[k], values[k + 1]
    h = g1 - g0
    t = (x - g0) / h
    return cum[k] + h * (f0 * t + 0.5 * (f1 - f0) * t * t)


def bin_average(grid, values, cum, lo, hi, xp=np):
    """Exact top-hat average of the piecewise-linear spectrum over [lo, hi] (arrays of any shape; hi > lo)."""
    return (_primitive(grid, values, cum, hi, xp) - _primitive(grid, values, cum, lo, xp)) / (hi - lo)


def check_inside(lo, hi, grid) -> None:
    """Bins outside the simulated range, or with hi <= lo, are rejected (plan Sec. 4, check 1)."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    if np.any(hi <= lo):
        raise ValueError("every bin needs hi > lo")
    if np.any(lo < grid[0]) or np.any(hi > grid[-1]):
        raise ValueError(f"bins must lie inside the simulated range [{grid[0]}, {grid[-1]}]")


def overlap_matrix(cell_edges: np.ndarray, bin_edges_lo: np.ndarray, bin_edges_hi: np.ndarray) -> np.ndarray:
    """A_G for piecewise-constant cells: A[i, k] = |cell_k ∩ bin_i| / |bin_i|. Rows of fully covered bins sum to 1."""
    c0, c1 = np.asarray(cell_edges[:-1])[None, :], np.asarray(cell_edges[1:])[None, :]
    lo, hi = np.asarray(bin_edges_lo)[:, None], np.asarray(bin_edges_hi)[:, None]
    overlap = np.clip(np.minimum(c1, hi) - np.maximum(c0, lo), 0.0, None)
    return overlap / (hi - lo)
