"""
Bin layouts for Stage 0 (host-side numpy).

A layout is a pair of arrays (lo, hi) of bin edges, sorted by lo, inside [LAM_MIN, LAM_MAX]. Batches are padded to a common length
with a mask. ``random_layout`` draws the "completely random layouts" of the plan (Sec. 5, "Can the network just recognize the layout?"):
a sub-range or the full range, log-spaced edges at a resolving power R drawn log-uniformly, jittered edges, random merges of
neighbours, randomly dropped bins and an occasional gap.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import instruments
from .toy import LAM_MAX, LAM_MIN

FIG1_FINE = np.array([0.5, 1.0, 1.35, 1.6, 1.8, 1.95, 2.1, 2.25, 2.45, 2.75, 3.15, 3.6,
                      4.3, 5.0, 5.6, 6.1, 6.6, 7.1, 7.7, 8.5, 9.5])
FIG1_COARSE = np.array([0.5, 2.2, 4.0, 6.0, 9.5])


def from_edges(edges) -> tuple[np.ndarray, np.ndarray]:
    edges = np.asarray(edges, dtype=np.float64)
    return edges[:-1].copy(), edges[1:].copy()


def log_edges(lam_lo: float, lam_hi: float, R: float) -> np.ndarray:
    """Edges with constant resolving power R = lambda / dlambda (the last bin is cut at lam_hi)."""
    n = max(1, int(np.ceil(np.log(lam_hi / lam_lo) * R)))
    edges = np.exp(np.linspace(np.log(lam_lo), np.log(lam_hi), n + 1))
    edges[0], edges[-1] = lam_lo, lam_hi  # exact ends (exp(log(x)) can overshoot the simulated range by rounding)
    return edges


def random_layout(rng: np.random.Generator, r_range=(1.0, 100.0), p_full=0.5, min_span=1.5, lam_range=None):
    """One random layout (lo, hi). R log-uniform in ``r_range``. ``lam_range`` = (min, max) wavelength, default the Stage 0a toy's
    (slice 011 uses Ariel's 0.5-7.8 um); the default draws exactly as before."""
    lam_min, lam_max = (LAM_MIN, LAM_MAX) if lam_range is None else lam_range
    if rng.random() < p_full:
        a, b = lam_min, lam_max
    else:
        span = rng.uniform(min_span, lam_max - lam_min)
        a = rng.uniform(lam_min, lam_max - span)
        b = min(a + span, lam_max)
    R = float(np.exp(rng.uniform(*np.log(r_range))))
    edges = log_edges(a, b, R)
    if len(edges) > 2:  # jitter inner edges by up to ±30 % of the neighbouring widths, keeping the order
        inner = edges[1:-1]
        left, right = inner - edges[:-2], edges[2:] - inner
        delta = rng.uniform(-0.3, 0.3, inner.size) * np.where(rng.random(inner.size) < 0.5, left, right)
        # For R < 1 neighbouring widths differ by up to e^(1/R), so a shift by a fraction of the wider neighbour can cross the
        # range ends (empty or negative bins). Only then limit the shift to 30 % of the width on its own side; layouts that
        # never cross (all of R >= 1 in practice) are unchanged, so attempt 1 and test set A stay identical.
        new = inner + delta
        bad = (new <= edges[0]) | (new >= edges[-1])
        delta = np.where(bad, np.clip(delta, -0.3 * left, 0.3 * right), delta)
        inner = inner + delta
        edges = np.concatenate([[edges[0]], np.sort(inner), [edges[-1]]])
    lo, hi = edges[:-1], edges[1:]
    if lo.size > 1 and rng.random() < 0.5:  # random merges of neighbours
        keep = rng.random(lo.size - 1) >= rng.uniform(0.0, 0.3)  # keep edge between bin j and j+1?
        starts = np.concatenate([[True], keep])
        ends = np.concatenate([starts[1:], [True]])  # bin j ends a merged group if bin j+1 starts one (vectorized 2026-12-08, same output)
        lo, hi = lo[starts], hi[ends]
    if lo.size > 1 and rng.random() < 0.5:  # randomly dropped bins
        drop = rng.random(lo.size) < rng.uniform(0.0, 0.3)
        if drop.all():
            drop[rng.integers(lo.size)] = False
        lo, hi = lo[~drop], hi[~drop]
    if lo.size > 2 and rng.random() < 0.3:  # one contiguous gap
        g0 = rng.integers(lo.size)
        g1 = min(lo.size, g0 + 1 + rng.integers(max(1, lo.size // 3)))
        keep = np.ones(lo.size, bool)
        keep[g0:g1] = False
        if keep.any():
            lo, hi = lo[keep], hi[keep]
    return lo, hi


def full_layout(rng: np.random.Generator, r_range=(0.5, 100.0), lam_range=None, min_bins: int = 35, max_tries: int = 100000):
    """A layout of ``random_layout``'s distribution (full range, ``p_full = 1``) conditioned on covering the whole range without holes
    (no dropped bins, no gap; jitter and merges allowed) and on at least ``min_bins`` bins: drawn by rejection (slice 012, test set F)."""
    lam_min, lam_max = (LAM_MIN, LAM_MAX) if lam_range is None else lam_range
    for _ in range(max_tries):
        lo, hi = random_layout(rng, r_range=r_range, p_full=1.0, lam_range=(lam_min, lam_max))
        if lo.size >= min_bins and lo[0] == lam_min and hi[-1] == lam_max and np.all(hi[:-1] == lo[1:]):
            return lo, hi
    raise RuntimeError(f"no full layout with >= {min_bins} bins in {max_tries} tries")


@lru_cache(maxsize=None)
def _instrument_layout(name: str, r_max: float | None):
    lo, hi = instruments.layout(name, r_max)
    lo.flags.writeable = hi.flags.writeable = False  # shared between calls
    return lo, hi


def mixed_layout(rng: np.random.Generator, r_range=(0.5, 300.0), lam_range=(0.2, 29.0), p_instrument=0.25, p_full=0.2, min_ratio=1.4,
                 r_instrument=10.0):
    """One layout (lo, hi) for the nine-gas database (slice 018), where ``random_layout`` almost never gives a near-infrared instrument.

    - With ``p_instrument``: a real instrument, each equally likely, all its bins. Its resolving power is capped at one of 12 values, log-spaced
      from ``r_instrument`` to ``r_range[1]`` (published spectra are binned). Ariel has fixed bins. ``lam_range`` must contain the instruments.
    - Otherwise ``random_layout`` (R log-uniform in ``r_range``, moved edges, merges, dropped bins, gap) on the full range (``p_full``) or on a piece
      [a, b]: ln(b / a) uniform from ln(``min_ratio``) to the full range, then ln(a) uniform. WFC3 G102 has b / a = 1.44, G141 1.58.

    The default shares and limits are choices, not tuned; maybe revisit them (docs/IDEAS.md). Draw a pool of layouts beforehand, not new ones per batch."""
    lam_min, lam_max = lam_range
    if rng.random() < p_instrument:
        name = instruments.NAMES[rng.integers(len(instruments.NAMES))]
        cap = float(np.geomspace(r_instrument, r_range[1], 12)[rng.integers(12)])
        return _instrument_layout(name, None if name == "ariel" else cap)
    a, b = lam_min, lam_max
    if rng.random() >= p_full:
        full = np.log(lam_max / lam_min)
        span = rng.uniform(np.log(min_ratio), full)
        a = max(lam_min, lam_min * float(np.exp(rng.uniform(0.0, full - span))))
        b = min(a * float(np.exp(span)), lam_max)
    return random_layout(rng, r_range=r_range, p_full=1.0, lam_range=(a, b))


def merge_pairs(lo: np.ndarray, hi: np.ndarray):
    """Merge bins 2k and 2k+1 (only if adjacent; a lone last bin stays). Returns (lo', hi', B) with y' = B y."""
    n = lo.size
    rows = []
    k = 0
    while k < n:
        if k + 1 < n and np.isclose(hi[k], lo[k + 1]):
            rows.append([k, k + 1])
            k += 2
        else:
            rows.append([k])
            k += 1
    B = np.zeros((len(rows), n))
    for i, r in enumerate(rows):
        w = hi[r] - lo[r]
        B[i, r] = w / w.sum()  # width-weighted average = the top-hat average over the merged bin
    lo2 = np.array([lo[r[0]] for r in rows])
    hi2 = np.array([hi[r[-1]] for r in rows])
    return lo2, hi2, B


def pad(layouts, n_pad: int | None = None, multiple: int = 32):
    """Pad a list of (lo, hi) to arrays [B, n_pad] + mask. Padded bins get dummy edges inside the range."""
    n_max = max(lo.size for lo, _ in layouts)
    if n_pad is None:
        n_pad = int(np.ceil(n_max / multiple) * multiple)
    if n_pad < n_max:
        raise ValueError("n_pad too small")
    b = len(layouts)
    LO = np.full((b, n_pad), LAM_MIN)
    HI = np.full((b, n_pad), LAM_MIN + 1.0)
    M = np.zeros((b, n_pad), bool)
    for i, (lo, hi) in enumerate(layouts):
        LO[i, : lo.size], HI[i, : lo.size], M[i, : lo.size] = lo, hi, True
    return LO, HI, M


def bucketed_batches(rng: np.random.Generator, n_batches: int, batch_size: int, **kw):
    """Draw n_batches * batch_size random layouts, sort by length, cut into batches, shuffle the batch order (less padding)."""
    lays = [random_layout(rng, **kw) for _ in range(n_batches * batch_size)]
    lays.sort(key=lambda t: t[0].size)
    batches = [pad(lays[i * batch_size:(i + 1) * batch_size]) for i in range(n_batches)]
    order = rng.permutation(n_batches)
    return [batches[i] for i in order]
