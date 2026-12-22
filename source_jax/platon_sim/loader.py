"""Training batches from the stored nine-gas spectra (slice 018, step 7): random planets, binned to any layout. No PLATON import.

Bin edges are moved to the nearest stored edge (``snap``; Marco 2026-12-21), so a bin average is an exact sum over whole stored cells, equal to
``store.rebin`` at the moved edges. The network must get the moved edges, not the original ones.
- ``bin_cpu``: numba, float64, all cores, straight from the packed uint16 array in RAM. Only the binned spectra go to the GPU.
- ``bin_gpu``: the same on the device from whole packed spectra, float32 (cumulative sum of the packed values, centered per spectrum).
- ``Prefetch``: makes batches in a background thread, so the trainer only waits if a batch takes longer than its step."""

from __future__ import annotations

import queue
import threading
from functools import partial

import jax
import jax.numpy as jnp
import numba
import numpy as np


def snap(edges, lo, hi):
    """Indices (ia, ib) of the stored edges nearest to lo, hi; every bin keeps at least one cell. Moved bin: edges[ia], edges[ib]."""
    edges, lo, hi = np.asarray(edges), np.asarray(lo, float), np.asarray(hi, float)
    if not (hi > lo).all():
        raise ValueError("bin with hi <= lo")
    if lo.min() < edges[0] or hi.max() > edges[-1]:
        raise ValueError("bin outside the stored range")

    def nearest(x):
        j = np.clip(np.searchsorted(edges, x), 1, len(edges) - 1)
        return np.where(x - edges[j - 1] <= edges[j] - x, j - 1, j)

    ia = np.minimum(nearest(lo), len(edges) - 2)
    return ia.astype(np.int32), np.maximum(nearest(hi), ia + 1).astype(np.int32)


@numba.njit(parallel=True, nogil=True, cache=True)
def _bin_cpu(packed, offset, step, rows, edges, ia, ib, n, out):
    width = np.diff(edges)
    for b in numba.prange(len(rows)):
        r = rows[b]
        p = packed[r]
        cum = np.empty(len(width) + 1)
        cum[0] = 0.0
        for j in range(len(width)):
            cum[j + 1] = cum[j] + p[j] * width[j]
        for i in range(n[b]):
            u, v = ia[b, i], ib[b, i]
            out[b, i] = offset[r] + step[r] * (cum[v] - cum[u]) / (edges[v] - edges[u])


def bin_cpu(packed, offset, step, rows, edges, ia, ib, n):
    """Spectra ``rows`` [b] averaged over their bins ia, ib [b, n_pad], of which the first n [b] are real; float32, 0 in padded bins."""
    out = np.zeros(ia.shape, np.float32)
    _bin_cpu(packed, offset, step, rows, edges, ia, ib, n, out)
    return out


@partial(jax.jit)
def bin_gpu(packed, offset, step, width, lo, hi, ia, ib, mask):
    """As ``bin_cpu`` for whole packed spectra [b, M] on the device. width [M]: cell widths; lo, hi [b, n_pad]: moved bin edges."""
    v = packed.astype(jnp.float32)
    mean = (v @ width / width.sum())[:, None]
    cum = jnp.concatenate([jnp.zeros((len(v), 1), jnp.float32), jnp.cumsum((v - mean) * width, axis=1)], 1)
    d = jnp.take_along_axis(cum, ib, 1) - jnp.take_along_axis(cum, ia, 1)
    y = offset[:, None] + step[:, None] * (mean + d / jnp.where(mask, hi - lo, 1.0))
    return jnp.where(mask, y, 0.0)


class Prefetch:
    """Iterator over ``make(i)``, i = 0, 1, ..., computed in one background thread, at most ``depth`` batches ahead. Errors are passed on."""

    def __init__(self, make, depth: int = 4):
        self._q, self._stop = queue.Queue(depth), threading.Event()

        def put(item):
            while not self._stop.is_set():
                try:
                    return self._q.put(item, timeout=0.1)
                except queue.Full:
                    pass

        def work():
            i = 0
            try:
                while not self._stop.is_set():
                    put((make(i), None))
                    i += 1
            except BaseException as e:  # noqa: BLE001  (raised again in __next__)
                put((None, e))

        self._t = threading.Thread(target=work, daemon=True)
        self._t.start()

    def __iter__(self):
        return self

    def __next__(self):
        item, error = self._q.get()
        if error is not None:
            self.close()
            raise error
        return item

    def close(self):
        self._stop.set()
        self._t.join()
