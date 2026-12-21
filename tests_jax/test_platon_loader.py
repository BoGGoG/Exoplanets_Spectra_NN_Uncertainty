"""Loader of the nine-gas database (slice 018, step 7). No PLATON needed."""
import jax.numpy as jnp
import numpy as np
import pytest

from source_jax.platon_sim import loader as L, store


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    edges = np.geomspace(0.2, 29.0, 3001)
    depth = 0.01 + 1e-4 * np.cumsum(rng.normal(size=(6, 3000)), 1) / 50
    return edges, *store.pack(depth)


def layouts(rng, b, n_pad, edges):
    LO, HI, n = np.full((b, n_pad), 1.0), np.full((b, n_pad), 2.0), rng.integers(1, n_pad + 1, b)
    for i in range(b):
        e = np.sort(np.exp(rng.uniform(np.log(edges[0]), np.log(edges[-1]), n[i] + 1)))
        LO[i, : n[i]], HI[i, : n[i]] = e[:-1], e[1:]
    return LO, HI, n.astype(np.int32)


def test_snap(data):
    edges = data[0]
    ia, ib = L.snap(edges, edges[[0, 5, 100]] * 1.0001, edges[[3, 6, 200]] * 0.9999)
    assert ia.tolist() == [0, 5, 100] and ib.tolist() == [3, 6, 200]
    x = edges[10] + 0.3 * (edges[11] - edges[10])                       # both ends next to the same edge: still one cell
    ia, ib = L.snap(edges, [x, edges[-2] * 1.0015], [x * 1.00001, edges[-1]])
    assert (ib - ia == 1).all() and ib.max() == len(edges) - 1
    for lo, hi in (([0.1], [1.0]), ([1.0], [30.0]), ([2.0], [1.0])):
        with pytest.raises(ValueError):
            L.snap(edges, lo, hi)


def test_cpu_and_gpu_equal_rebin(data):
    edges, packed, offset, step = data
    rng = np.random.default_rng(1)
    LO, HI, n = layouts(rng, 20, 64, edges)
    ia, ib = L.snap(edges, LO, HI)
    rows = rng.integers(0, 6, 20)
    y = L.bin_cpu(packed, offset, step, rows, edges, ia, ib, n)
    mask = np.arange(64)[None] < n[:, None]
    f = lambda a: jnp.asarray(a, jnp.float32)  # noqa: E731
    g = np.asarray(L.bin_gpu(jnp.asarray(packed[rows]), f(offset[rows]), f(step[rows]), f(np.diff(edges)), f(edges[ia]), f(edges[ib]), ia, ib, mask))
    for i, r in enumerate(rows):
        v = offset[r] + step[r] * packed[r:r + 1].astype(float)
        want = store.rebin(edges, v, edges[ia[i, : n[i]]], edges[ib[i, : n[i]]])[0]
        size = np.ptp(v)
        assert np.abs(y[i, : n[i]] - want).max() < 1e-7 * v.max()
        assert np.abs(g[i, : n[i]] - want).max() < 1e-3 * size
        assert (y[i, n[i]:] == 0).all() and (g[i, n[i]:] == 0).all()


def test_prefetch_order_and_errors():
    def make(i):
        if i == 5:
            raise RuntimeError("broken batch")
        return i

    p = L.Prefetch(make, depth=2)
    assert [next(p) for _ in range(5)] == list(range(5))
    with pytest.raises(RuntimeError, match="broken batch"):
        next(p)
    p = L.Prefetch(lambda i: i, depth=2)
    next(p)
    p.close()
    assert not p._t.is_alive()
