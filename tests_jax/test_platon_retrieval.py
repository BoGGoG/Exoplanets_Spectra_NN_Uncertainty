import numpy as np

from source_jax.platon_sim import retrieval, store


def test_bin_gather_equals_rebin():
    rng = np.random.default_rng(0)
    edges = np.cumsum(rng.uniform(0.5, 1.5, 2001)) / 100 + 0.2
    d = rng.normal(size=2000)
    lo = rng.uniform(edges[0], edges[-1] - 0.5, 300)
    hi = lo + rng.uniform(1e-4, 0.5, 300)                    # inside one cell up to hundreds of cells; overlapping bins
    lo[:2], hi[:2] = edges[0], edges[-1]                     # the whole range, and the first / last edge exactly
    idx, w = retrieval.bin_gather(edges, lo, hi)
    assert np.allclose(w.sum(1), 1, atol=1e-12)
    assert np.allclose((w * d[idx]).sum(1), store.rebin(edges, d[None], lo, hi)[0], rtol=1e-10, atol=1e-12)


def test_signal_to_noise():
    s = np.full(4, 2.0)
    assert np.isclose(retrieval.signal_to_noise(np.full(4, 7.0), s)[0], 0)         # a flat spectrum shows nothing
    assert np.isclose(retrieval.signal_to_noise(np.array([1, -1, 1, -1.0]) * 2 + 5, s)[0], 2)
