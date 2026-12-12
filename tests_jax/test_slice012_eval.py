"""Slice 012: test set F (full-range layouts with >= 35 bins) and evaluation of a subset of the test sets."""

import numpy as np

from source_jax.atmo import evaluate as E
from source_jax.atmo import generator as G
from source_jax.binning.layouts import full_layout


def test_full_layout_covers_range_without_holes():
    rng = np.random.default_rng(0)
    for _ in range(200):
        lo, hi = full_layout(rng, lam_range=(G.LAM_MIN, G.LAM_MAX))
        assert lo.size >= 35
        assert lo[0] == G.LAM_MIN and hi[-1] == G.LAM_MAX
        assert np.all(hi[:-1] == lo[1:]) and np.all(hi > lo)


def test_full_layout_is_deterministic():
    a = [full_layout(np.random.default_rng(3), lam_range=(G.LAM_MIN, G.LAM_MAX)) for _ in range(2)]
    assert np.array_equal(a[0][0], a[1][0]) and np.array_equal(a[0][1], a[1][1])


def test_subset_build_equals_full_build():
    gen = G.make()
    full = E.build_sets(gen, small=True)
    sub = E.build_sets(gen, small=True, only=("A", "merged", "F", "S12"))
    assert set(sub) == {"A", "merged", "F", "S12"}
    for k in sub:
        for f in ("y", "sigma", "theta", "LO", "HI", "M"):
            np.testing.assert_array_equal(np.asarray(sub[k][f]), np.asarray(full[k][f]), err_msg=f"{k} {f}")
    nb = full["F"]["M"].sum(1)
    assert nb.min() >= 35
