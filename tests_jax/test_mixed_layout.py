"""Random layouts for the nine-gas database (slice 018)."""
import numpy as np
import pytest

from source_jax.binning import instruments as I
from source_jax.binning import layouts as L


def test_layouts_are_valid_and_inside_the_range():
    rng = np.random.default_rng(0)
    for _ in range(5000):
        lo, hi = L.mixed_layout(rng, p_instrument=0.0)
        assert lo.size >= 1 and (hi > lo).all() and lo[0] >= 0.2 and hi[-1] <= 29.0
        assert (lo[1:] >= hi[:-1] - 1e-12).all()                # sorted, no overlap


def test_instrument_layouts_are_whole_instruments_with_capped_resolution():
    ranges = {n: (I.layout(n, None if n == "ariel" else 100)[0][0], I.layout(n, None if n == "ariel" else 100)[1][-1]) for n in I.NAMES}
    rng, seen = np.random.default_rng(1), set()
    for _ in range(1000):
        lo, hi = L.mixed_layout(rng, p_instrument=1.0)
        name = next(n for n, r in ranges.items() if np.allclose(r, (lo[0], hi[-1]), rtol=1e-12))
        seen.add(name)
        if name == "ariel":
            np.testing.assert_array_equal(lo, I.layout("ariel")[0])
        elif lo.size > 20:                                      # few wide bins: rounding up to whole bins matters
            assert ((lo + hi) / 2 / (hi - lo)).max() < 330
    assert seen == set(I.NAMES)


def test_pieces_are_uniform_in_log_wavelength():
    rng = np.random.default_rng(2)
    # dropped bins and gaps can shorten a piece: compare the median, not the extremes
    ends = np.array([(lo[0], hi[-1]) for lo, hi in (L.mixed_layout(rng, r_range=(50, 60), p_instrument=0.0, p_full=0.0) for _ in range(4000))])
    a, b = np.log(ends / 0.2).T / np.log(29.0 / 0.2)
    assert np.median(a + b) == pytest.approx(1.0, abs=0.04)     # symmetric in log wavelength: no preference for long wavelengths
    assert np.mean(ends[:, 1] <= 5.5) > 0.25 and (ends[:, 1] / ends[:, 0]).min() < 1.6


def test_seeded_and_shared_instrument_bins_are_read_only():
    a, b = (L.mixed_layout(np.random.default_rng(3)) for _ in range(2))
    np.testing.assert_array_equal(a[0], b[0])
    lo, _ = L.mixed_layout(np.random.default_rng(4), p_instrument=1.0)
    with pytest.raises(ValueError):
        lo[0] = 1.0
