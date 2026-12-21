"""Instrument bins (slice 018)."""
from pathlib import Path

import numpy as np
import pytest

from source_jax.binning import instruments as I

ABC = Path(__file__).resolve().parents[1] / "data/abc/observations.hdf5"


@pytest.mark.parametrize("name", I.NAMES)
def test_layout_is_sorted_and_inside_the_database(name):
    lo, hi = I.layout(name)
    assert (hi > lo).all() and (np.diff(lo) > 0).all()
    assert lo[0] >= 0.2 and hi[-1] <= 29.0
    if name != "ariel":                                         # the Ariel bins overlap slightly, as in the ABC data
        assert (lo[1:] >= hi[:-1] - 1e-12).all()


@pytest.mark.parametrize("name", list(I.INSTRUMENTS))
def test_bins_have_the_instrument_resolution_and_leave_the_gaps(name):
    ins, (lo, hi) = I.INSTRUMENTS[name], I.layout(name)
    mid = (lo + hi) / 2
    ratio = mid / (hi - lo) / np.interp(mid, ins.lam, ins.R)
    assert ratio.min() > 0.98 and ratio.max() < 1.1             # whole number of bins: slightly finer than R, never clearly coarser
    pieces = np.array(ins.ranges)
    assert all(((a >= pieces[:, 0] - 1e-9) & (b <= pieces[:, 1] + 1e-9)).any() for a, b in zip(lo, hi))
    assert (hi - lo).sum() == pytest.approx(np.diff(pieces).sum())


def test_mrs_covers_its_range_and_r_max_caps():
    lo, hi = I.layout("miri_mrs")
    assert lo[0] == 4.9 and hi[-1] == 27.9 and np.allclose(lo[1:], hi[:-1])
    lo, hi = I.layout("nirspec_g395h", r_max=100)
    assert ((lo + hi) / 2 / (hi - lo)).max() < 110 and lo.size < 70
    with pytest.raises(ValueError):
        I.layout("ariel", r_max=10)


@pytest.mark.skipif(not ABC.exists(), reason="ABC data not here")
def test_ariel_bins_equal_the_abc_file():
    import h5py
    with h5py.File(ABC) as f:
        g = f["Planet_0"]
        c, w = g["instrument_wlgrid"][:], g["instrument_width"][:]
    i = np.argsort(c)
    lo, hi = I.layout("ariel")
    np.testing.assert_allclose(lo, (c - w / 2)[i], rtol=1e-6)
    np.testing.assert_allclose(hi, (c + w / 2)[i], rtol=1e-6)
