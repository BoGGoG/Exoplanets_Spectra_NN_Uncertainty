"""Regression tests for the rebinning diagnostic of docs/plans/make_binning_figures.py (plan: binning-independent retrieval)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "docs" / "plans" / "make_binning_figures.py"
_spec = importlib.util.spec_from_file_location("make_binning_figures", _PATH)
mbf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mbf)


def test_overlap_mean_and_range_use_the_same_cells():
    """Counterexample to the old check: centres [1, 2, 3], depths [0, 0, 1], target bin [1.9, 2.7].
    Cells [0.5, 1.5], [1.5, 2.5], [2.5, 3.5] overlap the bin by 0, 0.6, 0.2 -> mean 0.2 / 0.8 = 0.25.
    The only centre inside the bin has depth 0, so a range check on centres-inside would wrongly flag 0.25."""
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([0.0, 0.0, 1.0])
    lo, hi, capped = mbf.source_cells(x)
    assert not capped.any()
    np.testing.assert_allclose(lo, [0.5, 1.5, 2.5])
    np.testing.assert_allclose(hi, [1.5, 2.5, 3.5])
    r = mbf.tophat_rebin(lo, hi, y, np.array([1.9, 2.7]))
    assert r["mean"][0] == pytest.approx(0.25)
    assert r["n_cells"][0] == 2
    assert r["cell_min"][0] <= r["mean"][0] <= r["cell_max"][0]
    assert (r["cell_min"][0], r["cell_max"][0]) == (0.0, 1.0)
    assert r["covered"][0] == pytest.approx(1.0)
    # the old, wrong check: only the centre inside the bin (x = 2, depth 0)
    inside = mbf.mean_of_points_inside(x, y, np.array([1.9, 2.7]))
    assert inside[0] == 0.0 and not (inside[0] <= r["mean"][0] <= inside[0])


def test_gap_cap_and_partial_coverage():
    # spacing 0.1, then a jump of 1.0 (gap): the cells next to the gap must not reach into it
    x = np.array([1.0, 1.1, 1.2, 2.2, 3.2])
    lo, hi, capped = mbf.source_cells(x, gap_ratio=3.0)
    assert capped[2] and hi[2] == pytest.approx(1.25)
    r = mbf.tophat_rebin(lo, hi, np.ones_like(x), np.array([1.2, 1.6]))
    assert r["covered"][0] == pytest.approx(0.05 / 0.4)
    assert r["mean"][0] == pytest.approx(1.0)


def test_constant_spectrum_gives_constant_bins():
    x = np.linspace(0.5, 8.0, 200)
    lo, hi, _ = mbf.source_cells(x)
    edges = mbf.edges_from_centres(np.geomspace(1.0, 7.0, 20))
    r = mbf.tophat_rebin(lo, hi, np.full_like(x, 0.02), edges)
    np.testing.assert_allclose(r["mean"], 0.02)


def test_unsorted_source_is_rejected():
    with pytest.raises(ValueError):
        mbf.source_cells(np.array([1.0, 3.0, 2.0]))
