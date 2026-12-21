"""
Instruments the nine-gas database must cover (slice 018): wavelength ranges without the detector gaps, resolving power R(lambda), and bins.

``layout(name)`` gives one bin per resolution element, width = lambda / R(lambda): the finest binning the instrument supports. Published
transmission spectra are usually coarser: ``layout(name, r_max=100)`` caps R. Ariel is the exception: the 52 bins of the ABC data (Tier 2).
Bins never cross a gap. Everything in um. Sources (read 2026-12-21) in ``SOURCES``; the table with comments is in docs/slices/018-nine-gas-data.md.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

JDOX = "https://jwst-docs.stsci.edu/"
SOURCES = {
    "ariel": "ABC data (52 bins, instrument_width); ArielRad, arXiv:2009.07824, Sec. 2 (Tier 2: R = 10 / 50 / 15)",
    "wfc3": "WFC3 Instrument Handbook, Table 8.1, https://hst-docs.stsci.edu/wfc3ihb/chapter-8-slitless-spectroscopy-with-wfc3/8-1-grism-overview",
    "soss": JDOX + "jwst-near-infrared-imager-and-slitless-spectrograph/niriss-instrumentation/niriss-gr700xd-grism",
    "nirspec": JDOX + "jwst-near-infrared-spectrograph/nirspec-instrumentation/nirspec-dispersers-and-filters (jwst_nirspec_*_disp.fits); "
               "ranges and gaps: page 'NIRSpec BOTS Wavelength Ranges and Gaps', subarray SUB2048",
    "lrs": JDOX + "jwst-mid-infrared-instrument/miri-observing-modes/miri-low-resolution-spectroscopy",
    "mrs": JDOX + "jwst-mid-infrared-instrument/miri-observing-modes/miri-medium-resolution-spectroscopy, Table 1 (flight-measured)",
}


class Instrument(NamedTuple):
    ranges: tuple      # (lo, hi) pieces without gaps
    lam: tuple         # nodes of R(lambda), linear in between, constant outside
    R: tuple
    source: str        # key of SOURCES


def _grism(ranges, dlam, source):
    """Constant width of a resolution element (um), as for a grism: R = lambda / dlam."""
    lam = (ranges[0][0], ranges[-1][1])
    return Instrument(ranges, lam, tuple(x / dlam for x in lam), source)


INSTRUMENTS = {
    # Hubble WFC3: R is given at one wavelength (70 at 0.3, 210 at 1.0, 130 at 1.4 um). G280 starts at 0.19, the database at 0.2 um.
    "wfc3_g280": _grism(((0.2, 0.8),), 0.3 / 70, "wfc3"),
    "wfc3_g102": _grism(((0.8, 1.15),), 1.0 / 210, "wfc3"),
    "wfc3_g141": _grism(((1.075, 1.7),), 1.4 / 130, "wfc3"),
    # NIRISS SOSS: order 1 has R = 700 at 1.4 um, order 2 R = 700 at 0.63 um; order 2 is used where order 1 does not reach.
    "niriss_soss_o2": _grism(((0.6, 0.9),), 0.63 / 700, "soss"),
    "niriss_soss_o1": _grism(((0.9, 2.8),), 1.4 / 700, "soss"),
    # NIRSpec: nodes read from the FITS files (interpolation error < 2 % for PRISM, < 0.3 % for the gratings).
    "nirspec_prism": Instrument(((0.6, 5.3),), (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.3),
                                (64.0, 48.9, 40.1, 34.8, 31.8, 30.4, 30.1, 30.6, 33.6, 40.0, 48.7, 71.6, 101.2, 137.3, 179.9, 229.3, 285.8, 323.2), "nirspec"),
    "nirspec_g140h": Instrument(((0.97, 1.31), (1.35, 1.83)), (0.8, 1.1, 1.4, 1.7, 1.9), (1509.5, 2093.5, 2701.7, 3350.7, 3827.4), "nirspec"),
    "nirspec_g235h": Instrument(((1.66, 2.20), (2.27, 3.07)), (1.65, 2.0, 2.4, 2.8, 3.1), (1863.5, 2276.4, 2764.5, 3279.8, 3695.3), "nirspec"),
    "nirspec_g395h": Instrument(((2.87, 3.72), (3.82, 5.18)), (2.85, 3.3, 3.8, 4.3, 4.8, 5.2), (1916.3, 2232.1, 2591.6, 2963.4, 3353.5, 3685.4), "nirspec"),
    # MIRI LRS: R given at 5, 7.5 and 10 um only; kept at 160 above 10 um (it probably keeps rising).
    "miri_lrs": Instrument(((5.0, 14.0),), (5.0, 7.5, 10.0), (40.0, 100.0, 160.0), "lrs"),
}

# MIRI MRS: (from, to, lowest R, highest R) of the 12 bands. The highest R is used; overlapping bands are cut in the middle of the overlap.
MRS_BANDS = ((4.90, 5.74, 3320, 3710), (5.66, 6.63, 3190, 3750), (6.53, 7.65, 3100, 3610),
             (7.51, 8.77, 2990, 3110), (8.67, 10.13, 2750, 3170), (10.01, 11.70, 2860, 3300),
             (11.55, 13.47, 2530, 2880), (13.34, 15.57, 1790, 2640), (15.41, 17.98, 1980, 2790),
             (17.70, 20.95, 1460, 1930), (20.69, 24.48, 1680, 1770), (24.40, 27.90, 1330, 1630))
# Ariel, from the ABC file: photometers (centre, width), then per spectrometer: first centre, ratio of neighbouring centres, number, R.
ARIEL_PHOT = ((0.55, 0.10083333), (0.70, 0.20416667), (0.95, 0.30767045))
ARIEL_SPEC = ((1.156375, 1.1025, 6, 10.2317218), (1.9695975, 1.0201, 33, 50.2462688), (4.0321667, 1.06777778, 10, 15.2377093))
NAMES = ("ariel", *INSTRUMENTS, "miri_mrs")


def _elements(lo, hi, lam, R, r_max):
    """Edges in [lo, hi] with width lambda / R(lambda): equal steps of int R / lambda dlambda (rounded up to whole bins)."""
    x = np.geomspace(lo, hi, 20001)
    r = np.interp(x, lam, R)
    if r_max is not None:
        r = np.minimum(r, r_max)
    u, f = np.log(x), np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(np.log(x)))])
    n = max(1, int(np.ceil(f[-1] - 1e-6)))
    edges = np.exp(np.interp(np.linspace(0.0, f[-1], n + 1), f, u))
    edges[0], edges[-1] = lo, hi
    return edges


def _ariel():
    """The 52 bins of the ABC data: three photometers, NIRSpec, AIRS-CH0, AIRS-CH1 (neighbours overlap slightly, as in the data)."""
    c, w = ([np.array(x)] for x in zip(*ARIEL_PHOT))
    for first, ratio, n, r in ARIEL_SPEC:
        centre = first * ratio ** np.arange(n)
        c.append(centre)
        w.append(centre / r)
    c, w = np.concatenate(c), np.concatenate(w)
    return c - w / 2, c + w / 2


def layout(name: str, r_max: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Bins (lo, hi) of an instrument, sorted; ``r_max`` caps the resolving power (not for Ariel, whose bins are fixed)."""
    if name == "ariel":
        if r_max is not None:
            raise ValueError("the Ariel bins are fixed")
        return _ariel()
    if name == "miri_mrs":
        cut = [MRS_BANDS[0][0]] + [(a[1] + b[0]) / 2 for a, b in zip(MRS_BANDS, MRS_BANDS[1:])] + [MRS_BANDS[-1][1]]
        parts = [_elements(lo, hi, (lo, hi), (b[3], b[3]), r_max) for lo, hi, b in zip(cut, cut[1:], MRS_BANDS)]
    else:
        ins = INSTRUMENTS[name]
        parts = [_elements(lo, hi, ins.lam, ins.R, r_max) for lo, hi in ins.ranges]
    return np.concatenate([e[:-1] for e in parts]), np.concatenate([e[1:] for e in parts])
