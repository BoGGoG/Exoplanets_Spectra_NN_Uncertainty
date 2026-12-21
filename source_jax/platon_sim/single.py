"""One spectrum at a time with PLATON's public API, with the conventions of our ABC data (TauREx 3, Changeat & Yip 2023):
isothermal, clear, constant mixing ratios of five gases in H2 / He (He / H2 = 0.17), planet radius defined at 10 bar, opaque below.
Units of the inputs: K, log10 mixing ratios, Jupiter radii / masses, solar radii (same constants as ``atmo/generator.py``)."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import numpy as np

GASES = ("H2O", "CO2", "CH4", "CO", "NH3")
HE_H2 = 0.17
P_BOTTOM, P_TOP, N_LAYERS = 1e6, 1e-4, 100   # Pa; 1e-4 Pa is PLATON's lowest pressure (ABC: 1e-5 Pa)
T_MAX = 4000.0                               # K, PLATON's opacity grid
R_JUP, M_JUP, R_SUN = 7.1492e7, 1.89813e27, 6.957e8


def opacities_installed() -> bool:
    """True if PLATON and its opacities are there (without them PLATON starts an 11 GB download)."""
    spec = find_spec("platon")
    return spec is not None and (Path(spec.origin).parent / "data").is_dir()


def make_calculator(lo_um=None, hi_um=None, ref_pressure=P_BOTTOM):
    """Calculator with our five opacities, binned to [lo, hi] (um) if given, else on PLATON's R = 20,000 grid."""
    from platon.transit_depth_calculator import TransitDepthCalculator

    calc = TransitDepthCalculator(ref_pressure=ref_pressure, include_opacities=list(GASES))
    if lo_um is not None:
        calc.change_wavelength_bins(1e-6 * np.stack([lo_um, hi_um], 1))
    return calc


def mixing_ratios(log_x, he_h2=HE_H2):
    """(gas names, volume mixing ratios) summing to 1: H2, He and the five gases."""
    x = 10.0 ** np.asarray(log_x, float)
    h2 = (1.0 - x.sum()) / (1.0 + he_h2)
    names, vals = ["H2"], [h2]
    if he_h2 > 0:
        names, vals = names + ["He"], vals + [he_h2 * h2]
    return names + list(GASES), np.array(vals + list(x))


def transit_depth(calc, T, log_x, rp_jup, mp_jup, rs_sun, he_h2=HE_H2, p_bottom=P_BOTTOM, **kwargs):
    """(wavelength in um, depth). ``kwargs`` go to PLATON's ``compute_depths``."""
    from platon.TP_profile import Profile

    p = np.geomspace(P_TOP, p_bottom, N_LAYERS)
    names, vmr = mixing_ratios(log_x, he_h2)
    lam, depth, _ = calc.compute_depths(Profile(p, np.full(N_LAYERS, float(T))), rs_sun * R_SUN, mp_jup * M_JUP, rp_jup * R_JUP,
                                        logZ=None, CO_ratio=None, gases=names, vmrs=vmr, **kwargs)
    return lam * 1e6, depth
