"""
Made-up molecular cross sections at the real band positions (slice 011; "ballpark" generator, not real opacities).

Each molecule k has a few bands b, Gaussian in ln(lambda), plus a floor (the far wings of real bands never vanish):
    sigma_k(lambda, T) = s_k * [ sum_b A_b(T) exp(-(ln lambda - ln c_b)^2 / (2 w_b(T)^2)) + floor_k ] * ripple_k(lambda, T)
    w_b(T) = w_b (T / 1000 K)^BETA_W,   A_b(T) = A_b (T / 1000 K)^-BETA_W   (hotter: wider, lower bands; the band area stays the same)
    ripple_k = 1 + a(T) cos(2 pi ln(lambda) / RIPPLE_PERIOD + phi_k),   a(T) = RIPPLE_AMP (1000 K / T)^0.2, at most 0.8
The ripple stands in for the unresolved line forest: its period (in ln lambda) is shorter than any bin of R <= 100, so a bin averages over it, and
the logarithm in the transit radius makes that average depend on the bin edges (as for real lines). ``s_k`` is a per-molecule scale for the
ballpark tuning (step 2); everything else is fixed. Peak values A_b are band averages at R ~ 100 and T = 1000 K, in cm^2 per molecule,
rough orders of magnitude only (to be tuned against our data in step 2).

Continuum: H2 Rayleigh scattering (Dalgarno & Williams 1962 fit) and a stand-in for H2-H2 / H2-He collision-induced absorption (CIA):
Gaussian bumps in ln(lambda) at the H2 fundamental (2.4 um) and overtone (1.2 um) plus a rise to the red (∝ λ³), as a coefficient k(lambda) in cm^5;
the effective cross section per molecule is X_H2 n_ref k(lambda), with n_ref = P_CIA / (k_B T) at a fixed reference pressure (the isobaric formula
cannot do the real P^2 dependence).
"""

from __future__ import annotations

import numpy as np

MOLECULES = ("H2O", "CO2", "CH4", "CO", "NH3")
VERSION = "bands-v1 (2026-12-09, tuned by eye against our 105,887 spectra on the Ariel bins; frozen)"

# (centre um, peak cm^2 at 1000 K, width sigma in ln lambda)
BANDS = {
    "H2O": [(0.94, 6e-23, 0.030), (1.14, 1e-22, 0.035), (1.38, 4e-22, 0.050), (1.87, 2e-22, 0.050), (2.70, 5e-22, 0.070), (6.30, 3e-22, 0.100)],
    "CO2": [(1.60, 1e-23, 0.020), (2.00, 1e-22, 0.020), (2.70, 1e-21, 0.030), (4.30, 3e-20, 0.040)],
    "CH4": [(1.15, 3e-23, 0.030), (1.40, 1e-22, 0.030), (1.70, 3e-22, 0.030), (2.30, 6e-22, 0.035), (3.30, 2e-21, 0.060), (7.70, 6e-22, 0.050)],
    "CO": [(1.57, 1e-24, 0.015), (2.35, 2e-23, 0.020), (4.60, 4e-22, 0.030)],
    "NH3": [(1.30, 1e-22, 0.030), (1.50, 5e-22, 0.040), (2.00, 2e-22, 0.030), (2.25, 2e-22, 0.030), (3.00, 2e-21, 0.040), (6.10, 1e-21, 0.070)],
}
FLOOR_REL = {"H2O": 1e-2, "CO2": 3e-3, "CH4": 1e-2, "CO": 1e-4, "NH3": 1e-2}  # floor_k = FLOOR_REL[k] * the largest peak of molecule k
SCALE = {m: 1.0 for m in MOLECULES}   # s_k, tuned in step 2
BETA_W = 0.3
RIPPLE_PERIOD = 0.004     # in ln(lambda): R ~ 250, shorter than a bin of R <= 100
RIPPLE_AMP = 0.5
RIPPLE_PHASE = {"H2O": 0.0, "CO2": 1.3, "CH4": 2.6, "CO": 3.9, "NH3": 5.2}

# CIA stand-in: (centre um, k in cm^5 at 1000 K, width in ln lambda); plus CIA_RED * (lambda / 7.8 um)^3
CIA_BUMPS = [(2.40, 4e-46, 0.12), (1.20, 6e-48, 0.10)]
CIA_RED = 1e-45
P_CIA = 1e4               # Pa (0.1 bar), reference pressure of the CIA stand-in

CM2 = 1e-4                # cm^2 -> m^2
CM5 = 1e-10               # cm^5 -> m^5


def band_arrays():
    """Per-molecule padded band table: centres ln c [K, B], peaks A (m^2) [K, B], widths w [K, B], floors (m^2) [K], scales [K], phases [K].
    Padded bands have A = 0."""
    nb = max(len(v) for v in BANDS.values())
    K = len(MOLECULES)
    lnc, amp, wid = np.zeros((K, nb)), np.zeros((K, nb)), np.ones((K, nb))
    for k, m in enumerate(MOLECULES):
        for b, (c, a, w) in enumerate(BANDS[m]):
            lnc[k, b], amp[k, b], wid[k, b] = np.log(c), a * CM2, w
    floor = np.array([FLOOR_REL[m] for m in MOLECULES]) * amp.max(axis=1)
    scale = np.array([SCALE[m] for m in MOLECULES])
    phase = np.array([RIPPLE_PHASE[m] for m in MOLECULES])
    return lnc, amp, wid, floor, scale, phase


def rayleigh_h2(lam_um, xp=np):
    """H2 Rayleigh cross section in m^2 (Dalgarno & Williams 1962: 8.14e-13 l^-4 + 1.28e-6 l^-6 + 1.61 l^-8 cm^2, l in Angstrom)."""
    la = lam_um * 1e4
    return (8.14e-13 * la**-4 + 1.28e-6 * la**-6 + 1.61 * la**-8) * CM2


def cia_coefficient(lam_um, xp=np):
    """Stand-in CIA coefficient k(lambda) in m^5 (no T dependence of the shape)."""
    lnl = xp.log(lam_um)
    k = CIA_RED * (lam_um / 7.8) ** 3
    for c, a, w in CIA_BUMPS:
        k = k + a * xp.exp(-0.5 * ((lnl - np.log(c)) / w) ** 2)
    return k * CM5
