"""
A simple transmission-spectrum generator in the right ballpark (slice 011): same parameters and ranges as our (Ariel Big Challenge) data,
any binning in Ariel's range 0.5-7.8 um, made-up cross sections (``bands.py``). Not a real simulator.

Transit radius: isothermal, isobaric formula (Heng & Kitzmann 2017, MNRAS 470, 2972):
    R(lambda) = R0 + H L(lambda),   L = gamma + ln( P0 kappa(lambda) / g * sqrt(2 pi R0 / H) ),   L >= 0 (opaque below P0)
    H = k_B T / (mu m_u g),   g = G M_p / R0^2,   kappa = sigma_tot / (mu m_u)   (mass opacity, m^2/kg)
    sigma_tot = sum_k X_k sigma_k(lambda, T) + X_H2 sigma_Rayleigh(lambda) + X_H2^2 n_ref k_CIA(lambda)
    depth = (R / R_star)^2 = (R0 / R_star)^2 (1 + h L)^2,   h = H / R0
R0 is the radius at P0 = 10 bar (the bottom of the ABC atmospheres). Background H2 / He with He / H2 = 0.17 (as ABC); mu from the composition.
Optional grey cloud deck at P_c: R >= R0 + H ln(P0 / P_c) (off by default; our data are clear).

theta = (T, log10 X_H2O, X_CO2, X_CH4, X_CO, X_NH3), the six targets of our data, in this order (columns of ``labels.csv``).
Prior as in ABC: log X uniform in ``LOGX_RANGES``; T from the empirical distribution of our 105,887 labels (quantile table ``t_quantiles.npy``).
Nuisance per spectrum (not targets): the radius ratio k = R0 / R_star from the empirical distribution of sqrt(mean depth) of our data
**given T** (quantile tables per T decile, ``k_given_t.npz``; keeps the hot-Jupiter correlation of the real planet list), R_star log-uniform
within RSTAR_RANGE and such that R0 = k R_star lies in RP_RANGE, M_p from a mass-radius relation with scatter, exposure factor m.

Noise per bin (ours; our data have no error bars): ABC chose for each planet the number of transits that reaches a signal-to-noise threshold, so the
noise scales with the planet's signal. Here
    sigma_i = NOISE_C * delta_H * m * s(lambda_i) * sqrt(WIDTH_REF / dlambda_i),   delta_H = 2 h (R0 / R_star)^2 (the depth of one scale height)
with s(lambda) = sqrt(N(LAM_REF) / N(lambda)) for the photon rate N ~ lambda B_lambda(T_STAR) of a black-body star (more noise to the red).
This default (``noise = "scale_height"``) ties the noise level to the planet: sigma / c = 2 h m x (fixed shape), and a model trained on it reads
T from the error bars (slice 014). Option ``noise = "independent"`` (slice 015): level and shape drawn independently of theta and the planet,
    sigma_i = sigma_ref * S_j(lambda_i) * exp(J z_i) * sqrt(WIDTH_REF / dlambda_i),
sigma_ref log-uniform in SIGMA_REF_RANGE (absolute depth units, 0.3-300 ppm: covers ABC's 0.4-63 ppm and noisier single targets; Marco 2026-12-15),
capped at SIGMA_REF_MAX_C * c0 (c0 = noise-free mean depth, weighted as the model's c): log-uniform in [min(lo, k c0), min(hi, k c0)].
Without the cap 0.1 % of spectra had mean depth c <= 0 (ln c of the model: NaN) and 1 % noise > c / 2 (useless observations).
The cap depends on the planet only through c0, which the model sees (ln c is an input), so sigma carries no information on theta beyond c.
S_j = the noise shape of a random ABC spectrum j (table ``noise_shapes_abc.npz``: sigma sqrt(width / WIDTH_REF), normalized to 1 at LAM_REF,
interpolated in ln lambda, constant beyond the Ariel bin centres 0.55-7.28 um), z_i ~ N(0, 1) per bin with J = JITTER_DEX ln 10.
ABC's noise level is tied to the planet (transits chosen per planet; slice 015), its shape is used here only as a shape, drawn independently.
The default draws exactly as before (the extra keys are folded from the noise key only in the new branch).
Option ``noise = "broad"`` (slice 015, second run; real JWST shapes are flatter / bluer / more structured than ABC's): as "independent", with
    ln S(lambda) = ln S_j(lambda) + D(u) - D(u_ref),   D(u) = sum_{k=1..BROAD_DEG} a_k P_k(u),   a_k ~ N(0, tau^2),   tau ~ U(0, BROAD_TAU_MAX),
u = ln lambda mapped linearly from BROAD_LNL_RANGE to [-1, 1] (clipped), P_k Legendre polynomials (S stays 1 at LAM_REF; the tilt
D(u) - D(u_ref) is clipped to +-BROAD_TILT_MAX), and a jitter level J
drawn per spectrum log-uniform in BROAD_JITTER_DEX (dex). The smooth part sigma_ref S(lambda) (WIDTH_REF bin) is capped at BROAD_BIN_MAX_C c0
in every bin (without it the tilt pushed red bins to many times the depth: c <= 0 in 0.02-0.08 % of spectra, NaN in training; the cap again
depends on the planet only through c0). "independent" draws exactly as before.
"""

from __future__ import annotations

from functools import lru_cache, partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import bands as BD

LAM_MIN, LAM_MAX = 0.5, 7.8           # um, Ariel
DLNL = 0.0004                         # fine-grid step in ln(lambda) (10 points per ripple period); fixed by the convergence test
PARAM_NAMES = ("T", "log_H2O", "log_CO2", "log_CH4", "log_CO", "log_NH3")
LOGX_RANGES = np.array([(-9.0, -3.0), (-9.0, -4.0), (-9.0, -3.0), (-6.0, -3.0), (-9.0, -4.0)])  # ABC priors (H2O, CO2, CH4, CO, NH3)
T_QUANTILE_FILE = Path(__file__).with_name("t_quantiles.npy")
K_TABLE_FILE = Path(__file__).with_name("k_given_t.npz")

# physics
K_B, M_U, G_NEWTON = 1.380649e-23, 1.66053907e-27, 6.674e-11
R_JUP, M_JUP, R_SUN, R_EARTH, M_EARTH = 7.1492e7, 1.89813e27, 6.957e8, 6.371e6, 5.9722e24
P0 = 1e6                              # Pa (10 bar)
EULER_GAMMA = 0.5772156649
HE_H2 = 0.17
MOL_MASS = np.array([18.015, 44.01, 16.04, 28.01, 17.031])  # H2O, CO2, CH4, CO, NH3 (u)
M_H2, M_HE = 2.016, 4.0026

# nuisance distributions
RP_RANGE = (0.13, 2.0)                # R_jup, allowed R0 (ABC removed planets below 1.5 R_earth = 0.134 R_jup)
RSTAR_RANGE = (0.4, 1.8)              # R_sun, log-uniform (narrowed by RP_RANGE given k)
MJ_RANGE = (0.3, 6.0)                 # M_jup, log-uniform for Jovian radii
MASS_SCATTER_DEX = 0.3
K_SHRINK = 0.9                        # k from the data includes the atmosphere (mean depth = base (1 + h L)^2): R0 = K_SHRINK k R_star
H_MAX_FRAC = 0.08                     # g is raised where needed so that H <= H_MAX_FRAC R0 (the formula needs H << R0)
EXPOSURE_RANGE = (0.5, 2.0)           # sigma multiplier m, log-uniform (as Stage 0a)

# noise
NOISE_C = 0.25
WIDTH_REF = 0.1                       # um
T_STAR = 5500.0                       # K
LAM_REF = 1.5                         # um
NOISE_MODES = ("scale_height", "independent", "broad")
# noise = "independent" (slice 015; ranges provisional, set from the ABC noise in step 1)
SIGMA_REF_RANGE = (3e-7, 3e-4)        # sigma at LAM_REF for a WIDTH_REF wide bin (depth units), log-uniform (0.3-300 ppm)
SIGMA_REF_MAX_C = 0.03                # cap sigma_ref <= this * c0 (old generator's 99 %: 0.031; ABC's 99 %: 0.013)
JITTER_DEX = 0.05                     # per-bin log-normal scatter of sigma (on top of the ABC shape, which has its own bin-to-bin structure)
NOISE_SHAPE_FILE = Path(__file__).with_name("noise_shapes_abc.npz")
# noise = "broad" (slice 015, second run): ABC shape times a random smooth tilt, per-spectrum jitter level
BROAD_LNL_RANGE = (np.log(0.5), np.log(12.0))  # ln lambda range on which the Legendre tilt is defined (constant beyond)
BROAD_DEG = 4                                  # Legendre degrees 1..BROAD_DEG
BROAD_TAU_MAX = 2.0                            # coefficient sd tau ~ U(0, BROAD_TAU_MAX) per spectrum (calibrated in runs/2026_12_15_noise_broad)
BROAD_TILT_MAX = 3.0                           # |ln tilt| clipped (tilt between 1/20 and 20; keeps sigma within ~4 decades of sigma_ref)
BROAD_JITTER_DEX = (0.02, 0.15)                # per-spectrum jitter level, log-uniform
BROAD_BIN_MAX_C = 1.0                          # smooth sigma (WIDTH_REF bin) <= this * c0 in every bin ("independent" reaches 0.03 * ~30 = 0.9)


class Gen(NamedTuple):
    """Device arrays of the generator (a pytree: pass it into jitted functions)."""

    lam: jax.Array        # fine grid (um) [N]
    lnl: jax.Array        # ln lambda [N]
    lnc: jax.Array        # band centres [K, B]
    amp: jax.Array        # band peaks / m_u (m^2/kg) [K, B]
    wid: jax.Array        # band widths [K, B]
    floor: jax.Array      # floors / m_u (m^2/kg) [K]
    scale: jax.Array      # [K]
    phase: jax.Array      # [K]
    rayleigh: jax.Array   # sigma_Rayleigh / m_u (m^2/kg) [N]
    cia: jax.Array        # k_CIA P_CIA / (k_B m_u) (m^2 K/kg) [N]
    # All cross sections are stored divided by m_u (and the CIA coefficient times P_CIA / k_B), on the host in float64: in SI units
    # k_CIA ~ 1e-56 m^5 underflows float32 (smallest normal 1.2e-38).
    t_q: jax.Array        # T quantiles [Q]
    t_edges: jax.Array    # T decile edges [11]
    k_q: jax.Array        # quantiles of k = sqrt(mean depth) per T decile [10, Qk]
    shape_lnl: jax.Array  # ln lambda of the ABC noise shapes [52] (noise = "independent")
    shape_log: jax.Array  # ln of the ABC noise shapes, 1 at LAM_REF [J, 52]


def fine_grid(dlnl: float = DLNL) -> np.ndarray:
    n = int(np.ceil(np.log(LAM_MAX / LAM_MIN) / dlnl)) + 1
    lam = np.exp(np.linspace(np.log(LAM_MIN), np.log(LAM_MAX), n))
    lam[0], lam[-1] = LAM_MIN, LAM_MAX
    return lam


def make_t_quantiles(labels_csv="data/cleaned_up_version/labels.csv", n: int = 1001) -> np.ndarray:
    """Quantile table of T over our 105,887 labels (written once to ``t_quantiles.npy``, tracked; needs the data)."""
    import polars as pl

    t = pl.read_csv(labels_csv)["planet_temp"].to_numpy()
    return np.quantile(t, np.linspace(0.0, 1.0, n))


def make_k_table(spectra_npy="data/cleaned_up_version/cache/spectra.npy", labels_npy="data/cleaned_up_version/cache/labels.npy",
                 n_t: int = 10, n: int = 101):
    """Quantiles of k = sqrt(mean depth) of our spectra per T decile (written once to ``k_given_t.npz``, tracked; needs the data)."""
    d, lab = np.load(spectra_npy), np.load(labels_npy)
    k, t = np.sqrt(d.mean(1)), lab[:, 0]
    edges = np.quantile(t, np.linspace(0.0, 1.0, n_t + 1))
    idx = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_t - 1)
    return dict(t_edges=edges, k_q=np.stack([np.quantile(k[idx == i], np.linspace(0.0, 1.0, n)) for i in range(n_t)]))


@lru_cache(maxsize=4)
def _host_arrays(dlnl: float):
    lam = fine_grid(dlnl)
    lnc, amp, wid, floor, scale, phase = BD.band_arrays()
    return dict(lam=lam, lnl=np.log(lam), lnc=lnc, amp=amp / M_U, wid=wid, floor=floor / M_U, scale=scale, phase=phase,
                rayleigh=BD.rayleigh_h2(lam) / M_U, cia=BD.cia_coefficient(lam) * BD.P_CIA / (K_B * M_U), t_q=np.load(T_QUANTILE_FILE),
                **dict(np.load(K_TABLE_FILE)), **dict(np.load(NOISE_SHAPE_FILE)))


def make_noise_shapes(abc_npz="data/abc/abc_level1.npz", n: int = 2000, seed: int = 0):
    """Noise shapes of n random ABC spectra (written once to ``noise_shapes_abc.npz``, tracked; needs ``runs/2026_12_15_abc_noise/convert.py``):
    shape_lnl [52], shape_log [n, 52] = ln(sigma sqrt(width / WIDTH_REF)) normalized to 0 at the bin nearest LAM_REF."""
    a = np.load(abc_npz)
    lam = a["lam"][0]
    i_ref = int(np.argmin(np.abs(lam - LAM_REF)))
    idx = np.sort(np.random.default_rng(seed).choice(a["noise"].shape[0], n, replace=False))
    s = np.log(a["noise"][idx] * np.sqrt(a["width"][idx] / WIDTH_REF))
    return dict(shape_lnl=np.log(lam), shape_log=s - s[:, [i_ref]])


def make(dlnl: float = DLNL, dtype=jnp.float32) -> Gen:
    return Gen(**{k: jnp.asarray(v, dtype=dtype) for k, v in _host_arrays(dlnl).items()})


def prior_moments():
    """Mean and sd of theta under the prior (for standardized targets z = (theta - mean) / sd)."""
    t_q = np.load(T_QUANTILE_FILE)
    u = np.linspace(0.0, 1.0, 200001)
    t = np.interp(u, np.linspace(0.0, 1.0, t_q.size), t_q)
    lo, hi = LOGX_RANGES[:, 0], LOGX_RANGES[:, 1]
    return np.concatenate([[t.mean()], 0.5 * (lo + hi)]), np.concatenate([[t.std()], (hi - lo) / np.sqrt(12.0)])


# ---------------------------------------------------------------------------------------------------------------- draws

def sample_theta(key, g: Gen, b: int):
    """theta [b, 6] from the prior."""
    k_t, k_x = jax.random.split(key)
    u = jax.random.uniform(k_t, (b,), g.lam.dtype)
    T = jnp.interp(u, jnp.linspace(0.0, 1.0, g.t_q.shape[0], dtype=g.lam.dtype), g.t_q)
    lo, hi = (jnp.asarray(LOGX_RANGES[:, i], g.lam.dtype) for i in (0, 1))
    x = lo + (hi - lo) * jax.random.uniform(k_x, (b, 5), g.lam.dtype)
    return jnp.concatenate([T[:, None], x], axis=1)


def _loguniform(key, shape, rng, dtype):
    a, b = np.log(rng)
    return jnp.exp(jax.random.uniform(key, shape, dtype, a, b))


def mass_from_radius(r_earth, key_jov, key_scatter, dtype):
    """M_p (kg) from R0: Chen & Kipping 2017 inverted (terran below 1.23 R_e, Neptunian up to 14.3 R_e), log-uniform in MJ_RANGE above;
    log-normal scatter of MASS_SCATTER_DEX."""
    m_terran = (r_earth / 1.008) ** (1.0 / 0.279)
    m_nep = 2.04 * (r_earth / 1.23) ** (1.0 / 0.589)
    m_jov = _loguniform(key_jov, r_earth.shape, MJ_RANGE, dtype) * (M_JUP / M_EARTH)
    m = jnp.where(r_earth < 1.23, m_terran, jnp.where(r_earth < 14.3, m_nep, m_jov))
    return m * M_EARTH * 10.0 ** (MASS_SCATTER_DEX * jax.random.normal(key_scatter, r_earth.shape, dtype))


def sample_ratio(key, g: Gen, T):
    """k = R0 / R_star from the quantile table of its T decile (linear between quantiles)."""
    n_t, n_q = g.k_q.shape
    i = jnp.clip(jnp.searchsorted(g.t_edges, T, side="right") - 1, 0, n_t - 1)
    pos = jax.random.uniform(key, T.shape, T.dtype) * (n_q - 1)
    j = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, n_q - 2)
    w = pos - j
    return (1.0 - w) * g.k_q[i, j] + w * g.k_q[i, j + 1]


def sample_nuisance(key, theta, g: Gen):
    """Planet and star per spectrum: dict r0 (m), g (m/s^2), rstar (m), exposure. g is raised where H would exceed H_MAX_FRAC R0."""
    b, dt = theta.shape[0], theta.dtype
    k_r, k_s, k_j, k_m, k_e = jax.random.split(key, 5)
    ratio = K_SHRINK * sample_ratio(k_r, g, theta[:, 0])
    s_lo = jnp.maximum(RSTAR_RANGE[0], RP_RANGE[0] * R_JUP / (ratio * R_SUN))
    s_hi = jnp.maximum(jnp.minimum(RSTAR_RANGE[1], RP_RANGE[1] * R_JUP / (ratio * R_SUN)), s_lo)
    rstar = jnp.exp(jnp.log(s_lo) + (jnp.log(s_hi) - jnp.log(s_lo)) * jax.random.uniform(k_s, (b,), dt)) * R_SUN
    r0 = ratio * rstar
    mp = mass_from_radius(r0 / R_EARTH, k_j, k_m, dt)
    g = G_NEWTON * mp / r0**2
    g_min = K_B * theta[:, 0] / (mean_molecular_weight(theta) * M_U * H_MAX_FRAC * r0)
    return dict(r0=r0, g=jnp.maximum(g, g_min), rstar=rstar, exposure=_loguniform(k_e, (b,), EXPOSURE_RANGE, dt))


# ---------------------------------------------------------------------------------------------------------------- physics

def _mixing(theta):
    x = 10.0 ** theta[:, 1:6]
    x_h2 = (1.0 - x.sum(axis=1)) / (1.0 + HE_H2)
    return x, x_h2


def mean_molecular_weight(theta):
    x, x_h2 = _mixing(theta)
    return x_h2 * (M_H2 + HE_H2 * M_HE) + x @ jnp.asarray(MOL_MASS, theta.dtype)


def cross_section_total(g: Gen, theta):
    """sigma_tot / m_u (m^2/kg; sigma_tot in m^2 per molecule) on the fine grid [b, N]. kappa = this / mu."""
    T = theta[:, 0:1]
    tt = T / 1000.0
    x, x_h2 = _mixing(theta)
    ripple_amp = jnp.minimum(BD.RIPPLE_AMP * tt ** -0.2, 0.8)
    two_pi = 2.0 * np.pi / BD.RIPPLE_PERIOD
    sig = x_h2[:, None] * g.rayleigh[None, :] + (x_h2**2)[:, None] / T * g.cia[None, :]
    for k in range(g.lnc.shape[0]):
        prof = g.floor[k] * jnp.ones_like(sig)
        for b in range(g.lnc.shape[1]):
            w = g.wid[k, b] * tt**BD.BETA_W
            a = g.amp[k, b] * tt ** -BD.BETA_W
            prof = prof + a * jnp.exp(-0.5 * ((g.lnl[None, :] - g.lnc[k, b]) / w) ** 2)
        ripple = 1.0 + ripple_amp * jnp.cos(two_pi * g.lnl[None, :] + g.phase[k])
        sig = sig + (x[:, k:k + 1] * g.scale[k]) * prof * ripple
    return sig


def radius_terms(g: Gen, theta, nuis, log10_pc=None):
    """(L [b, N], h [b], base [b]) with depth = base (1 + h L)^2, base = (R0 / R_star)^2."""
    T = theta[:, 0]
    mu = mean_molecular_weight(theta)
    H = K_B * T / (mu * M_U * nuis["g"])
    r0 = nuis["r0"]
    kappa = cross_section_total(g, theta) / mu[:, None]
    L = EULER_GAMMA + jnp.log(P0 * kappa / nuis["g"][:, None] * jnp.sqrt(2.0 * np.pi * r0 / H)[:, None])
    L = jnp.maximum(L, 0.0)
    if log10_pc is not None:  # grey cloud deck
        L = jnp.maximum(L, (np.log(P0) - np.log(10.0) * log10_pc)[:, None])
    return L, H / r0, (r0 / nuis["rstar"]) ** 2


def depth_fine(g: Gen, theta, nuis, log10_pc=None):
    """Noise-free transit depth on the fine grid [b, N]."""
    L, h, base = radius_terms(g, theta, nuis, log10_pc)
    return base[:, None] * (1.0 + h[:, None] * L) ** 2


# ---------------------------------------------------------------------------------------------------------------- binning, noise

def _primitive_rows(grid, values, cum, x):
    """Exact integral of the piecewise-linear rows ``values`` [b, N] from grid[0] to x [b, n] (shared grid [N])."""
    k = jnp.clip(jnp.searchsorted(grid, x, side="right") - 1, 0, grid.shape[0] - 2)
    g0, g1 = grid[k], grid[k + 1]
    f0 = jnp.take_along_axis(values, k, axis=-1)
    f1 = jnp.take_along_axis(values, k + 1, axis=-1)
    c0 = jnp.take_along_axis(cum, k, axis=-1)
    h = g1 - g0
    t = (x - g0) / h
    return c0 + h * (f0 * t + 0.5 * (f1 - f0) * t * t)


def bin_rows(grid, values, lo, hi):
    """Top-hat bin averages of each row of ``values`` [b, N] over its own bins lo, hi [b, n] (as ``binning.operator.bin_average``)."""
    seg = 0.5 * (values[:, 1:] + values[:, :-1]) * jnp.diff(grid)[None, :]
    cum = jnp.concatenate([jnp.zeros_like(values[:, :1]), jnp.cumsum(seg, axis=1)], axis=1)
    return (_primitive_rows(grid, values, cum, hi) - _primitive_rows(grid, values, cum, lo)) / (hi - lo)


def binned_depth(g: Gen, theta, nuis, lo, hi, log10_pc=None):
    """Noise-free binned depths [b, n]. Binned as base (1 + f) with f = 2 h L + h^2 L^2 small (float32 precision of the integral)."""
    L, h, base = radius_terms(g, theta, nuis, log10_pc)
    hl = h[:, None] * L
    f = 2.0 * hl + hl * hl
    return base[:, None] * (1.0 + bin_rows(g.lam, f, lo, hi))


def photon_shape(lam_um, t_star=T_STAR):
    """s(lambda) = sqrt(N(LAM_REF) / N(lambda)), N ~ lambda B_lambda(T_star) ~ lambda^-4 / (exp(hc / lambda k T) - 1). t_star: scalar or
    broadcastable to lam_um (e.g. [b, 1])."""
    c2 = 14387.77 / t_star  # hc / k in um K
    n = lambda l: l**-4 / jnp.expm1(c2 / l)  # noqa: E731
    return jnp.sqrt(n(LAM_REF) / n(lam_um))


def noise_sd(theta, nuis, lo, hi):
    """sigma_i [b, n] (see module docstring)."""
    mu = mean_molecular_weight(theta)
    h = K_B * theta[:, 0] / (mu * M_U * nuis["g"]) / nuis["r0"]
    delta_h = 2.0 * h * (nuis["r0"] / nuis["rstar"]) ** 2
    return (NOISE_C * delta_h * nuis["exposure"])[:, None] * photon_shape(0.5 * (lo + hi)) * jnp.sqrt(WIDTH_REF / (hi - lo))


def noise_shape(g: Gen, j, lam_um):
    """S_j(lambda) [b, n]: ABC noise shape j [b] at lambda [b, n] (linear in ln S over ln lambda, constant beyond the table)."""
    return jnp.exp(jax.vmap(lambda jj, l: jnp.interp(jnp.log(l), g.shape_lnl, g.shape_log[jj]))(j, lam_um))


def noise_sd_independent(key, g: Gen, lo, hi, c0):
    """sigma_i [b, n] for ``noise = "independent"`` (module docstring) and its draws (sigma_ref, shape index) [b]. c0 [b]: noise-free mean depth."""
    b, dt = lo.shape[0], lo.dtype
    k_s, k_j, k_z = jax.random.split(key, 3)
    cap = SIGMA_REF_MAX_C * c0
    a, z = jnp.log(jnp.minimum(SIGMA_REF_RANGE[0], cap)), jnp.log(jnp.minimum(SIGMA_REF_RANGE[1], cap))
    sigma_ref = jnp.exp(a + (z - a) * jax.random.uniform(k_s, (b,), dt))
    j = jax.random.randint(k_j, (b,), 0, g.shape_log.shape[0])
    jitter = jnp.exp(JITTER_DEX * np.log(10.0) * jax.random.normal(k_z, lo.shape, dt))
    sigma = sigma_ref[:, None] * noise_shape(g, j, 0.5 * (lo + hi)) * jitter * jnp.sqrt(WIDTH_REF / (hi - lo))
    return sigma, dict(sigma_ref=sigma_ref, noise_shape_index=j)


def legendre(u, deg):
    """P_1..P_deg(u) stacked on a new last axis (Bonnet recursion)."""
    p0, p1, out = jnp.ones_like(u), u, [u]
    for n in range(1, deg):
        p0, p1 = p1, ((2 * n + 1) * u * p1 - n * p0) / (n + 1)
        out.append(p1)
    return jnp.stack(out, axis=-1)


def broad_tilt(a, lam_um):
    """D(u(lambda)) - D(u(LAM_REF)) [b, n] for Legendre coefficients a [b, BROAD_DEG] (see module docstring)."""
    lo, hi = BROAD_LNL_RANGE
    u = lambda l: jnp.clip(2.0 * (jnp.log(l) - lo) / (hi - lo) - 1.0, -1.0, 1.0)  # noqa: E731
    d = jnp.einsum("bnk,bk->bn", legendre(u(lam_um), a.shape[1]), a)
    d_ref = legendre(u(jnp.full((1,), LAM_REF, lam_um.dtype)), a.shape[1])[0] @ a.T
    return jnp.clip(d - d_ref[:, None], -BROAD_TILT_MAX, BROAD_TILT_MAX)


def noise_sd_broad(key, g: Gen, lo, hi, c0):
    """sigma_i [b, n] for ``noise = "broad"`` (module docstring) and its draws [b] (sigma_ref, shape index, tau, jitter_dex, tilt coefficients)."""
    b, dt = lo.shape[0], lo.dtype
    k_s, k_j, k_z, k_tau, k_a, k_jd = jax.random.split(key, 6)
    cap = SIGMA_REF_MAX_C * c0
    a0, z0 = jnp.log(jnp.minimum(SIGMA_REF_RANGE[0], cap)), jnp.log(jnp.minimum(SIGMA_REF_RANGE[1], cap))
    sigma_ref = jnp.exp(a0 + (z0 - a0) * jax.random.uniform(k_s, (b,), dt))
    j = jax.random.randint(k_j, (b,), 0, g.shape_log.shape[0])
    tau = BROAD_TAU_MAX * jax.random.uniform(k_tau, (b,), dt)
    coef = tau[:, None] * jax.random.normal(k_a, (b, BROAD_DEG), dt)
    jd = _loguniform(k_jd, (b,), BROAD_JITTER_DEX, dt)
    lam = 0.5 * (lo + hi)
    jitter = jnp.exp((jd * np.log(10.0))[:, None] * jax.random.normal(k_z, lo.shape, dt))
    smooth = jnp.minimum(sigma_ref[:, None] * noise_shape(g, j, lam) * jnp.exp(broad_tilt(coef, lam)), BROAD_BIN_MAX_C * c0[:, None])
    sigma = smooth * jitter * jnp.sqrt(WIDTH_REF / (hi - lo))
    return sigma, dict(sigma_ref=sigma_ref, noise_shape_index=j, noise_tau=tau, noise_jitter_dex=jd, noise_tilt=coef)


@partial(jax.jit, static_argnames="noise")
def simulate(key, g: Gen, lo, hi, mask, noise: str = "scale_height"):
    """Fresh theta, nuisance and noise for padded layouts lo, hi, mask [b, n] (padded bins must lie inside the range).
    Returns dict theta [b, 6], mu (noise-free), sigma, y [b, n] (0 / 1 / 0 in padded bins) and the nuisance (+ the noise draws for
    ``noise = "independent"``)."""
    if noise not in NOISE_MODES:
        raise ValueError(f"unknown noise mode {noise!r}")
    k_th, k_nu, k_eps = jax.random.split(key, 3)
    theta = sample_theta(k_th, g, lo.shape[0])
    nuis = sample_nuisance(k_nu, theta, g)
    mu = binned_depth(g, theta, nuis, lo, hi)
    extra = {}
    if noise == "scale_height":
        sigma = noise_sd(theta, nuis, lo, hi)
    else:
        w = jnp.where(mask, jnp.log(hi / lo), 0.0)
        c0 = jnp.sum(w * jnp.where(mask, mu, 0.0), axis=1) / jnp.maximum(jnp.sum(w, axis=1), 1e-30)
        sd = noise_sd_independent if noise == "independent" else noise_sd_broad
        sigma, extra = sd(jax.random.fold_in(k_eps, 1), g, lo, hi, c0)
    y = mu + sigma * jax.random.normal(k_eps, lo.shape, lo.dtype)
    return dict(theta=theta, mu=jnp.where(mask, mu, 0.0), sigma=jnp.where(mask, sigma, 1.0), y=jnp.where(mask, y, 0.0), **nuis, **extra)


# ---------------------------------------------------------------------------------------------------------------- layouts

def ariel_layout():
    """The 52 Ariel Tier-2-like bins of our data (lo, hi). Only the centres are stored (``wavelengths.npy``); edges rebuilt from the channels
    (photometers 0.5-0.6-0.8-1.1 um; R ~ 10, 50, 15 in 1.1-1.95, 1.95-3.9, 3.9-7.8 um): inner edges at the geometric means of neighbouring
    centres, channel ends half a (log) spacing beyond the outer centres, clipped to the channel boundaries. The R ~ 50 channel then ends at
    3.76 um and the last channel at 7.52 um (its centres are spaced so); the true Ariel edges may differ slightly."""
    centres = np.array([
        0.55, 0.7, 0.95, 1.156375, 1.27490344, 1.40558104, 1.5496531, 1.70849254, 1.88361302, 1.9695975, 2.00918641, 2.04957106,
        2.09076743, 2.13279186, 2.17566098, 2.21939176, 2.26400154, 2.30950797, 2.35592908, 2.40328325, 2.45158925, 2.50086619,
        2.5511336, 2.60241139, 2.65471985, 2.70807972, 2.76251213, 2.81803862, 2.8746812, 2.93246229, 2.99140478, 3.05153202,
        3.11286781, 3.17543645, 3.23926272, 3.30437191, 3.37078978, 3.43854266, 3.50765736, 3.57816128, 3.65008232, 3.72344897,
        4.03216667, 4.30545796, 4.59727234, 4.90886524, 5.24157722, 5.59683967, 5.97618103, 6.3812333, 6.81373911, 7.2755592])
    lo, hi = [0.5, 0.6, 0.8], [0.6, 0.8, 1.1]
    for a, b in [(1.1, 1.95), (1.95, 3.9), (3.9, 7.8)]:
        c = centres[(centres > a) & (centres < b)]
        mid = np.sqrt(c[1:] * c[:-1])
        first = max(a, c[0] * np.sqrt(c[0] / c[1]))
        last = min(b, c[-1] * np.sqrt(c[-1] / c[-2]))
        lo += [first, *mid]
        hi += [*mid, last]
    return np.array(lo), np.array(hi)
