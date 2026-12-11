"""
Deep Sets encoder with a full-covariance Gaussian output (plan Sec. 5, Fig. 5 c1 + e).

Token per bin (plan Sec. 5): position u = normalized log lambda (with a positional encoding: sin/cos(2 pi k u), k = 1, 2, 4, ..., 2^(n_freq-1)),
relative width log(dlambda/lambda), depth y, error bar log sigma; each in fixed units.
    h = rho( slog( sum_i mask_i phi(t_i) ) ),   slog(x) = sign(x) log(1 + |x|)   (a fixed elementwise map of the sum)
Oracle option (slice 009, step 1; ``SetConfig.oracle_fbar``, off by default): the token also gets the exact bin average fbar_i of the toy
template as a 25th feature, computed inside the model from (lo, hi). Diagnostic only (a real spectrum has no known template): it tells apart
"learning the bin physics fbar(lambda, dlambda) is slow" from "pooling / head / optimization is slow".
Precision option (slice 009, option (b); ``SetConfig.precision_feats``, off by default): two more token features that every real spectrum has,
the inverse-variance weight w = (SIGMA_REF / sigma)^2 and w * (y - Y_CENTRE) / Y_SCALE. The exact posterior is built from sums of
w h h^T and w h y over the bins (h = (1, fbar)); with w and w y as inputs, phi needs not learn exp(-2 log sigma) and its products.
Relative-depth option (slice 011; ``SetConfig.y_mode = "relative"``, default "toy" = as before): for spectra whose depth level varies over
orders of magnitude between planets (the ballpark generator, ``source_jax/atmo``). Per spectrum c = mean depth over its bins; the tokens get
y / c - 1 (in units of REL_Y_SCALE) and log(sigma / c) instead of y and log sigma (precision features with REL_SIGMA_REF), and the standardized
log c goes into rho next to the pooled code (rho input code_dim + 1). The wavelength range of the position encoding is ``lam_min``, ``lam_max``
(default the toy's 0.5-9.5 um).
Bounded head (slice 011; ``SetConfig.head = "bounded"``, default "cholesky" = as before): L = D U with D = diag(softplus + min_diag) and
U unit lower-triangular with |U_ij| = offdiag_max * |tanh(raw / offdiag_max)| < offdiag_max (2-d correlation up to ~0.995 for 10). With the
free Cholesky factor, a member of a 6-d run drifted into diag L = 1e-3 with off-diagonals ~800 (covariance numerically singular, NLL = inf
on every spectrum, every update skipped; 2026-12-09); with U bounded, L^-1 stays bounded and the NLL finite.
Output: mean mu (d) and a lower-triangular Cholesky factor L of the covariance (positive diagonal via softplus) in prior-standardized units
z = (theta - m0) / s0. Loss: Gaussian NLL  0.5 |L^-1 (z - mu)|^2 + sum log diag L  (+ const).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .operator import bin_average
from .toy import LAM_MAX, LAM_MIN, SIGMA_REF, Toy

LOG_RANGE = float(np.log(LAM_MAX / LAM_MIN))
Y_CENTRE, Y_SCALE = 1.5, 0.5
FBAR_CENTRE, FBAR_SCALE = 0.25, 0.3
# y_mode "relative" (slice 011), measured on 4000 generator spectra, random layouts R in [0.5, 100], 0.5-7.8 um: y / c - 1 has sd 0.068
# (1-99 % -0.17 to 0.23); sigma / c median 0.014 (1-99 % 5e-4 to 0.12); ln c mean -6.0, sd 1.35. REL_SIGMA_REF puts the median of
# w = (REL_SIGMA_REF / (sigma / c))^2 at 0.2, as for the toy (its tail is longer: 99 % at ~160).
REL_Y_SCALE = 0.1
REL_SIGMA_REF = 0.0063
# The relative w has a far longer tail than the toy's (max per spectrum: median 2.5, 99.9 % 1.6e4, max 1.5e6 over 256k training spectra;
# very precise wide bins): raw, it made the training explode (slice 011, 2026-12-09). In relative mode the precision features use
# w~ = w / (1 + w / REL_W_CAP), linear for w << REL_W_CAP and bounded by it (the token keeps log sigma, so precise bins stay visible).
REL_W_CAP = 100.0
LOGC_CENTRE, LOGC_SCALE = -6.0, 1.35   # mean and sd of fbar over random layouts with R in [0.5, 100]


@lru_cache(maxsize=1)
def _toy_arrays():
    """(grid, f, cum) of the toy as numpy float64 (become jit constants; not model parameters, so not trained or saved)."""
    toy = Toy.make()
    return toy.grid, toy.f, toy.cum


def exact_fbar(lo, hi):
    """Exact top-hat bin average of the toy template (jnp; float32 inside jit: largest absolute error 1.3e-5 at R <= 100, 2e-4 at R 300-1000)."""
    g, f, c = (jnp.asarray(a, dtype=lo.dtype) for a in _toy_arrays())
    return bin_average(g, f, c, lo, hi, xp=jnp)


@dataclass(frozen=True)
class SetConfig:
    d_out: int = 2
    n_freq: int = 10          # positional encoding frequencies 1 .. 2^(n_freq-1) (in units of the full log-lambda range)
    phi_width: int = 128
    phi_depth: int = 3
    code_dim: int = 64
    rho_width: int = 256
    rho_depth: int = 3
    min_diag: float = 1e-3
    oracle_fbar: bool = False  # slice 009 step 1: exact bin average as an extra token feature (diagnostic)
    precision_feats: bool = False  # slice 009 option (b): w = (SIGMA_REF / sigma)^2 and w (y - Y_CENTRE) / Y_SCALE as token features
    y_mode: str = "toy"        # "relative" (slice 011): depths relative to the spectrum's mean c, log c into rho
    lam_min: float = LAM_MIN   # wavelength range of the position encoding (um)
    lam_max: float = LAM_MAX
    head: str = "cholesky"     # "bounded" (slice 011): L = D U, unit lower-triangular U with |U_ij| < offdiag_max
    offdiag_max: float = 10.0

    @property
    def n_tril(self) -> int:
        return self.d_out * (self.d_out + 1) // 2

    @property
    def rho_in(self) -> int:
        return self.code_dim + (1 if self.y_mode == "relative" else 0)

    @property
    def n_token(self) -> int:
        return 4 + 2 * self.n_freq + (1 if self.oracle_fbar else 0) + (2 if self.precision_feats else 0)


def tokens(lo, hi, y, sigma, n_freq: int, oracle_fbar: bool = False, precision_feats: bool = False, *, relative: bool = False,
           lam_min: float = LAM_MIN, lam_max: float = LAM_MAX):
    """Token features [..., n, 4 + 2 n_freq (+ 1 with oracle_fbar) (+ 2 with precision_feats)] (jnp). With relative=True, y and sigma
    are already divided by the spectrum's mean depth c (``DeepSetsGaussian.summary``)."""
    lam = 0.5 * (lo + hi)
    width = hi - lo
    u = (jnp.log(lam) - np.log(lam_min)) / float(np.log(lam_max / lam_min))
    k = 2.0 ** jnp.arange(n_freq)
    ang = 2 * jnp.pi * u[..., None] * k
    y_c, y_s, s_ref = (1.0, REL_Y_SCALE, REL_SIGMA_REF) if relative else (Y_CENTRE, Y_SCALE, SIGMA_REF)
    feats = [
        (u - 0.5)[..., None] * 2.0,
        ((jnp.log(width / lam) + 3.0) / 2.0)[..., None],
        ((y - y_c) / y_s)[..., None],
        (jnp.log(sigma / s_ref))[..., None],
        jnp.sin(ang),
        jnp.cos(ang),
    ]
    if oracle_fbar:
        if relative:
            raise ValueError("oracle_fbar is defined for the toy only")
        feats.append(((exact_fbar(lo, hi) - FBAR_CENTRE) / FBAR_SCALE)[..., None])
    if precision_feats:  # w: median 0.2, 99 % below 11 over the bins of random layouts with R in [0.5, 100]
        w = (s_ref / sigma) ** 2
        if relative:
            w = w / (1.0 + w / REL_W_CAP)
        feats += [w[..., None], (w * (y - y_c) / y_s)[..., None]]
    return jnp.concatenate(feats, -1)


def _mlp(in_dim, width, depth, out_dim, key):
    return eqx.nn.MLP(in_dim, out_dim, width, depth, activation=jax.nn.gelu, key=key)


class DeepSetsGaussian(eqx.Module):
    phi: eqx.nn.MLP
    rho: eqx.nn.MLP
    cfg: SetConfig = eqx.field(static=True)

    def __init__(self, cfg: SetConfig, *, key):
        k1, k2 = jax.random.split(key)
        self.cfg = cfg
        self.phi = _mlp(cfg.n_token, cfg.phi_width, cfg.phi_depth, cfg.code_dim, k1)
        self.rho = _mlp(cfg.rho_in, cfg.rho_width, cfg.rho_depth, cfg.d_out + cfg.n_tril, k2)

    def summary(self, lo, hi, y, sigma, mask):
        """h-input for one spectrum: slog(sum of codes). Shapes [n]."""
        cfg = self.cfg
        relative = cfg.y_mode == "relative"
        if relative:
            c = jnp.sum(jnp.where(mask, y, 0.0)) / jnp.maximum(jnp.sum(mask), 1)
            y, sigma = y / c, sigma / c
        elif cfg.y_mode != "toy":
            raise ValueError(f"unknown y_mode {cfg.y_mode!r}")
        t = tokens(lo, hi, y, sigma, cfg.n_freq, cfg.oracle_fbar, cfg.precision_feats, relative=relative,
                   lam_min=cfg.lam_min, lam_max=cfg.lam_max)
        codes = jax.vmap(self.phi)(t)
        s = jnp.sum(jnp.where(mask[:, None], codes, 0.0), axis=0)
        h = jnp.sign(s) * jnp.log1p(jnp.abs(s))
        if relative:
            h = jnp.concatenate([h, ((jnp.log(c) - LOGC_CENTRE) / LOGC_SCALE)[None]])
        return h

    def __call__(self, lo, hi, y, sigma, mask):
        """(mu [d], L [d, d]) for one spectrum."""
        out = self.rho(self.summary(lo, hi, y, sigma, mask))
        d = self.cfg.d_out
        mu = out[:d]
        raw = out[d:]
        rows, cols = np.tril_indices(d)
        L = jnp.zeros((d, d)).at[rows, cols].set(raw)
        diag = jax.nn.softplus(jnp.diag(L)) + self.cfg.min_diag
        if self.cfg.head == "bounded":
            k = self.cfg.offdiag_max
            U = jnp.tril(k * jnp.tanh(L / k), -1) + jnp.eye(d)
            return mu, diag[:, None] * U
        if self.cfg.head != "cholesky":
            raise ValueError(f"unknown head {self.cfg.head!r}")
        L = L.at[np.arange(d), np.arange(d)].set(diag)
        return mu, L


def gaussian_nll(mu, L, z, q_cap: float | None = None):
    """NLL of z under N(mu, L L^T), without the constant (d/2) log 2 pi.

    q_cap (slice 011, 2026-12-10; training loss only, default off = exactly as before): the squared Mahalanobis distance q = |L^-1 (z - mu)|^2
    enters as q for q <= q_cap and as q_cap (1 + ln(q / q_cap)) above (same value and slope at q_cap, then logarithmic). The gradient of
    the q term is then multiplied by q_cap / q: one wildly overconfident spectrum (q ~ 1e10 and more seen in the 1M runs) can no longer
    dominate a batch. For q_cap = 50 and a calibrated 6-d posterior, P(q > 50) = 5e-9."""
    v = jax.scipy.linalg.solve_triangular(L, z - mu, lower=True)
    q = jnp.sum(v * v)
    if q_cap is not None:
        q = jnp.where(q > q_cap, q_cap * (1.0 + jnp.log(jnp.maximum(q, q_cap) / q_cap)), q)
    return 0.5 * q + jnp.sum(jnp.log(jnp.diag(L)))
