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
Slice 012 options (all off by default; the default model and its parameter pytree are exactly as before, old checkpoints load):
- input normalization (relative mode only): ``c_weighted`` (c = mean depth weighted by the bin width in log lambda), ``amp_norm`` (amplitude
  s = width-weighted sd of y / c - 1, floored; tokens (y / c - 1) / s; standardized log s into rho), ``snr_sigma`` (needs amp_norm: the
  sigma token is log(sigma / (c s)), the precision features use sigma / (c s) with SNR_SIGMA_REF).
- ``resnet``: phi and rho as pre-LayerNorm residual MLPs (``ResMLP``) instead of plain MLPs.
- ``pooling = "multi"``: [slog(sum), masked mean, masked max] of the codes and the standardized log n_bins (default "slogsum").
- ``encoder``: "deepsets" (default), "settransformer" (token embedding, ``n_layers`` pre-LN self-attention blocks with ``n_heads``,
  pooling by attention with ``n_seeds`` learned queries; ``SetTransformerEncoder``), "gru" / "lstm" (bins sorted by wavelength, padding at
  the end, bidirectional masked recurrence; summary = last states of both directions and the masked mean of the outputs; ``RecurrentEncoder``).
  The Gaussian head (rho + Cholesky) is shared by all encoders.
- ``encoder = "flat"`` (2026-12-13, Marco: "a model that only gets the bin values and nothing else"): for a *fixed* binning (the Ariel 52
  bins; layouts sorted by wavelength, padding at the end). Input = the first ``n_flat`` depths only, as x_i = (ln y_i - LOGC_CENTRE) /
  LOGC_SCALE (a fixed elementwise map: no wavelengths, widths, sigma, per-spectrum normalization or set embedding); with ``flat_sigma`` also
  the n_flat values ln sigma_i, scaled by ``flat_sigma_scale``: "own" = (ln sigma_i - LOGSIG_CENTRE) / LOGSIG_SCALE (mean 0, sd 1 on Ariel
  spectra; fix of 2026-12-13, use this), "depth" (default, only to reproduce ``out_flatsig_s0``) = the depth constants LOGC_* (bug: the sigma
  inputs come out at mean -3.3, sd 1.1, two of five members died). ``flat_norm`` (2026-12-13): the depths normalized as the Set Transformer's
  tokens instead, (y_i / c - 1) / s with c the mean weighted by bin width in log lambda and s the spread (as ``c_weighted`` + ``amp_norm``), plus
  (ln c - LOGC_CENTRE) / LOGC_SCALE and (ln s - LOGS_CENTRE) / LOGS_SCALE as two extra inputs (n_flat + 2); excludes ``flat_sigma``. Plain MLP (width rho_width, depth phi_depth, output d_model) -> rho -> the same
  Gaussian head. Purpose: whether the set embedding of the binning-independent models costs accuracy on a fixed binning.
Slice 019 (all defaults = as before, old checkpoints give the same outputs bit for bit: tests_jax/test_old_checkpoints.py):
- The normalization constants are fields of ``SetConfig`` (defaults = the module constants below), so they are saved with every network. Give new
  values in the config; never change the module constants. (The toy's Y_CENTRE, Y_SCALE and SIGMA_REF stay constants.)
- ``safe_padding``: padded bins get safe values in one place (``safe_bins``, called by ``summary``), so any padding works, also zeros or NaN.
  An option only because it changes the rounding of older networks (~1e-6, other fusion by the compiler); always on in ``platon_sim.train``.
- ``signed_norm`` (needs c_weighted, amp_norm, snr_sigma; not for "flat"): finite for every mean depth c, also c <= 0. Tokens (y - c) / A and
  ln(sigma / A) with A^2 = weighted var(y) + (s_floor c)^2 + a_abs^2; per spectrum asinh(c / (2 c_ref)) (= ln(c / c_ref) for c >> c_ref) and ln A.
  For ordinary spectra the bin tokens are those of the slice 012 normalization. A spectrum without any valid bin gives NaN (0 / 0) on purpose.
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
LOGSIG_CENTRE, LOGSIG_SCALE = -10.4, 1.5   # mean and sd of ln sigma over the bins of 500 ariel test spectra (slice 012, 2026-12-13)
# Slice 012 normalization, measured on 4000 generator spectra (random layouts R in [0.5, 100], 0.5-7.8 um; width-weighted c): s median 0.024
# (1-99 % 1e-3 to 0.16; 1 % are single-bin spectra, s = floor); ln s mean -3.99, sd 1.33; (y / c - 1) / s has sd 1.0; sigma / (c s) median
# 0.37 (1-99 % 0.07 to 1.5); SNR_SIGMA_REF puts the median of w = (SNR_SIGMA_REF / (sigma / (c s)))^2 at 0.2 as before. ln n_bins mean 2.43, sd 1.53.
S_FLOOR = 1e-3
LOGS_CENTRE, LOGS_SCALE = -4.0, 1.33
SNR_SIGMA_REF = 0.165
LOGN_CENTRE, LOGN_SCALE = 2.43, 1.53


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
    # slice 012 (defaults = as before)
    c_weighted: bool = False   # c = mean depth weighted by bin width in log lambda
    amp_norm: bool = False     # tokens (y / c - 1) / s, log s into rho
    snr_sigma: bool = False    # sigma token log(sigma / (c s)) (needs amp_norm)
    resnet: bool = False       # residual pre-LN MLPs for phi and rho
    pooling: str = "slogsum"   # or "multi": slog(sum), mean, max, log n
    encoder: str = "deepsets"  # "deepsets", "settransformer", "gru", "lstm", "flat"
    d_model: int = 128         # settransformer: token width; gru / lstm: hidden size per direction
    n_heads: int = 4
    n_layers: int = 2
    n_seeds: int = 4           # settransformer: learned pooling queries
    n_flat: int = 52           # flat: number of bins (fixed binning)
    flat_sigma: bool = False   # flat: sigma values as a second input block
    flat_sigma_scale: str = "depth"  # flat_sigma: "own" (LOGSIG_*, the fix) or "depth" (LOGC_*, the 2026-12-13 bug; default for old runs)
    flat_norm: bool = False    # flat: depths as (y / c - 1) / s plus ln c, ln s (the Set Transformer's normalization)
    # slice 019: normalization constants, saved with the network
    rel_y_scale: float = REL_Y_SCALE
    rel_sigma_ref: float = REL_SIGMA_REF
    rel_w_cap: float = REL_W_CAP
    logc_centre: float = LOGC_CENTRE
    logc_scale: float = LOGC_SCALE
    logsig_centre: float = LOGSIG_CENTRE
    logsig_scale: float = LOGSIG_SCALE
    s_floor: float = S_FLOOR
    logs_centre: float = LOGS_CENTRE
    logs_scale: float = LOGS_SCALE
    snr_sigma_ref: float = SNR_SIGMA_REF
    logn_centre: float = LOGN_CENTRE
    logn_scale: float = LOGN_SCALE
    # slice 019: normalization for any sign of the mean depth c (module docstring)
    safe_padding: bool = False
    signed_norm: bool = False
    c_ref: float = 1e-5        # 10 ppm
    a_abs: float = 1e-7        # 0.1 ppm
    asinhc_centre: float = 0.0 # of asinh(c / (2 c_ref)) and ln A: measure them on training spectra
    asinhc_scale: float = 1.0
    loga_centre: float = 0.0
    loga_scale: float = 1.0

    @property
    def n_tril(self) -> int:
        return self.d_out * (self.d_out + 1) // 2

    @property
    def pooled_dim(self) -> int:
        if self.encoder == "deepsets":
            return self.code_dim * (3 if self.pooling == "multi" else 1) + (1 if self.pooling == "multi" else 0)
        if self.encoder == "settransformer":
            return self.n_seeds * self.d_model
        if self.encoder in ("gru", "lstm"):
            return 4 * self.d_model
        if self.encoder == "flat":
            return self.d_model
        raise ValueError(f"unknown encoder {self.encoder!r}")

    @property
    def rho_in(self) -> int:
        if self.encoder == "flat":  # bin values only: no log c / log s next to the code
            return self.pooled_dim
        return self.pooled_dim + (1 if self.y_mode == "relative" else 0) + (1 if self.amp_norm else 0)

    @property
    def n_token(self) -> int:
        return 4 + 2 * self.n_freq + (1 if self.oracle_fbar else 0) + (2 if self.precision_feats else 0)


def tokens(lo, hi, y, sigma, n_freq: int, oracle_fbar: bool = False, precision_feats: bool = False, *, relative: bool = False,
           lam_min: float = LAM_MIN, lam_max: float = LAM_MAX, rel=(REL_Y_SCALE, REL_SIGMA_REF, REL_W_CAP)):
    """Token features [..., n, 4 + 2 n_freq (+ 1 with oracle_fbar) (+ 2 with precision_feats)] (jnp). With relative=True, y and sigma
    are already divided by the spectrum's mean depth c (``DeepSetsGaussian.summary``);
    rel = (rel_y_scale, rel_sigma_ref, rel_w_cap) of the config."""
    lam = 0.5 * (lo + hi)
    width = hi - lo
    u = (jnp.log(lam) - np.log(lam_min)) / float(np.log(lam_max / lam_min))
    k = 2.0 ** jnp.arange(n_freq)
    ang = 2 * jnp.pi * u[..., None] * k
    y_c, y_s, s_ref = (1.0, rel[0], rel[1]) if relative else (Y_CENTRE, Y_SCALE, SIGMA_REF)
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
            w = w / (1.0 + w / rel[2])
        feats += [w[..., None], (w * (y - y_c) / y_s)[..., None]]
    return jnp.concatenate(feats, -1)


def safe_bins(lo, hi, y, sigma, mask):
    """Padded bins replaced by (1, 2, 0, 1): finite in every log and division. Their tokens are masked out later, but NaN or inf in the forward
    pass would still give NaN gradients (0 * inf)."""
    return jnp.where(mask, lo, 1.0), jnp.where(mask, hi, 2.0), jnp.where(mask, y, 0.0), jnp.where(mask, sigma, 1.0)


def _mlp(in_dim, width, depth, out_dim, key):
    return eqx.nn.MLP(in_dim, out_dim, width, depth, activation=jax.nn.gelu, key=key)


class ResMLP(eqx.Module):
    """Linear(in, width), ``depth`` pre-LayerNorm residual blocks x + W2 gelu(W1 LN(x)), LayerNorm, Linear(width, out) (slice 012)."""
    inp: eqx.nn.Linear
    norms: list
    l1: list
    l2: list
    out_norm: eqx.nn.LayerNorm
    out: eqx.nn.Linear

    def __init__(self, in_dim, width, depth, out_dim, key):
        ks = jax.random.split(key, 2 * depth + 2)
        self.inp = eqx.nn.Linear(in_dim, width, key=ks[0])
        self.norms = [eqx.nn.LayerNorm(width) for _ in range(depth)]
        self.l1 = [eqx.nn.Linear(width, width, key=ks[1 + 2 * i]) for i in range(depth)]
        self.l2 = [eqx.nn.Linear(width, width, key=ks[2 + 2 * i]) for i in range(depth)]
        self.out_norm = eqx.nn.LayerNorm(width)
        self.out = eqx.nn.Linear(width, out_dim, key=ks[-1])

    def __call__(self, x):
        h = self.inp(x)
        for n, a, b in zip(self.norms, self.l1, self.l2):
            h = h + b(jax.nn.gelu(a(n(h))))
        return self.out(self.out_norm(h))


def _net(cfg, in_dim, width, depth, out_dim, key):
    return ResMLP(in_dim, width, depth, out_dim, key) if cfg.resnet else _mlp(in_dim, width, depth, out_dim, key)


class _Block(eqx.Module):
    """Pre-LN transformer block: x + MHA(LN x), then x + FFN(LN x) (FFN width 2 d)."""
    ln1: eqx.nn.LayerNorm
    att: eqx.nn.MultiheadAttention
    ln2: eqx.nn.LayerNorm
    ff1: eqx.nn.Linear
    ff2: eqx.nn.Linear

    def __init__(self, d, heads, key):
        k1, k2, k3 = jax.random.split(key, 3)
        self.ln1, self.ln2 = eqx.nn.LayerNorm(d), eqx.nn.LayerNorm(d)
        self.att = eqx.nn.MultiheadAttention(heads, d, key=k1)
        self.ff1, self.ff2 = eqx.nn.Linear(d, 2 * d, key=k2), eqx.nn.Linear(2 * d, d, key=k3)

    def __call__(self, x, mask):
        h = jax.vmap(self.ln1)(x)
        x = x + self.att(h, h, h, mask=mask[None, :] & mask[:, None] | jnp.eye(x.shape[0], dtype=bool))
        h = jax.vmap(self.ln2)(x)
        return x + jax.vmap(lambda v: self.ff2(jax.nn.gelu(self.ff1(v))))(h)


class SetTransformerEncoder(eqx.Module):
    """Token embedding, n_layers self-attention blocks over the (masked) bins, pooling by attention with n_seeds learned queries (PMA).
    Output [n_seeds * d_model]. Permutation invariant; padded bins are masked out of every attention (a padded query attends to itself only)."""
    embed: eqx.nn.Linear
    blocks: list
    seeds: jax.Array
    ln: eqx.nn.LayerNorm
    pma: eqx.nn.MultiheadAttention

    def __init__(self, cfg, key):
        ks = jax.random.split(key, cfg.n_layers + 3)
        d = cfg.d_model
        self.embed = eqx.nn.Linear(cfg.n_token, d, key=ks[0])
        self.blocks = [_Block(d, cfg.n_heads, ks[1 + i]) for i in range(cfg.n_layers)]
        self.seeds = 0.02 * jax.random.normal(ks[-2], (cfg.n_seeds, d))
        self.ln = eqx.nn.LayerNorm(d)
        self.pma = eqx.nn.MultiheadAttention(cfg.n_heads, d, key=ks[-1])

    def __call__(self, t, mask):
        x = jax.vmap(self.embed)(t)
        for b in self.blocks:
            x = eqx.filter_checkpoint(lambda b_, x_, m_: b_(x_, m_))(b, x, mask)  # recompute in the backward pass (GPU memory)
        h = jax.vmap(self.ln)(x)
        pooled = self.pma(self.seeds, h, h, mask=jnp.broadcast_to(mask[None, :], (self.seeds.shape[0], mask.shape[0])))
        return pooled.reshape(-1)


class RecurrentEncoder(eqx.Module):
    """Bins sorted by wavelength (padding last), token embedding, bidirectional GRU / LSTM (hidden d_model per direction); padded steps leave
    the state unchanged. Output [last forward state, last backward state (= after the first bin), masked mean of the outputs of both
    directions] = 4 d_model. The model's output does not depend on the input order of the bins (they are sorted here)."""
    embed: eqx.nn.Linear
    fwd: eqx.Module
    bwd: eqx.Module
    kind: str = eqx.field(static=True)

    def __init__(self, cfg, key):
        k0, k1, k2 = jax.random.split(key, 3)
        d = cfg.d_model
        self.kind = cfg.encoder
        cell = eqx.nn.GRUCell if cfg.encoder == "gru" else eqx.nn.LSTMCell
        self.embed = eqx.nn.Linear(cfg.n_token, d, key=k0)
        self.fwd, self.bwd = cell(d, d, key=k1), cell(d, d, key=k2)

    def _run(self, cell, x, mask, reverse):
        d = self.embed.out_features
        h0 = jnp.zeros(d) if self.kind == "gru" else (jnp.zeros(d), jnp.zeros(d))

        def f(h, xm):
            xi, mi = xm
            hn = cell(xi, h)
            hn = jax.tree_util.tree_map(lambda a, b: jnp.where(mi, a, b), hn, h)
            out = hn if self.kind == "gru" else hn[0]
            return hn, jnp.where(mi, out, 0.0)

        h, outs = jax.lax.scan(jax.checkpoint(f), h0, (x, mask), reverse=reverse)  # remat per step (GPU memory)
        return (h if self.kind == "gru" else h[0]), outs

    def __call__(self, t, mask, lam):
        order = jnp.argsort(jnp.where(mask, lam, jnp.inf))
        t, mask = t[order], mask[order]
        x = jax.vmap(self.embed)(t)
        hf, of = self._run(self.fwd, x, mask, False)
        hb, ob = self._run(self.bwd, x, mask, True)
        n = jnp.maximum(jnp.sum(mask), 1)
        mean = jnp.concatenate([of.sum(0), ob.sum(0)]) / n
        return jnp.concatenate([hf, hb, mean])


class DeepSetsGaussian(eqx.Module):
    phi: eqx.Module | None
    rho: eqx.Module
    cfg: SetConfig = eqx.field(static=True)
    enc: eqx.Module | None = None   # slice 012: SetTransformerEncoder / RecurrentEncoder (None for Deep Sets: no leaves, old pytrees load)

    def __init__(self, cfg: SetConfig, *, key):
        k1, k2 = jax.random.split(key)
        self.cfg = cfg
        if cfg.snr_sigma and not cfg.amp_norm:
            raise ValueError("snr_sigma needs amp_norm")
        if (cfg.c_weighted or cfg.amp_norm) and cfg.y_mode != "relative":
            raise ValueError("c_weighted / amp_norm need y_mode = 'relative'")
        if cfg.signed_norm and (cfg.encoder == "flat" or not (cfg.c_weighted and cfg.amp_norm and cfg.snr_sigma)):
            raise ValueError("signed_norm needs c_weighted, amp_norm and snr_sigma, and is not defined for the flat encoder")
        if cfg.encoder == "deepsets":
            self.phi = _net(cfg, cfg.n_token, cfg.phi_width, cfg.phi_depth, cfg.code_dim, k1)
            self.enc = None
        elif cfg.encoder == "settransformer":
            self.phi, self.enc = None, SetTransformerEncoder(cfg, k1)
        elif cfg.encoder in ("gru", "lstm"):
            self.phi, self.enc = None, RecurrentEncoder(cfg, k1)
        elif cfg.encoder == "flat":
            if cfg.flat_norm and cfg.flat_sigma:
                raise ValueError("flat_norm and flat_sigma together are not implemented")
            if cfg.flat_sigma_scale not in ("own", "depth"):
                raise ValueError(f"unknown flat_sigma_scale {cfg.flat_sigma_scale!r}")
            n_in = cfg.n_flat * (2 if cfg.flat_sigma else 1) + (2 if cfg.flat_norm else 0)
            self.phi, self.enc = None, _net(cfg, n_in, cfg.rho_width, cfg.phi_depth, cfg.d_model, k1)
        else:
            raise ValueError(f"unknown encoder {cfg.encoder!r}")
        self.rho = _net(cfg, cfg.rho_in, cfg.rho_width, cfg.rho_depth, cfg.d_out + cfg.n_tril, k2)

    def spectrum_norm(self, lo, hi, y, mask):
        """(c, s) of the slice 012 normalization: c = mean depth (weighted by bin width in log lambda with c_weighted), s = weighted sd of
        y / c - 1 with floor S_FLOOR (amp_norm; else 1). With signed_norm: (c, A) of ``signed_moments``, what ``_tokens_v2`` expects as norm."""
        cfg = self.cfg
        if cfg.signed_norm:
            if cfg.safe_padding:                  # as in summary: padded bins may hold anything
                lo, hi, y, _ = safe_bins(lo, hi, y, y, mask)
            return self.signed_moments(lo, hi, y, mask)
        wgt = jnp.where(mask, jnp.log(hi / lo), 0.0) if cfg.c_weighted else mask.astype(y.dtype)
        wsum = jnp.maximum(jnp.sum(wgt), 1e-30)
        c = jnp.sum(wgt * jnp.where(mask, y, 0.0)) / wsum
        r = jnp.where(mask, y / c - 1.0, 0.0)
        s = jnp.sqrt(jnp.sum(wgt * r * r) / wsum + cfg.s_floor**2) if cfg.amp_norm else jnp.ones_like(c)
        return c, s

    def signed_moments(self, lo, hi, y, mask):
        """(c, A) of ``signed_norm``: width-weighted mean depth and amplitude."""
        wgt = jnp.where(mask, jnp.log(hi / lo), 0.0)
        wsum = jnp.sum(wgt)
        c = jnp.sum(wgt * jnp.where(mask, y, 0.0)) / wsum
        var = jnp.sum(wgt * jnp.where(mask, y - c, 0.0) ** 2) / wsum
        return c, jnp.sqrt(var + (self.cfg.s_floor * c) ** 2 + self.cfg.a_abs**2)

    def _tokens_v2(self, lo, hi, y, sigma, mask, norm=None):
        """Slice 012 normalization (relative mode with c_weighted / amp_norm / snr_sigma): (tokens, extra rho features).
        norm = (c, s) ((c, A) with signed_norm): use these instead of the values computed from y (slice 014, integrated gradients with the normalization held fixed);
        None (default) = as before."""
        cfg = self.cfg
        if cfg.signed_norm:
            c, A = self.signed_moments(lo, hi, y, mask) if norm is None else norm
            y_t = jnp.where(mask, y - c, 0.0) / A
            extra = [((jnp.arcsinh(c / (2.0 * cfg.c_ref)) - cfg.asinhc_centre) / cfg.asinhc_scale)[None],
                     ((jnp.log(A) - cfg.loga_centre) / cfg.loga_scale)[None]]
            sig, ref = sigma / A, cfg.snr_sigma_ref
        else:
            c, s = self.spectrum_norm(lo, hi, y, mask) if norm is None else norm
            r = jnp.where(mask, y / c - 1.0, 0.0)
            extra = [((jnp.log(c) - cfg.logc_centre) / cfg.logc_scale)[None]]
            if cfg.amp_norm:
                y_t = r / s
                extra.append(((jnp.log(s) - cfg.logs_centre) / cfg.logs_scale)[None])
            else:
                s, y_t = 1.0, r / cfg.rel_y_scale
            if cfg.snr_sigma:
                sig, ref = sigma / (c * s), cfg.snr_sigma_ref
            else:
                sig, ref = sigma / c, cfg.rel_sigma_ref
        lam = 0.5 * (lo + hi)
        width = hi - lo
        u = (jnp.log(lam) - np.log(cfg.lam_min)) / float(np.log(cfg.lam_max / cfg.lam_min))
        ang = 2 * jnp.pi * u[..., None] * 2.0 ** jnp.arange(cfg.n_freq)
        feats = [((u - 0.5) * 2.0)[..., None], ((jnp.log(width / lam) + 3.0) / 2.0)[..., None], y_t[..., None],
                 jnp.log(sig / ref)[..., None], jnp.sin(ang), jnp.cos(ang)]
        if cfg.precision_feats:
            w = (ref / sig) ** 2
            w = w / (1.0 + w / cfg.rel_w_cap)
            feats += [w[..., None], (w * y_t)[..., None]]
        return jnp.concatenate(feats, -1), extra

    def summary(self, lo, hi, y, sigma, mask, norm=None):
        """rho input for one spectrum. Shapes [n]. norm: see ``_tokens_v2`` (slice 012 normalization only)."""
        cfg = self.cfg
        if norm is not None and not (cfg.c_weighted or cfg.amp_norm):
            raise ValueError("norm needs the slice 012 normalization (c_weighted / amp_norm)")
        if cfg.safe_padding:
            lo, hi, y, sigma = safe_bins(lo, hi, y, sigma, mask)
        if cfg.encoder == "flat":
            n = cfg.n_flat
            if y.shape[0] < n:
                raise ValueError(f"flat encoder: {y.shape[0]} bins given, needs the fixed binning of {n}")
            if cfg.flat_norm:
                yb, wgt = y[:n], jnp.log(hi[:n] / lo[:n])
                wsum = jnp.sum(wgt)
                c = jnp.sum(wgt * yb) / wsum
                r = yb / c - 1.0
                s = jnp.sqrt(jnp.sum(wgt * r * r) / wsum + cfg.s_floor**2)
                x = jnp.concatenate([r / s, ((jnp.log(c) - cfg.logc_centre) / cfg.logc_scale)[None],
                                     ((jnp.log(s) - cfg.logs_centre) / cfg.logs_scale)[None]])
                return self.enc(x)
            x = (jnp.log(jnp.maximum(y[:n], 1e-12)) - cfg.logc_centre) / cfg.logc_scale
            if cfg.flat_sigma:
                sc, ss = (cfg.logsig_centre, cfg.logsig_scale) if cfg.flat_sigma_scale == "own" else (cfg.logc_centre, cfg.logc_scale)
                x = jnp.concatenate([x, (jnp.log(jnp.maximum(sigma[:n], 1e-12)) - sc) / ss])
            return self.enc(x)
        relative = cfg.y_mode == "relative"
        if cfg.c_weighted or cfg.amp_norm:
            t, extra = self._tokens_v2(lo, hi, y, sigma, mask, norm)
        else:
            if relative:
                c = jnp.sum(jnp.where(mask, y, 0.0)) / jnp.maximum(jnp.sum(mask), 1)
                y, sigma = y / c, sigma / c
                extra = [((jnp.log(c) - cfg.logc_centre) / cfg.logc_scale)[None]]
            elif cfg.y_mode != "toy":
                raise ValueError(f"unknown y_mode {cfg.y_mode!r}")
            else:
                extra = []
            t = tokens(lo, hi, y, sigma, cfg.n_freq, cfg.oracle_fbar, cfg.precision_feats, relative=relative,
                       lam_min=cfg.lam_min, lam_max=cfg.lam_max, rel=(cfg.rel_y_scale, cfg.rel_sigma_ref, cfg.rel_w_cap))
        if cfg.encoder == "settransformer":
            h = self.enc(t, mask)
        elif cfg.encoder in ("gru", "lstm"):
            h = self.enc(t, mask, 0.5 * (lo + hi))
        else:
            codes = jax.vmap(self.phi)(t)
            s = jnp.sum(jnp.where(mask[:, None], codes, 0.0), axis=0)
            h = jnp.sign(s) * jnp.log1p(jnp.abs(s))
            if cfg.pooling == "multi":
                n = jnp.maximum(jnp.sum(mask), 1)
                mx = jnp.max(jnp.where(mask[:, None], codes, -jnp.inf), axis=0)
                mx = jnp.where(jnp.isfinite(mx), mx, 0.0)
                h = jnp.concatenate([h, s / n, mx, ((jnp.log(n) - cfg.logn_centre) / cfg.logn_scale)[None]])
            elif cfg.pooling != "slogsum":
                raise ValueError(f"unknown pooling {cfg.pooling!r}")
        return jnp.concatenate([h] + extra) if extra else h

    def __call__(self, lo, hi, y, sigma, mask, norm=None):
        """(mu [d], L [d, d]) for one spectrum. norm: see ``_tokens_v2`` (default None = as before)."""
        out = self.rho(self.summary(lo, hi, y, sigma, mask, norm))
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
