"""
Layout pool with on-device simulation (slice 009, option (a) "cheaper spectra"; ``TrainConfig.pool_size`` > 0, off by default).

The fresh-layout pipeline of ``train0a`` draws every layout on the host (``random_layout``, ~30 us each, Python) and simulates in numpy:
3.5 + 0.9 ms per batch of 128, more than the training step on the GPU (2.7 ms). Here the layouts are drawn **once** (``pool_size`` of them,
from the same ``random_layout`` distribution), grouped by padded length (multiples of 32, as ``pad``) and kept on the device together with
their exact bin averages fbar. Every batch then takes ``batch_size`` random rows of one group (group chosen with probability proportional to
its size, so the batch layouts follow the pool's distribution) and draws **fresh** theta, exposure and noise on the device (jax.random), with
the formulas of ``toy.simulate_np``. Only the layouts are reused (each about n_spectra / pool_size times); theta and noise never repeat.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .layouts import pad, random_layout
from .toy import EXPOSURE_RANGE, PRIOR_MEAN, PRIOR_SD, SIGMA_REF, WIDTH_REF, Toy


class LayoutPool:
    """Groups g = 0..G-1 with device arrays lo, hi, fbar [N_g, n_pad_g] (float32) and the number of bins n [N_g] (int32)."""

    def __init__(self, groups: list[dict], n_layouts: int):
        self.groups = groups
        self.n_layouts = n_layouts
        sizes = np.array([g["lo"].shape[0] for g in groups], dtype=np.float64)
        self.p = sizes / sizes.sum()

    @classmethod
    def build(cls, toy: Toy, rng: np.random.Generator, n: int, r_range, multiple: int = 32, chunk: int = 20000):
        lays = [random_layout(rng, r_range=r_range) for _ in range(n)]
        lens = np.array([lo.size for lo, _ in lays])
        n_pad = (np.ceil(lens / multiple) * multiple).astype(int)
        groups = []
        for npad in np.unique(n_pad):
            idx = np.flatnonzero(n_pad == npad)
            parts = {"lo": [], "hi": [], "fbar": []}
            for c in range(0, idx.size, chunk):  # bounded host memory for the float64 bin averages
                LO, HI, M = pad([lays[i] for i in idx[c:c + chunk]], n_pad=int(npad))
                fb = np.where(M, toy.fbar(LO, HI), 0.0)
                for k, v in (("lo", LO), ("hi", HI), ("fbar", fb)):
                    parts[k].append(v.astype(np.float32))
            groups.append({k: jnp.asarray(np.concatenate(v)) for k, v in parts.items()} | {"n": jnp.asarray(lens[idx].astype(np.int32))})
        return cls(groups, n)

    def choose(self, rng: np.random.Generator) -> int:
        return int(rng.choice(len(self.groups), p=self.p))

    def batch(self, g: int, key, batch_size: int):
        """Device batch (LO, HI, Y, S, M, Z) of group g, as ``train0a.batch_arrays`` returns (float32, M bool)."""
        gr = self.groups[g]
        return _sample(key, gr["lo"], gr["hi"], gr["fbar"], gr["n"], batch_size=batch_size)


def simulate_jax(key, lo, hi, fbar, mask):
    """Fresh theta, exposure and noise for padded layouts [B, n] (formulas of ``toy.simulate_np``). Returns (y, sigma, theta)."""
    k_th, k_ex, k_eps = jax.random.split(key, 3)
    b = lo.shape[0]
    m0, s0 = jnp.asarray(PRIOR_MEAN, lo.dtype), jnp.asarray(PRIOR_SD, lo.dtype)
    theta = m0 + s0 * jax.random.normal(k_th, (b, 2), lo.dtype)
    lg = np.log(EXPOSURE_RANGE)
    exposure = jnp.exp(jax.random.uniform(k_ex, (b,), lo.dtype, lg[0], lg[1]))
    width = jnp.where(mask, hi - lo, 1.0)
    sigma = jnp.where(mask, SIGMA_REF * jnp.sqrt(WIDTH_REF / width) * exposure[:, None], 1.0)
    y = theta[:, :1] + theta[:, 1:] * fbar + sigma * jax.random.normal(k_eps, lo.shape, lo.dtype)
    return jnp.where(mask, y, 0.0), sigma, theta


@partial(jax.jit, static_argnames="batch_size")
def _sample(key, lo, hi, fbar, n, batch_size: int):
    k_idx, k_sim = jax.random.split(key)
    idx = jax.random.randint(k_idx, (batch_size,), 0, lo.shape[0])
    lo, hi, fbar, n = lo[idx], hi[idx], fbar[idx], n[idx]
    mask = jnp.arange(lo.shape[1])[None, :] < n[:, None]
    y, sigma, theta = simulate_jax(k_sim, lo, hi, fbar, mask)
    z = (theta - jnp.asarray(PRIOR_MEAN, lo.dtype)) / jnp.asarray(PRIOR_SD, lo.dtype)
    return lo, hi, y, sigma, mask, z
