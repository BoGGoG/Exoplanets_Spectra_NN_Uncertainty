"""
Integrated gradients (IG; Sundararajan et al. 2017) of the Set Transformer ensemble w.r.t. the input depths y per bin (slice 014, step 4).

    IG_i = (y_i - b_i) * int_0^1 d f / d y_i (b + a (y - b)) da      (trapezoid rule on n_steps + 1 points)
    completeness: sum_i IG_i = f(y) - f(b)  (exact up to the quadrature error; checked per spectrum)

Outputs f (12, standardized units z = (theta - m0) / s0): the ensemble mean (6; moment-matched mixture of the members) and the log sd of the
mixture (6). The error bars sigma are held fixed (an IG w.r.t. sigma would be a second pass).

Baseline b: the spectrum flat at its mean depth c (weighted by bin width in log lambda, as the model's c), same layout and sigma.
The model normalizes every spectrum, y_t = (y / c - 1) / s with c the mean depth and s the amplitude (both from y; log c, log s also go into rho).
Along the straight path from b to y, c stays the same, but s = a s(y) (floored at 1e-3): the normalized shape y_t is the same at every a > ~0.05
and only the amplitude changes. Two modes:
  "frozen" (default): c and s held at the values of the spectrum y. The path then moves the shape y_t from 0 to its value at fixed amplitude:
           IG_i = the contribution of bin i to f(y) - f(flat spectrum with the same c, s, sigma). The amplitude itself gets no attribution.
  "free":  c and s recomputed along the path (the model as trained, the plan's draft). Each IG_i includes the bin's share of the amplitude effect;
           the integrand is peaked near a ~ s_floor / s(y) (the floor), so it needs more steps (checked by completeness).
Padded bins (mask False) get IG 0.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY -m source_jax.atmo.attribution --out runs/<run>/out_<name> --set ariel|A [--n 1000] [--mode frozen] --dest DIR
"""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

N_OUT_NAMES = ("mean", "log_sd")


def trapezoid_weights(n_steps: int) -> jnp.ndarray:
    w = jnp.full(n_steps + 1, 1.0 / n_steps)
    return w.at[0].multiply(0.5).at[-1].multiply(0.5)


def integrated_gradients(f, x, x0, n_steps: int = 64):
    """IG of f: R^n -> R^k at x with baseline x0 (straight path, trapezoid rule). Returns (ig [k, n], f(x), f(x0))."""
    alphas = jnp.linspace(0.0, 1.0, n_steps + 1)
    jac = jax.lax.map(lambda a: jax.jacrev(f)(x0 + a * (x - x0)), alphas)  # [n_steps + 1, k, n]
    avg = jnp.tensordot(trapezoid_weights(n_steps), jac, axes=1)
    return avg * (x - x0)[None, :], f(x), f(x0)


def mixture_outputs(mu, L):
    """[mean (d), log sd (d)] of the moment-matched equal-weight mixture of the members (mu [M, d], L [M, d, d])."""
    cov = L @ jnp.swapaxes(L, -1, -2)
    m = mu.mean(0)
    dev = mu - m
    c = cov.mean(0) + dev.T @ dev / mu.shape[0]
    return jnp.concatenate([m, 0.5 * jnp.log(jnp.diag(c))])


def ensemble_fn(models, lo, hi, sigma, mask, norm=None):
    """f(y) = mixture outputs of the ensemble for one spectrum (layout, sigma and optionally the normalization (c, s) fixed)."""
    def f(y):
        mu, L = eqx.filter_vmap(lambda m: m(lo, hi, y, sigma, mask, norm=norm))(models)
        return mixture_outputs(mu, L)
    return f


def _first_member(models):
    return jax.tree_util.tree_map(lambda a: a[0] if eqx.is_array(a) else a, models)


def flat_baseline(models, lo, hi, y, mask):
    """(baseline y, (c, s) of y): the spectrum flat at its mean depth c (the model's own c), padded bins unchanged."""
    c, s = _first_member(models).spectrum_norm(lo, hi, y, mask)
    return jnp.where(mask, c, y), (c, s)


def attribute_one(models, lo, hi, y, sigma, mask, n_steps: int = 64, mode: str = "frozen"):
    """IG for one spectrum: dict ig [12, n], f [12], f0 [12] (f(y), f(baseline)), c, s."""
    if mode not in ("frozen", "free"):
        raise ValueError(f"unknown mode {mode!r}")
    y0, (c, s) = flat_baseline(models, lo, hi, y, mask)
    f = ensemble_fn(models, lo, hi, sigma, mask, norm=(c, s) if mode == "frozen" else None)
    ig, fx, f0 = integrated_gradients(f, y, y0, n_steps)
    return dict(ig=jnp.where(mask[None, :], ig, 0.0), f=fx, f0=f0, c=c, s=s)


def attribute(models, LO, HI, Y, S, M, n_steps: int = 64, mode: str = "frozen", chunk: int = 16, log=None):
    """IG for a batch of spectra (host numpy in, host numpy out, float64): ig [B, 12, n], f [B, 12], f0 [B, 12], c [B], s [B], and the
    completeness error err [B, 12] = sum_i ig - (f - f0).
    Bins must come first, padding last (``layouts.pad``). Spectra are processed in order of their bin count, each chunk trimmed to its own
    largest bin count (rounded up to a multiple of 32, to limit recompilations): with random layouts the global padding costs ~6x."""
    run = eqx.filter_jit(jax.vmap(lambda lo, hi, y, s, m: attribute_one(models, lo, hi, y, s, m, n_steps, mode)))
    B, n_pad = LO.shape
    n_bins = M.sum(1)
    order = np.argsort(n_bins, kind="stable")
    out = None
    for i in range(0, B, chunk):
        idx = order[i:i + chunk]
        w = min(n_pad, int(np.ceil(max(n_bins[idx].max(), 1) / 32) * 32))
        r = run(*(jnp.asarray(a[idx, :w], jnp.float32) for a in (LO, HI, Y, S)), jnp.asarray(M[idx, :w]))
        r = {k: np.asarray(v, np.float64) for k, v in r.items()}
        if out is None:
            out = {k: np.zeros((B,) + v.shape[1:-1] + (n_pad,) if k == "ig" else (B,) + v.shape[1:]) for k, v in r.items()}
        for k, v in r.items():
            if k == "ig":
                out[k][idx, :, :w] = v
            else:
                out[k][idx] = v
        if log is not None:
            log(f"  {min(i + chunk, B)} / {B}")
    out["err"] = out["ig"].sum(-1) - (out["f"] - out["f0"])
    return out


def run_set(out: Path, which: str, name: str, n: int, n_steps: int, mode: str, dest: Path, log=print):
    """IG on the first n spectra of test set ``name`` (ariel or A of ``evaluate.py``: same seeds and chunking, so the same spectra as the
    first n of the evaluation); writes dest / ig_<name>_<mode>.npz."""
    import json

    from ..binning.layouts import random_layout
    from . import generator as G
    from .evaluate import SEEDS
    from .train import LAM_RANGE, load, simulate_layouts

    models, scfg, _ = load(out, which)
    meta = json.loads((out / "meta.json").read_text())
    gen = G.make()
    if name == "ariel":
        lays = [G.ariel_layout()] * n
    elif name == "A":
        rng = np.random.default_rng(SEEDS["A"])
        lays = [random_layout(rng, r_range=(0.5, 100.0), lam_range=LAM_RANGE) for _ in range(n)]
    else:
        raise ValueError(f"set {name!r}: ariel or A")
    d = simulate_layouts(gen, lays, jax.random.PRNGKey(SEEDS[name]))
    r = attribute(models, d["LO"], d["HI"], d["y"], d["sigma"], d["M"], n_steps=n_steps, mode=mode, log=log)
    rel = np.abs(r["err"]) / np.maximum(np.abs(r["f"] - r["f0"]), 0.1)
    log(f"{name} {mode}: completeness |err| max {np.abs(r['err']).max():.2e}, |err| / max(|f - f0|, 0.1): 99 % {np.quantile(rel, 0.99):.2e}, "
        f"max {rel.max():.2e}")
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / f"ig_{name}_{mode}.npz", **r, theta=d["theta"], LO=d["LO"], HI=d["HI"], M=d["M"], y=d["y"],
                        sigma=d["sigma"], prior_mean=np.array(meta["prior_mean"]), prior_sd=np.array(meta["prior_sd"]), n_steps=n_steps,
                        model=str(out / which))


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--out", required=True, help="run directory of the ensemble")
    p.add_argument("--which", default="ensemble.eqx")
    p.add_argument("--set", default="ariel", choices=("ariel", "A"))
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--n-steps", type=int, default=64)
    p.add_argument("--mode", default="frozen", choices=("frozen", "free"))
    p.add_argument("--dest", required=True)
    a = p.parse_args(argv)
    run_set(Path(a.out), a.which, a.set, a.n, a.n_steps, a.mode, Path(a.dest))


if __name__ == "__main__":
    main()
