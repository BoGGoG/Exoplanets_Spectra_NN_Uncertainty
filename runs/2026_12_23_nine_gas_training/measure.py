"""Slice 019, step 1: (f) normalization constants on TRAINING planets with the final noise recipe, and the 1M-draw part of test P2 on VALIDATION planets.
    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY <this file> constants|draws       CPU, < 1 min each, no training."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from source_jax.binning.model import DeepSetsGaussian, SetConfig
from source_jax.platon_sim import batches as B
from source_jax.platon_sim import train as T

DB = Path(__file__).resolve().parents[1] / "2026_12_21_nine_gas_database/out"
CLASSES = ((64, 512), (128, 256), (256, 256), (512, 64), (2048, 16))


def main(what):
    db = B.Database.load(DB / ("train" if what == "constants" else "val"), 10_000)
    lay = B.Layouts.draw(db.edges, 100_000, (77_019 if what == "constants" else 77_020,))
    steps = B.Steps(db, lay, B.NoiseConfig(), B.class_tops(CLASSES, lay.n.max()), 5000, seed=1)
    model = DeepSetsGaussian(T.set_config(SetConfig(precision_feats=True), 10, (db.edges[0], db.edges[-1])), key=jax.random.PRNGKey(0))

    @jax.jit
    def f(lo, hi, y, sigma, mask):
        def one(*a):
            t, extra = model._tokens_v2(*a)
            c, A = model.signed_moments(*a[:3], a[4])
            return c, A, jnp.concatenate(extra), jnp.isfinite(t).all(), a[3] / A, t[:, 2]
        return jax.vmap(one)(lo, hi, y, sigma, mask)

    n = 20 if what == "constants" else 200
    c, extra, finite, e, v = [], [], [], [], []
    for s in range(n):
        for b in steps.step(s):
            r = [np.asarray(a)[b["real"]] for a in f(*(b[k] for k in ("lo", "hi", "y", "sigma", "mask")))]
            c.append(r[0]); extra.append(r[2]); finite.append(r[3] & np.isfinite(r[2]).all(1))
            if what == "constants":
                m = b["mask"][b["real"]]
                e.append(r[4][m]); v.append(r[5][m])
    c, x, finite = map(np.concatenate, (c, extra, finite))
    if what == "draws":
        print(f"P2: {len(c)} spectra of the recipe, validation planets: {(~finite).sum()} with a non-finite input, {(c <= 0).sum()} with mean depth <= 0 (expected 128 +- 13 per million)")
        return
    e, v = np.concatenate(e), np.concatenate(v)
    print(f"{len(c)} spectra, 10,000 training planets")                                      # x was made with centre 0, scale 1
    print(f"asinhc_centre = {x[:, 0].mean():.3f}   asinhc_scale = {x[:, 0].std():.3f}   (range {x[:, 0].min():.1f} to {x[:, 0].max():.1f})")
    print(f"loga_centre = {x[:, 1].mean():.3f}   loga_scale = {x[:, 1].std():.3f}   (range {x[:, 1].min():.1f} to {x[:, 1].max():.1f})")
    print(f"snr_sigma_ref = {np.sqrt(0.2) * np.median(e):.4f}   (median of w at 0.2, as before; median sigma / A {np.median(e):.3f})")
    print(f"depth token: mean {v.mean():.3f}, sd {v.std():.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
