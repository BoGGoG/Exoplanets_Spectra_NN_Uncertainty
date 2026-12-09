"""Slice 011, step 1: time the ballpark generator on the GPU (batches of 512 random layouts, R in [1, 100], Ariel range).

Run: PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python runs/2026_12_09_atmo_generator/timing.py [--cpu]
Writes timing.json next to this script. Compares with one training step of the Stage 0a model L (~16 ms: 1M steps in 4.5 h, slice 009).
"""

import json
import os
import sys
import time
from pathlib import Path

if "--cpu" in sys.argv:
    os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from source_jax.atmo import generator as G  # noqa: E402
from source_jax.binning.layouts import pad, random_layout  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")
OUT = Path(__file__).with_name("timing_cpu.json" if "--cpu" in sys.argv else "timing.json")


def main():
    rng = np.random.default_rng(0)
    g = G.make()
    res = {"device": str(jax.devices()[0]), "n_fine": int(g.lam.shape[0]), "batch": 512, "cases": []}
    lays = [random_layout(rng, r_range=(1.0, 100.0), lam_range=(G.LAM_MIN, G.LAM_MAX)) for _ in range(512 * 4)]
    lays.sort(key=lambda t: t[0].size)
    for name, sel in [("short (fewest bins)", lays[:512]), ("typical (median)", lays[768:1280]), ("long (most bins)", lays[-512:])]:
        LO, HI, M = (jnp.asarray(a) for a in pad(sel))
        LO, HI = LO.astype(jnp.float32), HI.astype(jnp.float32)
        key = jax.random.PRNGKey(0)
        out = G.simulate(key, g, LO, HI, M)
        jax.block_until_ready(out["y"])  # compile
        n_rep = 50
        t0 = time.perf_counter()
        for i in range(n_rep):
            out = G.simulate(jax.random.fold_in(key, i), g, LO, HI, M)
        jax.block_until_ready(out["y"])
        ms = 1e3 * (time.perf_counter() - t0) / n_rep
        res["cases"].append({"layouts": name, "n_pad": int(LO.shape[1]), "ms_per_batch": round(ms, 3)})
        print(f"{name:22s} n_pad={LO.shape[1]:4d}: {ms:7.3f} ms per batch of 512", flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
