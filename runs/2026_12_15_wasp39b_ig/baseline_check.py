"""
Slice 014: is the IG baseline (the spectrum flat at its mean depth, same layout and sigma) inside the training range? Member disagreement D at
the spectrum and D0 at the baseline, on the first 300 spectra of the 012 test sets ariel and A (same seeds as `evaluate.py`), as a reference
for WASP-39b (`wasp39b_ig.py`). Flag: D > D_flag (95 % of set A, slice 012 evaluation).

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_15_wasp39b_ig/baseline_check.py
Output: runs/2026_12_15_wasp39b_ig/out/baseline_check.npz, printed summary.
"""

import json
from pathlib import Path

import jax
import numpy as np

from source_jax.atmo import generator as G
from source_jax.atmo.attribution import attribute
from source_jax.atmo.evaluate import SEEDS
from source_jax.atmo.train import LAM_RANGE, load, simulate_layouts
from source_jax.binning.layouts import random_layout

MODEL = Path("../Exoplanets_Marco/runs/2026_12_12_model_improvements/out_dec200_st_s0")
OUT = Path("runs/2026_12_15_wasp39b_ig/out")
N = 300


def main():
    models, _, _ = load(MODEL)
    d_flag = json.loads((MODEL / "eval/summary.json").read_text())["D_flag"]
    gen = G.make()
    res = dict(d_flag=d_flag)
    for name in ("ariel", "A"):
        if name == "ariel":
            lays = [G.ariel_layout()] * N
        else:
            rng = np.random.default_rng(SEEDS["A"])
            lays = [random_layout(rng, r_range=(0.5, 100.0), lam_range=LAM_RANGE) for _ in range(N)]
        d = simulate_layouts(gen, lays, jax.random.PRNGKey(SEEDS[name]))
        r = attribute(models, d["LO"], d["HI"], d["y"], d["sigma"], d["M"], n_steps=1)  # only D, D0 are used
        res |= {f"{name}__D": r["D"], f"{name}__D0": r["D0"], f"{name}__n_bins": d["M"].sum(1)}
        print(f"{name}: D median {np.median(r['D']):.3f}, flagged {(r['D'] > d_flag).mean():.1%}; "
              f"D0 median {np.median(r['D0']):.3f}, flagged {(r['D0'] > d_flag).mean():.1%}")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "baseline_check.npz", **res)


if __name__ == "__main__":
    main()
