"""Slice 019 / 020: network against retrieval where the retrieval measures the parameter (sd < 0.3 prior sd) and the planet is visible, by S/N. Development data only.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY <this file> out/<run> [...]        reads dev.npz (evaluate_dev.py); seconds

width = network sd / retrieval sd, center = |network mean - retrieval mean| / retrieval sd; medians, +- from redrawing the planets (each with its three sets)."""
import sys

import numpy as np

from source_jax.platon_sim import density

SETS = ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs")
CLASSES = ((10, 1000), (10, 30), (30, 100), (100, 300), (300, 1000), (1000, np.inf))


def cases(d):
    """One row per case: planet, S/N, width, center."""
    out = []
    for s in SETS:
        m, sd = density.moments(d[s + "_mu"], d[s + "_L"])
        rs = d[s + "_r_sd"]
        i, k = np.nonzero((rs < 0.3) & d[s + "_visible"][:, None])
        out.append(np.c_[i, d[s + "_sn"][i], (sd / rs)[i, k], (np.abs(m - d[s + "_r_mean"]) / rs)[i, k]])
    return np.concatenate(out)


if __name__ == "__main__":
    for run in sys.argv[1:]:
        c, rng = cases(np.load(run + "/dev.npz")), np.random.default_rng(0)
        print(run.split("/")[-1])
        for lo, hi in CLASSES:
            q = c[(c[:, 1] >= lo) & (c[:, 1] < hi)]
            planets = np.unique(q[:, 0])
            groups = [q[q[:, 0] == p, 2:] for p in planets]
            boot = np.std([np.median(np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))]), 0) for _ in range(300)], 0)
            med = np.median(q[:, 2:], 0)
            print(f"  S/N {lo:>4}-{hi:<6} {len(q):4d} cases, {len(planets):2d} planets: width {med[0]:.2f} +- {boot[0]:.2f}, center {med[1]:.2f} +- {boot[1]:.2f}")
