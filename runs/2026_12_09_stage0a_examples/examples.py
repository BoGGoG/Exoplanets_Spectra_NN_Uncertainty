"""
Slice 010: network posteriors for the first N spectra of the Stage 0a test sets A, B fine and B coarse (inference only, saved weights).

eval0a stores only 8 example spectra per set; this regenerates the test sets exactly as eval0a does (same seeds and call order) and
predicts the first N with each run's selected weights (``ensemble.eqx``). The first 8 are checked against the stored ``ex_*`` arrays.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_09_stage0a_examples/examples.py --n 50 <run out dir> [...]

Writes runs/2026_12_09_stage0a_examples/out/<run dir with / -> __>.npz with keys like eval0a's ``ex_<set>__<field>``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from source_jax.binning import layouts as L
from source_jax.binning.eval0a import R_RANGE_A, SEEDS
from source_jax.binning.gauss import mixture_moments
from source_jax.binning.toy import Toy, exact_posterior, simulate_np
from source_jax.binning.train0a import load, predict

OUT = Path(__file__).parent / "out"


def test_sets(toy, n_a=2000, n_other=1000):
    """The simulated spectra of A, B fine, B coarse as in eval0a.main (padded arrays + simulation)."""
    sets = {}
    rng = np.random.default_rng(SEEDS["A"])
    lays = [L.random_layout(rng, r_range=R_RANGE_A) for _ in range(n_a)]
    sets["A"] = _sim(toy, lays, rng)
    rng = np.random.default_rng(SEEDS["B"])
    sets["B_fine"] = _sim(toy, [L.from_edges(L.FIG1_FINE)] * n_other, rng)
    sets["B_coarse"] = _sim(toy, [L.from_edges(L.FIG1_COARSE)] * n_other, rng)
    return sets


def _sim(toy, lays, rng):
    LO, HI, M = L.pad(lays)
    sim = simulate_np(toy, LO, HI, M, rng)
    em, ec = exact_posterior(sim["fbar"], sim["y"], sim["sigma"], M)
    return dict(LO=LO, HI=HI, M=M, sim=sim, exact_mean=em, exact_cov=ec)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--n", type=int, default=50)
    a = p.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    toy = Toy.make()
    sets = test_sets(toy)
    for run in a.runs:
        d = Path(run)
        models, _, _ = load(d)
        stored = np.load(d / "eval/arrays.npz")
        res = {}
        for name, s in sets.items():
            sl = slice(0, a.n)
            means, covs = predict(models, s["LO"][sl], s["HI"][sl], s["sim"]["y"][sl], s["sim"]["sigma"][sl], s["M"][sl])
            mm, mc = mixture_moments(means, covs)
            # the first 8 must reproduce eval0a's stored examples (same spectra, same weights)
            assert np.allclose(s["sim"]["theta"][:8], stored[f"ex_{name}__theta"]), (run, name, "theta")
            dev = np.max(np.abs(mm[:8] - stored[f"ex_{name}__mix_mean"]) / np.sqrt(np.einsum("bii->bi", s["exact_cov"][:8])))
            assert dev < 1e-3, (run, name, "mean differs from stored by", dev)
            res.update({f"ex_{name}__means": means, f"ex_{name}__covs": covs, f"ex_{name}__mix_mean": mm, f"ex_{name}__mix_cov": mc,
                        f"ex_{name}__exact_mean": s["exact_mean"][sl], f"ex_{name}__exact_cov": s["exact_cov"][sl],
                        f"ex_{name}__LO": s["LO"][sl], f"ex_{name}__HI": s["HI"][sl], f"ex_{name}__M": s["M"][sl]})
            for k in ("y", "sigma", "theta", "fbar", "exposure"):
                res[f"ex_{name}__{k}"] = s["sim"][k][sl]
        key = "__".join(d.parts[-2:])
        np.savez_compressed(OUT / f"{key}.npz", **res)
        print(f"{run}: {a.n} spectra per set, first 8 match the stored examples")


if __name__ == "__main__":
    main()
