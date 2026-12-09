"""
Slice 010: every member's posterior on every Stage 0a test set (inference only, saved weights).

eval0a stores per-spectrum metrics of the ensemble only (and no chi^2 / member widths for the sets C2 and S). This regenerates all
test sets exactly as eval0a does (same seeds and call order, eval0a.run_set) and stores, per spectrum, the 5 member means and
covariances, the exact posterior, theta, number of bins and exposure. Used for the member-spread and calibration sections of
notebooks/slice_010_stage0a_eval.py. The ensemble KL is recomputed and checked against the stored eval arrays.

    PYTHONPATH=. $JPY runs/2026_12_09_stage0a_best/members.py <run out dir> [...]

Writes runs/2026_12_09_stage0a_best/out/<run dir with / -> __>.npz with keys <set>__<field>; set S has a leading bin-number axis.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from source_jax.binning import layouts as L
from source_jax.binning.eval0a import R_RANGE_A, S_N_BINS, SEEDS, run_set
from source_jax.binning.gauss import compare
from source_jax.binning.toy import EXPOSURE_RANGE, PRIOR_MEAN, PRIOR_SD, Toy
from source_jax.binning.train0a import load

OUT = Path(__file__).parent / "out"


def _keep(r):
    return dict(means=r["means"].astype(np.float64), covs=r["covs"].astype(np.float64), exact_mean=r["exact_mean"],
                exact_cov=r["exact_cov"], theta=r["sim"]["theta"], n_bins=r["M"].sum(1), exposure=r["sim"]["exposure"])


def all_sets(models, toy, n_a=2000, n_other=1000, n_c2=1000, n_s=400):
    """Same order of random draws as eval0a.new_sets and eval0a.main."""
    out = {}
    rng = np.random.default_rng(SEEDS["C2"])
    out["C2_beyond"] = _keep(run_set(models, toy, [L.random_layout(rng, r_range=(300.0, 1000.0)) for _ in range(n_c2)], rng))
    rng = np.random.default_rng(SEEDS["S"])
    theta = PRIOR_MEAN + PRIOR_SD * rng.standard_normal((n_s, 2))
    exposure = np.exp(rng.uniform(*np.log(EXPOSURE_RANGE), size=n_s))
    per_n = []
    for n in S_N_BINS:
        edges = L.log_edges(0.5, 9.5, (n - 0.5) / np.log(9.5 / 0.5))
        per_n.append(_keep(run_set(models, toy, [L.from_edges(edges)] * n_s, rng, theta=theta, exposure=exposure)))
    out["S"] = {k: np.stack([p[k] for p in per_n]) for k in per_n[0]}
    rng = np.random.default_rng(SEEDS["A"])
    out["A"] = _keep(run_set(models, toy, [L.random_layout(rng, r_range=R_RANGE_A) for _ in range(n_a)], rng))
    rng = np.random.default_rng(SEEDS["B"])
    out["B_fine"] = _keep(run_set(models, toy, [L.from_edges(L.FIG1_FINE)] * n_other, rng))
    out["B_coarse"] = _keep(run_set(models, toy, [L.from_edges(L.FIG1_COARSE)] * n_other, rng))
    rng = np.random.default_rng(SEEDS["C"])
    out["C_finer"] = _keep(run_set(models, toy, [L.random_layout(rng, r_range=(150.0, 300.0)) for _ in range(n_other)], rng))
    rng = np.random.default_rng(SEEDS["D"])
    out["D_one_bin"] = _keep(run_set(models, toy, [L.from_edges([0.5, 9.5])] * n_other, rng))
    return out


def _ens_kl(s):
    from source_jax.binning.gauss import mixture_moments
    mm, mc = mixture_moments(s["means"], s["covs"])
    return compare(s["theta"], s["exact_mean"], s["exact_cov"], mm, mc)["kl"]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    a = p.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    toy = Toy.make()
    for run in a.runs:
        t0 = time.time()
        d = Path(run)
        models, _, _ = load(d)
        sets = all_sets(models, toy)
        stored, stored_new = np.load(d / "eval/arrays.npz"), np.load(d / "eval/new_sets.npz")
        # the regenerated sets must be the evaluated ones: same theta, and the ensemble KL as stored
        for name in ("A", "B_fine", "B_coarse", "C_finer", "D_one_bin"):
            assert np.allclose(sets[name]["theta"], stored[f"{name}__theta"]), (run, name)
            k, ks = _ens_kl(sets[name]), stored[f"{name}__kl"]
            print(f"  {name:10s} max |KL - stored| {np.max(np.abs(k - ks)):.2e}  (median KL {np.median(k):.4f})")
        k, ks = _ens_kl(sets["C2_beyond"]), stored_new["C2_beyond__kl"]
        print(f"  C2_beyond  max |KL - stored| / KL {np.max(np.abs(k - ks) / np.maximum(ks, 1e-3)):.2e}  (median KL {np.median(k):.3f})")
        for j, n in enumerate(S_N_BINS):
            sj = {f: v[j] for f, v in sets["S"].items()}
            k, ks = _ens_kl(sj), stored_new["S__kl"][j]
            print(f"  S n={n:5d}  max |KL - stored| / KL {np.max(np.abs(k - ks) / np.maximum(ks, 1e-3)):.2e}  (median KL {np.median(k):.4f})")
        res = {f"{name}__{f}": v for name, s in sets.items() for f, v in s.items()}
        res["S__n_bins_scan"] = np.array(S_N_BINS)
        np.savez_compressed(OUT / f"{'__'.join(d.parts[-2:])}.npz", **res)
        print(f"{run}: done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
