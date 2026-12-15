"""
Slice 014: does the final Set Transformer read planet parameters from the noise level? (Direct test after the sigma IG, 2026-12-15.)

In the slice 011 generator sigma_i = NOISE_C * delta_H * m * (photon, bin-width factors), delta_H = 2 h (R0 / R_star)^2, h = H / R0, m in [0.5, 2]:
sigma / c (c = mean depth) is 2 h m * (fixed shape), so the noise level tells the scale height up to the factor m.
Test: scale only sigma by k (depths fixed) on the first 1000 spectra of the 012 test sets ariel and A; record the ensemble's mixture mean and
log sd per parameter and the member disagreement D. Pure noise would leave the means unchanged on average; a systematic shift of the means with
k = the model reads planet parameters from the noise level. Model-free check: R^2 of a linear fit of T (and h) on ln(median sigma / c).

    PYTHONPATH=. XLA_PYTHON_CLIENT_PREALLOCATE=false $JPY runs/2026_12_14_integrated_gradients/sigma_scan.py
Output: runs/2026_12_14_integrated_gradients/out/sigma_scan.npz, printed summary.
"""

import json
from pathlib import Path

import jax
import numpy as np

from source_jax.atmo import generator as G
from source_jax.atmo.evaluate import SEEDS
from source_jax.atmo.train import LAM_RANGE, load, mixture_z, predict_z, simulate_layouts
from source_jax.binning.layouts import random_layout

MODEL = Path("../Exoplanets_Marco/runs/2026_12_12_model_improvements/out_dec200_st_s0")
OUT = Path("runs/2026_12_14_integrated_gradients/out")
KS = np.array([0.5, 2**-0.5, 1.0, 2**0.5, 2.0])
N = 1000


def spectra(gen, name):
    if name == "ariel":
        lays = [G.ariel_layout()] * N
    else:
        rng = np.random.default_rng(SEEDS["A"])
        lays = [random_layout(rng, r_range=(0.5, 100.0), lam_range=LAM_RANGE) for _ in range(N)]
    return simulate_layouts(gen, lays, jax.random.PRNGKey(SEEDS[name]))


def main():
    models, _, _ = load(MODEL)
    d_flag = json.loads((MODEL / "eval/summary.json").read_text())["D_flag"]
    gen = G.make()
    res = {}
    for name in ("ariel", "A"):
        d = spectra(gen, name)
        M = d["M"]
        w = np.where(M, np.log(d["HI"] / d["LO"]), 0.0)
        c = (w * np.where(M, d["y"], 0.0)).sum(1) / w.sum(1)
        ln_sc = np.log(np.array([np.median(d["sigma"][i, M[i]]) for i in range(N)]) / c)
        means, logsd, D = [], [], []
        for k in KS:
            mu, L = predict_z(models, d["LO"], d["HI"], d["y"], d["sigma"] * k, M, chunk=256)
            mm, mc = mixture_z(mu, L)
            covs = L @ np.swapaxes(L, -1, -2)
            dev = mu - mm
            D.append(np.sqrt(np.einsum("mbi,bij,mbj->b", dev, np.linalg.inv(covs.mean(0)), dev) / mu.shape[0]))
            means.append(mm)
            logsd.append(0.5 * np.log(np.einsum("bii->bi", mc)))
        res[name] = dict(theta=d["theta"], ln_sigma_c=ln_sc, mean=np.stack(means), logsd=np.stack(logsd), D=np.stack(D))
        # model-free: how much does ln(sigma / c) tell about T (standardized)?
        t = d["theta"][:, 0]
        X = np.c_[np.ones(N), ln_sc]
        beta, *_ = np.linalg.lstsq(X, t, rcond=None)
        r2 = 1 - np.sum((t - X @ beta) ** 2) / np.sum((t - t.mean()) ** 2)
        print(f"\n{name}: R^2 of T on ln(median sigma / c): {r2:.3f}  (Spearman {np.corrcoef(np.argsort(np.argsort(t)), np.argsort(np.argsort(ln_sc)))[0, 1]:+.3f})")
        i1 = int(np.where(KS == 1.0)[0][0])
        for j, p in enumerate(G.PARAM_NAMES):
            shifts = [np.median(res[name]["mean"][i, :, j] - res[name]["mean"][i1, :, j]) for i in range(len(KS))]
            sd = [np.median(res[name]["logsd"][i, :, j] - res[name]["logsd"][i1, :, j]) for i in range(len(KS))]
            print(f"  {p:8s} median shift of the mean (z) at k = {np.round(KS, 2).tolist()}: {np.round(shifts, 3).tolist()}   "
                  f"median d log sd: {np.round(sd, 3).tolist()}")
        print(f"  D > D_flag ({d_flag:.3f}) at each k: {[int((x > d_flag).sum()) for x in res[name]['D']]} of {N}")
    np.savez_compressed(OUT / "sigma_scan.npz", ks=KS, d_flag=d_flag,
                        **{f"{n}__{k}": v for n, r in res.items() for k, v in r.items()})


if __name__ == "__main__":
    main()
