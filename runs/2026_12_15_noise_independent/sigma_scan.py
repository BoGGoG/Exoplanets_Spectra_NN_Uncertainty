"""
Slice 015, step 4: the sigma x k test of slice 014 (`runs/2026_12_14_integrated_gradients/sigma_scan.py`), for any model and test sets.
Scale only sigma by k = 0.5 ... 2 (depths fixed) on the first N spectra of each set; record the ensemble's mixture mean and log sd per parameter
(standardized z) and the member disagreement D. Reading rule (slice plan, fixed before the runs): the model is fixed if |median shift| of the
mean of T and of log X CO < 0.03 z at every k, and D flags at most 2x the k = 1 count at every k.
Sets: ariel, A (noise of slice 011, as in 014), ariel_n, A_n (noise = "independent") and ariel_b, A_b (noise = "broad"); same layouts, theta and planets.

    PYTHONPATH=. XLA_PYTHON_CLIENT_PREALLOCATE=false $JPY runs/2026_12_15_noise_independent/sigma_scan.py --model <run out dir> --tag <name>
        [--sets ariel,A,ariel_n,A_n] [--n 1000]
Output: runs/2026_12_15_noise_independent/out/sigma_scan_<tag>.npz, printed summary.
"""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from source_jax.atmo import generator as G
from source_jax.atmo.evaluate import SEEDS
from source_jax.atmo.train import LAM_RANGE, load, mixture_z, predict_z, simulate_layouts
from source_jax.binning.layouts import random_layout

OUT = Path("runs/2026_12_15_noise_independent/out")
KS = np.array([0.5, 2**-0.5, 1.0, 2**0.5, 2.0])


def spectra(gen, name, n):
    suffix = {"_n": "independent", "_b": "broad"}
    base, noise = (name[:-2], suffix[name[-2:]]) if name[-2:] in suffix else (name, "scale_height")
    if base == "ariel":
        lays = [G.ariel_layout()] * n
    else:
        rng = np.random.default_rng(SEEDS["A"])
        lays = [random_layout(rng, r_range=(0.5, 100.0), lam_range=LAM_RANGE) for _ in range(n)]
    return simulate_layouts(gen, lays, jax.random.PRNGKey(SEEDS[base]), noise=noise)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--sets", default="ariel,A,ariel_n,A_n")
    p.add_argument("--n", type=int, default=1000)
    a = p.parse_args()
    model = Path(a.model)
    models, _, _ = load(model)
    d_flag = json.loads((model / "eval/summary.json").read_text())["D_flag"]
    gen = G.make()
    res = {}
    i1 = int(np.where(KS == 1.0)[0][0])
    for name in a.sets.split(","):
        d = spectra(gen, name, a.n)
        means, logsd, D = [], [], []
        for k in KS:
            mu, L = predict_z(models, d["LO"], d["HI"], d["y"], np.where(d["M"], d["sigma"] * k, 1.0), d["M"], chunk=256)
            mm, mc = mixture_z(mu, L)
            covs = L @ np.swapaxes(L, -1, -2)
            dev = mu - mm
            D.append(np.sqrt(np.einsum("mbi,bij,mbj->b", dev, np.linalg.inv(covs.mean(0)), dev) / mu.shape[0]))
            means.append(mm)
            logsd.append(0.5 * np.log(np.einsum("bii->bi", mc)))
        r = res[name] = dict(theta=d["theta"], mean=np.stack(means), logsd=np.stack(logsd), D=np.stack(D))
        shifts = np.median(r["mean"] - r["mean"][i1], axis=1)   # [k, 6]
        flags = (r["D"] > d_flag).sum(1)
        ok = bool(np.all(np.abs(shifts[:, [0, 4]]) < 0.03) and np.all(flags <= 2 * max(flags[i1], 1)))
        print(f"\n{name}: rule {'PASSED' if ok else 'not passed'}; D > D_flag ({d_flag:.3f}) at k = {np.round(KS, 2).tolist()}: {flags.tolist()} of {a.n}")
        for j, pn in enumerate(G.PARAM_NAMES):
            print(f"  {pn:8s} median shift of the mean (z): {np.round(shifts[:, j], 3).tolist()}   "
                  f"median d log sd: {np.round(np.median(r['logsd'][:, :, j] - r['logsd'][i1, :, j], axis=1), 3).tolist()}")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"sigma_scan_{a.tag}.npz", ks=KS, d_flag=d_flag, model=str(model),
                        **{f"{n}__{k}": v for n, r in res.items() for k, v in r.items()})


if __name__ == "__main__":
    main()
