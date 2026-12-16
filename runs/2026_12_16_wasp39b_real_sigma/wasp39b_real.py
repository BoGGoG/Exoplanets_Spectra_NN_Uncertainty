"""
Slice 015, step 5: WASP-39b with its real error bars, old vs new model.

Input `data/wasp39b_jwst/wasp39b_with_errors.npz` (runs/2026_12_15_wasp39b_errors): NIRSpec PRISM (FIREFLy, Rustamkulov et al. 2023) +
MIRI LRS (Tiberius, Powell et al. 2024), depth, sigma, bin edges. Choices:
- Bins inside the model's 0.5-7.8 um; MIRI bins overlapping PRISM (lo < last PRISM edge, 5.36 um) dropped -> MIRI from 5.5 um.
- Two layouts: "native" (PRISM R up to ~130 in places; trained on R <= 100) and "pairs" (neighbours merged in pairs, width-weighted depth,
  sigma propagated: R <= ~65).
- sigma x k, k = 0.25 ... 4 (depths fixed): with the real sigma the k = 1 row is the answer; the scan shows how much it hangs on sigma.
- IG w.r.t. the depths (`source_jax/atmo/attribution.py`, frozen normalization, flat baseline, 64 steps) at k = 0.5, 1, 2.
Models: slice 012 `out_st_s{0,1}` (old noise), slice 015 `st_s{0,1}` (noise = "independent") and the broad run
`runs/2026_12_15_noise_broad/out/st_s{0,1}` (noise = "broad"), same 100k recipe.

    PYTHONPATH=. ATMO_PRED_CHUNK_SCALE=0.25 $JPY runs/2026_12_16_wasp39b_real_sigma/wasp39b_real.py
Output: runs/2026_12_16_wasp39b_real_sigma/out/wasp39b_real.npz, printed summary.
"""

import json
from pathlib import Path

import numpy as np

from source_jax.atmo import generator as G
from source_jax.atmo.attribution import attribute
from source_jax.atmo.train import load, mixture_z, predict_z
from source_jax.binning.layouts import pad

MAIN = Path("../Exoplanets_Marco") if Path("../Exoplanets_Marco/runs").exists() else Path(".")
MODELS = {f"old_s{s}": MAIN / f"runs/2026_12_12_model_improvements/out_st_s{s}" for s in (0, 1)} | {
    f"new_s{s}": MAIN / f"runs/2026_12_15_noise_independent/out/st_s{s}" for s in (0, 1)} | {
    f"broad_s{s}": MAIN / f"runs/2026_12_15_noise_broad/out/st_s{s}" for s in (0, 1)}
DATA = Path("data/wasp39b_jwst/wasp39b_with_errors.npz")
OUT = Path("runs/2026_12_16_wasp39b_real_sigma/out")
KS = 2.0 ** np.arange(-2, 2.01, 0.5)          # sigma multipliers 0.25 ... 4
KS_IG = (0.5, 1.0, 2.0)


def native_layout():
    w = np.load(DATA)
    prism = w["instrument"] == 0
    keep = prism | (w["lo"] >= w["hi"][prism].max())
    keep &= (w["lo"] >= G.LAM_MIN) & (w["hi"] <= G.LAM_MAX)
    return w["lo"][keep], w["hi"][keep], w["depth"][keep], w["sigma"][keep], w["instrument"][keep]


def merge_pairs(lo, hi, y, s):
    n = lo.size // 2 * 2
    w = hi - lo
    wa, wb = w[:n:2], w[1:n:2]
    y2 = (y[:n:2] * wa + y[1:n:2] * wb) / (wa + wb)
    s2 = np.sqrt((s[:n:2] * wa) ** 2 + (s[1:n:2] * wb) ** 2) / (wa + wb)
    lo2, hi2 = lo[:n:2], hi[1:n:2]
    if lo.size % 2:
        lo2, hi2, y2, s2 = np.r_[lo2, lo[-1]], np.r_[hi2, hi[-1]], np.r_[y2, y[-1]], np.r_[s2, s[-1]]
    return lo2, hi2, y2, s2


def main():
    lo, hi, y, s, inst = native_layout()
    layouts = {"native": (lo, hi, y, s), "pairs": merge_pairs(lo, hi, y, s)}
    res = dict(ks=KS, ks_ig=np.array(KS_IG), instrument_native=inst)
    for lname, (lo_, hi_, y_, s_) in layouts.items():
        R = np.sqrt(lo_ * hi_) / (hi_ - lo_)
        w = np.log(hi_ / lo_)
        c = np.sum(w * y_) / w.sum()
        print(f"\n=== {lname}: {lo_.size} bins, {lo_[0]:.3f}-{hi_[-1]:.3f} um, R median {np.median(R):.0f} max {R.max():.0f}; c = {c:.5f}; "
              f"sigma median {1e6 * np.median(s_):.0f} ppm, median sigma / c = {np.median(s_) / c:.4f}")
        res |= {f"{lname}__lo": lo_, f"{lname}__hi": hi_, f"{lname}__y": y_, f"{lname}__sigma": s_}
        LO, HI, M = pad([(lo_, hi_)])
        n_pad = LO.shape[1]
        Y, S = np.zeros((1, n_pad)), np.ones((1, n_pad))
        Y[0, : lo_.size], S[0, : lo_.size] = y_, s_
        for mname, mdir in MODELS.items():
            models, _, _ = load(mdir)
            meta = json.loads((mdir / "meta.json").read_text())
            pm, ps = np.array(meta["prior_mean"]), np.array(meta["prior_sd"])
            d_flag = json.loads((mdir / "eval/summary.json").read_text())["D_flag"]
            B = len(KS)
            Sk = np.where(M, S * KS[:, None], 1.0)
            mu, L = predict_z(models, np.repeat(LO, B, 0), np.repeat(HI, B, 0), np.repeat(Y, B, 0), Sk, np.repeat(M, B, 0))
            mm, mc = mixture_z(mu, L)
            covs = L @ np.swapaxes(L, -1, -2)
            dev = mu - mm
            D = np.sqrt(np.einsum("mbi,bij,mbj->b", dev, np.linalg.inv(covs.mean(0)), dev) / mu.shape[0])
            sd_z = np.sqrt(np.einsum("bii->bi", mc))
            key = f"{lname}__{mname}"
            res |= {f"{key}__mean": pm + ps * mm, f"{key}__sd": ps * sd_z, f"{key}__mean_z": mm, f"{key}__member_mean": pm + ps * mu,
                    f"{key}__D": D, f"{key}__d_flag": d_flag, f"{key}__prior_mean": pm, f"{key}__prior_sd": ps}
            print(f"--- {mname} ({mdir}), D flag {d_flag:.3f}")
            print("  k     D      " + "  ".join(f"{p:>14s}" for p in G.PARAM_NAMES))
            for i, k in enumerate(KS):
                print(f"  {k:4.2f}  {D[i]:.3f}{'*' if D[i] > d_flag else ' '} " + "  ".join(
                    f"{pm[j] + ps[j] * mm[i, j]:8.2f}±{ps[j] * sd_z[i, j]:5.2f}" for j in range(6)))
            Bi = len(KS_IG)
            Si = np.where(M, S * np.array(KS_IG)[:, None], 1.0)
            r = attribute(models, np.repeat(LO, Bi, 0), np.repeat(HI, Bi, 0), np.repeat(Y, Bi, 0), Si, np.repeat(M, Bi, 0), n_steps=64)
            print(f"  IG completeness max |err| {np.abs(r['err']).max():.1e} z; D at the baseline: {np.round(r['D0'], 3).tolist()}")
            res |= {f"{key}__ig_{k}": v for k, v in r.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "wasp39b_real.npz", **res)
    print(f"\nwritten {OUT / 'wasp39b_real.npz'}  (* = D above the model's flag)")


if __name__ == "__main__":
    main()
