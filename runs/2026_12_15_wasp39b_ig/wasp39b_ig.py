"""
Slice 014, last step: the final Set Transformer of 012 on the real WASP-39b spectrum; predictions and integrated gradients (IG) w.r.t. the depths.

Input `data/observation_wasp39b.npy`: 233 points (lambda in um, depth), 0.53-11.4 um, no error bars, no bin edges. Choices (all assumptions):
- Range: points inside the model's 0.5-7.8 um. The MIRI point at 5.125 um (next to the NIRSpec point at 5.12476 um) is dropped.
- Bin edges: geometric midpoints between neighbouring points, the outer edges mirrored (as `docs/plans/make_binning_figures.py`), clipped to 0.5-7.8.
- Two layouts: "native" (R up to ~130 in places, the model was trained on R <= 100) and "pairs" (neighbouring points merged in pairs,
  width-weighted depth: R <= ~65, inside the training range).
- Error bars sigma: the generator's own noise formula (`generator.noise_sd`) with WASP-39b's literature values (Faedi et al. 2011:
  M_p = 0.28 M_J, R_star = 0.895 R_sun, T_eq = 1116 K; mu = 2.30, H2 / He; R0 = K_SHRINK sqrt(mean depth) R_star as in the generator;
  exposure m = 1). In the generator the noise level tells the scale height (slice 014), so this sigma already contains T = 1116 K;
  therefore every prediction is repeated with sigma x k, k = 0.25 ... 4.
- IG as `source_jax/atmo/attribution.py` (frozen normalization, flat baseline at the mean depth, 64 steps), at k = 0.5, 1, 2.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_15_wasp39b_ig/wasp39b_ig.py
Output: runs/2026_12_15_wasp39b_ig/out/wasp39b_ig.npz, printed summary.
"""

import json
from pathlib import Path

import numpy as np

from source_jax.atmo import generator as G
from source_jax.atmo.attribution import attribute
from source_jax.atmo.train import load, mixture_z, predict_z
from source_jax.binning.layouts import pad

MODEL = Path("../Exoplanets_Marco/runs/2026_12_12_model_improvements/out_dec200_st_s0")
OBS = Path("data/observation_wasp39b.npy")
OUT = Path("runs/2026_12_15_wasp39b_ig/out")
KS = 2.0 ** np.arange(-2, 2.01, 0.5)          # sigma multipliers 0.25 ... 4
KS_IG = (0.5, 1.0, 2.0)
# WASP-39b (Faedi et al. 2011)
MP_MJ, RSTAR_RSUN, T_EQ, MU = 0.28, 0.895, 1116.0, (G.M_H2 + G.HE_H2 * G.M_HE) / (1 + G.HE_H2)


def native_layout():
    obs = np.load(OBS)
    lam, depth = obs[:, 0], obs[:, 1]
    keep = ~np.isclose(lam, 5.125)                 # MIRI point overlapping the NIRSpec point at 5.12476 um
    lam, depth = lam[keep], depth[keep]
    mid = np.sqrt(lam[1:] * lam[:-1])
    lo = np.r_[lam[0] ** 2 / mid[0], mid]
    hi = np.r_[mid, lam[-1] ** 2 / mid[-1]]
    inside = (lo >= G.LAM_MIN) & (hi <= G.LAM_MAX)
    return lam[inside], lo[inside], hi[inside], depth[inside]


def merge_pairs(lo, hi, depth):
    n = lo.size // 2 * 2
    w = hi - lo
    y = (depth[:n:2] * w[:n:2] + depth[1:n:2] * w[1:n:2]) / (w[:n:2] + w[1:n:2])
    lo2, hi2 = lo[:n:2], hi[1:n:2]
    if lo.size % 2:                                 # odd count: last bin kept alone
        lo2, hi2, y = np.r_[lo2, lo[-1]], np.r_[hi2, hi[-1]], np.r_[y, depth[-1]]
    return lo2, hi2, y


def sigma_generator(lo, hi, depth):
    """generator.noise_sd for WASP-39b (exposure 1); c = width-in-ln-lambda weighted mean depth."""
    w = np.log(hi / lo)
    c = np.sum(w * depth) / w.sum()
    rstar = RSTAR_RSUN * G.R_SUN
    r0 = G.K_SHRINK * np.sqrt(c) * rstar
    g = G.G_NEWTON * MP_MJ * G.M_JUP / r0**2
    h = G.K_B * T_EQ / (MU * G.M_U * g) / r0
    delta_h = 2 * h * (r0 / rstar) ** 2
    shape = np.asarray(G.photon_shape(0.5 * (lo + hi)), np.float64)
    return G.NOISE_C * delta_h * shape * np.sqrt(G.WIDTH_REF / (hi - lo)), dict(c=c, h=h, delta_h=delta_h, g=g, r0=r0)


def main():
    models, _, _ = load(MODEL)
    meta = json.loads((MODEL / "meta.json").read_text())
    pm, ps = np.array(meta["prior_mean"]), np.array(meta["prior_sd"])
    d_flag = json.loads((MODEL / "eval/summary.json").read_text())["D_flag"]
    _, lo, hi, depth = native_layout()
    layouts = {"native": (lo, hi, depth), "pairs": merge_pairs(lo, hi, depth)}
    res = dict(ks=KS, ks_ig=np.array(KS_IG), d_flag=d_flag, prior_mean=pm, prior_sd=ps, model=str(MODEL))
    for name, (lo_, hi_, y_) in layouts.items():
        sig, info = sigma_generator(lo_, hi_, y_)
        R = np.sqrt(lo_ * hi_) / (hi_ - lo_)
        print(f"\n{name}: {lo_.size} bins, {lo_[0]:.3f}-{hi_[-1]:.3f} um, R median {np.median(R):.0f} max {R.max():.0f}; "
              f"c = {info['c']:.5f}, h = H / R0 = {info['h']:.4f}, delta_H = {1e6 * info['delta_h']:.0f} ppm, "
              f"sigma median {1e6 * np.median(sig):.0f} ppm")
        LO, HI, M = pad([(lo_, hi_)])
        n_pad = LO.shape[1]

        def padded(v, fill):
            a = np.full((1, n_pad), fill)
            a[0, : v.size] = v
            return a

        Y, S = padded(y_, 0.0), padded(sig, 1.0)
        # predictions at every k (batch of len(KS) copies, sigma scaled; padded sigma stays 1)
        B = len(KS)
        Sk = np.where(M, S * KS[:, None], 1.0)
        mu, L = predict_z(models, np.repeat(LO, B, 0), np.repeat(HI, B, 0), np.repeat(Y, B, 0), Sk, np.repeat(M, B, 0))
        mm, mc = mixture_z(mu, L)
        covs = L @ np.swapaxes(L, -1, -2)
        dev = mu - mm
        D = np.sqrt(np.einsum("mbi,bij,mbj->b", dev, np.linalg.inv(covs.mean(0)), dev) / mu.shape[0])
        sd_z = np.sqrt(np.einsum("bii->bi", mc))
        res |= {f"{name}__lo": lo_, f"{name}__hi": hi_, f"{name}__y": y_, f"{name}__sigma": sig, f"{name}__mean": pm + ps * mm,
                f"{name}__sd": ps * sd_z, f"{name}__mean_z": mm, f"{name}__member_mean": pm + ps * mu, f"{name}__D": D,
                f"{name}__h": info["h"], f"{name}__c": info["c"]}
        print("  k     D     " + "  ".join(f"{p:>14s}" for p in G.PARAM_NAMES))
        for i, k in enumerate(KS):
            print(f"  {k:4.2f}  {D[i]:.3f}{'*' if D[i] > d_flag else ' '} " + "  ".join(
                f"{pm[j] + ps[j] * mm[i, j]:8.2f}±{ps[j] * sd_z[i, j]:5.2f}" for j in range(6)))
        # IG at a few k
        Bi = len(KS_IG)
        Si = np.where(M, S * np.array(KS_IG)[:, None], 1.0)
        r = attribute(models, np.repeat(LO, Bi, 0), np.repeat(HI, Bi, 0), np.repeat(Y, Bi, 0), Si, np.repeat(M, Bi, 0), n_steps=64)
        print(f"  IG completeness max |err| {np.abs(r['err']).max():.1e} z; D at the baseline: {np.round(r['D0'], 3).tolist()} (flag {d_flag:.3f})")
        res |= {f"{name}__ig_{k}": v for k, v in r.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "wasp39b_ig.npz", **res)
    print(f"\nwritten {OUT / 'wasp39b_ig.npz'}  (D flag {d_flag:.3f}; * = flagged)")


if __name__ == "__main__":
    main()
