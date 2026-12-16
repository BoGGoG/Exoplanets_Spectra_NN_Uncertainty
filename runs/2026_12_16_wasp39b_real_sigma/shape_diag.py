"""Which feature of WASP-39b's real sigma puts the models out of range? Same depths, k = 1, native layout; sigma variants:
- real: the published sigma (reference, = wasp39b_real.py at k = 1)
- PRISM only: MIRI bins dropped (depths and sigma of PRISM unchanged)
- smooth: log10 sigma_0.1um replaced by a fit in ln(lambda), per instrument (PRISM deg 4, MIRI deg 1): no bin-to-bin roughness, step kept
- no step: MIRI sigma scaled so its first 5 bins continue the last 5 PRISM bins (median of log10 sigma_0.1um); roughness kept
- smooth, no step: both
- PRISM only, smooth
sigma_0.1um = sigma x sqrt(dlambda / WIDTH_REF) (the generator's reference bin width).
    PYTHONPATH=. ATMO_PRED_CHUNK_SCALE=0.25 $JPY runs/2026_12_16_wasp39b_real_sigma/shape_diag.py
Output: printed table (redirect to out/shape_diag.log), out/shape_diag.npz."""
import json
import sys

import numpy as np

sys.path.insert(0, "runs/2026_12_16_wasp39b_real_sigma")
from wasp39b_real import MODELS, OUT, native_layout  # noqa: E402

from source_jax.atmo import generator as G  # noqa: E402
from source_jax.atmo.train import load, mixture_z, predict_z  # noqa: E402
from source_jax.binning.layouts import pad  # noqa: E402

lo, hi, y, s, inst = native_layout()
lam = 0.5 * (lo + hi)
u = np.log(lam)
width = np.sqrt((hi - lo) / G.WIDTH_REF)
l01 = np.log10(s * width)                      # log10 sigma of a 0.1 um bin
P, Mi = inst == 0, inst != 0


def fit(mask, deg):
    return np.polynomial.legendre.Legendre.fit(u[mask], l01[mask], deg)(u[mask])


l_smooth = l01.copy()
l_smooth[P], l_smooth[Mi] = fit(P, 4), fit(Mi, 1)
step = np.median(l01[Mi][:5]) - np.median(l01[P][-5:])
l_nostep = np.where(Mi, l01 - step, l01)
l_smooth_nostep = np.where(Mi, l_smooth - step, l_smooth)
to_sigma = lambda lv: 10.0 ** lv / width  # noqa: E731
variants = {
    "real": (np.ones_like(P), s),
    "PRISM only": (P, s),
    "smooth": (np.ones_like(P), to_sigma(l_smooth)),
    "no step": (np.ones_like(P), to_sigma(l_nostep)),
    "smooth, no step": (np.ones_like(P), to_sigma(l_smooth_nostep)),
    "PRISM only, smooth": (P, to_sigma(l_smooth)),
}
print(f"MIRI step (median log10 sigma_0.1um, first 5 MIRI - last 5 PRISM): {step:+.3f} dex; "
      f"roughness (sd of log10 sigma_0.1um about the smooth fit): PRISM {np.std(l01[P] - l_smooth[P]):.3f}, MIRI {np.std(l01[Mi] - l_smooth[Mi]):.3f} dex")
res = dict(step=step, lam=lam, l01=l01, l_smooth=l_smooth, instrument=inst)
for mname, mdir in MODELS.items():
    models, _, _ = load(mdir)
    meta = json.loads((mdir / "meta.json").read_text())
    pm, ps = np.array(meta["prior_mean"]), np.array(meta["prior_sd"])
    flag = json.loads((mdir / "eval/summary.json").read_text())["D_flag"]
    print(f"--- {mname} (D flag {flag:.3f})")
    print(f"  {'sigma':20s} {'D/flag':>7s}  " + "  ".join(f"{p:>14s}" for p in G.PARAM_NAMES))
    for vname, (keep, sig) in variants.items():
        LO, HI, M = pad([(lo[keep], hi[keep])])
        Y, S = np.zeros(LO.shape), np.ones(LO.shape)
        n = int(keep.sum())
        Y[0, :n], S[0, :n] = y[keep], sig[keep]
        mu, L = predict_z(models, LO, HI, Y, S, M)
        mm, mc = mixture_z(mu, L)
        covs = L @ np.swapaxes(L, -1, -2)
        dev = mu - mm
        D = float(np.sqrt(np.einsum("mbi,bij,mbj->b", dev, np.linalg.inv(covs.mean(0)), dev) / mu.shape[0])[0])
        mean, sd = pm + ps * mm[0], ps * np.sqrt(np.diag(mc[0]))
        print(f"  {vname:20s} {D / flag:6.2f}{'*' if D > flag else ' '}  "
              + "  ".join(f"{mean[j]:8.2f}±{sd[j]:5.2f}" for j in range(6)))
        res |= {f"{mname}__{vname}__D_rel": D / flag, f"{mname}__{vname}__mean": mean, f"{mname}__{vname}__sd": sd}
np.savez_compressed(OUT / "shape_diag.npz", **res)
print(f"\nwritten {OUT / 'shape_diag.npz'}  (* = D above the model's flag)")
