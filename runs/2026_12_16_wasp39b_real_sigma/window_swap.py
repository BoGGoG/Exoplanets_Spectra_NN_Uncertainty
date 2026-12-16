"""Which wavelength region of WASP-39b's real sigma shape puts the models out of range? Native layout, same depths, k = 1.
Two sigma curves at the same level (sigma of a 0.1 um bin at 1.5 um, as in shape_check.py): the real one and the median ABC shape.
Wavelength windows w (PRISM 0.5-0.8, 0.8-1.2, 1.2-2, 2-3, 3-4, 4-5.4 um; MIRI 5.4-7.8 um); two designs per window:
- "ABC in w": real sigma everywhere, the ABC median in w (does fixing w bring the spectrum into range?)
- "real in w": the ABC median everywhere, the real sigma in w (is w alone enough to flag it?)
plus the two references (all real, all ABC median). Also printed per window: mean log10(real / ABC median) of the sigma.
    PYTHONPATH=. ATMO_PRED_CHUNK_SCALE=0.25 $JPY runs/2026_12_16_wasp39b_real_sigma/window_swap.py
Output: printed table (redirect to out/window_swap.log), out/window_swap.npz."""
import json
import sys

import numpy as np

sys.path.insert(0, "runs/2026_12_16_wasp39b_real_sigma")
from wasp39b_real import MODELS, OUT, native_layout  # noqa: E402

from source_jax.atmo import generator as G  # noqa: E402
from source_jax.atmo.train import load, mixture_z, predict_z  # noqa: E402
from source_jax.binning.layouts import pad  # noqa: E402

EDGES = [0.5, 0.8, 1.2, 2.0, 3.0, 4.0, 5.4, 7.8]
lo, hi, y, s, inst = native_layout()
lam = 0.5 * (lo + hi)
width = np.sqrt(G.WIDTH_REF / (hi - lo))
s01 = s / width
sref = np.exp(np.interp(np.log(G.LAM_REF), np.log(lam), np.log(s01)))
gen = G.make()
J = np.random.default_rng(0).choice(gen.shape_log.shape[0], 200, replace=False)   # the 200 shapes of shape_check.py
S_abc = np.asarray(G.noise_shape(gen, np.asarray(J), np.broadcast_to(lam, (200, lam.size))), np.float64)
s_abc = sref * np.exp(np.median(np.log(S_abc), 0)) * width
win = [(a, b, (lam >= a) & (lam < b)) for a, b in zip(EDGES[:-1], EDGES[1:])]
variants = {"all real": s, "all ABC median": s_abc}
print("window (um)   bins   mean log10(real / ABC median)")
for a, b, m in win:
    print(f"  {a:3.1f}-{b:3.1f}    {m.sum():4d}   {np.mean(np.log10(s[m] / s_abc[m])):+.2f}")
    variants[f"ABC in {a}-{b}"] = np.where(m, s_abc, s)
for a, b, m in win:
    variants[f"real in {a}-{b}"] = np.where(m, s, s_abc)
sig = np.stack(list(variants.values()))
LO, HI, M = pad([(lo, hi)])
nv, n = sig.shape[0], LO.shape[1]
Y, S = np.zeros((nv, n)), np.ones((nv, n))
Y[:, : lo.size], S[:, : lo.size] = y, sig
res = dict(edges=EDGES, lam=lam, sigma_real=s, sigma_abc=s_abc, names=np.array(list(variants)))
for mname, mdir in MODELS.items():
    models, _, _ = load(mdir)
    meta = json.loads((mdir / "meta.json").read_text())
    pm, ps = np.array(meta["prior_mean"]), np.array(meta["prior_sd"])
    flag = json.loads((mdir / "eval/summary.json").read_text())["D_flag"]
    mu, L = predict_z(models, np.repeat(LO, nv, 0), np.repeat(HI, nv, 0), Y, S, np.repeat(M, nv, 0))
    mm, _ = mixture_z(mu, L)
    covs = L @ np.swapaxes(L, -1, -2)
    dev = mu - mm
    D = np.sqrt(np.einsum("mbi,bij,mbj->b", dev, np.linalg.inv(covs.mean(0)), dev) / mu.shape[0])
    mean = pm + ps * mm
    print(f"--- {mname} (D flag {flag:.3f})      D/flag      T   log_H2O  log_CO2  log_CH4  log_CO")
    for i, vname in enumerate(variants):
        print(f"  {vname:22s} {D[i] / flag:6.2f}{'*' if D[i] > flag else ' '} {mean[i, 0]:7.0f}  "
              + "  ".join(f"{mean[i, j]:7.2f}" for j in (1, 2, 3, 4)))
    res |= {f"{mname}__D_rel": D / flag, f"{mname}__mean": mean}
np.savez_compressed(OUT / "window_swap.npz", **res)
print(f"\nwritten {OUT / 'window_swap.npz'}  (* = D above the model's flag)")
