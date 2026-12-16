"""Is WASP-39b flagged because of its noise shape? Same depths and layout (native), sigma replaced by sigma_ref_real x S(lambda) x
sqrt(WIDTH_REF / dlambda) with S = 200 random ABC shapes (the training shapes of the new model), the median ABC shape, or flat (S = 1);
sigma_ref_real = the real sigma of a 0.1 um bin at 1.5 um (interpolated). D and T per model.
    PYTHONPATH=. ATMO_PRED_CHUNK_SCALE=0.25 $JPY runs/2026_12_16_wasp39b_real_sigma/shape_check.py"""
import json
import sys

import numpy as np

sys.path.insert(0, "runs/2026_12_16_wasp39b_real_sigma")
from wasp39b_real import MODELS, native_layout  # noqa: E402

from source_jax.atmo import generator as G  # noqa: E402
from source_jax.atmo.train import load, mixture_z, predict_z  # noqa: E402
from source_jax.binning.layouts import pad  # noqa: E402

lo, hi, y, s, _ = native_layout()
lam = 0.5 * (lo + hi)
s01 = s * np.sqrt((hi - lo) / G.WIDTH_REF)
sref = np.exp(np.interp(np.log(G.LAM_REF), np.log(lam), np.log(s01)))
gen = G.make()
rng = np.random.default_rng(0)
J = rng.choice(gen.shape_log.shape[0], 200, replace=False)
S_abc = np.asarray(G.noise_shape(gen, np.asarray(J), np.broadcast_to(lam, (200, lam.size))), np.float64)
S_med = np.exp(np.median(np.log(S_abc), 0))
variants = {"real": s[None], "flat shape": (sref * np.sqrt(G.WIDTH_REF / (hi - lo)))[None],
            "ABC median shape": (sref * S_med * np.sqrt(G.WIDTH_REF / (hi - lo)))[None],
            "ABC shapes (200)": sref * S_abc * np.sqrt(G.WIDTH_REF / (hi - lo))}
LO, HI, M = pad([(lo, hi)])
n = LO.shape[1]
for mname, mdir in MODELS.items():
    models, _, _ = load(mdir)
    meta = json.loads((mdir / "meta.json").read_text())
    pm, ps = np.array(meta["prior_mean"]), np.array(meta["prior_sd"])
    flag = json.loads((mdir / "eval/summary.json").read_text())["D_flag"]
    print(f"--- {mname} (D flag {flag:.3f})")
    for vname, sig in variants.items():
        b = sig.shape[0]
        Y, S = np.zeros((b, n)), np.ones((b, n))
        Y[:, : lo.size], S[:, : lo.size] = y, sig
        mu, L = predict_z(models, np.repeat(LO, b, 0), np.repeat(HI, b, 0), Y, S, np.repeat(M, b, 0))
        mm, _ = mixture_z(mu, L)
        covs = L @ np.swapaxes(L, -1, -2)
        dev = mu - mm
        D = np.sqrt(np.einsum("mbi,bij,mbj->b", dev, np.linalg.inv(covs.mean(0)), dev) / mu.shape[0])
        T = pm[0] + ps[0] * mm[:, 0]
        q = lambda v: f"{np.median(v):.3f}" if b == 1 else f"median {np.median(v):.3f} (5-95 %: {np.percentile(v, 5):.3f}-{np.percentile(v, 95):.3f})"  # noqa: E731
        print(f"  {vname:18s} D {q(D):40s} flagged {np.mean(D > flag):.2f}   T {np.median(T):6.0f} K"
              + ("" if b == 1 else f" ({np.percentile(T, 5):.0f}-{np.percentile(T, 95):.0f})"))
