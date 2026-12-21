"""Stored spectra (R = 2,500) binned with store.rebin, against PLATON's own binning: which is closer to ABC? Planets of the ABC comparison."""
import sys; from pathlib import Path; import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "runs/2026_12_16_platon_abc")]
import score as C
from source_jax.platon_sim import forward as F, store
c = C.load(); ok = np.isfinite(c["platon"]).all(1); c = {k: (v[ok] if v.shape[:1] == ok.shape else v) for k, v in c.items()}; lam, w = c["lam"], c["width"]
calc = F.range_calculator(0.49, 7.9); m = F.unbinned(F.make(calc=calc), calc); n = len(c["rp"])
d = np.concatenate([np.asarray(F.depths(m, *(c[k][i:i + 50] if k != "theta" else None for k in ()), c["theta"][i:i + 50, 0], c["theta"][i:i + 50, 1:], c["rp"][i:i + 50], c["mp"][i:i + 50], c["rs"][i:i + 50], coarsen=8)[0]) for i in range(0, n, 50)])
p = store.rebin(store.coarse_edges(m.lam, 8), d, lam - w / 2, lam + w / 2)
for nm, x in (("PLATON's binning", c["platon"]), ("stored + our binning", p)):
    r = C.rms_sigma(x, c["abc"], c["noise"]); print(f"{nm:22s} rms/sigma median {np.median(r):.3f}, 95 % {np.quantile(r, .95):.2f}, slope {np.median(C.slope(x, c['abc'], c['noise'])):.3f}")
