"""Is the difference to Gaurav the top pressure (ours 1e-4 Pa, his 1e-1 Pa)? Recompute the outliers (max |rel| > 1 %), the planets only we
reject, and 5000 random rows with P_TOP = 0.1 Pa (module constant patched in this process only)."""
import sys; from pathlib import Path; import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from source_jax.platon_sim import forward as F, single as S, store
OUT = Path(__file__).parent / "out"; z = np.load(OUT / "ours.npz"); o, g, u, p, lam, w = (z[k] for k in ("ours", "gaurav", "unbound", "params", "lam", "width"))
gn = np.isnan(g).any(1); ok = ~gn & ~u
r = np.where(ok[:, None], np.abs((o - g) / g), 0).max(1)
big, extra = np.where(ok & (r > 0.01))[0], np.where(u & ~gn)[0]
rnd = np.random.default_rng(0).choice(np.where(ok)[0], 5000, replace=False)
S.P_TOP = 0.1
calc = F.range_calculator(0.49, 7.9); m = F.unbinned(F.make(calc=calc), calc); edges = store.coarse_edges(m.lam, 8)
def run(i):
    res, un = [], []
    for j in range(0, len(i), 512):
        k = i[j:j + 512]; d, b = (np.asarray(a) for a in F.depths(m, p[k, 3], p[k][:, [4, 7, 5, 6, 8]], p[k, 1], p[k, 2], p[k, 0], coarsen=8))
        res.append(store.rebin(edges, d, lam - w / 2, lam + w / 2)); un.append(b)
    return np.concatenate(res), np.concatenate(un)
for name, i in (("outliers", big), ("random", rnd), ("only we reject", extra)):
    d, b = run(i); a = np.abs((d - g[i]) / g[i]).max(1)
    print(f"{name:15s} n={len(i):5d}  P_top=1e-4: median max|rel| {np.median(r[i]) if name != 'only we reject' else float('nan'):.2e}"
          f"  | P_top=0.1: unbound {b.sum()}, median max|rel| {np.nanmedian(a[~b]):.2e}, 99 % {np.nanquantile(a[~b], .99):.2e}")
