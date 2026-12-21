"""Slice 018: time to draw and bin batches of 512 with the new layouts (mixed_layout, R up to 300) against the old recipe. CPU only, on the pilot (0.5 GB):
the copy to the GPU and the noise, and slower reading from the full 15 GB, are not included (bench.py has them for the old recipe)."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from source_jax.binning.layouts import mixed_layout, pad, random_layout
from source_jax.platon_sim import generate as G, loader as L
d, meta = G.load(ROOT / "runs/2026_12_21_nine_gas_database/out/data", unpack=False); edges = np.array(meta["edges_um"]); N, B, res = len(d["depth"]), 512, {}
recipes = {"old": lambda r: random_layout(r, r_range=(.5, 100), lam_range=(.2, 29.)), "new": mixed_layout}
for name, draw in recipes.items():
    rng = np.random.default_rng(0); [draw(rng) for _ in range(3000)]; T = []                # first draws fill the cache of instrument bins
    for i in range(63):
        t0 = time.perf_counter(); lays = [draw(rng) for _ in range(B)]; t1 = time.perf_counter()
        LO, HI, M = pad(lays); ia, ib = L.snap(edges, LO, HI); n = M.sum(1).astype(np.int32); rows = rng.integers(N, size=B); t2 = time.perf_counter()
        y = L.bin_cpu(d["depth"], d["offset"], d["step"], rows, edges, ia, ib, n); T.append((t1 - t0, t2 - t1, time.perf_counter() - t2, M.shape[1]))
        assert np.isfinite(y).all()
    x = np.array(T[3:]); ms = x[:, :3] * 1e3; tot = ms.sum(1)
    res[name] = dict(median=float(np.median(tot)), p95=float(np.quantile(tot, .95)), parts=np.median(ms, 0).tolist(), n_pad=float(np.median(x[:, 3])))
    print(f"{name}: {np.median(tot):.1f} / {np.quantile(tot, .95):.1f} ms (median / 95 %) = draw, pad + move edges, bin: " + ", ".join(f"{v:.1f}" for v in np.median(ms, 0)) + f"; arrays for {np.median(x[:, 3]):.0f} bins")
(Path(__file__).parent / "out/mixed.json").write_text(json.dumps(res, indent=1))
