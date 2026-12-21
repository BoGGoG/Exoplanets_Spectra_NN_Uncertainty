"""Slice 018, step 7: time to make a training batch (512 spectra: random planets, layouts, bins, noise). GPU, ~1 min, needs 16 GB of RAM.
The pilot is copied to a full-size array (300,000 spectra, 15 GB), so that random reading from RAM is as slow as in the real case.
CPU way: bin in numba, send the binned spectra. GPU way: send whole packed spectra, bin on the device. Noise is drawn on the device in both (simple model)."""
import json, os, sys, time
from functools import partial
from pathlib import Path
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp, numba, numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from source_jax.binning.instruments import layout
from source_jax.binning.layouts import pad, random_layout
from source_jax.platon_sim import generate as G, loader as L, store
OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True); B, N, res = 512, 300_000, {}
t = time.perf_counter(); d, meta = G.load(ROOT / "runs/2026_12_21_nine_gas_database/out/data", unpack=False); t = time.perf_counter() - t
gb = d["depth"].nbytes / 1e9; res["read_gb_per_s"] = gb / t; print(f"pilot read: {gb:.2f} GB in {t:.1f} s (may come from the disk cache)")
edges, k = np.array(meta["edges_um"]), N // len(d["depth"]); big = np.empty((N, d["depth"].shape[1]), np.uint16)
for i in range(k): big[i * len(d["depth"]):(i + 1) * len(d["depth"])] = d["depth"]
offset, step = np.tile(d["offset"], k), np.tile(d["step"], k); print(f"array in RAM: {big.nbytes / 1e9:.1f} GB; {os.cpu_count()} CPUs, numba uses {numba.get_num_threads()}", flush=True)
rng = np.random.default_rng(0); wid = jnp.asarray(np.diff(edges), jnp.float32)

@jax.jit
def noise(key, y, lo, hi, mask):
    k1, k2 = jax.random.split(key); s = jnp.exp(jax.random.uniform(k1, (len(y), 1), minval=np.log(3e-6), maxval=np.log(3e-4)))
    s = s * jnp.sqrt((lo + hi) / 2 / (hi - lo) / 100); return y + s * mask * jax.random.normal(k2, y.shape), jnp.where(mask, s, 1.0)

def pool(lays, multiple=32):
    LO, HI, M = pad(lays, multiple=multiple); LO, HI = np.clip(LO, edges[0], edges[-1]), np.clip(HI, edges[0], edges[-1]); ia, ib = L.snap(edges, LO, HI); return ia, ib, M, M.sum(1).astype(np.int32)

t = time.perf_counter(); lays = [random_layout(rng, r_range=(.5, 100), lam_range=(.2, 29.)) for _ in range(5000)]; res["layout_us"] = (time.perf_counter() - t) / 5000 * 1e6
fine = [random_layout(rng, r_range=(100, 3000), lam_range=(.2, 29.)) for _ in range(1000)]
inst = lambda n: [tuple(np.minimum(a, edges[-1]) for a in layout(n))] * 2
pools = {"random layouts, R 0.5-100": pool(lays), "random layouts, R 100-3000": pool(fine), "G395H": pool(inst("nirspec_g395h")), "MRS": pool(inst("miri_mrs"))}

def batch(p, way, key, parts=None):
    ia, ib, M, n = p; t0 = time.perf_counter(); l = rng.integers(len(ia), size=B); rows = rng.integers(N, size=B); a, b, m = ia[l], ib[l], M[l]
    lo, hi = edges[a].astype(np.float32), edges[b].astype(np.float32); t1 = time.perf_counter()
    if way == "cpu":
        y = L.bin_cpu(big, offset, step, rows, edges, a, b, n[l]); t2 = time.perf_counter(); y, lo, hi, m = jax.device_put((y, lo, hi, m))
    else:
        s = big[rows]; t2 = time.perf_counter(); s, o, st, lo, hi, a, b, m = jax.device_put((s, offset[rows].astype(np.float32), step[rows].astype(np.float32), lo, hi, a, b, m))
        y = L.bin_gpu(s, o, st, wid, lo, hi, a, b, m)
    out = noise(key, y, lo, hi, m); jax.block_until_ready(out)
    if parts is not None: parts.append((t1 - t0, t2 - t1, time.perf_counter() - t2))
    return y, out, (rows, l)

print("ms per batch of 512 (median / 95 %) = draw + CPU work + transfer and GPU work"); key = jax.random.PRNGKey(0)
for name, p in pools.items():
    for way in ("cpu", "gpu"):
        parts = []; [batch(p, way, key) for _ in range(3)]
        for i in range(60): batch(p, way, jax.random.fold_in(key, i), parts)
        x = np.array(parts) * 1e3; s = x.sum(1); res[f"{name}|{way}"] = dict(median=float(np.median(s)), p95=float(np.quantile(s, .95)), parts=np.median(x, 0).tolist(), n_pad=p[0].shape[1])
        print(f"{name:28s} {p[0].shape[1]:6d} bins (padded) {way}: {np.median(s):6.1f} / {np.quantile(s, .95):6.1f} = " + " + ".join(f"{v:.1f}" for v in np.median(x, 0)), flush=True)

print("largest error of a bin against store.rebin (float64), ppm and in units of the spectrum's range")
for name, p in pools.items():
    for way in ("cpu", "gpu"):
        y, _, (rows, l) = batch(p, way, key); y = np.asarray(y, float); e, rel = [], []
        for i in range(40):
            j = rows[i]; q = p[3][l[i]]; v = offset[j] + step[j] * big[j:j + 1].astype(float); w = store.rebin(edges, v, edges[p[0][l[i], :q]], edges[p[1][l[i], :q]])[0]; e.append(np.abs(y[i, :q] - w).max() * 1e6); rel.append(e[-1] / np.ptp(v) / 1e6)
        res[f"{name}|{way}"].update(err_ppm=float(max(e)), err_rel=float(max(rel))); print(f"{name:28s} {way}: {max(e):.4f} ppm, {max(rel):.1e}", flush=True)

for name in ("random layouts, R 0.5-100", "random layouts, R 100-3000"):       # what a trainer with 40 ms steps would notice
    p = L.Prefetch(lambda i: batch(pools[name], "cpu", jax.random.fold_in(key, i))[1]); next(p); w = []
    for _ in range(100): time.sleep(.04); t = time.perf_counter(); next(p); w.append((time.perf_counter() - t) * 1e3)
    p.close(); res[f"wait|{name}"] = float(np.mean(w)); print(f"prefetch, 40 ms steps (sleep), {name}: the trainer waits {np.mean(w):.2f} ms per step (max {max(w):.1f})", flush=True)
res["peak_gpu_mb"] = jax.local_devices()[0].memory_stats()["peak_bytes_in_use"] / 1e6; print(f"peak GPU memory {res['peak_gpu_mb']:.0f} MB; drawing one random layout {res['layout_us']:.0f} us")
(OUT / "result.json").write_text(json.dumps(res, indent=1))
