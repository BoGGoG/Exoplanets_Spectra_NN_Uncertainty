"""Slice 018, step 8, set D: PLATON retrievals (dynesty) of the D test planets (runs/2026_12_22_nine_gas_test_sets/make_d.py). GPU.
    python runs/2026_12_22_nine_gas_retrievals/run.py --set D_ariel [--n 100] [--slot K --slots 5] [--level 30] [--nlive 250] [--seed 0] [--maxcall N] [--out DIR]
Decided by Marco (2026-12-22): sets D_ariel, D_nirspec_prism, D_soss_g395h_lrs, D_random_snapped (bins, sigma, z of C_ariel, ..., A_random_snapped); 30 ppm; planets 0-99 of the test set (the same in every set,
chosen before any result: the test set is a random draw of the prior); 250 live points, one sampler seed.
Retrieval as in step 9 (runs/2026_12_21_nine_gas_retrieval_timing/run.py): dynesty with the settings of PLATON's run_dynesty (bound "multi"), on the forward model
that made the database (platon_sim/forward.py: 1e-9 bar top, 143 layers, R_p at 10 bar, He / H2 = 0.17); all 13 parameters free with the database prior; unbound
planets rejected. Data: y and sigma of the D file (full resolution, exact bins, the source set's noise draw), the same y the network gets for set D; the
likelihood bins the full-resolution model the same way (checked against the file's y_clean, < 0.01 sigma: float32).
Slot K of --slots runs planets K, K + slots, ... (several processes side by side). Finished planets are skipped on a restart; with --maxcall a run may stop
early and is then marked unfinished (its posterior means nothing)."""
import argparse
import json
import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]
SN_VISIBLE, REJECT = 10.0, -1e300
a = argparse.ArgumentParser()
a.add_argument("--set", required=True)
a.add_argument("--n", type=int, default=100)
a.add_argument("--slot", type=int, default=0)
a.add_argument("--slots", type=int, default=1)
a.add_argument("--level", type=float, default=30.0, help="ppm (sigma of a bin with R = 100)")
a.add_argument("--nlive", type=int, default=250)
a.add_argument("--seed", type=int, default=0, help="of the sampler; the noise is the set's")
a.add_argument("--maxcall", type=int)
a.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
a = a.parse_args()
out = a.out / a.set
out.mkdir(parents=True, exist_ok=True)

import dynesty  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from platon import _forward_model as fm  # noqa: E402

from source_jax.platon_sim import forward as F, generate as G, retrieval, testsets  # noqa: E402

DB = ROOT / "runs/2026_12_21_nine_gas_database/out/test"
meta = json.loads((DB / "meta.json").read_text())
cfg = G.Config(**meta["config"])
atm = cfg.atmosphere()
K = len(atm.gases)
names = [*meta["param_names"], "rp", "mp", "rs"]
low, high = np.array([cfg.planet_ranges["T"], *cfg.log_x.values(), *(cfg.planet_ranges[k] for k in ("rp", "mp", "rs"))]).T
d, smeta = testsets.read(ROOT / "runs/2026_12_22_nine_gas_test_sets/out" / a.set, level=a.level)
truth = np.column_stack([d["theta"], d["rp"], d["mp"], d["rs"]])
commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
f32 = partial(jnp.asarray, dtype=jnp.float32)
REJECT_J = jnp.float32(-1e30)
assert a.set.startswith("D_") and smeta["kind"] == "D" and a.n <= smeta["n_planets"]
last, current = None, None


@partial(jax.jit, static_argnums=0)
def binned(cfg_, data, template, idx, w, v):
    """(depth in the bins, unbound) for v = names. The mean is taken out before the average: float32."""
    o = fm._transit_depths_only(cfg_, data, F._inputs(current[0]._replace(cfg=cfg_, data=data, template=template), v[0], v[1:1 + K], v[1 + K], v[2 + K], v[3 + K], cfg.t_star))
    dd = o[:-2]
    c = dd.mean()
    return c + (w * (dd[idx] - c)).sum(1), o[-2] > 0


@partial(jax.jit, static_argnums=0)
def loglike(cfg_, data, template, idx, w, y, s, v):
    dd, unbound = binned(cfg_, data, template, idx, w, v)
    return jnp.where(unbound, REJECT_J, -0.5 * jnp.sum(((dd - y) / s) ** 2))


todo = range(a.n)[a.slot::a.slots]
print(f"{a.set} at {a.level:g} ppm: planets {list(todo)}; commit {commit[:7]}{' (dirty)' if dirty else ''}", flush=True)
for i in todo:
    f = out / f"planet{i}_live{a.nlive}_seed{a.seed}.npz"
    if f.exists() and bool(np.load(f)["finished"]):
        print(f"{f.name}: done before")
        continue
    m = d["mask"][i]
    b0, b1, sigma, z, y, y_file = (d[k][i][m] for k in ("lo", "hi", "sigma", "z", "y", "y_clean"))
    t = time.perf_counter()
    if (b0.min(), b1.max()) != last:          # the C bins need one model, the random layouts one per planet
        last = (b0.min(), b1.max())
        current = retrieval.full_resolution(atm, *last)
    model, edges = current
    idx, w = retrieval.bin_gather(edges, b0, b1)
    fixed = (model.cfg, model.data, model.template, jnp.asarray(idx), f32(w))
    dd, unbound = binned(*fixed, f32(truth[i]))
    assert not bool(unbound)
    clean = np.asarray(dd, float)
    e1 = np.abs((clean - y_file) / sigma).max()                  # float32 likelihood bins vs the file (store.rebin of the full resolution, float64)
    assert e1 < 0.01 and np.allclose(y, y_file + sigma * z), e1
    sn = float(retrieval.signal_to_noise(y_file, sigma)[0])
    one = partial(loglike, *fixed, f32(y), f32(sigma))
    one(f32(truth[i])).block_until_ready()
    print(f"planet {i}: {len(b0)} bins {b0.min():.2f}-{b1.max():.2f} um, {len(model.lam)} wavelengths, S/N {sn:.1f}; against the file's y_clean {e1:.4f} sigma; ready after {time.perf_counter() - t:.0f} s", flush=True)
    count = dict(calls=0, bad=0, rejected=0)
    t0 = time.perf_counter()

    def lnl(v):
        x = float(one(f32(v)))
        count["calls"] += 1
        if count["calls"] % 50000 == 0:
            print(f"  {count['calls']} calls, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        if not np.isfinite(x):
            count["bad"] += 1
            return REJECT
        if x <= -1e29:
            count["rejected"] += 1
            return REJECT
        return x

    s = dynesty.NestedSampler(lnl, lambda u: low + (high - low) * u, len(low), bound="multi", nlive=a.nlive, rstate=np.random.default_rng([a.seed, i]))
    s.run_nested(maxcall=a.maxcall, print_progress=False)
    sec = time.perf_counter() - t0
    r = s.results
    p = r.importance_weights()
    n_eff = 1 / (p ** 2).sum()
    finished = a.maxcall is None or int(np.sum(r.ncall)) < a.maxcall
    q = np.array([p[r.samples[:, k] < truth[i, k]].sum() for k in range(len(low))])
    np.savez(f, finished=finished, samples=r.samples, weights=p, logl=r.logl, logz=r.logz[-1], logzerr=r.logzerr[-1], truth=truth[i], names=names,
             planet=i, index=d["index"][i], set=a.set, level_ppm=a.level, y=y, clean=clean, y_clean=y_file, sigma=sigma, z=z, lo=b0, hi=b1, sn=sn,
             visible=sn > SN_VISIBLE, seconds=sec, calls=count["calls"], rejected=count["rejected"], bad=count["bad"], n_eff=n_eff,
             quantile_of_truth=q, nlive=a.nlive, seed=a.seed, commit=commit, dirty=dirty, test_set_commit=smeta.get("commit", ""))
    print(f"planet {i}: {'finished' if finished else 'UNFINISHED (maxcall), posterior not usable'}, {sec / 60:.1f} min, {count['calls']} likelihoods "
          f"({sec / max(count['calls'], 1) * 1e3:.2f} ms each), {count['rejected']} unbound, {count['bad']} not finite, {n_eff:.0f} effective samples, "
          f"ln Z = {r.logz[-1]:.1f} +- {r.logzerr[-1]:.1f}, best chi2 {-2 * r.logl.max():.0f}, at the truth {(((clean - y) / sigma) ** 2).sum():.0f} ({len(b0)} bins)", flush=True)
print("DONE", flush=True)
