"""Slice 018, step 9: how long does a PLATON retrieval of a nine-gas spectrum take, and does it find the truth? GPU.
    python run.py [--layout ariel] [--n 5] [--nlive 250] [--seed 0] [--maxcall N] [--only K] [--speed-only] [--out DIR]
Nested sampling with dynesty, settings as PLATON's run_dynesty (bound "multi", 250 live points), but not run_dynesty itself: it cannot set our top pressure,
R_p at 10 bar and He / H2 = 0.17. The forward model is the one that made the database (platon_sim/forward.py), so the physics is the same.
Free: all 13 parameters of the prior (T, nine log X, R_p, M_p, R_s), same ranges; unbound planets are excluded, as in the database.
Data: planets of the pilot, computed again at full resolution (R = 20,000), exact bins, one noise draw; 30 ppm per bin of R = 100 (assumed), ~ 1 / sqrt(width).
Planets, rule fixed before any retrieval: the prior range of T in --n equal parts, in each the first pilot planet with S/N > 10 (offset removed).
Finished planets are skipped on a restart. With --maxcall a run may stop early: then it is marked as unfinished, its posterior means nothing."""
import argparse, json, os, time, sys
from functools import partial
from pathlib import Path
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
NOISE, SN_MIN, REJECT = 30.0, 10.0, -1e300
a = argparse.ArgumentParser(); a.add_argument("--layout", default="ariel"); a.add_argument("--n", type=int, default=5); a.add_argument("--nlive", type=int, default=250)
a.add_argument("--seed", type=int, default=0, help="of the sampler; the noise does not depend on it"); a.add_argument("--maxcall", type=int); a.add_argument("--only", type=int, help="only the k-th of the --n planets, to run several processes side by side"); a.add_argument("--speed-only", action="store_true")
a.add_argument("--out", type=Path, default=Path(__file__).parent / "out"); a = a.parse_args(); a.out.mkdir(parents=True, exist_ok=True)

from platon import _forward_model as fm
import dynesty, jax, jax.numpy as jnp
from source_jax.binning.instruments import layout
from source_jax.platon_sim import forward as F, generate as G, store

pilot, meta = G.load(ROOT / "runs/2026_12_21_nine_gas_database/out/data", unpack=False); cfg = G.Config(**meta["config"]); atm = cfg.atmosphere()
names = [*meta["param_names"], "rp", "mp", "rs"]
low, high = np.array([cfg.planet_ranges["T"], *cfg.log_x.values(), *(cfg.planet_ranges[k] for k in ("rp", "mp", "rs"))]).T
truth = np.column_stack([pilot["theta"], pilot["rp"], pilot["mp"], pilot["rs"]]); K = len(atm.gases)
b0, b1 = layout(a.layout); sigma = NOISE * 1e-6 * np.sqrt((b0 + b1) / 2 / (b1 - b0) / 100)

calc = F.range_calculator(b0.min() * .999, min(b1.max() * 1.001, 30.), atm.gases, ref_pressure=atm.p_bottom)
model = F.unbinned(F.make(calc=calc, atm=atm), calc); edges = store.coarse_edges(model.lam, 1)
W = np.clip(np.minimum(edges[1:], b1[:, None]) - np.maximum(edges[:-1], b0[:, None]), 0, None)      # overlap of every point with every bin
assert np.allclose(W.sum(1), b1 - b0, rtol=1e-9); W /= W.sum(1, keepdims=True); Wj = jnp.asarray(W, jnp.float32)

@partial(jax.jit, static_argnums=0)
def binned(cfg_, data, template, W_, v):
    """(depth in the bins, unbound) for v = names. The mean is taken out before the average: float32."""
    m = model._replace(cfg=cfg_, data=data, template=template); out = fm._transit_depths_only(cfg_, data, F._inputs(m, v[0], v[1:1 + K], v[1 + K], v[2 + K], v[3 + K], cfg.t_star))
    d = out[:-2]; c = d.mean(); return c + W_ @ (d - c), out[-2] > 0

@partial(jax.jit, static_argnums=0)
def loglike(cfg_, data, template, W_, y, s, v):
    d, unbound = binned(cfg_, data, template, W_, v); return jnp.where(unbound, REJECT_J, -0.5 * jnp.sum(((d - y) / s) ** 2))

@partial(jax.jit, static_argnums=0)
def loglikes(cfg_, data, template, W_, y, s, V): return jax.lax.map(lambda v: loglike(cfg_, data, template, W_, y, s, v), V)

REJECT_J = jnp.float32(-1e30); fixed = (model.cfg, model.data, model.template, Wj); f32 = lambda x: jnp.asarray(x, jnp.float32)

def data_of(i):
    d, unbound = binned(*fixed, f32(truth[i])); assert not unbound
    clean = np.asarray(d, float); return clean, clean + sigma * np.random.default_rng([98, 9, int(i)]).normal(size=len(b0))

def choose():
    picked, T = [], truth[:, 0]; cuts = np.linspace(low[0], high[0], a.n + 1)
    for t0, t1 in zip(cuts, cuts[1:]):
        for i in np.where((T >= t0) & (T < t1))[0]:
            v = store.rebin(np.array(meta["edges_um"]), (pilot["offset"][i] + pilot["step"][i] * pilot["depth"][i].astype(float))[None], b0, b1)[0]; w = sigma ** -2 / (sigma ** -2).sum()
            if np.sqrt((((v - (v * w).sum()) / sigma) ** 2).sum()) > SN_MIN: picked.append((int(i), v)); break
        else: raise RuntimeError(f"no planet with S/N > {SN_MIN} in T = {t0:.0f}-{t1:.0f} K")
    return picked

t = time.perf_counter(); picked = choose(); first = picked[0][0]; clean, y = data_of(first); print(f"{a.layout}: {len(b0)} bins, {len(model.lam)} wavelengths, {len(names)} free parameters; planets {[p[0] for p in picked]}; first spectrum after {time.perf_counter() - t:.0f} s (compiling)")
for i, v in picked:                                                            # the same planet as in the pilot, and exact bins
    c = data_of(i)[0]; full = np.asarray(F.depths(model, truth[i, :1], truth[i:i + 1, 1:1 + K], *truth[i:i + 1, 1 + K:].T, cfg.t_star)[0], float); exact = store.rebin(edges, full, b0, b1)[0]
    e1, e2 = np.abs((c - exact) / sigma).max(), np.abs((c - v) / sigma).max(); print(f"  planet {i}: against store.rebin {e1:.4f} sigma, against the stored R = 5,000 pilot {e2:.3f} sigma"); assert e1 < .01 and e2 < .2
rng = np.random.default_rng(1); V = rng.uniform(low, high, (256, len(low))); one = partial(loglike, *fixed, f32(y), f32(sigma)); one(f32(V[0])).block_until_ready()
t = time.perf_counter(); L1 = np.array([float(one(f32(v))) for v in V]); single = (time.perf_counter() - t) / len(V) * 1e3
many = partial(loglikes, *fixed, f32(y), f32(sigma)); many(f32(V)).block_until_ready(); t = time.perf_counter(); L2 = np.asarray(many(f32(V))); batch = (time.perf_counter() - t) / len(V) * 1e3
assert np.allclose(L1, L2, rtol=1e-3) and np.isfinite(L1).all(); print(f"one likelihood: {single:.2f} ms alone, {batch:.2f} ms in a batch of 256 (one after the other on the GPU)", flush=True)
if a.speed_only: raise SystemExit

for i, _ in picked if a.only is None else picked[a.only:a.only + 1]:
    f = a.out / f"{a.layout}_planet{i}_live{a.nlive}_seed{a.seed}.npz"
    if f.exists() and bool(np.load(f)["finished"]): print(f"{f.name}: done before"); continue
    clean, y = data_of(i); one = partial(loglike, *fixed, f32(y), f32(sigma)); count = dict(calls=0, bad=0, rejected=0); t0 = time.perf_counter()

    def lnl(v):
        x = float(one(f32(v))); count["calls"] += 1
        if count["calls"] % 25000 == 0: print(f"  {count['calls']} calls, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        if not np.isfinite(x): count["bad"] += 1; return REJECT
        if x <= -1e29: count["rejected"] += 1; return REJECT
        return x
    s = dynesty.NestedSampler(lnl, lambda u: low + (high - low) * u, len(low), bound="multi", nlive=a.nlive, rstate=np.random.default_rng(a.seed))
    s.run_nested(maxcall=a.maxcall, print_progress=False); sec = time.perf_counter() - t0; r = s.results; p = r.importance_weights(); n_eff = 1 / (p ** 2).sum()
    finished = a.maxcall is None or int(np.sum(r.ncall)) < a.maxcall; q = np.array([p[r.samples[:, k] < truth[i, k]].sum() for k in range(len(low))])
    order = np.argsort(r.samples, 0); quant = np.array([np.interp([.16, .5, .84], np.cumsum(p[order[:, k]]), r.samples[order[:, k], k]) for k in range(len(low))])
    np.savez(f, finished=finished, samples=r.samples, weights=p, logl=r.logl, logz=r.logz[-1], logzerr=r.logzerr[-1], truth=truth[i], names=names, y=y, clean=clean, sigma=sigma, lo=b0, hi=b1, seconds=sec, calls=count["calls"], quantile_of_truth=q)
    print(f"planet {i}: {'finished' if finished else 'UNFINISHED (maxcall), posterior not usable'}, {sec / 60:.1f} min, {count['calls']} likelihoods ({sec / count['calls'] * 1e3:.2f} ms each), {count['rejected']} unbound, {count['bad']} not finite, "
          f"{r.niter} iterations, {n_eff:.0f} effective samples, ln Z = {r.logz[-1]:.1f} +- {r.logzerr[-1]:.1f}, best chi2 {-2 * r.logl.max():.0f}, at the truth {(((clean - y) / sigma) ** 2).sum():.0f} ({len(b0)} bins)")
    for k, n in enumerate(names if finished else []): print(f"  {n:9s} truth {truth[i, k]:8.2f}   median {quant[k, 1]:8.2f}  68 % {quant[k, 0]:8.2f} to {quant[k, 2]:8.2f}   truth at quantile {q[k]:.2f}")
    sys.stdout.flush()
