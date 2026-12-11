"""Diagnosis of the step3 divergence: draw training batches exactly like the trainer, score them with a model, and characterise the
# Run from the worktree root: JAX_PLATFORMS=cpu PYTHONPATH=runs/2026_12_09_atmo_deepsets/out_code_step3 $JPY runs/2026_12_09_atmo_deepsets/diag/scan.py runs/2026_12_09_atmo_deepsets/out_g_s0 best_raw 200 random
spectra with the largest per-spectrum NLL. Usage: scan.py RUN_OUT WHICH(best_raw|ckpt) N_BATCHES LAYOUT_SET"""
import json, sys
from pathlib import Path
import equinox as eqx, jax, jax.numpy as jnp, numpy as np, optax
from source_jax.atmo import train as T, generator as G
from source_jax.binning.model import SetConfig, gaussian_nll
from source_jax.binning.train0a import ensemble_apply, init_ensemble

out, which, nb, layout_set = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
import tomllib
cfg = tomllib.loads((out.parent / "config.toml").read_text())
scfg = T.atmo_set_config(SetConfig(**cfg["model"]))
tcfg = T.AtmoTrainConfig(**{**cfg["train"], "layout_set": layout_set})
like = init_ensemble(scfg, 5, jax.random.PRNGKey(0))
if which == "ckpt":
    st = json.loads((out / "ckpt/state.json").read_text())
    opt = optax.adamw(T.make_schedule(tcfg), weight_decay=tcfg.weight_decay)
    ost = opt.init(eqx.filter(like, eqx.is_inexact_array))
    models, _, _ = eqx.tree_deserialise_leaves(out / "ckpt" / st["file"], (like, ost, eqx.filter(like, eqx.is_inexact_array)))
else:
    models = eqx.tree_deserialise_leaves(out / f"{which}.eqx", like)
gen = G.make(); m0, s0 = T.prior_moments_f32()
pool = T.AtmoPool.build(np.random.default_rng(4000), 20000, r_range=(0.5, 100.0), layout_set=layout_set)
rng = np.random.default_rng(7)

@eqx.filter_jit
def score(models, LO, HI, Y, S, M, Z):
    mu, L = ensemble_apply(models, LO, HI, Y, S, M)
    nll = jax.vmap(jax.vmap(gaussian_nll), in_axes=(0, 0, None))(mu, L, Z)
    c = jnp.sum(jnp.where(M, Y, 0), 1) / jnp.sum(M, 1)
    return nll, jnp.max(jnp.abs(mu), -1), jnp.min(jnp.diagonal(L, axis1=-2, axis2=-1), -1), c

rows = []
for i in range(nb):
    g = pool.choose(rng)
    LO, HI, Y, S, M, Z = pool.batch(gen, g, jax.random.PRNGKey(10_000 + i), 256, jnp.asarray(m0), jnp.asarray(s0))
    nll, amu, dmin, c = (np.asarray(a, np.float64) for a in score(models, LO, HI, Y, S, M, Z))
    Mn = np.asarray(M); Yn = np.asarray(Y); Sn = np.asarray(S)
    for b in range(256):
        m = Mn[b]
        rows.append(dict(nll=nll[:, b], amu=amu[:, b], dmin=dmin[:, b], c=c[b], n=int(m.sum()), ymin_c=float(Yn[b, m].min() / c[b]),
                         ymax_c=float(Yn[b, m].max() / c[b]), sc_min=float(Sn[b, m].min() / abs(c[b])), sc_max=float(Sn[b, m].max() / abs(c[b])),
                         z=np.asarray(Z[b])))
N = len(rows)
nll = np.array([r["nll"] for r in rows])                     # [N, 5]
c = np.array([r["c"] for r in rows]); n = np.array([r["n"] for r in rows])
yminc = np.array([r["ymin_c"] for r in rows]); ymaxc = np.array([r["ymax_c"] for r in rows]); scmax = np.array([r["sc_max"] for r in rows])
print(f"{out.name} {which} layouts={layout_set}: {N} spectra")
print("per-member NLL quantiles 50/99/99.9/99.99/max:")
for k in range(5):
    q = np.quantile(nll[:, k], [0.5, 0.99, 0.999, 0.9999]); print(f"  m{k}: " + " ".join(f"{v:9.3g}" for v in q) + f"  max {np.nanmax(nll[:, k]):.3g}  nonfinite {np.sum(~np.isfinite(nll[:, k]))}")
worst = np.nanmax(np.where(np.isfinite(nll), nll, 1e30), 1)
bad = worst > 1e3
print(f"spectra with some member NLL > 1e3: {bad.sum()} ({bad.mean():.2%})")
print(f"c <= 0: all {np.mean(c <= 0):.4%} | among bad {np.mean(c[bad] <= 0) if bad.any() else 0:.2%}")
for name, v in (("n bins", n), ("min y/c", yminc), ("max y/c", ymaxc), ("max sigma/|c|", scmax), ("c", c)):
    qa = np.quantile(v, [0.01, 0.5, 0.99]); qb = np.quantile(v[bad], [0.01, 0.5, 0.99]) if bad.sum() > 2 else [np.nan] * 3
    print(f"  {name:14s} all 1/50/99%: {qa[0]:9.3g} {qa[1]:9.3g} {qa[2]:9.3g} | bad: {qb[0]:9.3g} {qb[1]:9.3g} {qb[2]:9.3g}")
order = np.argsort(-worst)[:12]
print("worst spectra: worst NLL, member, n, c, min y/c, max y/c, max sigma/|c|, max|mu| of that member, min diag L, true z")
for i in order:
    r = rows[i]; k = int(np.nanargmax(np.where(np.isfinite(r['nll']), r['nll'], 1e30)))
    print(f"  {worst[i]:9.3g} m{k} n={r['n']:3d} c={r['c']:+.2e} y/c [{r['ymin_c']:+8.2f},{r['ymax_c']:+8.2f}] s/|c| {r['sc_max']:8.3g} |mu| {r['amu'][k]:9.3g} dmin {r['dmin'][k]:.3g} z {np.round(r['z'], 1).tolist()}")
