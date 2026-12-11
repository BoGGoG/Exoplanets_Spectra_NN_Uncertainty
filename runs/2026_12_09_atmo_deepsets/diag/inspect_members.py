"""Inside the members: weight norms, rho input h, outputs on validation spectra; healthy (best_raw) vs now (ckpt)."""
# Run from the worktree root: JAX_PLATFORMS=cpu PYTHONPATH=runs/2026_12_09_atmo_deepsets/out_code_step3 $JPY runs/2026_12_09_atmo_deepsets/diag/inspect_members.py runs/2026_12_09_atmo_deepsets/out_g_s0 random
import json, sys, tomllib
from pathlib import Path
import equinox as eqx, jax, jax.numpy as jnp, numpy as np, optax
from source_jax.atmo import train as T, generator as G
from source_jax.binning.model import SetConfig
from source_jax.binning.train0a import init_ensemble

out = Path(sys.argv[1]); layout_set = sys.argv[2]
cfg = tomllib.loads((out.parent / "config.toml").read_text())
scfg = T.atmo_set_config(SetConfig(**cfg["model"]))
tcfg = T.AtmoTrainConfig(**{**cfg["train"], "layout_set": layout_set, "n_val": 512})
like = init_ensemble(scfg, 5, jax.random.PRNGKey(0))
opt = optax.adamw(T.make_schedule(tcfg), weight_decay=tcfg.weight_decay)
ost = opt.init(eqx.filter(like, eqx.is_inexact_array))
st = json.loads((out / "ckpt/state.json").read_text())
now, ost_now, _ = eqx.tree_deserialise_leaves(out / "ckpt" / st["file"], (like, ost, eqx.filter(like, eqx.is_inexact_array)))
best = eqx.tree_deserialise_leaves(out / "best_raw.eqx", like)
val = T.validation_set(G.make(), tcfg)
m0, s0 = T.prior_moments_f32()
z = (val["theta"] - m0) / s0
X = [jnp.asarray(val[k], jnp.float32) for k in ("LO", "HI", "y", "sigma")] + [jnp.asarray(val["M"])]

def member(models, k):
    return jax.tree_util.tree_map(lambda a: a[k] if eqx.is_array(a) else a, models)

for tag, models in (("best", best), ("now", now)):
    print(f"--- {out.name} {tag}")
    for k in range(5):
        m = member(models, k)
        h = jax.vmap(m.summary)(*X)
        mu, L = jax.vmap(m)(*X)
        h, mu, L = (np.asarray(a, np.float64) for a in (h, mu, L))
        d = np.diagonal(L, axis1=1, axis2=2)
        wn = [float(jnp.linalg.norm(l.weight)) for l in m.phi.layers] + [float(jnp.linalg.norm(l.weight)) for l in m.rho.layers]
        bmax = max(float(jnp.max(jnp.abs(l.bias))) for l in list(m.phi.layers) + list(m.rho.layers))
        print(f" m{k}: |h| max {np.abs(h).max():8.3g} sd(h) {h.std(0).mean():7.3g} | mu sd across spectra {mu.std(0).mean():8.3g} |mu| max {np.abs(mu).max():8.3g}"
              f" | diag L median {np.median(d):8.3g} min {d.min():8.3g} | rmse {np.sqrt(np.mean((mu - z) ** 2)):8.3g}"
              f" | W norms {[round(v, 1) for v in wn]} bias max {bmax:.3g}")
# Adam second moments per member (how large the clipped gradients made v)
adam = [s for s in jax.tree_util.tree_leaves(ost_now, is_leaf=lambda x: isinstance(x, optax.ScaleByAdamState)) if isinstance(s, optax.ScaleByAdamState)][0]
vs = jax.tree_util.tree_leaves(eqx.filter(adam.nu, eqx.is_inexact_array))
for k in range(5):
    print(f" adam nu m{k}: median {np.median(np.concatenate([np.ravel(np.asarray(v[k])) for v in vs])):.3g}  max {max(float(jnp.max(v[k])) for v in vs):.3g}")
