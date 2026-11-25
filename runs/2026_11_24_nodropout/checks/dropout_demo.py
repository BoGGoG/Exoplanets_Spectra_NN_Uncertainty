"""
Illustration data for the slides "Guilty" and "And it fooled the repulsion": the trained slice 002 members (beta0_seed0, dropout 0.1)
with dropout off and on (BatchNorm as in evaluation). No training, CPU.
Run from the repo root: JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_24_nodropout/checks/dropout_demo.py
Writes out/checks/dropout_demo.npz, original units:
  err_off, err_on, sig_off, sig_on: errors mu - y and claimed sigma [10 members, 4096 validation spectra, 6 targets];
  one_off [10, 6], one_on [10, 200, 6]: mu for a single spectrum, dropout off and 200 dropout passes, one_y [6], one_row.
The single spectrum is the one whose ratio (dropout noise / member spread), median over the targets, is closest to the median over 256 spectra.
"""
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import source_jax.models.cnn as cnn
from source_jax.data import load_dataset
from source_jax.train import ensemble_forward, load_ensemble

RUN, OUT = Path("runs/2026_11_11_jax_ensemble/out/beta0_seed0"), Path("runs/2026_11_24_nodropout/out/checks")
models, states = load_ensemble(RUN)[:2]
data = load_dataset()
M = jax.tree_util.tree_leaves(eqx.filter(models, eqx.is_array))[0].shape[0]
drop0, bn0 = cnn._dropout, cnn.BatchNorm1d.__call__
cnn.BatchNorm1d.__call__ = lambda self, x, st, inf: bn0(self, x, st, True)
fwd = {}
for name, off in (("off", True), ("on", False)):
    cnn._dropout = lambda x, p, key, inf, off=off: drop0(x, p, key, off)
    fwd[name] = eqx.filter_jit(lambda x, k: ensemble_forward(models, states, x, k, inference=False)[:2])
    fwd[name](jnp.asarray(data.x_val[:32]), jax.random.split(jax.random.PRNGKey(0), M))  # compile now: the patch is read while tracing
scale, mean = data.scaler.scale, data.scaler.mean


def run(name, x, seed):
    mu, s2 = [], []
    for n in range(0, len(x), 32):
        a, v = fwd[name](jnp.asarray(x[n:n + 32]), jax.random.split(jax.random.PRNGKey(seed + n), M))
        mu.append(np.asarray(a)); s2.append(np.asarray(v))
    return np.concatenate(mu, 1)[:10].astype(np.float64), np.concatenate(s2, 1)[:10].astype(np.float64)


out = {}
i = np.random.default_rng(0).permutation(len(data.x_val))[:4096]
X, Y = data.x_val[i], data.y_val[i].astype(np.float64)
for name in ("off", "on"):
    mu, s2 = run(name, X, 0)
    out[f"err_{name}"], out[f"sig_{name}"] = ((mu - Y) * scale).astype(np.float32), (np.sqrt(s2) * scale).astype(np.float32)
# how much does dropout move one network, compared with the differences between the networks?
x = X[:256]
off = run("off", x, 0)[0]
on = np.stack([run("on", x, 10_000 * (k + 1))[0] for k in range(40)])  # [pass, member, spectrum, target]
ratio = on.std(0).mean(0) / off.std(0, ddof=1)
r = np.median(ratio, 1)
row = int(np.argmin(np.abs(r - np.median(r))))
print("noise / member spread, median over spectra:", np.median(ratio, 0).round(2), "chosen row", row, ratio[row].round(2))
rep = np.repeat(x[row:row + 1], 32, 0)
one = np.concatenate([run("on", rep, 777 + 100_000 * k)[0] for k in range(7)], 1)[:, :200]  # every copy in a batch has its own mask?
out.update(one_off=off[:, row] * scale + mean, one_on=one * scale + mean, one_y=Y[row] * scale + mean, one_row=int(i[row]), noise_ratio=np.median(ratio, 0))
print("unique passes:", len(np.unique(one[0, :, 0].round(7))))
for t in range(6):
    e0, e1 = out["err_off"][..., t], out["err_on"][..., t]
    print(t, "median |err| off/on", np.median(abs(e0)), np.median(abs(e1)), "median sigma off/on", np.median(out["sig_off"][..., t]), np.median(out["sig_on"][..., t]), "pull", (e0 / out["sig_off"][..., t]).std(), (e1 / out["sig_on"][..., t]).std())
np.savez_compressed(OUT / "dropout_demo.npz", **out)
