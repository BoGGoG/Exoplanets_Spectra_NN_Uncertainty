"""
Pulls of the trained slice 002 members (beta0_seed0) with dropout / batch BatchNorm on and off. No training, CPU.
Run from the repo root: JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_24_nodropout/checks/dropout_modes.py
Writes out/checks/dropout_modes.json (standardized units, 8,192 random spectra of train and val, 10 members) and
out/checks/dropout_pulls.npz (validation pulls [member, spectrum, target] with dropout off / on, for the pull histograms of the notes).
"""
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import source_jax.models.cnn as cnn
from source_jax.data import load_dataset
from source_jax.train import ensemble_forward, load_ensemble

RUN = Path("runs/2026_11_11_jax_ensemble/out/beta0_seed0")
OUT = Path("runs/2026_11_24_nodropout/out/checks")
OUT.mkdir(parents=True, exist_ok=True)
MODES = {"evaluation (dropout off)": (0, 0), "batch BatchNorm": (0, 1), "dropout on": (1, 0), "dropout on + batch BatchNorm": (1, 1)}

models, states = load_ensemble(RUN)[:2]
data = load_dataset()
N, rng = 8192, np.random.default_rng(0)
drop0, bn0 = cnn._dropout, cnn.BatchNorm1d.__call__
M = jax.tree_util.tree_leaves(eqx.filter(models, eqx.is_array))[0].shape[0]
res, pulls = [], {}
for split, (X, Y) in {"train": (data.x_train, data.y_train), "val": (data.x_val, data.y_val)}.items():
    i = rng.permutation(len(X))[:N]
    X, Y = jnp.asarray(X[i]), np.asarray(Y[i], dtype=np.float64)
    for mode, (d, b) in MODES.items():
        cnn._dropout = lambda x, p, key, inf, d=d: drop0(x, p, key, not d)
        cnn.BatchNorm1d.__call__ = lambda self, x, st, inf, b=b: bn0(self, x, st, not b)
        f = eqx.filter_jit(lambda m, s, x, k: ensemble_forward(m, s, x, k, inference=False)[:2])
        mu, s2 = [], []
        for n in range(0, N, 32):
            a, v = f(models, states, X[n:n + 32], jax.random.split(jax.random.PRNGKey(n), M))
            mu.append(np.asarray(a)); s2.append(np.asarray(v))
        mu, s2 = np.concatenate(mu, 1).astype(np.float64)[:10], np.concatenate(s2, 1).astype(np.float64)[:10]
        e = mu - Y
        pull = e / np.sqrt(s2)
        res.append(dict(split=split, mode=mode, pull_std=pull.std((0, 1)).tolist(), cov68=(abs(pull) < 1).mean((0, 1)).tolist(),
                        rmse=np.sqrt((e**2).mean((0, 1))).tolist(), nll=float((0.5 * (pull**2 + np.log(s2))).sum(-1).mean())))
        if split == "val" and b == 0:
            pulls["on" if d else "off"] = pull.astype(np.float32)
        print(res[-1], flush=True)
(OUT / "dropout_modes.json").write_text(json.dumps(res, indent=1))
np.savez_compressed(OUT / "dropout_pulls.npz", **pulls)
