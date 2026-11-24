"""
Member spread and kernel bandwidth seen by the repulsion, with dropout on (training mode) and off, for slice 002 ensembles
and (if finished) slice 005 ensembles. No training, CPU.
Run from the repo root: JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_24_nodropout/checks/kernel_spread.py
Writes out/checks/kernel_spread.json (standardized units, first 2,048 validation spectra, batches of 32).
"""
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from source_jax.data import load_dataset
from source_jax.repulsion import median_bandwidth, pairwise_sq_dists, repulsion_features
from source_jax.train import ensemble_forward, load_ensemble

OUT = Path("runs/2026_11_24_nodropout/out/checks")
OUT.mkdir(parents=True, exist_ok=True)
RUNS = {"dropout 0.1": "runs/2026_11_11_jax_ensemble/out/beta0_seed0", "no dropout": "runs/2026_11_24_nodropout/out/beta0_seed0"}
data = load_dataset()
X, Y = jnp.asarray(data.x_val[:2048]), jnp.asarray(data.y_val[:2048])
res = []
for label, run in RUNS.items():
    m, s = load_ensemble(Path(run))[:2]
    for inf in (True, False):
        f = eqx.filter_jit(lambda x, k: ensemble_forward(m, s, x, k, inference=inf)[:2])
        mus, h = [], {k: [] for k in ("mu", "mu_logs2", "loglik")}
        for n in range(0, 2048, 32):
            mu, s2 = f(X[n:n + 32], jax.random.split(jax.random.PRNGKey(n), 10))
            mus.append(np.asarray(mu))
            for sp in h:
                feat = repulsion_features(mu, s2, Y[n:n + 32], sp)
                h[sp].append(float(median_bandwidth(pairwise_sq_dists(feat, feat))))
        res.append(dict(run=label, mode="evaluation" if inf else "training mode", median_std=np.median(np.concatenate(mus, 1).std(0), 0).tolist(),
                        h={k: float(np.median(v)) for k, v in h.items()}))
        print(res[-1], flush=True)
(OUT / "kernel_spread.json").write_text(json.dumps(res, indent=1))
