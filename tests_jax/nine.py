"""Small made-up nine-gas database and networks for the tests of slice 019 (no files needed)."""

import numpy as np

from source_jax.binning.model import SetConfig
from source_jax.platon_sim import batches as B
from source_jax.platon_sim import store
from source_jax.platon_sim import train as T

NAMES = ("T", *(f"log_{g}" for g in ("H2O", "CO2", "CH4", "CO", "NH3", "HCN", "SO2", "C2H2", "CS2")))
ENCODERS = ("settransformer", "deepsets", "gru", "lstm")
SMALL = dict(n_freq=4, phi_width=16, phi_depth=1, code_dim=8, rho_width=16, rho_depth=1, precision_feats=True, d_model=16, n_heads=2, n_layers=1, n_seeds=2,
             asinhc_centre=6.0, asinhc_scale=2.0, loga_centre=-9.0, loga_scale=2.0)


def database(n=60, seed=0, cells=400):
    rng = np.random.default_rng([19, seed])
    low, high = np.array([300.0, *[-9.0] * 9]), np.array([3000.0, *[-3.0] * 9])
    u = rng.random((n, 10))
    edges = np.geomspace(0.2, 29.01, cells + 1)
    x = np.log(edges[:-1])
    depth = np.exp(rng.normal(-5, 1, (n, 1))) * (1 + 0.05 * sum(u[:, k:k + 1] * np.sin((k + 1) * x + k) for k in range(10)))
    return B.Database(*store.pack(depth.astype(np.float32)), low + u * (high - low), edges, NAMES, low, high, dict(config=dict(n=n, seed=seed), platon_commit="test", n=n))


def model_config(encoder="deepsets", **kw):
    return T.set_config(SetConfig(**{**SMALL, "encoder": encoder, **kw}), 10, (0.2, 29.01))
