"""
Slice 008, stage 1 (no training): ratio of the repulsion gradient to the NLL gradient, per unit beta,

    q = (1 / N_train) |grad R| / |grad NLL|      (global norm per member, before clipping; median over members and batches)

so that beta = target / q gives a ratio "target" (1 %, 10 %, 100 %). Measured
- on the trained slice 006 beta = 0 ensemble of the region (seed 0): the spread at which the force acts at the end of training;
- at the initialisation of seed 0 (members far apart: with a fixed bandwidth the force is ~0 there; for information).
Arms: A (unlabeled ood_val inputs), A0 (the training batch), both with the per-spectrum kernel in mu space, h in {1, 10, 100} x h0
(h0 from reference.json). Writes out/checks/calibration.json. Run from the repo root:
    PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python runs/2026_12_02_repulsion_unlabeled/checks/calibrate_beta.py [--region hot] [--batches 20]
"""
import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from source_jax.data import load_dataset
from source_jax.models.cnn import CNNConfig, trainable_filter
from source_jax.train import TrainConfig, gradient_norms, init_ensemble, load_ensemble

jax.config.update("jax_default_matmul_precision", "highest")
HERE = Path(__file__).resolve().parents[1]
REGIONS = {"hot": {"label": "planet_temp", "low": 2000, "high": 1e9}, "band": {"label": "planet_temp", "low": 1000, "high": 1200}}
TARGETS = (0.01, 0.1, 1.0)


def measure(models, states, data, cfg, n_batches, rng):
    params, static = eqx.partition(models, trainable_filter(models))
    f = eqx.filter_jit(lambda p, x, y, k, xr: gradient_norms(p, static, states, x, y, k, cfg, xr))
    qs, g_nll_all, g_rep_all = [], [], []
    for _ in range(n_batches):
        idx = rng.choice(len(data.x_train), cfg.batch_size, replace=False)
        ridx = rng.choice(len(data.x_ood_val), cfg.batch_size, replace=False)
        x, y = jnp.asarray(data.x_train[idx]), jnp.asarray(data.y_train[idx])
        xr = jnp.asarray(data.x_ood_val[ridx]) if cfg.repulsion_points == "unlabeled" else None
        keys = jax.random.split(jax.random.PRNGKey(int(rng.integers(1 << 30))), cfg.n_members)
        g_nll, g_rep = (np.asarray(a) for a in f(params, x, y, keys, xr))
        qs.append(g_rep / len(data.x_train) / g_nll)
        g_nll_all.append(g_nll)
        g_rep_all.append(g_rep)
    q = float(np.median(np.concatenate(qs)))
    return dict(q=q, beta={f"{t:g}": (t / q if q > 0 else float("inf")) for t in TARGETS},
                g_nll_median=float(np.median(g_nll_all)), g_rep_median=float(np.median(g_rep_all)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="hot")
    ap.add_argument("--batches", type=int, default=20)
    args = ap.parse_args()
    ref = json.loads((HERE / "out/checks/reference.json").read_text())[args.region]
    h0 = ref["h0"]
    data = load_dataset(split="grouped", n_bins=52, holdout=REGIONS[args.region])
    trained = load_ensemble(Path(f"runs/2026_11_26_hold_out/out/{args.region}_b0_seed0"))
    model_cfg = trained[2]["model_cfg"]
    model_cfg = CNNConfig.from_dict(model_cfg)
    init = init_ensemble(model_cfg, 10, jax.random.split(jax.random.PRNGKey(0))[0])
    out = dict(region=args.region, h0=h0, n_train=len(data.x_train), targets=TARGETS, results=[])
    for state_name, (models, states) in (("trained", trained[:2]), ("init", init)):
        for points in ("unlabeled", "batch"):
            for mult in (1, 10, 100):
                cfg = TrainConfig(n_members=10, beta=1.0, repulsion_kernel="per_spectrum", repulsion_points=points,
                                  bandwidth=mult * h0)
                r = measure(models, states, data, cfg, args.batches, np.random.default_rng(0))
                r.update(state=state_name, points=points, h_mult=mult)
                out["results"].append(r)
                print(f"{state_name:7s} {points:9s} h={mult:3d} h0: q = {r['q']:.3g}  |gNLL| {r['g_nll_median']:.3g} "
                      f"|gR| {r['g_rep_median']:.3g}  beta(1/10/100 %) = "
                      + ", ".join(f"{b:.3g}" for b in r["beta"].values()), flush=True)
    p = HERE / f"out/checks/calibration_{args.region}.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
