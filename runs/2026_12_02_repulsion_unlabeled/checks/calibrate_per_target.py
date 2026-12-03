"""
Slice 008 (2026-12-03, no training): calibration of the per-target kernel (train.repulsion_kernel = "per_target").
- h0_d per target d = median over validation spectra of the mean pairwise (mu_id - mu_jd)^2 (standardized units), slice 006 beta = 0 runs
  of the region (seeds 0-2, mean), as h0 in reference.py but per target;
- the gradient ratio q per unit beta, as in calibrate_beta.py (trained slice 006 beta = 0 ensemble, seed 0, unlabeled points), for
  h = 1 and 10 x h0_d; beta = target / q for target ratios 0.3 / 1 / 3 %. For comparison the per-spectrum kernel at h0 (the setting
  hot_A_b3e4_h1 ran at beta 3e4).
Writes out/checks/calibration_per_target_<region>.json. Run from the repo root (CPU is fine):
    JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python runs/2026_12_02_repulsion_unlabeled/checks/calibrate_per_target.py [--region hot]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_beta import REGIONS, measure  # noqa: E402

from source_jax.data import load_dataset  # noqa: E402
from source_jax.train import TrainConfig, load_ensemble  # noqa: E402

RATIOS = (0.003, 0.01, 0.03)


def h0_per_target(region: str, data) -> np.ndarray:
    sd = np.sqrt(data.scaler.var)
    out = []
    for s in (0, 1, 2):
        pv = np.load(f"runs/2026_11_26_hold_out/out/{region}_b0_seed{s}/predictions_val.npz")
        mu = (pv["predictions"][..., 0].astype(np.float64) - data.scaler.mean) / sd  # [M, N, T]
        m = mu.shape[0]
        iu = np.triu_indices(m, 1)
        d2 = (mu[:, None] - mu[None]) ** 2  # [M, M, N, T]
        out.append(np.median(d2[iu].mean(0), axis=0))  # [T]
    return np.mean(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="hot")
    ap.add_argument("--batches", type=int, default=20)
    args = ap.parse_args()
    data = load_dataset(split="grouped", n_bins=52, holdout=REGIONS[args.region])
    h0d = h0_per_target(args.region, data)
    h0 = json.loads((HERE / "out/checks/reference.json").read_text())[args.region]["h0"]
    print(f"{args.region}: h0_d = {np.array2string(h0d, precision=3)} (sum {h0d.sum():.3g}; per-spectrum h0 {h0:.3g})", flush=True)
    models, states, _ = load_ensemble(Path(f"runs/2026_11_26_hold_out/out/{args.region}_b0_seed0"))
    out = dict(region=args.region, h0_d=h0d.tolist(), h0=h0, ratios=RATIOS, results=[])
    runs = [("per_target", m, [float(m * v) for v in h0d]) for m in (1, 10)] + [("per_spectrum", 1, h0)]
    for kernel, mult, bw in runs:
        cfg = TrainConfig(n_members=10, beta=1.0, repulsion_kernel=kernel, repulsion_points="unlabeled", bandwidth=bw)
        r = measure(models, states, data, cfg, args.batches, np.random.default_rng(0))
        r["beta"] = {f"{t:g}": t / r["q"] for t in RATIOS}
        r.update(kernel=kernel, h_mult=mult, bandwidth=bw)
        out["results"].append(r)
        print(f"{kernel:12s} h = {mult:2d} h0: q = {r['q']:.3g}  beta(0.3/1/3 %) = " + ", ".join(f"{b:.3g}" for b in r["beta"].values()),
              flush=True)
    p = HERE / f"out/checks/calibration_per_target_{args.region}.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
