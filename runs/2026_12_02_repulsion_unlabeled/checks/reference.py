"""
Slice 008, stage 1 (no training): from the slice 006 beta = 0 runs ({hot,band}_b0_seed{0,1,2}),
- h0 = median over validation spectra of the mean pairwise |mu_i - mu_j|^2 (standardized units, 6 targets), per region;
- the beta = 0 reference of the rules: val member NLL (best), val RMSE (ensemble mean, members), and on ood_test w, median sigma_stat, RMSE
  (mean and range over the seeds).
Writes runs/2026_12_02_repulsion_unlabeled/out/checks/reference.json. Run from the repo root (CPU):
    JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python runs/2026_12_02_repulsion_unlabeled/checks/reference.py
"""
import json
from pathlib import Path

import numpy as np

from source_jax.data import load_dataset
from source_jax.eval.holdout import ensemble_stats

HO = Path("runs/2026_11_26_hold_out/out")
OUT = Path("runs/2026_12_02_repulsion_unlabeled/out/checks")
REGIONS = {"hot": {"label": "planet_temp", "low": 2000, "high": 1e9}, "band": {"label": "planet_temp", "low": 1000, "high": 1200}}


def mean_pair_d2(mu):
    """mu [M, N, D] -> [N] mean over i < j of |mu_i - mu_j|^2."""
    m = mu.shape[0]
    iu = np.triu_indices(m, 1)
    d2 = ((mu[:, None] - mu[None]) ** 2).sum(-1)  # [M, M, N]
    return d2[iu].mean(0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for region, ho in REGIONS.items():
        data = load_dataset(split="grouped", n_bins=52, holdout=ho)
        sd = np.sqrt(data.scaler.var)
        per_seed = []
        for s in (0, 1, 2):
            run = HO / f"{region}_b0_seed{s}"
            meta = json.loads((run / "meta.json").read_text())
            pv, pt = np.load(run / "predictions_val.npz"), np.load(run / "predictions_ood_test.npz")
            mu_std = (pv["predictions"][..., 0].astype(np.float64) - data.scaler.mean) / sd
            yv = pv["labels"].astype(np.float64)
            st_v, st_t = ensemble_stats(pv["predictions"], yv), ensemble_stats(pt["predictions"], pt["labels"])
            per_seed.append(dict(
                h0=float(np.median(mean_pair_d2(mu_std))),
                val_nll=float(np.mean(meta["best_val_nll"])),
                val_rmse=st_v["rmse"].tolist(),
                member_val_rmse=np.sqrt(((pv["predictions"][..., 0] - yv[None]) ** 2).mean(1)).tolist(),
                w_val=st_v["w"].tolist(),
                ood_w=st_t["w"].tolist(), ood_sig_stat=st_t["sig_stat"].tolist(), ood_rmse=st_t["rmse"].tolist(),
                ood_cov68=st_t["cov68"].tolist(), ood_pull_mean=st_t["pull_tot_mean"].tolist(),
            ))
        agg = lambda k: np.array([p[k] for p in per_seed])  # noqa: E731
        members = np.concatenate([np.asarray(p["member_val_rmse"]) for p in per_seed])
        res[region] = dict(
            h0=float(np.mean(agg("h0"))), h0_seeds=agg("h0").tolist(),
            val_nll=float(agg("val_nll").mean()), val_nll_range=float(np.ptp(agg("val_nll"))),
            val_rmse=agg("val_rmse").mean(0).tolist(),
            member_val_rmse_median=np.median(members, 0).tolist(),
            w_val=agg("w_val").mean(0).tolist(),
            ood_w=agg("ood_w").mean(0).tolist(), ood_w_seeds=agg("ood_w").tolist(),
            ood_sig_stat=agg("ood_sig_stat").mean(0).tolist(), ood_sig_stat_range=np.ptp(agg("ood_sig_stat"), 0).tolist(),
            ood_rmse=agg("ood_rmse").mean(0).tolist(), ood_cov68=agg("ood_cov68").mean(0).tolist(),
            ood_pull_mean=agg("ood_pull_mean").mean(0).tolist(),
            n_ood_test=int(len(data.x_ood_test)), n_ood_val=int(len(data.x_ood_val)), n_train=int(len(data.x_train)),
        )
    (OUT / "reference.json").write_text(json.dumps(res, indent=1))
    for region, r in res.items():
        print(f"{region}: h0 = {r['h0']:.4g} (seeds {np.round(r['h0_seeds'], 5)}), val NLL {r['val_nll']:.3f} (range {r['val_nll_range']:.3f})")
        print(f"  ood_test w     {np.round(r['ood_w'], 2)}")
        print(f"  ood_test sig_stat {np.round(r['ood_sig_stat'], 4)} range {np.round(r['ood_sig_stat_range'], 4)}")
        print(f"  ood_test rmse  {np.round(r['ood_rmse'], 4)};  val w {np.round(r['w_val'], 2)}")


if __name__ == "__main__":
    main()
