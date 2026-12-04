"""
Slice 008: rules V and P per single run (one seed), with the same functions as checks/evaluate.py (which averages over the seeds of a setting).
Run from the repo root (CPU):
    JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python runs/2026_12_02_repulsion_unlabeled/checks/per_seed.py [run names...]
Without names: every finished run in out/.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import run_stats  # noqa: E402

from source_jax.eval.holdout import help_rules, validation_rules  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out"


def main():
    ref = json.loads((OUT / "checks/reference.json").read_text())
    names = sys.argv[1:] or sorted(p.name for p in OUT.iterdir() if (p / "predictions_ood_test.npz").exists())
    for n in names:
        region = n.split("_")[0]
        s, r = run_stats(OUT / n), ref[region]
        v = validation_rules(s["val_nll"], r["val_nll"], s["val_rmse"], np.array(r["val_rmse"]), s["member_val_rmse"],
                             np.array(r["member_val_rmse_median"]))
        p = help_rules(region, s["ood_sig_stat"], r["ood_sig_stat"], r["ood_sig_stat_range"], s["ood_w"], r["ood_w"],
                       s["ood_rmse"], r["ood_rmse"], v["V"])
        print(f"{n:26s} dNLL {v['dnll']:+.3f} V {v['V']:d} P1 {p['P1']:d} ({p['n_p1']}) P2 {p['P2']:d} ({p['n_p2']}) P3 {p['P3']:d} "
              f"|log w| {p['mean_abs_log_w']:.3f}")
        print(f"{'':26s} w {np.round(s['ood_w'], 2)}  sig_stat x{np.round(s['ood_sig_stat'] / np.array(r['ood_sig_stat']), 2)}  "
              f"rmse x{np.round(s['ood_rmse'] / np.array(r['ood_rmse']), 2)}  val w {np.round(s['val_w'], 2)}")


if __name__ == "__main__":
    main()
