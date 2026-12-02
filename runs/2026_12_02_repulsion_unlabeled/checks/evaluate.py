"""
Slice 008: rules V (validation) and P (helps on ood_test) for every finished run in out/, against the slice 006 beta = 0 reference
(out/checks/reference.json, made by checks/reference.py). Runs are grouped into settings by their name without "_seed<n>";
values of a setting are means over the seeds present (P is judged with 3 seeds; at seed 0 it is the input of the choice rule).
Choice rule (stage 2, per arm A / A0 / B): among settings passing V1-V3 and P3, the smallest mean |log w| over the hard targets.
Writes out/checks/evaluate.json. Run from the repo root (CPU):
    JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python runs/2026_12_02_repulsion_unlabeled/checks/evaluate.py [--out-dir DIR]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from source_jax.eval.holdout import HARD_TARGETS, ensemble_stats, help_rules, validation_rules

HERE = Path(__file__).resolve().parents[1]
TARGETS = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]


def run_stats(run: Path) -> dict:
    meta = json.loads((run / "meta.json").read_text())
    pv, pt = np.load(run / "predictions_val.npz"), np.load(run / "predictions_ood_test.npz")
    yv = pv["labels"].astype(np.float64)
    sv, st = ensemble_stats(pv["predictions"], yv), ensemble_stats(pt["predictions"], pt["labels"])
    return dict(
        val_nll=float(np.mean(meta["best_val_nll"][: meta["train_cfg"]["n_members"]])),
        val_rmse=sv["rmse"], member_val_rmse=np.sqrt(((pv["predictions"][..., 0] - yv[None]) ** 2).mean(1)),
        val_w=sv["w"], val_sig_stat=sv["sig_stat"],
        ood_w=st["w"], ood_sig_stat=st["sig_stat"], ood_rmse=st["rmse"], ood_cov68=st["cov68"], ood_pull_mean=st["pull_tot_mean"],
        best_epoch=meta["best_epoch"],
    )


def arm(name: str) -> str:
    m = re.match(r"(hot|band)_(A0|A|B1|B2)", name)
    return m.group(2) if m else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HERE / "out"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    ref = json.loads((HERE / "out/checks/reference.json").read_text())
    groups = defaultdict(list)
    for run in sorted(out_dir.iterdir()):
        if (run / "predictions_ood_test.npz").exists() and (run / "meta.json").exists():
            groups[re.sub(r"_seed\d+$", "", run.name)].append(run)
    res = {}
    for setting, runs in groups.items():
        region = setting.split("_")[0]
        r = ref[region]
        stats = [run_stats(x) for x in runs]
        mean = lambda k: np.mean([s[k] for s in stats], 0)  # noqa: E731
        members = np.concatenate([s["member_val_rmse"] for s in stats])
        v = validation_rules(float(mean("val_nll")), r["val_nll"], mean("val_rmse"), np.array(r["val_rmse"]), members,
                             np.array(r["member_val_rmse_median"]))
        p = help_rules(region, mean("ood_sig_stat"), r["ood_sig_stat"], r["ood_sig_stat_range"], mean("ood_w"), r["ood_w"],
                       mean("ood_rmse"), r["ood_rmse"], v["V"])
        res[setting] = dict(
            region=region, arm=arm(setting), seeds=[x.name for x in runs], V=v, P=p,
            ood_w=mean("ood_w").tolist(), ood_sig_stat_ratio=(mean("ood_sig_stat") / np.array(r["ood_sig_stat"])).tolist(),
            ood_rmse_ratio=(mean("ood_rmse") / np.array(r["ood_rmse"])).tolist(), ood_cov68=mean("ood_cov68").tolist(),
            ood_pull_mean=mean("ood_pull_mean").tolist(), val_w=mean("val_w").tolist(),
            eligible=bool(v["V"] and p["P3"]),
        )
    # choice rule per region and arm
    choice = {}
    for (region, a) in {(x["region"], x["arm"]) for x in res.values()}:
        cand = [(x["P"]["mean_abs_log_w"], k) for k, x in res.items() if x["region"] == region and x["arm"] == a and x["eligible"]]
        choice[f"{region}_{a}"] = min(cand)[1] if cand else None
    (out_dir / "checks").mkdir(exist_ok=True)
    (out_dir / "checks/evaluate.json").write_text(json.dumps(dict(settings=res, choice=choice, reference=ref), indent=1))

    for region in ("hot", "band"):
        r = ref[region]
        hard = HARD_TARGETS[region]
        print(f"\n=== {region} (hard targets {[TARGETS[j] for j in hard]}); beta = 0: w {np.round(r['ood_w'], 2)}, "
              f"mean |log w| {np.abs(np.log(np.array(r['ood_w'])[hard])).mean():.3f}")
        for k, x in sorted(res.items()):
            if x["region"] != region:
                continue
            v, p = x["V"], x["P"]
            print(f"{k:24s} n={len(x['seeds'])} V1 {v['V1']:d} (dNLL {v['dnll']:+.3f}) V2 {v['V2']:d} V3 {v['V3']:d} | "
                  f"P1 {p['P1']:d} ({p['n_p1']}) P2 {p['P2']:d} ({p['n_p2']}) P3 {p['P3']:d} helps {p['helps']:d} | "
                  f"|log w| {p['mean_abs_log_w']:.3f}")
            print(f"{'':24s} w {np.round(x['ood_w'], 2)}  sig_stat x{np.round(x['ood_sig_stat_ratio'], 2)}  "
                  f"rmse x{np.round(x['ood_rmse_ratio'], 2)}  val rmse x{np.round(v['rmse_ratio'], 2)}")
    print("\nchoice:", choice)


if __name__ == "__main__":
    main()
