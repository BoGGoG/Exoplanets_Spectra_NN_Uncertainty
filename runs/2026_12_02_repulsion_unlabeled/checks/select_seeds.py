"""
Slice 008: automatic seed choice after a seed-0 stage (rule fixed 2026-12-04, before the night2 runs).
Reads queue job lines (``<name>_seed0 <overrides...>``) on stdin, evaluates each finished run with the same functions as checks/per_seed.py,
and prints the job lines for seeds 1 and 2 of at most ``--max-settings`` settings that pass the rule at seed 0:
  --rule helps    (default) V1-V3 and P1-P4 (``help_rules(...)["helps"]``);
  --rule eligible V1-V3 and P3 only (the choice-rule filter; for testing on the existing runs).
Order: arm priority (``--priority``, default hot Apt, band A, hot B2; other arms after), within an arm the smallest mean |log w| over the hard targets.
Nothing passes -> prints nothing (the queue stage is empty and stops). Verdicts go to stderr (queue.log).
Run from the repo root (CPU), e.g. in queue.sh:
    jobs_night2 | JAX_PLATFORMS=cpu PYTHONPATH=. $PY runs/2026_12_02_repulsion_unlabeled/checks/select_seeds.py
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import run_stats  # noqa: E402

from source_jax.eval.holdout import help_rules, validation_rules  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out"
PRIORITY = ["hot_Apt", "band_A", "hot_B2"]


def verdict(name: str, out_dir: Path, ref: dict) -> dict:
    region = name.split("_")[0]
    s, r = run_stats(out_dir / name), ref[region]
    v = validation_rules(s["val_nll"], r["val_nll"], s["val_rmse"], np.array(r["val_rmse"]), s["member_val_rmse"],
                         np.array(r["member_val_rmse_median"]))
    p = help_rules(region, s["ood_sig_stat"], r["ood_sig_stat"], r["ood_sig_stat_range"], s["ood_w"], r["ood_w"],
                   s["ood_rmse"], r["ood_rmse"], v["V"])
    return dict(V=v["V"], dnll=v["dnll"], P=p)


def arm_key(name: str) -> str:
    m = re.match(r"(hot|band)_(Apt|A0|A|B1|B2)_", name)
    return f"{m.group(1)}_{m.group(2)}" if m else "?"


def reseed(line: str, seed: int) -> str:
    name, *overrides = line.split()
    overrides = [re.sub(r"^train\.seed=0$", f"train.seed={seed}", o) for o in overrides]
    return " ".join([re.sub(r"_seed0$", f"_seed{seed}", name), *overrides])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--rule", choices=["helps", "eligible"], default="helps")
    ap.add_argument("--max-settings", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--priority", nargs="+", default=PRIORITY)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    ref = json.loads((out_dir / "checks/reference.json").read_text())

    cand = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        name = line.split()[0]
        if not name.endswith("_seed0") or "train.seed=0" not in line.split():
            print(f"select_seeds: skip (not a seed-0 job line): {name}", file=sys.stderr)
            continue
        if not (out_dir / name / "predictions_ood_test.npz").exists():
            print(f"select_seeds: {name}: no predictions (run missing or crashed), not eligible", file=sys.stderr)
            continue
        x = verdict(name, out_dir, ref)
        p = x["P"]
        ok = (x["V"] and p["helps"]) if args.rule == "helps" else (x["V"] and p["P3"])
        print(f"select_seeds: {name:26s} dNLL {x['dnll']:+.3f} V {x['V']:d} P1 {p['P1']:d} ({p['n_p1']}) P2 {p['P2']:d} ({p['n_p2']}) "
              f"P3 {p['P3']:d} helps {p['helps']:d} |log w| {p['mean_abs_log_w']:.3f} -> {'pass' if ok else 'fail'} ({args.rule})",
              file=sys.stderr)
        if ok:
            a = arm_key(name)
            rank = args.priority.index(a) if a in args.priority else len(args.priority)
            cand.append((rank, p["mean_abs_log_w"], line))
    chosen = sorted(cand)[: args.max_settings]
    print(f"select_seeds: chosen {[c[2].split()[0] for c in chosen] or 'none (stage stops)'}", file=sys.stderr)
    for _, _, line in chosen:
        for seed in args.seeds:
            print(reseed(line, seed))


if __name__ == "__main__":
    main()
