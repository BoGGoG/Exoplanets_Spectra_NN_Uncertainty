"""Metrics of the slice 009 reading rules for steps 1-2 (docs/slices/009-stage0a-followup.md), per run: label=dir ... (run from the repo root)."""
import json, sys
import numpy as np
print(f"{'run':16s} {'A KL':>7s} {'val KL':>7s} {'Bf KL':>7s} {'Bc KL':>7s} {'Bf sr':>6s} {'Bf sa':>6s} {'Bc sr':>6s} {'Bc sa':>6s} {'A>10%r':>7s} {'A>10%a':>7s} {'D KL':>7s}")
for arg in sys.argv[1:]:
    lab, d = arg.split("=", 1)
    a = np.load(f"{d}/eval/arrays.npz"); s = json.load(open(f"{d}/eval/summary.json"))
    h = [json.loads(l) for l in open(f"{d}/history.jsonl")][-1]
    sf = np.median(a["B_fine__sd_ratio"], 0) - 1; sc = np.median(a["B_coarse__sd_ratio"], 0) - 1
    share = (np.abs(a["A__sd_ratio"] - 1) > 0.1).mean(0)
    print(f"{lab:16s} {s['A']['kl_median']:7.4f} {h['kl_median_ensemble']:7.4f} {s['B_fine']['kl_median']:7.4f} {s['B_coarse']['kl_median']:7.4f} "
          f"{100*sf[0]:+6.1f} {100*sf[1]:+6.1f} {100*sc[0]:+6.1f} {100*sc[1]:+6.1f} {100*share[0]:7.1f} {100*share[1]:7.1f} {s['D_one_bin']['kl_median']:7.4f}")
