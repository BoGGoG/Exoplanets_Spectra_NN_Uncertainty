"""
Slice 005, learning rate schedule tests against the criteria fixed beforehand (docs/slices/005-no-dropout-repulsion.md, 2026-11-25).
JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_25_lr_schedule/checks/evaluate.py
"""
import json

import numpy as np

from source_jax.eval.metrics import combine, summary

np.set_printoptions(precision=3, suppress=True, linewidth=170)
REF, OUT = "runs/2026_11_24_nodropout/out/", "runs/2026_11_25_lr_schedule/out/"
base = [f"{REF}beta0_seed{i}" for i in range(3)]
cyc = [f"{OUT}cyc5_seed{i}" for i in range(3)]
other = [OUT + r for r in ("lr3e-4_seed0", "warmup10_seed0", "onecos198_seed0")]
runs = base + cyc + other


def evaluate(run, split):
    z = np.load(f"{run}/predictions_{split}.npz")
    p, y = z["predictions"].astype(float), z["labels"].astype(float)
    s, c, e = summary(p, y), combine(p), p[..., 0] - y
    out = {k: np.array(list(s[k].values())) for k in ("pull_stat_std", "sig_stat/sig_syst", "pull_tot_std", "rmse", "nll")}
    out["median sig_stat/sig_syst"] = np.median(np.sqrt(c["s2_stat"] / c["s2_syst"]), 0)
    out["member pull std"] = (e / np.sqrt(p[..., 1])).std((0, 1))
    return out


res = {}
for r in runs:
    meta = json.load(open(f"{r}/meta.json"))
    hist = [json.loads(line) for line in open(f"{r}/history.jsonl")]
    train = np.array([h["train_nll"][:10] for h in hist])
    spikes = [(i, "%.1e" % hist[i]["lr"], "%.1e" % train[i].max()) for i in range(1, len(hist)) if train[i].max() > 0]
    print(f"{r.split('/')[-1]:18s} epochs {len(hist)}  member val NLL {np.mean(meta['best_val_nll'][:10]):.3f}  final train/val NLL "
          f"{train[-1].mean():.3f} / {np.mean(hist[-1]['val_nll'][:10]):.3f}  spikes (epoch, lr, max) {spikes}")
    res[r] = {sp: evaluate(r, sp) for sp in ("val", "test")}
for sp in ("val", "test"):
    for k in res[base[0]][sp]:
        print(f"\n[{sp}] {k}")
        for r in runs:
            print(f"  {r.split('/')[-1]:18s}", res[r][sp][k])
print("\nRule of test 2 (validation): targets where all 3 cyc5 seeds are outside the range of the 3 beta = 0 seeds")
for k in ("pull_stat_std", "sig_stat/sig_syst", "median sig_stat/sig_syst"):
    b, c = (np.array([res[r]["val"][k] for r in g]) for g in (base, cyc))
    print(f"  {k:26s} above {(c > b.max(0)).all(0).astype(int)}  below {(c < b.min(0)).all(0).astype(int)}  mean ratio {c.mean(0) / b.mean(0)}")
