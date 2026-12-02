"""
Slice 006 step A, second scan: constant_decay at lr 1e-4 / 3e-4 and the 52-bin cosine check. Rules W1-W4 and the bins check fixed before the runs
(docs/slices/006-repulsion-hold-out.md, "Rules of the second scan"). Also prints the best constant-lr run (runs/2026_11_26_constant_lr) for comparison.
Missing runs are skipped. Writes out/checks/lr_decay.json.
JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_26_lr_decay/checks/evaluate.py
"""
import json
from pathlib import Path

import numpy as np

from source_jax.eval.metrics import LABEL_NAMES, summary

np.set_printoptions(precision=3, suppress=True, linewidth=170)
OUT = Path("runs/2026_11_26_lr_decay/out")
M = 10


def load(d, split):
    z = np.load(d / f"predictions_{split}.npz")
    return z["predictions"].astype(np.float64), z["labels"].astype(np.float64)


def metrics(d):
    if not (d / "predictions_test.npz").exists():
        return None
    pv, yv = load(d, "val")
    pt, yt = load(d, "test")
    meta = json.loads((d / "meta.json").read_text())
    sv, st = summary(pv, yv), summary(pt, yt)
    vec = lambda s, k: np.array([s[k][t] for t in LABEL_NAMES])  # noqa: E731
    nll = np.array(meta["best_val_nll"][:M])
    return dict(
        member_val_nll=float(nll.mean()),
        member_val_nll_worst_minus_median=float(nll.max() - np.median(nll)),
        best_epoch=meta["best_epoch"][:M],
        pull_member_val=vec(sv, "pull_member_std"),
        pull_member_mean_val=np.mean((pv[..., 0] - yv[None]) / np.sqrt(pv[..., 1]), axis=(0, 1)),
        rmse_val=vec(sv, "rmse"),
        rmse_test=vec(st, "rmse"),
        ratio_val=vec(sv, "sig_stat/sig_syst"),
        pull_tot_val=vec(sv, "pull_tot_std"),
        sig_syst_q10_test=np.quantile(np.sqrt(pt[..., 1]), 0.1, axis=(0, 1)),
    )


def show(name, m):
    print(f"{name}: member val NLL {m['member_val_nll']:.3f}  (worst - median member {m['member_val_nll_worst_minus_median']:.2f})")
    print(f"   best epochs {m['best_epoch']}")
    print(f"   pull_member_val std {m['pull_member_val']}  mean {m['pull_member_mean_val']}")
    print(f"   rmse_val  {m['rmse_val']}")
    print(f"   rmse_test {m['rmse_test']}")
    print(f"   sig_stat/sig_syst val {m['ratio_val']}  pull_tot_val {m['pull_tot_val']}  sig_syst q10 test {m['sig_syst_q10_test']}")


runs = {k: metrics(OUT / f"{k}_seed0") for k in ("wsd1e-4", "wsd3e-4", "cos52")}
ref51 = {s: metrics(Path(f"runs/2026_11_25_grouped_split/out/grouped_seed{s}")) for s in (0, 1, 2)}
const = metrics(Path("runs/2026_11_26_constant_lr/out/lr1e-4_seed0"))

print("targets", LABEL_NAMES)
for s, m in ref51.items():
    show(f"REF cosine 51 bins seed{s}", m)
show("constant lr 1e-4 (no decay)", const)
print()
for k, m in runs.items():
    if m:
        show(k, m)

print("\nRULES")
verdict = {}
for k in ("wsd1e-4", "wsd3e-4"):
    m = runs[k]
    if m is None:
        continue
    w1 = m["member_val_nll_worst_minus_median"] <= 1.0
    w2 = bool(np.all((m["pull_member_val"] >= 0.9) & (m["pull_member_val"] <= 1.15)))
    verdict[k] = dict(stable=w1, calibrated=w2)
    print(f"{k}: W1 stable {w1}  W2 calibrated {w2}  (pull std {m['pull_member_val']})")
cand = [k for k, v in verdict.items() if v["stable"] and v["calibrated"]]
chosen = None
if len(cand) == 1:
    chosen = cand[0]
elif len(cand) == 2:
    a, b = sorted(cand, key=lambda k: runs[k]["member_val_nll"])
    if abs(runs[a]["member_val_nll"] - runs[b]["member_val_nll"]) < 0.05:
        a, b = (a, b) if np.sum(runs[a]["rmse_val"] < runs[b]["rmse_val"]) >= 4 else (b, a)
        print(f"W3 tie (< 0.05): the one with the better RMSE on more targets: {a}")
    worse = int(np.sum(runs[a]["rmse_val"] > 1.10 * runs[b]["rmse_val"]))
    print(f"W3 RMSE guard: {a} worse than {b} by > 10 % on {worse} targets")
    chosen = a if worse <= 2 else b
print("CHOSEN:", chosen)
if chosen and runs["cos52"]:
    gap = runs[chosen]["member_val_nll"] - runs["cos52"]["member_val_nll"]
    print(f"W4 good enough: {chosen} - cos52 = {gap:+.3f} (rule: <= 0.5) -> {gap <= 0.5}")
if runs["cos52"]:
    ref = np.mean([m["member_val_nll"] for m in ref51.values()])
    d = runs["cos52"]["member_val_nll"] - ref
    print(f"Bins check: cos52 - mean(cos51 seeds) = {d:+.3f} (rule: |.| <= 0.3) -> 52nd bin not part of the gap: {abs(d) <= 0.3}")
    print(f"   RMSE val ratio cos52 / mean cos51: {runs['cos52']['rmse_val'] / np.mean([m['rmse_val'] for m in ref51.values()], 0)}")

out = OUT / "checks"
out.mkdir(parents=True, exist_ok=True)
conv = lambda x: x.tolist() if isinstance(x, np.ndarray) else x  # noqa: E731
(out / "lr_decay.json").write_text(json.dumps(dict(
    targets=LABEL_NAMES,
    runs={k: {a: conv(b) for a, b in m.items()} for k, m in runs.items() if m},
    verdict=verdict, chosen=chosen,
), indent=1))
print("wrote", out / "lr_decay.json")
