"""
Slice 006, 12 h queue, stage 0: choose the schedule for everything after it. Rule fixed 2026-11-26 evening before the runs
(docs/slices/006-repulsion-hold-out.md, "Rule of stage 0"); validation only:
a candidate (constant_decay at lr 1e-3, 6e-4; seed 0) passes if W1 (worst member's best val NLL within 1.0 of the median member),
W2 (member pull std 0.9-1.15 for every target), member val NLL <= cos52 + 0.5 and val RMSE <= 1.10 x cos52 on >= 4 of 6 targets.
Among passing candidates the lower member val NLL wins; if none passes: cosine_restarts (123 epochs, lr 1e-3).
Writes out/checks/schedule.json ({"name", "overrides", "lr_schedule", ...}); the queue reads "overrides".
JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_26_lr_decay/checks/decide.py
"""
import json
from pathlib import Path

import numpy as np

from source_jax.eval.metrics import LABEL_NAMES, summary

OUT = Path("runs/2026_11_26_lr_decay/out")
M = 10
CANDIDATES = {"wsd1e-3": 1e-3, "wsd6e-4": 6e-4}
COSINE = dict(name="cos52", overrides="train.lr_schedule=cosine_restarts train.epochs=123 train.lr=1e-3", lr_schedule="cosine_restarts",
              lr=1e-3, epochs=123, seed0_run=str(OUT / "cos52_seed0"))


def metrics(d):
    if not ((d / "predictions_val.npz").exists() and (d / "meta.json").exists()):
        return None
    z = np.load(d / "predictions_val.npz")
    s = summary(z["predictions"].astype(np.float64), z["labels"].astype(np.float64))
    nll = np.array(json.loads((d / "meta.json").read_text())["best_val_nll"][:M], dtype=float)
    return dict(nll=float(nll.mean()), worst_minus_median=float(nll.max() - np.median(nll)),
                pull=np.array([s["pull_member_std"][t] for t in LABEL_NAMES]), rmse=np.array([s["rmse"][t] for t in LABEL_NAMES]))


ref = metrics(OUT / "cos52_seed0")
report, passing = {}, []
for name, lr in CANDIDATES.items():
    m = metrics(OUT / f"{name}_seed0")
    if m is None:
        report[name] = "missing"
        print(name, "missing (crashed or not run): fails")
        continue
    w1 = m["worst_minus_median"] <= 1.0
    w2 = bool(np.all((m["pull"] >= 0.9) & (m["pull"] <= 1.15)))
    gap = m["nll"] - ref["nll"]
    ratio = m["rmse"] / ref["rmse"]
    n_ok = int(np.sum(ratio <= 1.10))
    ok = bool(w1 and w2 and gap <= 0.5 and n_ok >= 4)
    report[name] = dict(nll=m["nll"], worst_minus_median=m["worst_minus_median"], pull=m["pull"].tolist(), rmse_ratio_to_cos52=ratio.tolist(),
                        W1=w1, W2=w2, nll_gap=gap, n_rmse_within_10pct=n_ok, passes=ok)
    print(f"{name}: NLL {m['nll']:.3f} (cos52 {ref['nll']:.3f}, gap {gap:+.3f})  W1 {w1}  W2 {w2} pull {np.round(m['pull'], 3)}")
    print(f"   RMSE / cos52 {np.round(ratio, 3)} -> within 10 % on {n_ok} of 6  => passes {ok}")
    if ok:
        passing.append((m["nll"], name, lr))
if passing:
    _, name, lr = min(passing)
    choice = dict(name=name, overrides=f"train.lr={lr:g}", lr_schedule="constant_decay", lr=lr, epochs=150, seed0_run=str(OUT / f"{name}_seed0"))
else:
    choice = COSINE
print("CHOICE:", choice)
(OUT / "checks").mkdir(parents=True, exist_ok=True)
(OUT / "checks" / "schedule.json").write_text(json.dumps(dict(choice, report=report, reference=dict(nll=ref["nll"], rmse=ref["rmse"].tolist())), indent=1))
