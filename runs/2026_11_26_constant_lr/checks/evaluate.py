"""
Slice 006 step A: choice of the constant learning rate. Rules 1-6 fixed before the runs (docs/slices/006-repulsion-hold-out.md, "Step A").
Reference (not part of the rules): runs/2026_11_25_grouped_split/out/grouped_seed* (cosine schedule, split by planet, but 51 bins).
Also the test of Butter et al. 2026 (Sec. 3.2, Eq. 21): 0.1 quantile of the learned member sigma_syst per target against eta (min sigma_syst ~ sqrt(eta)).
Missing runs are skipped. Writes out/checks/lr_scan.json.
JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_26_constant_lr/checks/evaluate.py
"""
import json
from pathlib import Path

import numpy as np

from source_jax.eval.metrics import LABEL_NAMES, summary

np.set_printoptions(precision=3, suppress=True, linewidth=170)
OUT = Path("runs/2026_11_26_constant_lr/out")
REF = Path("runs/2026_11_25_grouped_split/out")
LRS = [3e-5, 1e-4, 3e-4, 1e-3]
M = 10
SPIKE = 1.0  # rule 1: val NLL (standardized, summed over targets) above the best so far by more than this ...
RECOVER = 5  # ... and still above it RECOVER epochs later
LATE = 30


def load(d, split):
    z = np.load(d / f"predictions_{split}.npz")
    return z["predictions"].astype(np.float64), z["labels"].astype(np.float64)


def spikes(hist):
    """Per member: list of (epoch, excess) for unrecovered spikes after epoch LATE (rule 1)."""
    ep = np.array([r["epoch"] for r in hist])
    v = np.array([r["val_nll"][:M] for r in hist])  # [E, M]
    best = np.minimum.accumulate(v, axis=0)
    out = []
    for m in range(v.shape[1]):
        bad = []
        for i in range(1, len(ep)):
            if ep[i] <= LATE:
                continue
            exc = v[i, m] - best[i - 1, m]
            if exc > SPIKE:
                j = min(i + RECOVER, len(ep) - 1)
                if v[j, m] - best[i - 1, m] > SPIKE or j == i:
                    bad.append((int(ep[i]), float(exc)))
        out.append(bad)
    return out, int((np.abs(np.diff(v, axis=0)) > SPIKE).sum())


def metrics(d, n_epochs):
    if not (d / "predictions_test.npz").exists():
        return None
    pv, yv = load(d, "val")
    pt, yt = load(d, "test")
    meta = json.loads((d / "meta.json").read_text())
    hist = [json.loads(line) for line in (d / "history.jsonl").read_text().splitlines()]
    sv, st = summary(pv, yv), summary(pt, yt)
    vec = lambda s, k: np.array([s[k][t] for t in LABEL_NAMES])  # noqa: E731
    sp, n_jumps = spikes(hist)
    sig_syst = np.sqrt(pt[..., 1])  # [M, N, D], original units
    best = np.array(meta["best_epoch"][:M])
    return dict(
        member_val_nll=float(np.mean(meta["best_val_nll"][:M])),
        member_val_nll_spread=float(np.std(meta["best_val_nll"][:M])),
        best_epoch=best.tolist(),
        n_best_in_last10=int((best >= n_epochs - 10).sum()),
        unrecovered_spikes=sp,
        n_jumps_gt_spike=n_jumps,
        max_val_nll_after_late=float(max(np.max(r["val_nll"][:M]) for r in hist if r["epoch"] > LATE)),
        pull_member_val=vec(sv, "pull_member_std"),
        pull_member_mean_val=np.mean((pv[..., 0] - yv[None]) / np.sqrt(pv[..., 1]), axis=(0, 1)),
        rmse_val=vec(sv, "rmse"),
        rmse_test=vec(st, "rmse"),
        ratio_val=vec(sv, "sig_stat/sig_syst"),
        pull_tot_val=vec(sv, "pull_tot_std"),
        nll_ens_test=vec(st, "nll"),
        sig_syst_q10_test=np.quantile(sig_syst, 0.1, axis=(0, 1)),
        sig_syst_median_test=np.median(sig_syst, axis=(0, 1)),
        final_train_nll=float(np.mean(hist[-1]["train_nll"][:M])),
        final_val_nll=float(np.mean(hist[-1]["val_nll"][:M])),
    )


res = {lr: metrics(OUT / f"lr{lr:.0e}_seed0".replace("e-0", "e-"), 150) for lr in LRS}
ref = {s: metrics(REF / f"grouped_seed{s}", 123) for s in (0, 1, 2)}
ok = {lr: m for lr, m in res.items() if m is not None}

print("targets", LABEL_NAMES)
for s, m in ref.items():
    if m:
        print(f"REF cosine grouped seed{s} (51 bins): member val NLL {m['member_val_nll']:.3f}  rmse_val {m['rmse_val']}  "
              f"pull_member {m['pull_member_val']}")
print()
for lr, m in ok.items():
    print(f"lr {lr:.0e}: member val NLL {m['member_val_nll']:.3f} (+- {m['member_val_nll_spread']:.3f} over members)  "
          f"final train/val NLL {m['final_train_nll']:.2f} / {m['final_val_nll']:.2f}")
    print(f"   best epochs {m['best_epoch']}  (in last 10: {m['n_best_in_last10']})")
    print(f"   unrecovered spikes after ep {LATE}: {[s for s in m['unrecovered_spikes'] if s] or 'none'};  "
          f"epoch-to-epoch jumps > {SPIKE}: {m['n_jumps_gt_spike']}")
    print(f"   pull_member_val std {m['pull_member_val']}  mean {m['pull_member_mean_val']}")
    print(f"   rmse_val {m['rmse_val']}")
    print(f"   rmse_test {m['rmse_test']}")
    print(f"   sig_stat/sig_syst val {m['ratio_val']}  pull_tot_val {m['pull_tot_val']}")
    print(f"   sig_syst q10 test {m['sig_syst_q10_test']}  median {m['sig_syst_median_test']}")

# ------------------------------------------------------------------ rules
print("\nRULES")
rmse_best = np.min([m["rmse_val"] for m in ok.values()], axis=0)
verdict = {}
for lr, m in ok.items():
    r1 = not any(m["unrecovered_spikes"])
    r2 = bool(np.all((m["pull_member_val"] >= 0.9) & (m["pull_member_val"] <= 1.15)))
    worse = int(np.sum(m["rmse_val"] > 1.10 * rmse_best))
    r4 = worse <= 2
    r6 = m["n_best_in_last10"] > M // 2
    verdict[lr] = dict(stable=r1, calibrated=r2, rmse_targets_worse_10pct=worse, rmse_guard=r4, best_epochs_at_end=r6)
    print(f"lr {lr:.0e}: R1 stable {r1}  R2 calibrated {r2}  R4 rmse >10% worse on {worse} targets ({'ok' if r4 else 'FAIL'})  "
          f"R6 best epochs at end: {r6}  | NLL {m['member_val_nll']:.3f}")
cand = sorted([lr for lr in ok if verdict[lr]["stable"] and verdict[lr]["calibrated"]], key=lambda lr: ok[lr]["member_val_nll"])
print("passing R1, R2, ordered by member val NLL (R3):", [f"{lr:.0e}" for lr in cand])
chosen = None
for lr in cand:
    if verdict[lr]["rmse_guard"]:
        chosen = lr
        break
if chosen is not None:
    ties = [lr for lr in cand if lr != chosen and verdict[lr]["rmse_guard"]
            and abs(ok[lr]["member_val_nll"] - ok[chosen]["member_val_nll"]) < 0.05]
    for lr in ties:  # R5
        better = int(np.sum(ok[lr]["rmse_val"] < ok[chosen]["rmse_val"]))
        print(f"R5 tie {lr:.0e} vs {chosen:.0e}: {lr:.0e} better RMSE on {better}/6 targets")
        if better > 3:
            chosen = lr
print("CHOSEN:", f"{chosen:.0e}" if chosen else None, "| R6 (needs longer run):", verdict[chosen]["best_epochs_at_end"] if chosen else None)

# ------------------------------------------------------------------ Butter et al. sqrt(eta) test
print("\nButter test: log-log slope of the sigma_syst 0.1 quantile (test) against eta (expected 0.5 if lr noise dominates)")
etas = np.array(sorted(ok))
if len(etas) >= 2:
    q = np.array([ok[e]["sig_syst_q10_test"] for e in etas])  # [L, D]
    med = np.array([ok[e]["sig_syst_median_test"] for e in etas])
    slope_q = np.polyfit(np.log(etas), np.log(q), 1)[0]
    slope_med = np.polyfit(np.log(etas), np.log(med), 1)[0]
    print("   q10 slope   ", slope_q)
    print("   median slope", slope_med)
    for i in range(len(etas) - 1):
        print(f"   local q10 slope {etas[i]:.0e}->{etas[i + 1]:.0e}:", np.log(q[i + 1] / q[i]) / np.log(etas[i + 1] / etas[i]))

out = OUT / "checks"
out.mkdir(parents=True, exist_ok=True)
conv = lambda x: x.tolist() if isinstance(x, np.ndarray) else x  # noqa: E731
(out / "lr_scan.json").write_text(json.dumps(dict(
    targets=LABEL_NAMES,
    runs={f"{lr:.0e}": {k: conv(v) for k, v in m.items()} for lr, m in ok.items()},
    ref_cosine_grouped={str(s): {k: conv(v) for k, v in m.items()} for s, m in ref.items() if m},
    verdict={f"{lr:.0e}": v for lr, v in verdict.items()},
    chosen=f"{chosen:.0e}" if chosen else None,
), indent=1))
print("wrote", out / "lr_scan.json")
