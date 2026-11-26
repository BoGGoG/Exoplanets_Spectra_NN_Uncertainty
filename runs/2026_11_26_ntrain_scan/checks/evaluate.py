"""
N_train scan (slice 005 step 5), criteria S1, S2, R fixed beforehand (docs/slices/005-no-dropout-repulsion.md, 2026-11-26 00:40 and 01:55).
Two arms: constant steps (n{N}_*) and constant epochs (e123_n{N}_*); full N = runs/2026_11_25_grouped_split/out/grouped_seed{0,1,2} in both.
Missing runs are skipped (the script can be run while the queue is still going). Writes out/checks/scan_summary.json.
JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_26_ntrain_scan/checks/evaluate.py
"""
import json
from pathlib import Path

import numpy as np

from source_jax.eval.metrics import LABEL_NAMES, coverage, combine, fit_variance_scale, gaussian_nll_full, reliability, summary

np.set_printoptions(precision=3, suppress=True, linewidth=170)
OUT = Path("runs/2026_11_26_ntrain_scan/out")
FULL = Path("runs/2026_11_25_grouped_split/out")
NS = [1000, 3000, 10000, 30000]
SEEDS = [0, 1, 2]
ARMS = {"steps": "n{k}k_{tag}seed{s}", "epochs": "e123_n{k}k_{tag}seed{s}"}
REP_TAG = {"steps": {100: "loglik1e2_", 300: "loglik3e2_", 1000: "loglik1e3_"},  # names in jobs.sh
           "epochs": {100: "loglik100_", 300: "loglik300_", 1000: "loglik1000_"}}


def run_dir(arm, n, seed, tag=""):
    if n is None:
        return FULL / f"grouped_seed{seed}"
    return OUT / ARMS[arm].format(k=n // 1000, tag=tag, s=seed)


def load(d, split):
    z = np.load(d / f"predictions_{split}.npz")
    return z["predictions"].astype(np.float64), z["labels"].astype(np.float64)


def metrics(d):
    """Everything used by the rules and the report, or None if the run is not complete."""
    if not (d / "predictions_test.npz").exists():
        return None
    pv, yv = load(d, "val")
    pt, yt = load(d, "test")
    meta = json.loads((d / "meta.json").read_text())
    sv, st = summary(pv, yv), summary(pt, yt)
    vec = lambda s, k: np.array([s[k][t] for t in LABEL_NAMES])  # noqa: E731
    cv = combine(pv)
    k = fit_variance_scale(pv, yv)  # (a+d): one factor per target, fitted on val, applied to test
    ct = combine(pt, var_scale=k)
    member_rmse_val = np.sqrt(((pv[..., 0] - yv[None]) ** 2).mean(1))  # [M, D]
    return dict(
        member_val_nll=float(np.mean(meta["best_val_nll"][:10])),  # standardized units, training metric
        best_epoch=meta["best_epoch"][:10],
        ens_val_nll=float(gaussian_nll_full(cv["mu"], cv["s2_tot"], yv).mean()),  # (a), original units
        ens_val_nll_t=gaussian_nll_full(cv["mu"], cv["s2_tot"], yv).mean(0),  # per target
        ratio_val=vec(sv, "sig_stat/sig_syst"),
        pull_member_val=vec(sv, "pull_member_std"),
        pull_tot_val=vec(sv, "pull_tot_std"),
        max_member_rmse_val=member_rmse_val.max(0),
        rmse_test=vec(st, "rmse"),
        cov68_ad_test=coverage(ct["mu"], ct["s2_tot"], yt)[0.683],
        ence_ad_test=np.array([reliability(ct["mu"][:, j], ct["s2_tot"][:, j], yt[:, j])["ence"] for j in range(6)]),
    )


res = {arm: {} for arm in ARMS}
full = {s: metrics(run_dir(None, None, s)) for s in SEEDS}
for arm in ARMS:
    for n in NS:
        for s in SEEDS:
            res[arm][(n, s, 0.0)] = metrics(run_dir(arm, n, s))
    for b in (100, 300, 1000):
        res[arm][(1000, 0, float(b))] = metrics(run_dir(arm, 1000, 0, REP_TAG[arm][b]))
    for s in (1, 2):  # follow-up of beta = 1e2 (JOBS4)
        res[arm][(1000, s, 100.0)] = metrics(run_dir(arm, 1000, s, REP_TAG[arm][100]))
    res[arm][(3000, 0, 100.0)] = metrics(run_dir(arm, 3000, 0, REP_TAG[arm][100]))
full_ok = [m for m in full.values() if m is not None]
full_ratio = np.mean([m["ratio_val"] for m in full_ok], 0)

print("targets", LABEL_NAMES)
print(f"full N (grouped seeds {[s for s in SEEDS if full[s]]}): member val NLL {[round(m['member_val_nll'], 3) for m in full_ok]}, "
      f"sig_stat/sig_syst (mean) {full_ratio}")
for arm in ARMS:
    print(f"\n==================== arm: constant {arm}")
    for n in NS:
        for s in SEEDS:
            m = res[arm][(n, s, 0.0)]
            if m is None:
                continue
            print(f"N {n:6d} seed {s}: member val NLL {m['member_val_nll']:8.3f}  ens (a) val NLL {m['ens_val_nll']:8.3f}  "
                  f"best epochs {min(m['best_epoch'])}-{max(m['best_epoch'])}")
            for key in ("ratio_val", "pull_member_val", "pull_tot_val", "rmse_test", "cov68_ad_test", "ence_ad_test"):
                print(f"    {key:16s}", m[key])

    # S1: epistemic part grows (N = 1k vs full N), seeds 0 and 1; seed 2 reported
    print(f"\n--- S1 ({arm}): sig_stat/sig_syst at 1k >= 1.5 x full N in >= 4 of 6 targets, seeds 0 and 1")
    s1 = {}
    for s in SEEDS:
        m = res[arm][(1000, s, 0.0)]
        if m is not None:
            r = m["ratio_val"] / full_ratio
            s1[s] = int((r >= 1.5).sum())
            print(f"  seed {s}: ratio / full {r}  -> {s1[s]} targets")
    if 0 in s1 and 1 in s1:
        print(f"  S1 {'HOLDS' if s1[0] >= 4 and s1[1] >= 4 else 'does not hold'}"
              + (f"; seed 2: {'agrees' if (s1[2] >= 4) == (s1[0] >= 4 and s1[1] >= 4) else 'DISAGREES (not robust)'}" if 2 in s1 else ""))

    # S2: members over-confident at N, seeds 0 and 1
    print(f"\n--- S2 ({arm}): member val pull std > 1.2 in >= 3 targets, seeds 0 and 1")
    for n in NS:
        c = {s: int((res[arm][(n, s, 0.0)]["pull_member_val"] > 1.2).sum()) for s in SEEDS if res[arm][(n, s, 0.0)] is not None}
        if 0 in c and 1 in c:
            print(f"  N {n:6d}: targets > 1.2 per seed {c} -> S2 {'HOLDS' if c[0] >= 3 and c[1] >= 3 else 'does not hold'}")

    # R: repulsion at 1k, seed 0, against the beta = 0 run of the same arm
    print(f"\n--- R ({arm}): repulsion at N = 1k (seed 0)")
    b0, b1 = res[arm][(1000, 0, 0.0)], res[arm][(1000, 1, 0.0)]
    if b0 is None or b1 is None:
        print("  beta = 0 seeds 0 and 1 at 1k not both available")
        continue
    spread = abs(b0["ens_val_nll"] - b1["ens_val_nll"])
    limit = 2 * np.maximum(b0["max_member_rmse_val"], b1["max_member_rmse_val"])
    print(f"  beta = 0: ens (a) val NLL {b0['ens_val_nll']:.4f} / {b1['ens_val_nll']:.4f} (seeds 0 / 1), spread {spread:.4f}; collapse limits {limit}")
    for b in (100, 300, 1000):
        m = res[arm][(1000, 0, float(b))]
        if m is None:
            continue
        gain = b0["ens_val_nll"] - m["ens_val_nll"]
        ok_i, ok_ii = gain > spread, bool((m["max_member_rmse_val"] < limit).all())
        print(f"  beta {b:5d}: ens val NLL {m['ens_val_nll']:.4f} (gain {gain:+.4f}), member val NLL {m['member_val_nll']:.3f}, "
              f"max member RMSE {m['max_member_rmse_val']}, sig_stat/sig_syst {m['ratio_val']}"
              f"  -> (i) {ok_i}, (ii) {ok_ii}: {'HELPS' if ok_i and ok_ii else 'no'}")

# follow-up rule for beta = 1e2 (slice 005, 2026-11-26 04:40)
print("\n--- beta = 1e2 follow-up at N = 1k (seeds 0-2 vs beta = 0 seeds 0-2, per arm)")
for arm in ARMS:
    r0 = [res[arm][(1000, s, 0.0)] for s in SEEDS]
    r1 = [res[arm][(1000, s, 100.0)] for s in SEEDS]
    if any(m is None for m in r0 + r1):
        print(f"  {arm}: not all 6 runs available")
        continue
    v0, v1 = np.array([m["ens_val_nll"] for m in r0]), np.array([m["ens_val_nll"] for m in r1])
    t0, t1 = np.mean([m["ens_val_nll_t"] for m in r0], 0), np.mean([m["ens_val_nll_t"] for m in r1], 0)
    gain, rng_ = v0.mean() - v1.mean(), v0.max() - v0.min()
    lower = t1 < t0
    ok = gain > rng_ and lower[0] and lower[1:].sum() >= 3
    print(f"  {arm}: beta=0 {v0.round(4)}, beta=1e2 {v1.round(4)}; gain of means {gain:+.4f} vs range {rng_:.4f}; "
          f"per-target lower {lower.tolist()} -> {'HELPS' if ok else 'no'}")
    m3, b3 = res[arm][(3000, 0, 100.0)], res[arm][(3000, 0, 0.0)]
    if m3 is not None and b3 is not None:
        print(f"    N = 3k seed 0 (reported): ens val NLL beta=0 {b3['ens_val_nll']:.4f}, beta=1e2 {m3['ens_val_nll']:.4f}")

# arms compared (descriptive): member val NLL per N
print("\n--- arms: member val NLL (mean over seeds available)")
for n in NS:
    row = []
    for arm in ARMS:
        v = [res[arm][(n, s, 0.0)]["member_val_nll"] for s in SEEDS if res[arm][(n, s, 0.0)] is not None]
        row.append(f"{arm} {np.mean(v):8.3f} (n={len(v)})" if v else f"{arm}    --   ")
    print(f"  N {n:6d}: " + "   ".join(row))

conv = lambda m: None if m is None else {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items()}  # noqa: E731
dump = {"targets": LABEL_NAMES, "full": {str(s): conv(m) for s, m in full.items()},
        **{arm: {f"{n}_{s}_{b:g}": conv(m) for (n, s, b), m in r.items()} for arm, r in res.items()}}
(OUT / "checks").mkdir(exist_ok=True)
(OUT / "checks" / "scan_summary.json").write_text(json.dumps(dump, indent=1))
print(f"\nwritten {OUT / 'checks' / 'scan_summary.json'}")
