"""
Slice 006 C: hold-out test. Rules O0-O2 fixed 2026-11-26 evening before the runs (O0, O2 corrected 18:44 before any result) (docs/slices/006-repulsion-hold-out.md,
"Rules of the hold-out test"); judged on ood_val and val, mean over the seeds present (claims need 3). ood_test is reported only.
Also: input-space distance of the held-out spectra to the training spectra (as the network sees them), the val-fitted variance factor
off the data, and binned metrics along the held-out label. Missing runs are skipped. Writes out/checks/hold_out.json.
JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_26_hold_out/checks/evaluate.py
"""
import json
import os
from pathlib import Path

import numpy as np

from source_jax.data import load_dataset
from source_jax.eval.holdout import (against_full_data, binned, ensemble_stats, growth_ratio, growth_ratio_robust, nn_distance, region_rows,
                                     val_factor_transfer)
from source_jax.eval.metrics import LABEL_NAMES

np.set_printoptions(precision=3, suppress=True, linewidth=170)
OUT = Path(os.environ.get("HOLDOUT_OUT", "runs/2026_11_26_hold_out/out"))  # env: dry runs only
M = 10
REGIONS = {"hot": {"label": "planet_temp", "low": 2000, "high": 1e9}, "band": {"label": "planet_temp", "low": 1000, "high": 1200},
           # stage 6, exploratory (reported only, seed 0): an abundance cut
           "co2": {"label": "log(X_CO2)", "low": -4.5, "high": 1e9}}
LABEL_INDEX = {"planet_temp": 0, "log(X_H2O)": 1, "log(X_CO2)": 2, "log(X_CH4)": 3, "log(X_CO)": 4, "log(X_NH3)": 5}
BINS = {"hot": [2000, 2400, 2800, 3300, 4000, 6000], "band": [1000, 1040, 1080, 1120, 1160, 1200], "co2": [-4.5, -4.4, -4.3, -4.2, -4.1, -4.0]}
VARIANTS = ("b0", "loglik3e4", "mu1e3", "loglik1e5")  # loglik1e5: stage 6, hot seed 0 only, reported
SEEDS = (0, 1, 2)


def load(d, split):
    z = np.load(d / f"predictions_{split}.npz")
    return z["predictions"].astype(np.float64), z["labels"].astype(np.float64)


def run_metrics(d):
    if not (d / "predictions_ood_test.npz").exists():
        return None
    p = {s: load(d, s) for s in ("val", "ood_val", "test", "ood_test")}
    st = {s: ensemble_stats(*p[s]) for s in p}
    meta = json.loads((d / "meta.json").read_text())
    return dict(
        member_val_nll=float(np.mean(meta["best_val_nll"][:M])),
        stats=st,
        r_val=growth_ratio(st["ood_val"], st["val"]),
        r_robust_val=growth_ratio_robust(st["ood_val"], st["val"]),
        r_test=growth_ratio(st["ood_test"], st["test"]),
        factor=val_factor_transfer(*p["val"], *p["ood_val"]),
        binned_ood_val=None,  # filled below (needs the region)
        _pred=p,
    )


def mean_over(ms, f):
    return np.mean([f(m) for m in ms], 0)


def rng_over(ms, f):
    v = np.array([f(m) for m in ms])
    return v.max(0) - v.min(0)


res = {}
for region, h in REGIONS.items():
    j = LABEL_INDEX[h["label"]]  # the held-out label
    for v in VARIANTS:
        for s in SEEDS:
            m = run_metrics(OUT / f"{region}_{v}_seed{s}")
            if m is not None:
                m["binned_ood_val"] = binned(*m["_pred"]["ood_val"], j, BINS[region])
                res[(region, v, s)] = m

report = {"targets": LABEL_NAMES, "regions": REGIONS, "runs": {}, "rules": {}, "distance": {}}
print("targets", LABEL_NAMES)

# ------------------------------------------------------------------ input-space distance (independent of the runs)
for region, h in REGIONS.items():
    d = load_dataset(split="grouped", n_bins=52, holdout=h)
    rng = np.random.default_rng(0)
    sub = lambda x: x[rng.choice(len(x), size=min(4000, len(x)), replace=False)]  # noqa: E731
    dist_val, dist_ood = nn_distance(d.x_train, sub(d.x_val)), nn_distance(d.x_train, sub(d.x_ood_val))
    q = lambda a: np.quantile(a, [0.1, 0.5, 0.9]).round(4).tolist()  # noqa: E731
    report["distance"][region] = dict(val=q(dist_val), ood_val=q(dist_ood), n_train=len(d.x_train), n_val=len(d.x_val),
                                      n_ood_val=len(d.x_ood_val), n_ood_test=len(d.x_ood_test))
    print(f"\n{region}: n_train {len(d.x_train)}, val {len(d.x_val)}, ood_val {len(d.x_ood_val)}, ood_test {len(d.x_ood_test)}")
    print(f"   nearest-training-spectrum distance (shape), 10/50/90 %: val {q(dist_val)}  ood_val {q(dist_ood)}")

# ------------------------------------------------------------------ per run
for (region, v, s), m in sorted(res.items()):
    st = m["stats"]
    print(f"\n{region} {v} seed{s}: member val NLL {m['member_val_nll']:.3f}")
    for split in ("val", "ood_val"):
        x = st[split]
        print(f"   {split:8s} rmse {x['rmse']}  sig_tot {x['sig_tot']}  sig_stat {x['sig_stat']}")
        print(f"   {'':8s} pull_tot std {x['pull_tot_std']} mean {x['pull_tot_mean']}  cov68 {x['cov68']}  rho(stat,|err|) {x['rho_stat_err']}")
    print(f"   r (ood_val/val) {m['r_val']}  robust (median |err|) {m['r_robust_val']}")
    print(f"   val factor k {m['factor']['k']} -> ood pull {m['factor']['pull_std_ood']}")
    report["runs"][f"{region}_{v}_seed{s}"] = dict(
        member_val_nll=m["member_val_nll"], r_val=m["r_val"].tolist(), r_robust_val=m["r_robust_val"].tolist(), r_test=m["r_test"].tolist(),
        stats={sp: {k: np.asarray(a).tolist() for k, a in x.items()} for sp, x in st.items()},
        factor={k: a.tolist() for k, a in m["factor"].items()},
        binned_ood_val=[{k: (np.asarray(a).tolist()) for k, a in row.items()} for row in m["binned_ood_val"]],
    )

# ------------------------------------------------------------------ rules (seed means)
print("\nRULES (mean over the seeds present)")
for region in REGIONS:
    b0 = [res[(region, "b0", s)] for s in SEEDS if (region, "b0", s) in res]
    if not b0:
        continue
    rr = {}
    ratio = mean_over(b0, lambda m: m["stats"]["ood_val"]["rmse"] / m["stats"]["val"]["rmse"])
    hard = ratio >= 1.5  # the hard targets of the region (O0 corrected 2026-11-26 18:44: judged on T, the held-out label)
    o0 = bool(hard[LABEL_INDEX[REGIONS[region]["label"]]])  # the held-out label is hard (T for hot / band)
    r_b0 = mean_over(b0, lambda m: m["r_val"])
    stat_ratio = mean_over(b0, lambda m: m["stats"]["ood_val"]["sig_stat"] / m["stats"]["val"]["sig_stat"])
    print(f"{region} (beta = 0, {len(b0)} seeds): O0 RMSE ood_val / val {ratio} -> hard targets {[t for t, h in zip(LABEL_NAMES, hard) if h]}; O0 (held-out label hard): {o0}")
    print(f"   O1 r {r_b0}  (> 1: over-confident off the data); robust r {mean_over(b0, lambda m: m['r_robust_val'])};  sigma_stat ood / val {stat_ratio}")
    print(f"      pull_tot ood_val {mean_over(b0, lambda m: m['stats']['ood_val']['pull_tot_std'])}  cov68 {mean_over(b0, lambda m: m['stats']['ood_val']['cov68'])}")
    rr["b0"] = dict(n_seeds=len(b0), O0_rmse_ratio=ratio.tolist(), O0=o0, hard=[t for t, h in zip(LABEL_NAMES, hard) if h], O1_r=r_b0.tolist(), sig_stat_ratio=stat_ratio.tolist())
    seed_rng = rng_over(b0, lambda m: m["stats"]["ood_val"]["sig_stat"]) if len(b0) > 1 else np.zeros(6)
    for v in VARIANTS[1:]:
        ms = [res[(region, v, s)] for s in SEEDS if (region, v, s) in res]
        if not ms:
            continue
        b0s = [res[(region, "b0", s)] for s in SEEDS if (region, v, s) in res and (region, "b0", s) in res]
        if not b0s:
            continue
        d_stat = mean_over(ms, lambda m: m["stats"]["ood_val"]["sig_stat"]) - mean_over(b0s, lambda m: m["stats"]["ood_val"]["sig_stat"])
        n_hard = max(int(hard.sum()), 1)
        hard_or_t = hard if hard.any() else np.eye(6, dtype=bool)[LABEL_INDEX[REGIONS[region]["label"]]]
        a = int(np.sum((d_stat > seed_rng) & hard_or_t))
        lr_v, lr_0 = np.abs(np.log(mean_over(ms, lambda m: m["r_val"]))), np.abs(np.log(mean_over(b0s, lambda m: m["r_val"])))
        b = int(np.sum((lr_v < lr_0) & hard_or_t))
        b_other = bool(np.all((lr_v - lr_0)[~hard_or_t] <= 0.1))
        dnll = np.mean([m["member_val_nll"] for m in ms]) - np.mean([m["member_val_nll"] for m in b0s])
        rmse_rel = mean_over(ms, lambda m: m["stats"]["val"]["rmse"]) / mean_over(b0s, lambda m: m["stats"]["val"]["rmse"])
        c = bool(dnll <= 0.1 and int(np.sum(rmse_rel > 1.05)) <= 2)
        ok = bool(o0 and a > n_hard / 2 and b > n_hard / 2 and b_other and c)
        print(f"   O2 {v} ({len(ms)} seeds): (a) sigma_stat ood up by > seed range on {a} of {n_hard} hard targets {np.round(d_stat, 4)}")
        print(f"      (b) |log r| smaller on {b} of {n_hard} hard targets (r {mean_over(ms, lambda m: m['r_val'])}); (b') others not worse by > 0.1: {b_other}")
        print(f"      (c) dNLL val {dnll:+.3f}, RMSE val ratio {rmse_rel} -> {c}")
        print(f"      => passes: {ok}" + ("" if len(ms) == 3 else "  (not final: fewer than 3 seeds)"))
        rr[v] = dict(n_seeds=len(ms), a=a, d_sig_stat=d_stat.tolist(), b=b, b_other=b_other, n_hard=n_hard, dnll_val=float(dnll), rmse_val_ratio=rmse_rel.tolist(), c=c, passes=ok)
    report["rules"][region] = rr

# ------------------------------------------------------------------ reported: same held-out test spectra, held-out model vs full-data model
# Full-data beta = 0 runs on the same split (cosine, 52 bins): cos52_seed0 and stage 4. Their test rows inside a region = that region's ood_test rows.
FULL = [Path("runs/2026_11_26_lr_decay/out/cos52_seed0")] + [OUT / f"full_b0_seed{s}" for s in (1, 2)]
full = [load(d, "test") for d in FULL if (d / "predictions_test.npz").exists()]
print(f"\nREPORTED: held-out test spectra, held-out model vs full-data model ({len(full)} full-data seeds; error = median |error|, error bar = median sigma_tot)")
report["against_full_data"] = {}
for region, h in REGIONS.items():
    if not full:
        break
    fs = [ensemble_stats(p[:, region_rows(y, h)], y[region_rows(y, h)]) for p, y in full]
    ref = {k: np.mean([f[k] for f in fs], 0) for k in fs[0]}
    print(f"{region}: full-data model: error {ref['med_abs_err']}  error bar {ref['sig_tot']}  cov68 {ref['cov68']}")
    for (rg, v, s), m in sorted(res.items()):
        if rg != region:
            continue
        a = against_full_data(*m["_pred"]["ood_test"], ref)
        print(f"   {v} seed{s}: error x{a['error_growth']}  error bar x{a['errorbar_growth']}  -> keep pace {a['keep_pace']}  cov68 {a['cov68']}")
        report["against_full_data"][f"{region}_{v}_seed{s}"] = {k: x.tolist() for k, x in a.items()}

(OUT / "checks").mkdir(parents=True, exist_ok=True)
(OUT / "checks" / "hold_out.json").write_text(json.dumps(report, indent=1))
print("wrote", OUT / "checks" / "hold_out.json")
