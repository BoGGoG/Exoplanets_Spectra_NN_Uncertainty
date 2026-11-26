"""
Grouped (by planet) vs random split, criteria fixed beforehand (docs/slices/005-no-dropout-repulsion.md, 2026-11-25 19:59).
Compared on the same spectra: rows in the grouped test set and in the original test set. The references (beta0_seed{0,1,2},
random split) saw the planets of these rows in training, the grouped run did not.
JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_25_grouped_split/checks/evaluate.py [seed]   (default 0)
"""
import json
import sys
from pathlib import Path

import numpy as np

from source_jax.data import load_grouped_split, load_split_indices
from source_jax.eval.metrics import LABEL_NAMES, combine, summary

np.set_printoptions(precision=3, suppress=True, linewidth=170)
REF, OUT = "runs/2026_11_24_nodropout/out/", "runs/2026_11_25_grouped_split/out/"
N_ORIG_TRAIN = 84_709  # rows of the train CSV (train + val); original test rows follow
RUN = f"grouped_seed{sys.argv[1] if len(sys.argv) > 1 else 0}"


def load(run, split):
    z = np.load(f"{run}/predictions_{split}.npz")
    return z["predictions"].astype(float), z["labels"].astype(float)


_, y_all, tr, va, te = load_grouped_split()
T = np.round(y_all[:, 0], 6)
g_pred, g_y = load(OUT + RUN, "test")
assert len(g_y) == len(te) and np.allclose(g_y, y_all[te], rtol=1e-3, atol=1e-3)
sel = te >= N_ORIG_TRAIN  # positions in the grouped test set that are original test rows
rows = te[sel] - N_ORIG_TRAIN
new, y, groups = g_pred[:, sel], y_all[te][sel], T[te][sel]
refs = []
for i in range(3):
    p, ry = load(f"{REF}beta0_seed{i}", "test")
    assert np.allclose(ry[rows], y, rtol=1e-3, atol=1e-3)
    refs.append(p[:, rows])
orig_train_T = set(T[:N_ORIG_TRAIN][load_split_indices()[0]])
print(f"same spectra: {len(y)} rows, {len(set(groups))} planets; rows whose T is in the train part: "
      f"references {np.mean([t in orig_train_T for t in groups]):.3f}, grouped run {np.isin(groups, T[tr]).mean():.3f}")
meta = json.load(open(OUT + RUN + "/meta.json"))
hist = [json.loads(line) for line in open(OUT + RUN + "/history.jsonl")]
train = np.array([h["train_nll"][:10] for h in hist])
print(f"grouped run: epochs {len(hist)}, best epochs {meta['best_epoch']}, best val NLL {np.mean(meta['best_val_nll']):.3f} (its own val), "
      f"final train/val NLL {train[-1].mean():.3f} / {np.mean(hist[-1]['val_nll'][:10]):.3f}, "
      f"spike epochs {[i for i in range(1, len(hist)) if train[i].max() > 0]}")


def mean_mu(p):
    return combine(p)["mu"]


err_new, err_refs = mean_mu(new) - y, [mean_mu(p) - y for p in refs]
rmse = lambda e: np.sqrt((e**2).mean(0))  # noqa: E731
med = lambda e: np.median(np.abs(e), 0)  # noqa: E731
ratio = lambda f, en, er: f(en) / np.mean([f(e) for e in er], 0)  # noqa: E731
print("\n                     ", LABEL_NAMES)
for name, f in (("RMSE", rmse), ("median |error|", med)):
    print(f"{name:15s} refs  ", np.array([f(e) for e in err_refs]).round(4).tolist())
    print(f"{name:15s} grouped", f(err_new))
r_rmse, r_med = ratio(rmse, err_new, err_refs), ratio(med, err_new, err_refs)
uniq, inv = np.unique(groups, return_inverse=True)
members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
rng = np.random.default_rng(0)
boot = {"rmse": [], "med": []}
for _ in range(2000):
    idx = np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
    boot["rmse"].append(ratio(rmse, err_new[idx], [e[idx] for e in err_refs]))
    boot["med"].append(ratio(med, err_new[idx], [e[idx] for e in err_refs]))
lo, hi = np.percentile(boot["rmse"], [2.5, 97.5], axis=0)
mlo, mhi = np.percentile(boot["med"], [2.5, 97.5], axis=0)
print("RMSE ratio     ", r_rmse, "95 %:", lo, hi)
print("median ratio   ", r_med, "95 %:", mlo, mhi)

mem = lambda p: ((p[..., 0] - y) / np.sqrt(p[..., 1])).std((0, 1))  # noqa: E731
print("\nmember pull std (same spectra): refs", np.array([mem(p) for p in refs]).round(3).tolist(), "grouped", mem(new))
print("member pull std (full test): grouped", ((g_pred[..., 0] - y_all[te]) / np.sqrt(g_pred[..., 1])).std((0, 1)))
for name, p, yy in [("grouped, same", new, y), ("ref seed0, same", refs[0], y), ("grouped, full test", g_pred, y_all[te])]:
    s = summary(p, yy)
    print(f"\n{name}: " + "; ".join(f"{k} {np.array(list(s[k].values()))}" for k in
          ("rmse", "sig_stat/sig_syst", "pull_tot_std", "pull_stat_std", "cov0.683")))

A = (r_rmse > 1.10) & (lo > 1)
B = int((mem(new) > 1.2).sum())
print(f"\nCriterion A (T or >= 2 abundances): T {A[0]}, abundances {int(A[1:].sum())} -> {bool(A[0] or A[1:].sum() >= 2)}")
print(f"Criterion B (member pull std > 1.2 in >= 3 targets): {B} targets -> {B >= 3}")

# for the slice 005 notebook / notes: one json per seed
_out = Path(OUT) / "checks"
_out.mkdir(exist_ok=True)
(_out / f"{RUN}.json").write_text(json.dumps(dict(
    run=RUN, n_rows=int(len(y)), n_planets=int(len(set(groups))), targets=LABEL_NAMES,
    rmse_ratio=r_rmse.tolist(), rmse_ratio_lo=lo.tolist(), rmse_ratio_hi=hi.tolist(),
    median_ratio=r_med.tolist(), median_ratio_lo=mlo.tolist(), median_ratio_hi=mhi.tolist(),
    member_pull=mem(new).tolist(), member_pull_refs=[mem(p).tolist() for p in refs],
    rmse=rmse(err_new).tolist(), rmse_refs=[rmse(e).tolist() for e in err_refs],
    best_val_nll=float(np.mean(meta["best_val_nll"][:10])), crit_A=bool(A[0] or A[1:].sum() >= 2), crit_B=bool(B >= 3),
), indent=1))
print(f"written {_out / (RUN + '.json')}")
