"""
Slice 005 evaluation of ensembles (validation criteria + test table).
JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_24_nodropout/checks/evaluate.py DIR [DIR ...]
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from source_jax.eval.metrics import combine, coverage, fit_variance_scale, summary

np.set_printoptions(precision=3, suppress=True, linewidth=160)
for d in map(Path, sys.argv[1:]):
    meta = json.loads((d / "meta.json").read_text())
    M = meta["train_cfg"]["n_members"]
    h = [json.loads(line) for line in (d / "history.jsonl").read_text().splitlines()][-1]
    v, t = np.load(d / "predictions_val.npz"), np.load(d / "predictions_test.npz")
    nll = np.array(meta["best_val_nll"][:M])
    print(f"\n===== {d}\nmember val NLL {nll.mean():.3f} +- {nll.std(ddof=1):.3f}  best epochs {meta['best_epoch'][:M]}"
          f"  final train NLL {np.mean(h['train_nll'][:M]):.3f} final val NLL {np.mean(h['val_nll'][:M]):.3f}")
    for name, z in (("val", v), ("test", t)):
        p, y = z["predictions"].astype(float), z["labels"].astype(float)
        e = p[..., 0] - y
        pull = e / np.sqrt(p[..., 1])
        c = combine(p)
        z_ = (c["mu"] - y) / np.sqrt(c["s2_tot"])
        print(f"[{name}] member pull std   ", pull.std((0, 1)))
        print(f"[{name}] member cov68      ", (abs(pull) <= 1).mean((0, 1)))
        print(f"[{name}] ens pull std (a)  ", z_.std(0))
        print(f"[{name}] ens cov68 (a)     ", coverage(c["mu"], c["s2_tot"], y)[0.683])
        if name == "val":
            print("[val] scale k (a)        ", fit_variance_scale(p, y))
    k = fit_variance_scale(v["predictions"].astype(float), v["labels"].astype(float))
    for lab, kw in (("a", {}), ("a+d", dict(var_scale=k))):
        s = summary(p, y, **kw)
        for m in ("rmse", "mae", "cov0.683", "cov0.954", "pull_tot_std", "pull_stat_std", "sig_stat/sig_syst", "ence", "nll"):
            if lab == "a" or m in ("cov0.683", "cov0.954", "ence", "nll", "pull_tot_std"):
                print(f"[test {lab}] {m:18s}", np.array(list(s[m].values())))
    print("[test] median |e| ens    ", np.median(abs(c["mu"] - y), 0), " ens/member", np.median(abs(c["mu"] - y), 0) / np.median(abs(e), 1).mean(0))
    print("[test] RMSE ens/member   ", np.sqrt(((c["mu"] - y) ** 2).mean(0)) / np.sqrt((e**2).mean(1)).mean(0))
    pr = list(combinations(range(M), 2))[:20]
    print("[test] err corr spearman ", np.array([np.mean([spearmanr(e[a, :, j], e[b, :, j])[0] for a, b in pr]) for j in range(6)]))
    print("[test] spearman(sig_stat,|err|)", np.array([spearmanr(np.sqrt(c["s2_stat"][:, j]), abs(c["mu"][:, j] - y[:, j]))[0] for j in range(6)]),
          " (sig_tot,|err|)", np.array([spearmanr(np.sqrt(c["s2_tot"][:, j]), abs(c["mu"][:, j] - y[:, j]))[0] for j in range(6)]))
