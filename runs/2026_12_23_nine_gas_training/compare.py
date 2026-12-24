"""Slice 019: does an ensemble repair what is weak in its single networks? Development data only; reads the files of evaluate_dev.py and diagnose.py.

    PYTHONPATH=. $JPY <this file> out/<ensemble>        -> <ensemble>/compare.json; the members need their own evaluation first

"Same" = the parameters that every single network detects (sd < 0.3 prior sd), so all columns are judged on the same cases."""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from source_jax.platon_sim import density

LEVELS, D_SETS = ("10", "30", "100"), ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs")
CLASSES = ((0, 3), (3, 30), (30, 300), (300, np.inf))


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def main(ens):
    ens = Path(ens)
    names = json.loads((ens / "members.json").read_text())
    dirs = [ens.parent / n for n in names] + [ens]
    dev, sn, out = [load(d / "dev.npz") for d in dirs], load(ens / "diag_val.npz")["sn"], dict(columns=[*names, "ensemble"])
    z = dev[-1]["val_z"]
    assert all(np.array_equal(z, d["val_z"]) for d in dev)

    lp = density.log_prob_members(dev[-1]["val_mu"], dev[-1]["val_L"], z)
    out["size"] = {m: [float(-np.mean(np.logaddexp.reduce(lp[list(c)], axis=0) - np.log(m))) for c in combinations(range(len(lp)), m)] for m in range(1, len(lp) + 1)}
    out["nll_val"] = [float(d["val_nll"].mean()) for d in dev]
    gain = np.mean([d["val_nll"] for d in dev[:-1]], 0) - dev[-1]["val_nll"]
    out["gain"] = [float(gain.mean()), float(gain.std() / np.sqrt(len(gain)))]
    out["gain_by_sn"] = [[float(gain[q].mean()), float(gain[q].std() / np.sqrt(q.sum()))] for q in ((sn >= a) & (sn < b) for a, b in CLASSES)]

    ms = [density.moments(d["val_mu"], d["val_L"]) for d in dev]
    same = np.all([sd < 0.3 for _, sd in ms[:-1]], 0)
    pull = [np.abs(z - m) / sd for m, sd in ms]
    out["detected"] = [int((sd < 0.3).sum()) for _, sd in ms]
    out["miss4_own"] = [int(((p > 4) & (sd < 0.3)).sum()) for p, (_, sd) in zip(pull, ms)]
    out["same"], out["miss4_same"], out["miss3_same"] = int(same.sum()), [int((p[same] > 4).sum()) for p in pull], [int((p[same] > 3).sum()) for p in pull]
    any4 = np.any([(p > 4) & (sd < 0.3) for p, (_, sd) in zip(pull[:-1], ms)], 0)
    out["miss4_any_single"], out["miss4_any_still"], out["miss4_any_undetected"] = int(any4.sum()), int((any4 & (pull[-1] > 4) & (ms[-1][1] < 0.3)).sum()), int((any4 & (ms[-1][1] >= 0.3)).sum())

    out["twins"] = {}
    for f in sorted(ens.glob("twin_*.npz")):
        t = [load(d / f.name) for d in dirs]
        cov, own = np.empty((3, len(t))), np.empty((3, len(t)))
        for i, l in enumerate(LEVELS):
            q = np.all([x["sd_" + l] < 0.3 for x in t[:-1]], 0)
            for j, x in enumerate(t):
                inside = np.abs(x.get("pit_" + l, ndtr((x["z"] - x["mu_" + l]) / x["sd_" + l])) - 0.5) < 0.5 * 0.6827
                cov[i, j], own[i, j] = 100 * inside[q].mean(), 100 * inside[x["sd_" + l] < 0.3].mean()
        out["twins"][f.stem[5:]] = dict(cover_same=cov.mean(0).tolist(), cover_own=own.mean(0).tolist(), nll=[float(np.mean([x["nll_" + l].mean() for l in LEVELS])) for x in t])

    out["retrieval"] = {}
    for s in D_SETS:
        rows = {}
        for who in ("all", "visible"):
            c, w, far = [], [], []
            for d in dev:
                q = d[s + "_visible"] if who == "visible" else np.ones(100, bool)
                m, sd = density.moments(d[s + "_mu"], d[s + "_L"])
                off = (np.abs(m - d[s + "_r_mean"]) / d[s + "_r_sd"])[q]
                c.append(np.median(off, 0).tolist()); w.append(np.median((sd / d[s + "_r_sd"])[q], 0).tolist()); far.append(float((off > 1).mean()))
            rows[who] = dict(center=c, width=w, differs=far)
        out["retrieval"][s] = rows | dict(lnq=[float(d[s + "_lnq"].mean()) for d in dev])
    (ens / "compare.json").write_text(json.dumps(out, indent=1))

    f = lambda v, p=2: "  ".join(f"{x:8.{p}f}" for x in v)  # noqa: E731
    print("columns:", out["columns"])
    print("nll_val", f(out["nll_val"], 3), "| gain over the mean single network", out["gain"], "by S/N", out["gain_by_sn"])
    print("by size", {m: np.round([np.mean(v), np.min(v), np.max(v)], 3).tolist() for m, v in out["size"].items()})
    print("detected", out["detected"], "| > 4 sd, own", out["miss4_own"], f"| same ({out['same']}): > 4 sd", out["miss4_same"], "> 3 sd", out["miss3_same"])
    print("misses of any single network", out["miss4_any_single"], "still misses", out["miss4_any_still"], "no longer detected", out["miss4_any_undetected"])
    for n, t in out["twins"].items():
        print(f"{n:20s} 68 % same {f(t['cover_same'], 1)} | own {f(t['cover_own'], 1)} | loss {f(t['nll'])}")
    for s, r in out["retrieval"].items():
        for who in ("all", "visible"):
            v = r[who]
            print(f"{s:18s} {who:8s} T center {f([c[0] for c in v['center']])} | T width {f([w[0] for w in v['width']])} | differs {f([100 * x for x in v['differs']], 1)} % | in target (center) "
                  f"{[int((np.array(c) <= 0.3).sum()) for c in v['center']]} (width) {[int(((np.array(w) >= 0.85) & (np.array(w) <= 1.2)).sum()) for w in v['width']]}")
        print(f"{s:18s} mean ln q on retrieval samples {f(r['lnq'])}")


if __name__ == "__main__":
    main(sys.argv[1])
