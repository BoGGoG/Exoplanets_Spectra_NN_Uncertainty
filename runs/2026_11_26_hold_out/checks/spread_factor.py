"""
Slice 006, exploratory (IDEAS "Towards WASP-39b" item 10; reported, not a rule): can the scale of the ensemble spread be calibrated on a simulated hold-out?
Per target, fit c in sigma_tot^2 = sigma_syst^2 + c * sigma_stat^2 (maximum Gaussian likelihood, grid in log c) on one region's ood_val, then look at
pull width and 68 % coverage on another region's ood_test, on its own ood_test, and on the normal test spectra. beta = 0 runs, per seed.
Writes out/checks/spread_factor.json.
JAX_PLATFORMS=cpu PYTHONPATH=. python runs/2026_11_26_hold_out/checks/spread_factor.py
"""
import json
from pathlib import Path

import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=170)
OUT = Path("runs/2026_11_26_hold_out/out")
REGIONS = ("hot", "band", "co2")
LOG_C = np.linspace(np.log(0.1), np.log(1e4), 400)


def parts(d, split):
    z = np.load(d / f"predictions_{split}.npz")
    p, y = z["predictions"].astype(np.float64), z["labels"].astype(np.float64)
    return p[..., 0].mean(0), p[..., 0].var(0), p[..., 1].mean(0), y  # mu, s2_stat, s2_syst, y


def fit_c(mu, s2_stat, s2_syst, y):
    """Per target: c maximizing the Gaussian likelihood of y under N(mu, s2_syst + c s2_stat)."""
    r2 = (y - mu) ** 2
    nll = [(0.5 * np.log(s2_syst + np.exp(lc) * s2_stat) + 0.5 * r2 / (s2_syst + np.exp(lc) * s2_stat)).mean(0) for lc in LOG_C]
    return np.exp(LOG_C[np.argmin(np.array(nll), 0)])


def check(c, mu, s2_stat, s2_syst, y):
    s = np.sqrt(s2_syst + c * s2_stat)
    z = (mu - y) / s
    return dict(pull=z.std(0), cov68=(np.abs(z) <= 1).mean(0))


res = {}
for s in (0, 1, 2):
    runs = {r: OUT / f"{r}_b0_seed{s}" for r in REGIONS if (OUT / f"{r}_b0_seed{s}" / "predictions_ood_test.npz").exists()}
    if len(runs) < 2:
        continue
    print(f"\nseed {s}")
    for src, d in runs.items():
        c = fit_c(*parts(d, "ood_val"))
        print(f"  c fitted on {src} ood_val: {c}  (sqrt c {np.sqrt(c)})")
        row = {"c": c.tolist()}
        for name, dd, split in [(f"{src} ood_test", d, "ood_test"), (f"{src} normal test", d, "test")] + [
                (f"{dst} ood_test", runs[dst], "ood_test") for dst in runs if dst != src]:
            base, fit = check(1.0, *parts(dd, split)), check(c, *parts(dd, split))
            print(f"    {name:18s} pull {base['pull']} -> {fit['pull']}   cov68 {base['cov68']} -> {fit['cov68']}")
            row[name] = dict(c1=({k: v.tolist() for k, v in base.items()}), fitted={k: v.tolist() for k, v in fit.items()})
        res[f"seed{s}_{src}"] = row
(OUT / "checks").mkdir(parents=True, exist_ok=True)
(OUT / "checks" / "spread_factor.json").write_text(json.dumps(res, indent=1))
print("wrote", OUT / "checks" / "spread_factor.json")
