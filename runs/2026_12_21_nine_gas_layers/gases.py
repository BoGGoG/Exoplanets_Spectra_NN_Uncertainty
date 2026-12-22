"""Slice 018: which gas makes the difference between the top pressures? Leave one gas out (log X = -30) and see how much of
d = depth(1e-9 bar, 143 layers) - depth(1e-6 bar, 100 layers) disappears. GPU, < 1 min → out/gases.{json,npz}. Same 150 planets as run.py, Ariel bins, assumed noise 30 ppm at R = 100.
Share of a gas = 1 - sum((d_without / s)^2) / sum((d / s)^2) (noise-weighted). Shares need not add up to 100 % (bands overlap; mu changes a little)."""
import json, sys, tomllib
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from source_jax.binning import instruments as I
from source_jax.platon_sim import forward as F, generate as G, store
OUT = Path(__file__).parent / "out"
cfg = G.Config(**tomllib.loads((ROOT / "runs/2026_12_21_nine_gas_database/config.toml").read_text())); GASES = list(cfg.log_x)
N = 150; rng = np.random.default_rng(1)
T, rp, mp, rs = rng.uniform([300, 0.1, 0.01, 0.5], [3000, 2, 5, 2], (N, 4)).T; logx = rng.uniform(-9, -3, (N, 9))
calc = F.range_calculator(0.45, 8.0, tuple(GASES), ref_pressure=cfg.p_bottom)
models = {top: F.unbinned(F.make(calc=calc, atm=replace(cfg, p_top=top, n_layers=n).atmosphere()), calc) for top, n in ((1e-1, 100), (1e-4, 143))}
edges = store.coarse_edges(models[1e-1].lam, 1); lo, hi = I.layout("ariel"); s = 30 * np.sqrt((lo + hi) / 2 / (hi - lo) / 100); c = (lo + hi) / 2
def diff(lx):
    out, bad = [], np.zeros(N, bool)
    for top in (1e-4, 1e-1):
        o = [F.depths(models[top], T[k], lx[k], rp[k], mp[k], rs[k], cfg.t_star) for k in np.array_split(np.arange(N), 6)]
        out.append(store.rebin(edges, np.concatenate([np.asarray(a, float) for a, _ in o]) * 1e6, lo, hi)); bad |= np.concatenate([np.asarray(u) for _, u in o])
    return out[0] - out[1], bad
d, bad = diff(logx); without = {}
for g, name in enumerate(GASES):
    lx = logx.copy(); lx[:, g] = -30; without[name], b = diff(lx); bad |= b
ok = ~bad; chi = ((d / s) ** 2).sum(1)
share = {n: 1 - ((w / s) ** 2).sum(1) / chi for n, w in without.items()}
z = np.abs(d / s).max(1); hit = ok & (z > 1)
print(f"{ok.sum()} planets; {hit.sum()} with a difference > 1 sigma in a bin")
main = np.array([max(GASES, key=lambda n: share[n][i]) for i in range(N)])
res = {"planets_over_1sigma": int(hit.sum()), "main_gas": {}, "examples": {}}
print("main gas (largest share) of the planets > 1 sigma: count, median share, median log X of that gas")
for g, n in enumerate(GASES):
    m = hit & (main == n)
    if m.any():
        res["main_gas"][n] = dict(count=int(m.sum()), median_share=float(np.median(share[n][m])), median_logx=float(np.median(logx[m, g])))
        print(f"  {n:5s} {m.sum():3d}  {np.median(share[n][m]):.0%}  {np.median(logx[m, g]):.1f}")
print("median log X of each gas when it has a share > 25 % (planets > 1 sigma):", {n: (round(float(np.median(logx[hit & (share[n] > .25), g])), 1), int((hit & (share[n] > .25)).sum())) for g, n in enumerate(GASES) if (hit & (share[n] > .25)).any()})
for i, q in zip((41, 138, 130), (50, 85, 95)):
    top = {n: float(share[n][i]) for n in sorted(GASES, key=lambda n: -share[n][i])[:4]}
    big = np.argsort(-np.abs(d[i] / s))[:4]
    bins = [(float(c[b]), float(d[i, b]), max(GASES, key=lambda n: d[i, b] - without[n][i, b]), float(max(d[i, b] - without[n][i, b] for n in GASES) / d[i, b])) for b in big]
    res["examples"][q] = dict(planet=i, shares=top, bins=bins)
    print(f"example {q} % (planet {i}): shares", {k: f"{v:.0%}" for k, v in top.items()}, "| largest bins (um, ppm, gas, part of the bin):", [(round(a, 2), round(b, 1), g, f"{f:.0%}") for a, b, g, f in bins])
(OUT / "gases.json").write_text(json.dumps(res, indent=1))
# arrays for notebooks/slice_018_gases.py (ppm; without[g] = d with gas g left out)
np.savez(OUT / "gases.npz", gases=np.array(GASES), d=d, without=np.stack([without[n] for n in GASES]), s=s, lo=lo, hi=hi, ok=ok,
         T=T, rp=rp, mp=mp, rs=rs, logx=logx)
