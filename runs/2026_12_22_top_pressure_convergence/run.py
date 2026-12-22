"""Slice 018: does the transit depth converge as the model atmosphere ends higher up? Is the 1e-6 -> 1e-9 bar effect numerical?
Top pressure from 1e-6 to 1e-9 bar in 10 log steps, continued to 1e-12 bar (beyond PLATON's opacity tables, which end at 1e-9 bar = 1e-4 Pa:
there the cross sections are clamped to their 1e-9 bar values, fine because the lines are Doppler-broadened at such pressures).
Layers equally thick at every top (100 layers for 10 bar -> 1e-6 bar = 7 decades); every top also with twice the layers (numerical check).
Same 150 planets as runs/2026_12_21_nine_gas_layers/gases.py (seed 1), Ariel bins. GPU, a few minutes -> out/convergence.npz, out/run.log."""
import sys, time, tomllib
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from source_jax.binning import instruments as I
from source_jax.platon_sim import forward as F, generate as G, store
OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
cfg = G.Config(**tomllib.loads((ROOT / "runs/2026_12_21_nine_gas_database/config.toml").read_text())); GASES = list(cfg.log_x)
N = 150; rng = np.random.default_rng(1)
T, rp, mp, rs = rng.uniform([300, 0.1, 0.01, 0.5], [3000, 2, 5, 2], (N, 4)).T; logx = rng.uniform(-9, -3, (N, 9))
tops_bar = np.r_[np.geomspace(1e-6, 1e-9, 10), 1e-10, 1e-11, 1e-12]
calc = F.range_calculator(0.45, 8.0, tuple(GASES), ref_pressure=cfg.p_bottom)
lo, hi = I.layout("ariel"); s = 30 * np.sqrt((lo + hi) / 2 / (hi - lo) / 100)
depth = np.full((len(tops_bar), 2, N, len(lo)), np.nan); bad = np.zeros((len(tops_bar), 2, N), bool); layers = np.zeros((len(tops_bar), 2), int)
edges = None
for t, top in enumerate(tops_bar):
    decades = np.log10(cfg.p_bottom / (top * 1e5))
    for v, factor in enumerate((1, 2)):
        n = int(round(factor * 100 * decades / 7)); layers[t, v] = n; t0 = time.time()
        model = F.unbinned(F.make(calc=calc, atm=replace(cfg, p_top=top * 1e5, n_layers=n).atmosphere()), calc)
        if edges is None:
            edges = store.coarse_edges(model.lam, 1)
        o = [F.depths(model, T[k], logx[k], rp[k], mp[k], rs[k], cfg.t_star) for k in np.array_split(np.arange(N), 6)]
        depth[t, v] = store.rebin(edges, np.concatenate([np.asarray(a, float) for a, _ in o]) * 1e6, lo, hi)
        bad[t, v] = np.concatenate([np.asarray(u) for _, u in o])
        print(f"top {top:.2e} bar, {n} layers: {bad[t, v].sum()} unbound, {time.time() - t0:.0f} s", flush=True)
np.savez(OUT / "convergence.npz", tops_bar=tops_bar, layers=layers, depth=depth, bad=bad, s=s, lo=lo, hi=hi, T=T, rp=rp, mp=mp, rs=rs, logx=logx, gases=np.array(GASES))
ok = ~bad.any((0, 1))
z = np.abs((depth[:, 0] - depth[-1, 0]) / s)[:, ok].max(-1)          # top, planet: largest difference to the 1e-12 bar result, sigma
num = np.abs((depth[:, 1] - depth[:, 0]) / s)[:, ok].max(-1)         # top, planet: twice the layers - once
print(f"{ok.sum()} planets accepted at every top")
for t, top in enumerate(tops_bar):
    print(f"{top:.2e} bar: vs 1e-12 bar median {np.median(z[t]):.3g}, 95 % {np.percentile(z[t], 95):.3g}, max {z[t].max():.3g} sigma | "
          f"2x layers: max {num[t].max():.3g} sigma")
