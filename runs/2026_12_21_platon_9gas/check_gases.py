"""How visible is each of the nine gases? 200 random planets from the prior of config.toml, each computed with all gases and without gas k;
52 Ariel bins, constant offset removed, in units of the ABC noise of the same planet. About 1 min on the CPU. Writes out/check_gases.txt."""
import sys, tomllib; from pathlib import Path; import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from source_jax.platon_sim import forward as F, generate as Gn, store
cfg = Gn.Config(**tomllib.loads((HERE / "config.toml").read_text())); atm = cfg.atmosphere(); N = 200
tab = Gn.planet_table(cfg.planets, cfg.t_max); rng = np.random.default_rng(1); i = rng.integers(len(tab["T"]), size=N)
lo, hi = np.array(list(cfg.log_x.values())).T; x = rng.uniform(lo, hi, (N, len(lo))); p = {k: v[i] for k, v in tab.items()}
z = np.load(cfg.planets); noise = z["noise"][p["abc_row"]]; lam, w = z["lam"][0], z["width"][0]
calc = F.range_calculator(cfg.lam_min, cfg.lam_max, atm.gases, ref_pressure=atm.p_bottom); m = F.unbinned(F.make(calc=calc, atm=atm), calc)
e = store.coarse_edges(m.lam, cfg.coarsen)
def run(lx):
    d, u = (np.asarray(a) for a in F.depths(m, p["T"], lx, p["rp"], p["mp"], p["rs"], p["ts"], coarsen=cfg.coarsen))
    return store.rebin(e, d, lam - w / 2, lam + w / 2), u
full, u = run(x); lines = [f"{N} planets, {u.sum()} rejected as unbound, all finite: {np.isfinite(full[~u]).all()}",
                           "gas   matters (> 1 sigma rms)   same, only log X > -5   strongest bins (um)"]
for k, g in enumerate(atm.gases):
    y = x.copy(); y[:, k] = -30; d, uk = run(y); ok = ~u & ~uk
    r = ((full - d) / noise)[ok]; r -= r.mean(1, keepdims=True); s = np.sqrt((r**2).mean(1)); a = x[ok, k] > -5
    top = np.argsort(-np.abs(r[a]).mean(0))[:3]
    lines.append(f"{g:5s} {(s > 1).mean():12.0%} {(s[a] > 1).mean():24.0%} (n = {a.sum():3d})        " + ", ".join(f"{v:.2f}" for v in sorted(lam[top])))
(HERE / "out").mkdir(exist_ok=True); (HERE / "out/check_gases.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
