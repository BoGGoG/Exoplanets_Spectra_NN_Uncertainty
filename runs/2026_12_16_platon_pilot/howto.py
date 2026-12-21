"""One example planet with one thing changed at a time, for the notebook (CPU is enough). Writes out/howto.csv."""
import sys; from pathlib import Path; import numpy as np, polars as pl
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from source_jax.platon_sim import single as S
e = np.geomspace(.5, 7.8, 276); calc = S.make_calculator(e[:-1], e[1:]); X = np.array([-4., -5., -5., -4., -6.]); rows = []
def add(change, value, T=1200., x=X, **k):
    lam, d = S.transit_depth(calc, T, x, 1.2, .6, 1., **k); rows.extend(dict(change=change, value=value, lam=float(a), depth=float(1e6 * b)) for a, b in zip(lam, d))
for T in (800, 1200, 1800): add("temperature", f"{T} K", T=T)
for j, g in enumerate(S.GASES):
    for lx in (X[j] - 1.5, X[j], X[j] + 1): add(g, f"log X = {lx:g}", x=np.where(np.arange(5) == j, lx, X))
for p, n in ((np.inf, "no clouds"), (1e3, "cloud top at 10 mbar"), (1e2, "cloud top at 1 mbar")): add("clouds", n, cloudtop_pressure=p)
pl.DataFrame(rows).write_csv(HERE / "out/howto.csv"); print(len(rows))
