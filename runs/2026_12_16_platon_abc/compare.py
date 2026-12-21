"""Slice 017, step 4: recompute ABC (TauREx) planets with PLATON on the same 52 bins. From the repo root:
    python -m runs.2026_12_16_platon_abc.compare      (or: python runs/2026_12_16_platon_abc/compare.py)
Planets: 50 per T decile of the spectra with T <= 4000 K, seed 0. Writes out/compare.npz (depths in ABC's bin order)."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from source_jax.platon_sim import single as S
from platon.errors import AtmosphereError

OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
z = np.load("data/abc/abc_level1.npz"); T = z["planet_temp_model"]
rng = np.random.default_rng(0); ok = np.where(T <= S.T_MAX)[0]; e = np.quantile(T[ok], np.linspace(0, 1, 11))
idx = np.unique(np.concatenate([rng.choice(ok[(T[ok] >= e[i]) & (T[ok] <= e[i + 1])], 50, replace=False) for i in range(10)]))
lam, w = z["lam"][0], z["width"][0]
theta = np.stack([T] + [np.log10(z[f"{g}_model"]) for g in S.GASES], 1)[idx]
rp, mp, rs, ts = (z[k][idx] for k in ("planet_radius", "planet_mass", "star_radius", "star_temperature"))
calc = S.make_calculator(lam - w / 2, lam + w / 2); calc1 = S.make_calculator(lam - w / 2, lam + w / 2, ref_pressure=1e5)

variants = {"platon": {}, **{f"no_{g}": dict(zero_opacities=[g]) for g in S.GASES}, "star_weighted": "star", "ref_1bar": "ref", "no_He": dict(he_h2=0.0),
            "T_1.05": "T"}
res = {k: np.full((len(idx), len(lam)), np.nan) for k in variants}; fail = []
t0 = time.time()
for i in range(len(idx)):
    for k, v in variants.items():
        kw, c, t = (v if isinstance(v, dict) else {}), calc, theta[i, 0]
        if v == "star": kw = dict(T_star=ts[i])
        if v == "ref": c = calc1
        if v == "T":
            t = min(1.05 * t, S.T_MAX)
        try:
            res[k][i] = S.transit_depth(c, t, theta[i, 1:], rp[i], mp[i], rs[i], **kw)[1]
        except AtmosphereError as err:
            fail.append((int(idx[i]), k, str(err)))
            if k == "platon": print("rejected", idx[i], theta[i, 0], rp[i], mp[i], err)
print(f"{len(idx)} planets x {len(variants)} variants in {time.time() - t0:.0f} s; failures {len(fail)}")
np.savez(OUT / "compare.npz", idx=idx, theta=theta, rp=rp, mp=mp, rs=rs, ts=ts, lam=lam, width=w, abc=z["depth"][idx], noise=z["noise"][idx], **res)
