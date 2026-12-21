"""Where do PLATON and ABC differ (bins 0.95 and 4.31 um, worst planets)? Residuals in scale heights, relative to nearby bins."""
import sys; from pathlib import Path; import numpy as np
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[2])]
import score as C
from source_jax.platon_sim import single as S
c = C.load(); ok = np.isfinite(c["platon"]).all(1); c = {k: (v[ok] if v.shape[:1] == ok.shape else v) for k, v in c.items()}
n, abc, p, dh, th, lam, w = c["noise"], c["abc"], c["platon"], C.depth_of_one_h(c), c["theta"], c["lam"], c["width"]
dH = (p - abc) / dh[:, None]; b95, b43 = np.argmin(abs(lam - .95)), np.argmin(abs(lam - 4.31))
def med(x): return np.round(np.quantile(x, [.05, .25, .5, .75, .95]), 2)
for nm, b in (("0.55", 0), ("0.70", 1), ("0.95", b95), ("1.16", 3), ("2.1", 12), ("4.31", b43)):
    print(f"{nm:5s} (PLATON - ABC)/H quantiles", med(dH[:, b]), "| noise/H", np.round(np.median(n[:, b] / dh), 2))
    for j in range(6): print("     corr with", ("T", *S.GASES)[j], np.round(np.corrcoef(dH[:, b], th[:, j])[0, 1], 2), end="")
    print()
gasfree = np.max([C.rms_sigma(c[f"no_{g}"], p, n) for g in S.GASES], 0); m = gasfree < np.quantile(gasfree, .05)
print("planets with the weakest gas features, dH at first 4 bins", np.round(np.median(dH[m][:, :4], 0), 2))
# other bin edges for the 0.95 um photometer, on 60 planets
sel = np.random.default_rng(1).choice(len(p), 60, replace=False)
for lo, hi in ((.80, 1.10), (.796, 1.104), (.85, 1.05), (.90, 1.00), (.75, 1.10), (.80, 1.15), (.85, 1.10), (.80, 1.00)):
    calc = S.make_calculator(np.array([lo]), np.array([hi]))
    d = np.array([S.transit_depth(calc, th[i, 0], th[i, 1:], c["rp"][i], c["mp"][i], c["rs"][i])[1][0] for i in sel])
    r = (d - abc[sel, b95]) / dh[sel]; print(f"bin {lo}-{hi}: median diff/H {np.median(r):+.3f}, median |diff| {np.median(abs(r)):.3f}")
r = C.rms_sigma(p, abc, n); o = np.argsort(-r)[:12]
for i in o:
    s = C.shape(p, abc, n)[i] / n[i]; k = np.argsort(-abs(s))[:3]
    print(f"worst {c['idx'][i]} rms {r[i]:.2f} T {th[i,0]:.0f} logX", np.round(th[i, 1:], 1), f"H/R {dh[i]*(c['rs'][i]*6.957e8)**2/2/(c['rp'][i]*7.1492e7)**2:.3f} worst bins", [(round(lam[a], 2), round(s[a], 1)) for a in k])
hr = dh * (c["rs"] * 6.957e8) ** 2 / 2 / (c["rp"] * 7.1492e7) ** 2
print("corr rms with logX", np.round([np.corrcoef(r, th[:, j])[0, 1] for j in range(1, 6)], 2), "with H/R", np.corrcoef(r, hr)[0, 1].round(2))
no2 = np.ones(52, bool); no2[[b95, b43]] = False
r2 = np.sqrt((lambda s: (s**2).mean(1))(C.shape(p[:, no2], abc[:, no2], n[:, no2]) / n[:, no2])); print("rms/sigma without the two bins", np.median(r2).round(2), np.quantile(r2, .95).round(2))
