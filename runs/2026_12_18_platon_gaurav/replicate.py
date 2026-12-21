"""Gaurav's notebook exactly (public compute_depths, P 0.1 Pa-10 bar, no H-, Rayleigh, R = 1000 bins 0.4-10 um) for the 30 worst outliers,
then binned to the 52 bins with our exact average of the piecewise-constant R = 1000 spectrum. Also with H- on. Against his file and ours."""
import sys; from pathlib import Path; import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT)]
from source_jax.platon_sim import single as S, store
from platon.TP_profile import Profile
OUT = Path(__file__).parent / "out"; z = np.load(OUT / "ours.npz"); o, g, u, p, lam, w = (z[k] for k in ("ours", "gaurav", "unbound", "params", "lam", "width"))
ok = ~np.isnan(g).any(1) & ~u; r = np.where(ok[:, None], np.abs((o - g) / g), 0).max(1); worst = np.argsort(-r)[:30]
N = int(np.ceil(np.log(10 / 0.4) / np.log(1 + 1 / 1000))) + 1; e = np.geomspace(0.4e-6, 10e-6, N)
calc = S.make_calculator(); calc.change_wavelength_bins(np.column_stack([e[:-1], e[1:]]))
P = np.geomspace(1e-1, 1e6, 100); X = ["H2O", "CH4", "CO", "CO2", "NH3"]
def one(k, hminus):
    xt = 10 ** p[k, 4:]; bg = 1 - xt.sum(); v = np.concatenate([xt, [bg / 1.17, bg * 0.17 / 1.17]])
    _, d, _ = calc.compute_depths(Profile(P, np.full(100, p[k, 3])), p[k, 0] * 6.957e8, p[k, 2] * 1.89813e27, p[k, 1] * 7.1492e7, logZ=None, CO_ratio=None,
                                  gases=X + ["H2", "He"], vmrs=v, add_gas_absorption=True, add_collisional_absorption=True,
                                  add_H_minus_absorption=hminus, add_scattering=True)
    return store.rebin(e * 1e6, np.asarray(d)[None], lam - w / 2, lam + w / 2)[0]
rel = lambda a, b: np.abs(a / b - 1).max()  # noqa: E731
res = np.array([[rel(one(k, False), g[k]), rel(one(k, True), g[k]), rel(o[k], g[k]), rel(one(k, True), o[k])] for k in worst])
print("max |rel| per spectrum, medians over the 30 worst:")
for nm, c in zip(["his settings vs his file", "his settings + H- vs his file", "ours vs his file", "his settings + H- vs ours"], res.T):
    print(f"  {nm:32s} median {np.median(c):.2e}  max {c.max():.2e}")
