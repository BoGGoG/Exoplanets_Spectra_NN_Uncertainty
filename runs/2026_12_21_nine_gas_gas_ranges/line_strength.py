"""Slice 018, step 4: are hot lines missing in PLATON's opacities? CPU. Cross section integrated over wavenumber, against its value at 300 K.
PLATON's files hold cross section / (k_B T), so they are multiplied by T first.
For a complete line list this total band strength changes only slowly with temperature; a strong fall towards hot means missing hot lines (rough test)."""
import json
from pathlib import Path
import numpy as np
D = Path.home() / "Programs/platon/platon/data"; OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
lam, T, P = (np.load(D / f"{n}.npy") for n in ("wavelengths", "temperatures", "pressures"))
nu = 1 / lam; ip = int(np.argmin(np.abs(np.log(P / 1e4)))); show = [300, 600, 1000, 1500, 2000, 2500, 3000]; it = [int(np.argmin(np.abs(T - t))) for t in show]
print("pressure", P[ip], "Pa; T", T[it]); res = {}
for g in ("H2O", "CO2", "CH4", "CO", "NH3", "HCN", "SO2", "C2H2", "CS2"):
    k = np.load(D / f"Absorption/absorb_coeffs_{g}.npy", mmap_mode="r"); assert k.shape == (len(T), len(P), len(lam)), k.shape
    s = np.array([-np.trapezoid(np.asarray(k[i, ip], float), nu) * T[i] for i in it]); res[g] = (s / s[0]).tolist(); print(f"{g:5s}", (s / s[0]).round(3), f"300 K: {s[0]:.3g}", flush=True)
(OUT / "line_strength.json").write_text(json.dumps(dict(T=T[it].tolist(), relative=res), indent=1))
