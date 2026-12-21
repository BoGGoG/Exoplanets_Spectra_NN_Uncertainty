"""Slice 018: up to which temperature do PLATON 7's files have CH4 and NH3 absorption, and is it still complete there? CPU.
Band strength = cross section integrated over wavenumber, 0.5-20 um, 1 mbar; the files store sigma n, n = P / kT, hence the factor T. A complete line list keeps it nearly constant with T; a drop means missing hot lines.
Reference 1500 K, not 300 K: when cold, part of the rotational band (NH3, H2O) lies beyond 20 um, so a ratio to 300 K depends on the cut."""
from pathlib import Path
import numpy as np, platon
d = Path(platon.__file__).parent / "data"; T, P, lam = (np.load(d / f"{k}.npy") for k in ("temperatures", "pressures", "wavelengths"))
w = (lam > .5e-6) & (lam < 20e-6); nu = 1 / lam[w]; ip = int(np.where(np.isclose(P, 100))[0][0]); show = [300, 1000, 1500, 1600, 2000, 2500, 3000, 3500, 4000]
print("T grid", T.min(), T.max(), "| band strength relative to 1500 K at", show)
for g in ("CH4", "NH3", "H2O", "CO2"):
    a = np.array(np.load(d / f"Absorption/absorb_coeffs_{g}.npy", mmap_mode="r")[:, ip][:, w])
    S = T * np.array([-np.trapezoid(r, nu) for r in a]); S /= S[T == 1500]
    same = [int(T[i]) for i in range(1, len(T)) if np.array_equal(a[i], a[i - 1])]
    print(g, "finite", np.isfinite(a).all(), "| T without any absorption:", T[(a > 0).sum(1) == 0], "| share of points > 0 at 3000 K", (a[T == 3000] > 0).mean().round(3), "| T identical to the one below:", same)
    print("   ", [round(float(S[T == t][0]), 2) for t in show])
p = np.load("/home/bigbogo/Documents/Projects/Exoplanets/Exoplanets_Marco/data/Gaurav/platon7_params.npy", allow_pickle=True); print("Gaurav", p.shape, p.dtype)
