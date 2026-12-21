"""Do our settings (number of layers, top pressure) explain the CH4 (0.95 um) and CO2 (4.31 um) differences? And PLATON's CH4 opacity below 1.2 um."""
import sys; from pathlib import Path; import numpy as np
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[2])]
import score as C
from source_jax.platon_sim import single as S
import platon
c = C.load(); lam, w, th = c["lam"], c["width"], c["theta"]; dh = C.depth_of_one_h(c)
good = np.isfinite(c["platon"]).all(1)
calc = S.make_calculator(lam - w / 2, lam + w / 2)
def run(i, nl, pt):
    S.N_LAYERS, S.P_TOP = nl, pt
    return S.transit_depth(calc, th[i, 0], th[i, 1:], c["rp"][i], c["mp"][i], c["rs"][i])[1]
for name, g, b in (("CH4-rich", 3, np.argmin(abs(lam - .95))), ("CO2-rich", 2, np.argmin(abs(lam - 4.31)))):
    sel = np.where(good)[0]; sel = sel[np.argsort(-th[sel, g])[:40]]
    print(name, "bin", lam[b].round(2), "(value - ABC)/H, median:", end=" ")
    for nl, pt in ((100, 1e-4), (100, 1e-3), (100, 1e-2), (400, 1e-4)):
        print(f"{nl} layers, top {pt:g} Pa: {np.median([(run(i, nl, pt)[b] - c['abc'][i, b]) / dh[i] for i in sel]):+.3f}", end=" | ")
    print()
d = Path(platon.__file__).parent / "data"; l = np.load(d / "wavelengths.npy") * 1e6; T = np.load(d / "temperatures.npy"); P = np.load(d / "pressures.npy")
for g in ("CH4", "H2O"):
    k = np.load(d / f"Absorption/absorb_coeffs_{g}.npy", mmap_mode="r")[list(T).index(1000), list(P).index(1e3)] * 1.380649e-23 * 1000 / 1e3 * 1e4
    print(g, "mean cross section (cm^2) at 1000 K, 10 mbar:", " ".join(f"{a:.2f}:{k[(l >= a) & (l < a + .05)].mean():.1e}" for a in np.arange(.5, 1.45, .05)))
