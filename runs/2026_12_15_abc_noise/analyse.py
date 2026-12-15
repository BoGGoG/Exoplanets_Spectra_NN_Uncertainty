"""
Slice 015, step 1a: the noise of the ABC database (ArielRad, Changeat & Yip 2023) vs the planet, and vs our generator (slice 011).

Input: data/abc/abc_level1.npz (`convert.py`). Per planet: noise sigma_i per bin (52 Ariel bins), bin widths, depths, planet / star parameters,
instrument_nobs (number of transits ABC chose). Quantities:
- sigma_ref = sigma at the bin nearest LAM_REF = 1.5 um, scaled to a WIDTH_REF = 0.1 um bin (x sqrt(width / 0.1)): the generator's sigma_ref.
- c = mean depth (width in ln lambda weighted, as the model), h = H / R_p with H = k T / (mu m_u g) (T = planet_temp_model, g = surface gravity,
  mu from the mixing ratios), delta_H = 2 h (R_p / R_star)^2.
- shape_i = sigma_i sqrt(width_i / 0.1) / sigma_ref (the shape over lambda without the bin-width factor).
Same for our generator (default noise, slice 011) on the Ariel layout, for comparison.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_15_abc_noise/analyse.py
Output: runs/2026_12_15_abc_noise/out/abc_noise.npz, printed summary.
"""

from pathlib import Path

import jax
import numpy as np

from source_jax.atmo import generator as G

ABC = Path("data/abc/abc_level1.npz")
OUT = Path("runs/2026_12_15_abc_noise/out")
MOL_MASS = dict(H2O=18.015, CO2=44.01, CH4=16.04, CO=28.01, NH3=17.031)


def r2(x, y):
    X = np.c_[np.ones_like(x), x]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return 1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)


def describe(name, d, log):
    """d: dict lam [52], width [N, 52], depth, sigma [N, 52], T, h, delta_h, rp_rs2 (N)."""
    lam, w = d["lam"], d["width"]
    i_ref = int(np.argmin(np.abs(lam - G.LAM_REF)))
    sref = d["sigma"][:, i_ref] * np.sqrt(w[:, i_ref] / G.WIDTH_REF)
    lnw = np.log((lam + w / 2) / (lam - w / 2))
    c = (lnw * d["depth"]).sum(1) / lnw.sum(1)
    shape = d["sigma"] * np.sqrt(w / G.WIDTH_REF) / sref[:, None]
    med = np.median(d["sigma"], 1)
    q = lambda v: np.quantile(v, [0.01, 0.05, 0.5, 0.95, 0.99])  # noqa: E731
    log(f"\n== {name} ({len(sref)} spectra) ==")
    log(f"  sigma_ref (ppm, 1.5 um, 0.1 um bin) 1/5/50/95/99 %: {np.round(1e6 * q(sref), 1).tolist()}")
    log(f"  sigma_ref / c:                                       {np.round(q(sref / c), 5).tolist()}")
    log(f"  sigma_ref / delta_H:                                 {np.round(q(sref / d['delta_h']), 3).tolist()}")
    log(f"  corr(ln sigma_ref, .): T {np.corrcoef(np.log(sref), d['T'])[0, 1]:+.2f}, ln h {np.corrcoef(np.log(sref), np.log(d['h']))[0, 1]:+.2f}, "
        f"ln delta_H {np.corrcoef(np.log(sref), np.log(d['delta_h']))[0, 1]:+.2f}, ln c {np.corrcoef(np.log(sref), np.log(c))[0, 1]:+.2f}")
    log(f"  R^2 of T on ln(median sigma / c): {r2(np.log(med / c), d['T']):.3f};  on ln sigma_ref: {r2(np.log(sref), d['T']):.3f};  "
        f"on (ln sigma_ref, ln c): {1 - np.sum((d['T'] - np.c_[np.ones_like(c), np.log(sref), np.log(c)] @ np.linalg.lstsq(np.c_[np.ones_like(c), np.log(sref), np.log(c)], d['T'], rcond=None)[0]) ** 2) / np.sum((d['T'] - d['T'].mean()) ** 2):.3f}")
    sq = np.quantile(shape, [0.05, 0.5, 0.95], axis=0)
    for lam_i in (0.55, 1.0, 2.0, 3.0, 4.03, 5.24, 7.28):
        j = int(np.argmin(np.abs(lam - lam_i)))
        log(f"  shape at {lam[j]:.2f} um: median {sq[1, j]:.2f}, 5-95 % {sq[0, j]:.2f}-{sq[2, j]:.2f}")
    return dict(sigma_ref=sref, c=c, shape=shape, T=d["T"], h=d["h"], delta_h=d["delta_h"])


def main():
    a = dict(np.load(ABC))
    x = np.stack([a[f"{m}_model"] for m in MOL_MASS], 1)
    x_h2 = (1 - x.sum(1)) / (1 + G.HE_H2)
    mu = x_h2 * (G.M_H2 + G.HE_H2 * G.M_HE) + x @ np.array(list(MOL_MASS.values()))
    T, g = a["planet_temp_model"], a["planet_surface_gravity"]
    rp = a["planet_radius"] * G.R_JUP
    rs = a["star_radius"] * G.R_SUN
    h = G.K_B * T / (mu * G.M_U * g) / rp
    abc = dict(lam=a["lam"][0], width=a["width"], depth=a["depth"], sigma=a["noise"], T=T, h=h, delta_h=2 * h * (rp / rs) ** 2)
    lines = []
    log = lambda s: (print(s), lines.append(s))  # noqa: E731
    r_abc = describe("ABC (ArielRad)", abc, log)
    nobs = a["instrument_nobs"]
    log(f"  transits (instrument_nobs) 1/5/50/95/99 %: {np.quantile(nobs, [0.01, 0.05, 0.5, 0.95, 0.99]).round(0).tolist()}; "
        f"corr(ln sigma_ref, ln nobs) {np.corrcoef(np.log(r_abc['sigma_ref']), np.log(nobs))[0, 1]:+.2f}; "
        f"corr(ln sigma_ref, K mag) {np.corrcoef(np.log(r_abc['sigma_ref']), a['star_magnitudeK'])[0, 1]:+.2f}")
    # shape vs star temperature: residual of ABC's shape from our photon shape with the ABC star's T
    ts = a["star_temperature"]
    ph = np.asarray(G.photon_shape(abc["lam"][None, :], ts[:, None]), np.float64)
    ph /= ph[:, [int(np.argmin(np.abs(abc["lam"] - G.LAM_REF)))]]
    res = np.log10(r_abc["shape"] / ph)
    log(f"  shape / photon shape (star T from ABC): log10 residual median per bin range {np.median(res, 0).min():+.2f} … "
        f"{np.median(res, 0).max():+.2f}, sd over spectra (median over bins) {np.median(res.std(0)):.2f} dex")

    # our generator (default noise) on the Ariel layout
    gen = G.make()
    lo, hi = G.ariel_layout()
    b = 20000
    LO, HI = np.tile(lo, (b, 1)).astype(np.float32), np.tile(hi, (b, 1)).astype(np.float32)
    s = G.simulate(jax.random.PRNGKey(0), gen, LO, HI, np.ones_like(LO, bool))
    th = np.asarray(s["theta"], np.float64)
    mu_g = np.asarray(G.mean_molecular_weight(s["theta"]), np.float64)
    h_g = G.K_B * th[:, 0] / (mu_g * G.M_U * np.asarray(s["g"])) / np.asarray(s["r0"])
    ours = dict(lam=np.sqrt(lo * hi), width=np.tile(hi - lo, (b, 1)), depth=np.asarray(s["mu"], np.float64), sigma=np.asarray(s["sigma"], np.float64),
                T=th[:, 0], h=h_g, delta_h=2 * h_g * (np.asarray(s["r0"]) / np.asarray(s["rstar"])) ** 2)
    r_gen = describe("our generator, default noise (slice 011), Ariel layout", ours, log)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "abc_noise.npz", lam=abc["lam"], nobs=nobs, star_temperature=ts, star_K=a["star_magnitudeK"],
                        **{f"abc__{k}": v for k, v in r_abc.items()}, **{f"gen__{k}": v for k, v in r_gen.items()})
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
