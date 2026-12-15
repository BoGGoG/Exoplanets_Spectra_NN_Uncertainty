"""
Slice 015, step 1b: the real error bars of our WASP-39b spectrum.

`data/observation_wasp39b.npy` (233 points, no errors) = FIREFLy reduction of JWST NIRSpec PRISM (Rustamkulov et al. 2023, Nature 614, 659;
Zenodo 7388032, `transit_spectra/FIREFLy_transit_spec.h5`, 207 points, 0.53-5.34 um; depths equal to 2e-8) + Tiberius reduction of JWST MIRI LRS
(Powell et al. 2024, Nature 626, 979; Zenodo 10055845, `Figure2_Spectra/spectra/Tiberius-wasp-39b-spectrum.h5`, 26 bins of 0.25 um, 5.0-11.5 um).
Both CC-BY-4.0, fetched 2026-12-15 into data/wasp39b_jwst/ (only these files, by HTTP range requests).
Bin edges: MIRI from its half widths; PRISM has none in the file -> geometric midpoints (as slice 014).
Needs h5py (env `pennylane`).

    ~/miniconda3/envs/pennylane/bin/python runs/2026_12_15_wasp39b_errors/assemble.py
Output: data/wasp39b_jwst/wasp39b_with_errors.npz (lam, lo, hi, depth, sigma, instrument 0 = PRISM / 1 = MIRI), printed summary.
"""
from pathlib import Path

import h5py
import numpy as np

D = Path("data/wasp39b_jwst")


def main():
    obs = np.load("data/observation_wasp39b.npy")
    with h5py.File(D / "rustamkulov2023/FIREFLy_transit_spec.h5") as h:
        wp, dp, ep = (h[k][()] for k in ("wavelength", "transit_depth", "transit_depth_uncertainty"))
    with h5py.File(D / "powell2024/Tiberius-wasp-39b-spectrum.h5") as h:
        wm, dm, em, hw = (h[k][()] for k in ("central_wavelength", "dppm", "dppm_error", "bin_half_width"))
    dm, em = dm * 1e-6, em * 1e-6
    o = np.argsort(wp)
    wp, dp, ep = wp[o], dp[o], ep[o]
    mid = np.sqrt(wp[1:] * wp[:-1])
    lo_p, hi_p = np.r_[wp[0] ** 2 / mid[0], mid], np.r_[mid, wp[-1] ** 2 / mid[-1]]
    lam = np.r_[wp, wm]
    lo, hi = np.r_[lo_p, wm - hw], np.r_[hi_p, wm + hw]
    depth, sigma = np.r_[dp, dm], np.r_[ep, em]
    inst = np.r_[np.zeros(wp.size, int), np.ones(wm.size, int)]
    o = np.argsort(lam, kind="stable")
    lam, lo, hi, depth, sigma, inst = lam[o], lo[o], hi[o], depth[o], sigma[o], inst[o]
    # check: the same points as our file (λ, depth)
    assert len(lam) == len(obs), (len(lam), len(obs))
    print(f"vs observation_wasp39b.npy: max |dλ| {np.abs(lam - obs[:, 0]).max():.1e} um, max |d depth| {np.abs(depth - obs[:, 1]).max():.1e}")
    # PRISM midpoint edges overlap the first MIRI bin? (the PRISM edge at its last point vs MIRI's first lo)
    print(f"PRISM last hi {hi_p[-1]:.3f} um, MIRI first lo {(wm - hw).min():.3f} um")
    np.savez(D / "wasp39b_with_errors.npz", lam=lam, lo=lo, hi=hi, depth=depth, sigma=sigma, instrument=inst)
    w01 = sigma * np.sqrt((hi - lo) / 0.1)
    for name, sel in (("PRISM", inst == 0), ("MIRI", inst == 1)):
        print(f"{name}: {sel.sum()} points, sigma median {1e6 * np.median(sigma[sel]):.0f} ppm (range {1e6 * sigma[sel].min():.0f}-"
              f"{1e6 * sigma[sel].max():.0f}); scaled to a 0.1 um bin: median {1e6 * np.median(w01[sel]):.0f} ppm")
    i = int(np.argmin(np.abs(lam - 1.5)))
    print(f"sigma_ref (1.5 um, 0.1 um bin) = {1e6 * w01[i]:.1f} ppm; c = {np.mean(depth):.4f}; sigma_ref / c = {w01[i] / np.mean(depth):.5f}")


if __name__ == "__main__":
    main()
