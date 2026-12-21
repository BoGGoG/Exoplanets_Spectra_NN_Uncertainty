"""Bin edges of the FIREFLy NIRSpec PRISM spectrum of WASP-39b (Rustamkulov et al. 2023). The published file has only centers.
1. The jumps in the spacing of the centers give the detector pixels per bin (N below); pixel -> wavelength must then be smooth.
2. Edges = wavelength at the pixel boundaries.
3. Test: depths from the published light curves of the single pixels, grouped like this, against the published depths, for every pixel offset.
    python prism_bins.py firefly_normalized_specphot.h5      (from W39_PRISM_data.zip, Zenodo 7388032; ~20 s)
Output: data/wasp39b_jwst/wasp39b_with_edges.npz (as wasp39b_with_errors.npz, with these PRISM edges and n_pixels; MIRI unchanged)."""
import sys; from pathlib import Path; import h5py, numpy as np
from scipy.interpolate import CubicSpline
np.set_printoptions(precision=4, suppress=True, linewidth=160)
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "data/wasp39b_jwst"
z = dict(np.load(D / "wasp39b_with_errors.npz")); m = z["instrument"] == 0; lam, depth, sigma = z["lam"][m], z["depth"][m], z["sigma"][m]
N = np.repeat([3, 2, 1, 3, 2, 3, 4, 5], [1, 2, 37, 18, 120, 18, 9, 2]); assert len(N) == len(lam)

# 1. wavelength of pixel p: spline through (bin middle, center), corrected so that the mean over the pixels of each bin is the center
pe = np.r_[0, np.cumsum(N)]; pc = 0.5 * (pe[1:] + pe[:-1])                    # pixel boundaries, pixel k covers [k, k + 1]
node = lam.copy()
for _ in range(20):
    f = CubicSpline(pc, node); mean = np.array([f(np.arange(a, b) + 0.5).mean() for a, b in zip(pe[:-1], pe[1:])]); node += lam - mean
disp = f(np.arange(1, pe[-1] - 1) + 1.0) - f(np.arange(1, pe[-1] - 1) + 0.0)  # um per pixel
print(f"{pe[-1]} pixels; centers reproduced to {np.abs(mean - lam).max() * 1e3:.1e} nm; um/pixel changes per pixel by at most {np.abs(np.diff(disp) / disp[1:]).max():.1%}")
edges = f(pe)

# 2. against the midpoints assumed so far
lo0, hi0 = z["lo"][m], z["hi"][m]; w, w0 = np.diff(edges), hi0 - lo0
print("width assumed / pixel based: 5 %, 50 %, 95 %", np.quantile(w0 / w, [.05, .5, .95]), " off by > 2 %:", [(round(float(lam[i]), 3), int(N[i]), round(float(w0[i] / w[i]), 2)) for i in np.where(abs(w0 / w - 1) > .02)[0]])

# 3. the light curves [pixel, integration]; windows read off the white light curve (transit 8,000-15,500; flat 10,000-13,500)
if len(sys.argv) > 1:
    with h5py.File(sys.argv[1]) as h: a = h["specphot"][()]
    t = np.arange(a.shape[1]); out = (t < 7500) | (t > 16500); inn = (t > 10000) & (t < 13500); tt = (t - 11750) / 1e4
    med = np.median(a, 1, keepdims=True); sd = 1.4826 * np.median(np.abs(a[:, :7500] - np.median(a[:, :7500], 1, keepdims=True)), 1)
    a = np.clip(a, med - 0.03 - 5 * sd[:, None], med + 0.03 + 5 * sd[:, None])
    X = np.stack([np.ones(out.sum()), tt[out]], 1); c = np.linalg.lstsq(X, a[:, out].T, rcond=None)[0]
    pix = 1 - (a[:, inn] / (c[0][:, None] + c[1][:, None] * tt[inn])).mean(1); wt = 1 / sd**2
    P = np.vander(np.linspace(-1, 1, len(lam)), 7)                            # limb darkening differs smoothly with wavelength
    use = (lam > 0.6) & (lam < 5.2)
    def score(n, off):
        e = np.r_[0, np.cumsum(n)] + off
        x = np.add.reduceat(np.r_[pix * wt, 0], e)[:-1] / np.add.reduceat(np.r_[wt, 0], e)[:-1]
        y, W = (x - depth)[use], 1 / sigma[use]
        r = y - P[use] @ np.linalg.lstsq(P[use] * W[:, None], y * W, rcond=None)[0]
        return float(np.sqrt(np.mean((r * W) ** 2)))                          # rms difference in units of the published error bars
    def best(n): return sorted((score(n, o), o) for o in range(512 - n.sum() + 1))
    b = best(N); off = b[0][1]; print("grouping as found, rms / sigma by offset, best first:", [(round(x, 2), o) for x, o in b[:4]], " median of all offsets", round(float(np.median([x for x, _ in b])), 2))
    equal = np.diff(np.round(np.linspace(0, pe[-1], len(N) + 1)).astype(int)); print("control, equal groups:", round(best(equal)[0][0], 2))
    print("one bin boundary run moved by one bin (best offset):")
    for k in np.where(np.diff(N))[0]:
        v = []
        for a_, b_ in ((k, N[k + 1]), (k + 1, N[k])):
            n = N.copy(); n[a_] = b_; v.append(round(best(n)[0][0], 2) if n.sum() <= 512 else None)
        print(f"  change at {lam[k]:.3f} um ({N[k]} -> {N[k + 1]} px): one bin earlier {v[0]}, one bin later {v[1]}")

lo, hi = z["lo"].copy(), z["hi"].copy(); lo[m], hi[m] = edges[:-1], edges[1:]; n_all = np.zeros(len(lo), int); n_all[m] = N
np.savez(D / "wasp39b_with_edges.npz", **{**z, "lo": lo, "hi": hi}, n_pixels=n_all)
for k in (0, 1, 3, 39, 40, 41, 57, 58, 177, 178, 196, 206): print(f"  {lam[k]:.4f}: {edges[k]:.4f}-{edges[k + 1]:.4f}  {N[k]} px  assumed {lo0[k]:.4f}-{hi0[k]:.4f}")
