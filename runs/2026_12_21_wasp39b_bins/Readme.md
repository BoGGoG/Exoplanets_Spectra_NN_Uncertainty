# The JWST bins of our WASP-39b spectrum (2026-12-21)
```bash
~/miniconda3/envs/exoplanets-jax/bin/python runs/2026_12_21_wasp39b_bins/prism_bins.py firefly_normalized_specphot.h5   # ~10 s, CPU
```
Light curves: `normalized_specphot/firefly_normalized_specphot.h5` in `W39_PRISM_data.zip`, Zenodo 7388032 (79 MB; needed only for the test, not kept).
Output: `data/wasp39b_jwst/wasp39b_with_edges.npz` (λ, lo, hi, depth, σ, instrument, n_pixels). `wasp39b_with_errors.npz` is unchanged.
- **MIRI** (Powell 2024): published, 26 bins of 0.25 µm. **PRISM** (Rustamkulov 2023, FIREFLy): only centers published; edges **reconstructed**.
- The spacing of the centers jumps by whole-pixel ratios: 3, 2, 1, 3, 2, 3, 4, 5 detector pixels per bin (1, 2, 37, 18, 120, 18, 9, 2 bins; 438 pixels).
  Edges = wavelength at the pixel boundaries (smooth pixel → wavelength relation that gives every center exactly).
- **Test:** transit depths of the published single-pixel light curves, grouped like this, against the published depths (0.6–5.2 µm): rms 1.15 σ at one
  pixel offset (23), 1.76 σ for one pixel off, 3.3 σ for equal groups. The changes at 0.73 and 1.47 µm are fixed to the bin; those at 4.57 and
  5.0 µm only weakly by this test (noise); the ones below 0.6 and above 5.2 µm rest on the spacing alone.
- Against the midpoints assumed so far: widths equal to 0.1 % for most bins; 14 of 207 differ by > 2 %, at the changes (worst: 0.726 µm, 1.5× too wide).
- Carter et al. 2024 (`data/wasp39b_jwst/carter2024/`, `wave_low`, `wave_hig`) publish edges, but for their own reduction and binning, not for our spectrum.
