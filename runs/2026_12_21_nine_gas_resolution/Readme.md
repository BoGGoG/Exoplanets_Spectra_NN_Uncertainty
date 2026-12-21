# Slice 018, step 2: is R = 5,000 fine enough to store? (2026-12-21)
300 planets of the nine-gas prior (seed 99) at PLATON's full resolution (R = 20,000); 30 ppm noise per bin of R = 100, scaled with sqrt(R / 100).

- `check.py compute`: spectra (GPU, 30 s) → `out/full.npz`; errors per bin → `out/result.json`. Without `compute`: only the comparison (CPU).
- `bias.py`: linear estimate of the shift of 13 parameters for the first 100 planets (GPU, 25 s) → `out/bias.json`.

Share of planets with at least one parameter shifted by more than half its uncertainty:

| bins | stored 10,000 | stored 5,000 | stored 2,500 | **5,000, edges aligned** | PLATON's own sampling |
|---|---|---|---|---|---|
| Ariel | 1 % | 1 % | 1 % | 0 % | 12 % |
| WFC3 G141 | 0 % | 1 % | 1 % | 0 % | 8 % |
| NIRISS SOSS order 1 | 2 % | 2 % | 6 % | 0 % | 7 % |
| NIRSpec PRISM | 1 % | 1 % | 2 % | 0 % | 12 % |
| NIRSpec G395H | 4 % | **10 %** | 17 % | 0 % | 13 % |
| MIRI MRS | 9 % | **21 %** | 36 % | 0 % | 12 % |

- The error comes only from bins whose edges cut a stored cell. Edges moved to the nearest stored edge: largest shift 0.002 of the uncertainty.
- uint16 rounding: 0.02 ppm at most (rms), negligible.
- PLATON's sampling = half the difference between bins from even and odd grid points: a rough estimate, not a comparison with a finer opacity grid.
- Limits: linear estimate, 100 planets (1 % = one planet), one noise level; more noise makes all shifts smaller.
