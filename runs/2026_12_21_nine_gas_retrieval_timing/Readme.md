# Slice 018, step 9: how long does a PLATON retrieval of a nine-gas spectrum take? (2026-12-21)
`run.py` (GPU, needs PLATON and the pilot) → `out/`. **Only tested so far; the full run (250 live points) has not been started.**
- dynesty with the settings of PLATON's `run_dynesty`, but not `run_dynesty` itself: it always uses PLATON's default pressure grid, defines R_p at 1 bar and has no
  He / H2 = 0.17. The forward model is the one of the database (`platon_sim/forward.py`).
- All 13 parameters free (T, nine gases, R_p, M_p, R_s), prior of the database. Ariel bins, 30 ppm per bin of R = 100 (assumed noise), one noise draw.
- Planets: 8, 11, 2, 0, 1 of the pilot = in each fifth of the range of T the first with S/N > 10.

## Test (30 live points, five processes side by side)
Far too few live points for 13 parameters: **a test of the script and of the time, not usable posteriors**.

| planet | T (K) | likelihoods | minutes | scaled to 250 live points |
|---|---|---|---|---|
| 8 | 665 | 22,843 | 1.0 | 8 |
| 11 | 1357 | 42,788 | 1.4 | 12 |
| 2 | 1768 | 39,070 | 1.3 | 11 |
| 0 | 2020 | 46,927 | 1.6 | 13 |
| 1 | 2496 | 22,816 | 0.8 | 7 |

- Scaling: likelihoods grow in proportion to the live points (estimate, not measured).
- 2.0-2.5 ms per likelihood, **the same with five processes at once** (2.5 GB of GPU memory each). In a batch of 256 it is 0.3 ms: a sampler that asks for many at once could be faster.
- Best chi2 45-52 for 52 bins: the fits reach the data. But R_p, M_p, R_s are off for planets 8, 0 and 1 (truth at the edge of the posterior): they are degenerate, and 30 live points
  probably miss most of the degeneracy. **To check in the full run**, with a second sampler seed.
- Spectra agree with `store.rebin` to 0.001 sigma, with the stored pilot (R = 5,000) to 0.16 sigma.
