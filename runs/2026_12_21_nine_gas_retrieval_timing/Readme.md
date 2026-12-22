# Slice 018, step 9: how long does a PLATON retrieval of a nine-gas spectrum take? (2026-12-21)
`run.py` (GPU, needs PLATON and the pilot) → `out/`. **Full run done 2026-12-22** (250 live points, sampler seeds 0 and 1, pilot with 1e-9 bar / 143 layers): see "Full run" below.
- dynesty with the settings of PLATON's `run_dynesty`, but not `run_dynesty` itself: it always uses PLATON's default pressure grid, defines R_p at 1 bar and has no
  He / H2 = 0.17. The forward model is the one of the database (`platon_sim/forward.py`).
- All 13 parameters free (T, nine gases, R_p, M_p, R_s), prior of the database. Ariel bins, 30 ppm per bin of R = 100 (assumed noise), one noise draw.
- Planets: 8, 11, 2, 0, 1 of the pilot = in each fifth of the range of T the first with S/N > 10.

## Test (2026-12-21, 30 live points, five processes side by side; the pilot then had 1e-6 bar and 100 layers)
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

## Full run (2026-12-22, 250 live points, sampler seeds 0 and 1)
`queue.sh` (logs and posteriors in `out/`): five processes side by side per seed (`--only k --seed S`), logs `out/seedS_k.log`, posteriors `out/ariel_planet<i>_live250_seed<S>.npz`.
Seed 0, slot 0 failed at start ("no supported devices found for platform CUDA", five processes starting at once under WSL; log `out/cudafail_seed0_0.txt`) and was
restarted alone; so seed 1 overlapped with it at first (six processes): its ms per likelihood are higher.

| planet | T (K) | likelihoods (seed 0 / 1) | minutes (0 / 1) | ms per likelihood (0 / 1) | ln Z seed 0 / 1 (± dynesty) | best chi2 / at the truth (52 bins) |
|---|---|---|---|---|---|---|
| 8 | 665 | 192k / 184k | 9.1 / 15.0 | 2.8 / 4.9 | −53.4 / −52.7 (± 0.3) | 46 / 56 |
| 11 | 1357 | 266k / 266k | 12.1 / 17.5 | 2.7 / 4.0 | −64.4 / −63.7 (± 0.4) | 45 / 53 |
| 2 | 1768 | 318k / 321k | 13.7 / 20.7 | 2.6 / 3.9 | −76.7 / −77.2 (± 0.4) | 50 / 59 |
| 0 | 2020 | 333k / 332k | 14.2 / 19.1 | 2.6 / 3.5 | −70.7 / −70.0 (± 0.4) | 45 / 51 |
| 1 | 2496 | 185k / 179k | 8.8 / 15.1 | 2.9 / 5.1 | −56.0 / −55.0 (± 0.3) | 49 / 61 |

- **Time: 9-14 min per planet** with five side by side (≈ 15 min for five planets on the GPU), 180k-330k likelihoods, 1,550-2,150 effective samples. The
  test's estimate (7-13 min) held: likelihoods grow about in proportion to the live points.
- **Seeds agree:** medians differ by ≤ 0.4 posterior sd except broad, one-sided gas posteriors (planet 0 CO 1.0 sd, planet 8 SO2 0.8 sd). ln Z differs by
  0.5-1.0, i.e. 1-2× dynesty's stated error (its error is optimistic, as usual).
- **Truth in the posteriors:** 55 % / 62 % of the 65 parameters inside the central 68 %, 85 % / 86 % inside 90 % (seed 0 / 1). Slightly low, but 5 planets with
  correlated parameters are far too few to call it overconfident.
- **Planet 0, R_p / M_p / R_s at quantile 0.00 (both seeds): a degeneracy, not a failure.** The data fix R_p / R_s and M_p / R_s (ridge R_p ∝ R_s, M_p ∝ R_s);
  M_p / R_s truth at quantile 0.27-0.30, R_p / R_s 1.160 ± 0.004 vs truth 1.167. Along the ridge the posterior follows the prior; the truth (R_s = 0.52) sits at its end,
  next to the bound 0.5. How much weight the end gets differs between the seeds (R_s < 0.6: 11 % / 2 %). The test's worry is resolved for planets 8 and 1: their R_p, M_p, R_s truths are at quantiles 0.16-0.87; their T is in the
  tails (0.02-0.05), unexplained (one noise draw each).
- **Posteriors of undetected gases are broad, one-sided and end at the prior bound** (e.g. CO of planets 0, 1, 2): the shape a Gaussian network head cannot represent.
- Nothing non-finite; 250-900 unbound draws per run (rejected in the likelihood).
