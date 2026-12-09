# Slice 011, step 1: the ballpark generator (timing)

Generator: `source_jax/atmo/` (`bands.py` = made-up cross sections, version "bands-v0 (2026-12-09, untuned)"; `generator.py` = prior,
nuisance, isobaric transit formula, noise, binning). Tests: `tests_jax/test_atmo.py`. No training.

```bash
PYTHONPATH=. $JPY runs/2026_12_09_atmo_generator/timing.py          # GPU -> timing.json
PYTHONPATH=. $JPY runs/2026_12_09_atmo_generator/timing.py --cpu    # CPU -> timing_cpu.json
```
`simulate` (fresh θ, planet, noise, binning) for batches of 512 random layouts (R in [1, 100], 0.5–7.8 µm, padded), 50 repetitions after compiling.
Result 2026-12-09 (RTX 4090, shared with another job holding 7.3 GB, fine grid 6870 points): **≈ 2 ms per batch** (1.9–3.8 ms; the first case
includes warm-up), independent of the number of bins up to 288; CPU 16–23 ms. One training step of model L takes ≈ 16 ms (slice 009), so fresh
spectra every batch cost ≈ 1/8 of a step.
