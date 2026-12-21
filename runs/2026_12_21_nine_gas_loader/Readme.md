# Slice 018, step 7: how fast are training batches from the stored spectra? (2026-12-21)
`bench.py` (GPU, 40 s, 16 GB RAM) → `out/result.json`. Code: `source_jax/platon_sim/loader.py`, tests `tests_jax/test_platon_loader.py`.
Batch = 512 random planets, a random layout each, binned, noise added. The pilot is copied 30 times to a full-size array in RAM (300,000 spectra, 14.9 GB).
- **CPU way:** bin with numba (float64, 32 threads), send only the binned spectra to the GPU.
- **GPU way:** send the whole packed spectra, bin there (float32).

| layouts | bins incl. padding | CPU way, ms | GPU way, ms | largest error CPU / GPU, ppm |
|---|---|---|---|---|
| **random, R 0.5-100** (as in training so far, but 0.2-29 µm) | 512 | **3.3** | 9.4 | 0.004 / 0.007 |
| NIRSpec G395H | 1,536 | 8.6 | 17 | 0.004 / 0.8 |
| MIRI MRS | 4,992 | 24 | 33 | 0.007 / 1.2 |
| random, R 100-3,000 | 14,784 | 45 | 79 | 0.004 / 0.9 |

- With batches made in the background (`Prefetch`) and steps of 40 ms (a pause, not a real training), the trainer waits 0.3 ms per step for R 0.5-100, 32 ms for R 100-3,000.
- For very fine layouts the binning itself stays cheap (2 ms); the time goes into copying the padded arrays. Grouping layouts by length, as `atmo.train.AtmoPool` does, should
  help (not measured).
- **The layouts were drawn beforehand** (5,000; not in the times above). `bench_mixed.py` (CPU only, 10 s, → `out/mixed.json`) draws 512 new ones per batch: 29 ms with the old recipe,
  48 ms with `mixed_layout` (R ≤ 300, arrays for ≈ 1,280 bins); the binning is 1.2 / 1.4 ms of it. So draw a pool once.
- Noise here is a simple model (one level per spectrum, sigma ~ 1 / sqrt(width)), not the one of slice 015.
- Not measured: a real training next to it, and reading 15 GB from a cold disk (pilot: 0.7 s for 0.5 GB, probably from the cache).
