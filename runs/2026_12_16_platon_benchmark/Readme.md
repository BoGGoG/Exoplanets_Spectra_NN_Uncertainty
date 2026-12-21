# PLATON 7 benchmark (slice 017, step 6), 2026-12-16
RTX 4090, driver 621.47, JAX 0.11.2; GPU otherwise idle (≈ 9 GB used by the desktop). `bash run.sh` → `out/results.jsonl`.
Median time per spectrum after warm-up, 100 layers, R = 20,000, five gases unless noted. Includes drawing the planets on the host, not writing
spectra to disk or binning to random layouts.

| what | ms per spectrum | peak GPU memory |
|---|---|---|
| PLATON's own function, GPU (Ariel bins / 0.5–7.8 µm / 0.2–30 µm) | 1.9 / 1.9 / 1.9 | 1.1–2.3 GB |
| the same with 14 gases | 4.3 | 3.4 GB |
| the same, CPU (Ariel bins) | 35 | – |
| **batched (`map`), Ariel bins, 1 / 8 / 32 / 128 / 512 per call** | 2.6 / 0.49 / 0.26 / 0.20 / **0.17** | 1.1 GB |
| batched 128, unbinned 0.5–7.8 µm / 0.2–30 µm | 0.20 / 0.33 | 1.1 / 2.3 GB |
| batched 128, 14 gases | 0.42 | 3.3 GB |
| batched 128, T–P profile instead of isothermal | 0.58 | 1.1 GB |
| batched 128, every 2nd / 4th wavelength (R = 10,000 / 5,000; accuracy not checked) | 0.13 / 0.10 | 0.6 / 0.5 GB |
| `vmap`, 1 / 2 / 4 / 8 per call | 2.6 / 3.6 / 3.1 / 2.8 | up to 4.6 GB; 16 runs out of memory |
| made-up generator of slice 011, 512 per call | 0.006 | 0.3 GB |

Loading 2–4 s, first call 4–6 s more (14 gases: up to 9 + 11 s).
