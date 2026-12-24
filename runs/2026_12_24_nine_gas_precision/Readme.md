# Why is the network less precise than the retrieval? (slice 020, before any run)
CPU only, no training, development data only (never A-C or D_random_snapped). Results: `docs/RESULTS.md`, 2026-12-24; meaning: `docs/slices/020-nine-gas-precision.md`.
- `predict.py`: predictions of 019's networks, six parts that can run side by side: `noise:D_ariel`, `noise:D_nirspec_prism`, `noise:D_soss_g395h_lrs`, `seen:0`, `seen:100000`, `seen:val` (10 s to 2.5 min each on 4 cores, at most 2.8 GB RAM).
- `why.py`: the four tests from these files (seconds) -> `out/why.txt`.
