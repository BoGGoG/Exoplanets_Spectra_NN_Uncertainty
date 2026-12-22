# Fixed test sets A-C (slice 018, step 8)
**Generated 2026-12-22** (Marco's OK) by `make.py` (CPU, < 1 min; log `out/make.log`, summary `out/summary.json`); 2.4 GB in `out/` (ignored by git).
Plan and reasoning: `docs/slices/018-nine-gas-data.md`, step 8. Recipe: `source_jax/platon_sim/testsets.py` (tests `tests_jax/test_platon_testsets.py`).
Figures, every choice, noise reasoning, checks: `notebooks/slice_018_test_sets.py`.

- Source: `runs/2026_12_21_nine_gas_database/out/test` (seed 2), all 10,000 planets in every set, row i = planet i.
- `A_random_snapped`: one `mixed_layout` per planet (training defaults, generator (8018, i)), edges moved to the stored edges (`loader.snap`).
- `B_random_exact`: the same layouts unmoved, `store.rebin`.
- `C_<set>`: instrument bins, R capped at 300 (Ariel's 52 bins as they are): ariel, wfc3_g280, wfc3_g102, wfc3_g141, niriss_soss (orders 1 + 2), nirspec_prism,
  nirspec_g140h, nirspec_g235h, nirspec_g395h, miri_lrs, miri_mrs, and soss_g395h_lrs (combined, Marco).
- Noise: levels 10 / 30 / 100 ppm; sigma = L * sqrt(R_bin / 100), R_bin = centre / width; y = y_clean + sigma * z, z drawn once per set
  (generator (9018, crc32(name)); A and B share z; the levels share z).
- Files: `out/<set>/data.npz` (ragged: `n`, flat `lo`, `hi`, `y_clean`, `z`, `sigma_<L>`, `y_<L>`; `index`, `theta`, `rp`, `mp`, `rs`) and `meta.json`.
  Read: `testsets.read(path, level=30)` (padded arrays + mask) or `pad=False`.
- `meta.json` says `dirty: true`: made before `testsets.py` was committed; the code is unchanged since (rerunning gives identical files).

Results (notebook): A vs B differ by < 0.1 sigma (30 ppm) in every bin for 9,287 of 10,000 spectra; the rest are planets with very deep features (puffy), where moving
an edge by half a stored cell matters (largest 15 sigma): the network must use the edges it is given. 8 % of the A / B bins have R > 300 (up to 728; random edge moves).
