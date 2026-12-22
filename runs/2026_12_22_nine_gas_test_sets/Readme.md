# Fixed test sets A-D (slice 018, step 8)
**Generated 2026-12-22** (Marco's OK) by `make.py` (CPU, < 1 min; log `out/make.log`, summary `out/summary.json`); 2.4 GB in `out/` (ignored by git).
Plan and reasoning: `docs/slices/018-nine-gas-data.md`, step 8. Recipe: `source_jax/platon_sim/testsets.py` (tests `tests_jax/test_platon_testsets.py`).
Figures, every choice, noise reasoning, checks: `notebooks/slice_018_test_sets.py`.

- Source: `runs/2026_12_21_nine_gas_database/out/test` (seed 2), all 10,000 planets in every set, row i = planet i.
- `A_random_snapped`: one `mixed_layout` per planet (training defaults, generator (8018, i)), edges moved to the stored edges (`loader.snap`).
- `B_random_exact`: the same layouts unmoved, `store.rebin`.
- `C_<set>`: instrument bins, R capped at 300 (Ariel's 52 bins as they are): ariel, wfc3_g280, wfc3_g102, wfc3_g141, niriss_soss (orders 1 + 2), nirspec_prism,
  nirspec_g140h, nirspec_g235h, nirspec_g395h, miri_lrs, miri_mrs, and soss_g395h_lrs (combined, Marco).
- Noise: levels 10 / 30 / 100 ppm; sigma = L * sqrt(R_bin / 100), R_bin = center / width; y = y_clean + sigma * z, z drawn once per set
  (generator (9018, crc32(name)); A and B share z; the levels share z).
- Files: `out/<set>/data.npz` (ragged: `n`, flat `lo`, `hi`, `y_clean`, `z`, `sigma_<L>`, `y_<L>`; `index`, `theta`, `rp`, `mp`, `rs`) and `meta.json`.
  Read: `testsets.read(path, level=30)` (padded arrays + mask) or `pad=False`.
- `meta.json`: commit `e27b2b4`, `dirty: false` (rerun 2026-12-22 after the commit; files byte-identical to the first run).

Results (notebook): A vs B differ by < 0.1 sigma (30 ppm) in every bin for 9,287 of 10,000 spectra; the rest are planets with very deep features (puffy), where moving
an edge by half a stored cell matters (largest 15 sigma): the network must use the edges it is given. 8 % of the A / B bins have R > 300 (up to 728; random edge moves).

## Set D (2026-12-22): inputs of the PLATON retrievals
`make_d.py` (CPU, ≈ 5 min; summary in `out/summary.json`) → `out/D_ariel`, `D_nirspec_prism`, `D_soss_g395h_lrs`, `D_random_snapped` (sources `C_ariel`, `C_nirspec_prism`,
`C_soss_g395h_lrs`, `A_random_snapped`; Marco 2026-12-22). Planets 0-99 of the test set (the same in all four; the test set is a random draw of the prior).
- **Full resolution:** each spectrum recomputed with the unbinned forward model (R = 20,000), binned exactly on the source's edges; sigma and z of the source, so
  y = y_clean + sigma * z differs from the source only by the storage resolution. Network and retrieval get these identical y (Marco: "new D files, full res").
- **Why:** binned from the stored R = 5,000 cells, the C sets differ from full resolution by up to 0.55 / 2.7 / 3.0 sigma (30 ppm) in single bins (Ariel / PRISM / SOSS+G395H+LRS;
  median 0.0004-0.0006 sigma, 99 % quantile 0.15 / 0.24 / 0.31 sigma), in deep spectra (several % depth; ≈ ±1 σ scatter over the whole range): a stored cell split by an exact edge is
  not resolved. For A (edges on stored edges) only 0.005 sigma. The storage error (uint16) is < 1 ppm; the step 8 plan's "< 1 ppm" counted only that.
- Same file format as A-C (`testsets.read`), all three levels; meta.json has `kind: "D"`, `source_set`, `n_planets`.
- Retrievals on them: `runs/2026_12_22_nine_gas_retrievals/`.
