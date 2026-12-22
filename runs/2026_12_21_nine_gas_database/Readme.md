# Nine-gas PLATON database (slice 018)
**Pilot generated 2026-12-21** (10,000 spectra, seed 0, 0.5 GB, `out/data/`, ignored by git); **large set generated 2026-12-22** (below). Checks: `check_pilot.py` → `out/check_pilot.txt`, `out/examples.png`.
Settings with their sources: `config.toml`.
**Since 2026-12-22 the config has 1e-9 bar and 143 layers** (Marco). **Pilot regenerated 2026-12-22** with these settings (`out/data`, 22 s GPU, `out/generate.log`;
checks `out/check_pilot.txt`, `out/examples.png`). The old pilot (1e-6 bar, 100 layers) is kept in `out/pilot_1e-6bar_100layers/`.
- Same seed, but other planets (only 1.6 % equal): more draws are rejected as unbound (274 = 2.7 % instead of 198 = 1.9 %), which shifts the sequence.
- Checks as before except: **3 spectra have a transit depth > 1** (up to 24, i.e. the absorbing atmosphere covers more than the star): planets 1711, 3876, 3719,
  all ≈ 7-24 Earth masses, 1.6-1.8 R_J, scale height ≈ 5,000 km. PLATON calls them bound. Physically impossible; one of them makes its uint16 step coarse (half-step 186 ppm;
  all others ≤ 2.2 ppm). With 1e-6 bar the largest half-step was 3.4 ppm.
- **Decided (Marco, 2026-12-22): drop spectra with a transit depth > 1.** `max_depth = 1.0` in `config.toml` (new field of `generate.Config`, default `None` = no cut,
  as all older data sets): such spectra are replaced by new draws like unbound planets, counted in `meta.json` as `too_deep` per shard.
  **Pilot regenerated again with the cut** (2026-12-22): exactly these 3 replaced (all in shard 0), deepest kept spectrum 0.43, largest half-step 2.2 ppm;
  everything else as in the run without the cut (same seed).
- "distinct spectra: 9999": two different planets with the same minimum depth (the check counts distinct minima); not a duplicate.
```bash
$JPY -m source_jax.platon_sim.generate --config runs/2026_12_21_nine_gas_database/config.toml --dry-run    # print settings and size only
XLA_PYTHON_CLIENT_PREALLOCATE=false $JPY -m source_jax.platon_sim.generate --config runs/2026_12_21_nine_gas_database/config.toml   # GPU, ask Marco first
```
- `--n`, `--seed`, `--out` replace the config's values: training seed 0, validation 1, test 2, each with its own `--out`.
- Read with `source_jax.platon_sim.generate.load`, bin with `platon_sim.store.rebin`. Noise-free.

## Large set (step 6, 2026-12-22, Marco's OK)
`make_large.sh` (from the repo root): `out/train` 300,000 (seed 0), `out/val` 10,000 (seed 1), `out/test` 10,000 (seed 2); 16.0 GB; logs `out/generate_*.log`.
- 9 min GPU for the training set; 2.9 % of the draws unbound in every set; 17 / 1 / 0 spectra deeper than 1 replaced.
- The validation process crashed at its first shards (`CUDA_ERROR_UNKNOWN`, `out/crash_val_cuda_unknown.log`) and was rerun alone with the same command; the script's `fail=1` is that crash.
- The first 10,000 training spectra equal the pilot `out/data` (same seed and config). Statistics, every choice, examples: `notebooks/slice_018_nine_gas_data.py`.
- Load: `generate.load(out/train)` needs ≈ 31 GB unpacked, ≈ 15 GB with `unpack=False` (since 2026-12-22 filled shard by shard).
