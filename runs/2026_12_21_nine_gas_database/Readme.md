# Nine-gas PLATON database (slice 018)
**Pilot generated 2026-12-21** (10,000 spectra, seed 0, 0.5 GB, `out/data/`, ignored by git); the large set is not. Checks: `check_pilot.py` → `out/check_pilot.txt`, `out/examples.png`.
Settings with their sources: `config.toml`.
**Since 2026-12-22 the config has 1e-9 bar and 143 layers** (Marco). The pilot was made with 1e-6 bar and 100 layers (its `meta.json`): regenerate before use.
```bash
$JPY -m source_jax.platon_sim.generate --config runs/2026_12_21_nine_gas_database/config.toml --dry-run    # print settings and size only
XLA_PYTHON_CLIENT_PREALLOCATE=false $JPY -m source_jax.platon_sim.generate --config runs/2026_12_21_nine_gas_database/config.toml   # GPU, ask Marco first
```
- `--n`, `--seed`, `--out` replace the config's values: training seed 0, validation 1, test 2, each with its own `--out`.
- Read with `source_jax.platon_sim.generate.load`, bin with `platon_sim.store.rebin`. Noise-free.
