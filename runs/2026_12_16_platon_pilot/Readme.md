# PLATON pilot data set (slice 017, steps 7 to 9), 2026-12-16
10,000 noise-free spectra, exactly the ABC setup: real ABC planets (T ≤ 4000 K), five gases, clear, isothermal, 0.49–7.9 µm at R = 2,500.
```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false $JPY -m source_jax.platon_sim.generate --config runs/2026_12_16_platon_pilot/config.toml   # 12 s, 267 MB → out/data/
```
Read it with `source_jax.platon_sim.generate.load`, bin it with `platon_sim.store.rebin`. Split by `planet`, not by spectrum.
- `resolution.py` (step 7): error of storing at R = 2,500 is < 0.1 σ for 99 % of the bins up to layouts of R = 300 (0.14 σ for R 300–1000).
  Computing only every 2nd wavelength is **not** good enough (0.5 σ).
- `check.py` (step 9): all finite; 1.2 % of the draws rejected as unbound; a second run gives identical inputs and depths equal to 2e-7.
- `binning_vs_abc.py`: stored and binned with our operator, 0.38 σ from ABC (PLATON's own binning 0.41 σ).
