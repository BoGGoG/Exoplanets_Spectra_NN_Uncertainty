# Slice 018: does the spectrum converge with the top pressure? (2026-12-22)
Marco's question: is the 1e-6 → 1e-9 bar effect numerical, does it converge, or should the top be even higher up (beyond PLATON)?

`run.py` (GPU, ≈ 2 min) → `out/convergence.npz`, `out/run.log`. Notebook: `notebooks/slice_018_gases.py`, section 5.
- Same 150 planets as `runs/2026_12_21_nine_gas_layers/gases.py` (seed 1), Ariel bins, assumed noise 30 ppm at R = 100 (our choice).
- Top pressure: 10 log steps from 1e-6 to 1e-9 bar, then 1e-10, 1e-11, 1e-12 bar. Layers equally thick (100 for 10 bar → 1e-6 bar; 186 at 1e-12 bar), and each top again with twice the layers.
- **Beyond 1e-9 bar:** PLATON's opacity tables end at 1e-4 Pa = 1e-9 bar (`platon/data/pressures.npy`). The JAX model clamps to the edge
  (`_interpolator_3D.fractional_index`), so the cross sections are held at their 1e-9 bar values. Physically fine: Doppler broadening dominates there.

## Result
- **Not numerical:** twice the layers changes the effect 1e-6 → 1e-9 bar by ≤ 1 % of its size (median 0.6 %, 41 planets with an effect > 1σ).
- **Converges:** the change per decade of top pressure shrinks ≈ 6× per decade (median; at least 3.2×; 26 planets with > 0.5σ from 1e-7 to 1e-8 bar).
  Per decade, largest change in a bin (147 planets bound to 1e-9 bar): 1e-6 → 1e-7: > 1σ for 39 planets; 1e-7 → 1e-8: 17; 1e-8 → 1e-9: 8;
  1e-9 → 1e-10: 2 (scale heights 1,270 and 3,134 km; 10σ for the latter), median 0.0006σ.
- 1e-9 against 1e-12 bar (the 144 planets bound at every top): median 0.0007σ, 95 % 0.08σ, max 1.35σ.
- **Unbound:** 3 planets at every top (scale heights 1,134, 7,524 and 44,658 km), 1 more from 1e-10 bar (planet 121, 3,567 km), 2 more at 1e-12 bar (48, 79).
  The puffiest planets do not converge before PLATON calls them unbound.
- Noise floor: changes below ≈ 1e-3σ (≈ 0.02 ppm) are float rounding (the rise in the last decade).
- **Conclusion:** 1e-9 bar is converged except for planets with scale heights above ≈ 1,000 km. A lower top would not fix those (they turn unbound); cutting them from the prior would.

## How far to trust the region beyond 1e-9 bar (checked 2026-12-22)
- The JAX model interpolates the **cross section** per molecule (`_atmosphere_solver.py`: table / (P / k T)) and multiplies by each layer's number density
  (`_forward_model._opacity`). Beyond the table only the cross section is held at its 1e-9 bar value; the density falls correctly. CIA (∝ n²), H⁻ (∝ P²) and Rayleigh (∝ n) use the actual density.
- PLATON's tables, cross section per molecule, strongest 1 % of wavelengths in 0.5–8 µm, CO2 / CS2 / SO2 / HCN / H2O / CH4 at 500, 1500, 2500 K:
  change 1e-8 → 1e-9 bar median 1e-8 to 4e-7 relative (max 1.2e-3, CO2 at 500 K), 10x smaller per further decade (pressure broadening ∝ P, Doppler dominates).
- Not physics of real upper atmospheres (isothermal, constant composition, no photochemistry / escape): a test of the model's convergence only.
