# Nine gases with PLATON (slice 017, 2026-12-21): prepared, data set NOT generated
The five ABC gases + HCN, SO2, C2H2, CS2 (wish of Marco's supervisor). Everything else as in the pilot `runs/2026_12_16_platon_pilot/`.
**The ranges of the new gases (log X from -9 to -3) are a first proposal, to be confirmed.**
```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false $JPY -m source_jax.platon_sim.generate --config runs/2026_12_21_platon_9gas/config.toml   # not run yet
JAX_PLATFORMS=cpu $JPY runs/2026_12_21_platon_9gas/check_gases.py    # how visible is each gas; 1 to 3 min -> out/check_gases.txt
```
## Check (200 random planets; gas "matters" = leaving it out changes the 52 Ariel bins by > 1 sigma rms, ABC noise, offset removed)
| gas | all planets | only log X > -5 |
|---|---|---|
| H2O | 32 % | 78 % |
| CO2 | 28 % | 88 % |
| CH4 | 38 % | 97 % |
| **CO** | **0 %** | **0 %** |
| NH3 | 26 % | 92 % |
| HCN | 21 % | 63 % |
| SO2 | 22 % | 67 % |
| C2H2 | 34 % | 89 % |
| CS2 | 24 % | 59 % |

- **CO is covered by the other gases.** Same planets: CO alone 34 %, with the five ABC gases 9 % (the 500 planets of `2026_12_16_platon_abc`: 10 %), with nine 0 %.
- **Opacities at high T:** the band strength (1-12 um, 1e3 Pa) should hardly fall with T. Relative to 500 K, at 1700 / 3000 K: CS2 0.50 / 0.12, SO2 0.89 / 0.46,
  HCN 1.12 / 1.44, C2H2 1.63 / 1.13 (CH4 0.92 / 0.34, NH3 0.78 / 0.46). So hot lines are probably missing for CS2: its signal is too weak in hot planets.
- No opacity at all below 1.32 um (CS2), 1.25 um (SO2), 1.00 um (C2H2), 0.57 um (HCN).
