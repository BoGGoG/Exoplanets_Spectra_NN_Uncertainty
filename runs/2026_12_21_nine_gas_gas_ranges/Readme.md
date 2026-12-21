# Slice 018, step 4: from which abundance is each gas visible? (2026-12-21)
Each gas at log X = -9, -8.5, ..., -3 against the same planet without it; the other eight gases from the prior. 1e-6 bar: 295 planets; 1e-9 bar: the first 96 of them.

- `check.py` (GPU, 82 s) → `out/visibility.npz`, `out/result.json`, `out/report.txt` (all tables). `--only-report`: tables again from the saved numbers.
- `line_strength.py` (CPU, seconds) → `out/line_strength.json`: do the opacities miss hot lines?

**Visible** = S/N > 3: difference over all bins of an instrument, constant offset removed, with assumed noise (ppm per bin of R = 100). Everything else about the
planet counts as known, so these are upper limits of what a retrieval sees. The rms per bin (measure of the plan) is in the report; it drops when the same data are
cut into more bins, so it cannot compare instruments.

Best of Ariel, PRISM and G395H for each planet, 1e-6 bar:

| gas | 5 % of planets from log X = (10 / 30 / 100 ppm) | planets at -7 (10 / 30 ppm) | planets at -3 (30 ppm) |
|---|---|---|---|
| H2O | -7.6 / -7.0 / -6.4 | 13 / 5 % | 65 % |
| CO2 | -8.9 / -8.3 / -7.4 | 40 / 25 % | 71 % |
| CH4 | -8.3 / -7.5 / -6.6 | 23 / 11 % | 70 % |
| CO | -7.9 / -6.9 / -5.4 | 14 / 4 % | 44 % |
| NH3 | -7.7 / -7.2 / -6.5 | 14 / 6 % | 71 % |
| HCN | -7.6 / -6.9 / -6.2 | 10 / 4 % | 62 % |
| SO2 | -7.8 / -7.3 / -6.6 | 14 / 7 % | 66 % |
| C2H2 | -7.9 / -7.3 / -6.6 | 17 / 8 % | 70 % |
| CS2 | -8.6 / -7.9 / -7.0 | 26 / 14 % | 67 % |

- 295 planets: a share of 5 % is 15 planets, uncertain by about ± 1.3 percentage points.
- The top pressure does not matter here: on the same 96 planets the shares differ by at most 3 percentage points.
- 25 % of the planets show no gas even at -3 (30 ppm); 73 % of these are denser than 25 g/cm³.
- CO, G395H, 30 ppm: 5 % of the planets from -6.9 at full resolution, from -6.0 with the same data at R = 100; at -3 44 % against 36 %.

Band strength (cross section integrated over wavenumber, relative to 300 K; stays about constant if no lines are missing):

| | 1000 K | 1500 K | 2000 K | 3000 K |
|---|---|---|---|---|
| CO | 1.05 | 1.07 | 1.08 | 1.10 |
| CO2 | 0.97 | 0.97 | 0.96 | 0.85 |
| HCN | 0.92 | 0.96 | 1.05 | 1.17 |
| NH3 | 1.16 | 1.31 | 1.28 | 0.79 |
| CH4 | 1.03 | 0.99 | 0.77 | 0.35 |
| SO2 | 0.99 | 0.92 | 0.76 | 0.44 |
| C2H2 | 0.91 | 0.83 | 0.72 | 0.46 |
| **CS2** | 0.88 | 0.62 | 0.38 | 0.12 |

H2O rises to 2.6 (rotational lines beyond 30 µm move into the range: our explanation, not checked), so the test does not work for it.
