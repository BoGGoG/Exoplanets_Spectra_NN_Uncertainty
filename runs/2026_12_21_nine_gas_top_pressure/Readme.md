# Slice 018, step 3: top pressure, layers, rejected planets (2026-12-21)
`check.py` (GPU, 55 s) → `out/result.json`. Planets of the nine-gas prior (seed 98), the same in every case. Reference: 1e-9 bar (PLATON's lowest) with 286 layers.
Shifts: linear estimate for 150 planets, 13 parameters, 30 ppm noise per bin of R = 100.

Share of planets with at least one parameter shifted by more than half its uncertainty:

| top, layers | Ariel | G141 | SOSS order 1 | PRISM | G395H | MRS | rejected as unbound (20,000 draws) |
|---|---|---|---|---|---|---|---|
| **1e-6 bar, 100 (Gaurav)** | 21 % | 0 % | 4 % | 13 % | 11 % | 19 % | 2.05 % |
| 1e-6 bar, 200 | 21 % | 0 % | 4 % | 13 % | 11 % | 19 % | – |
| 1e-7 bar, 100 | 7 % | 0 % | 1 % | 6 % | 3 % | 5 % | 2.23 % |
| 1e-8 bar, 100 | 2 % | 0 % | 0 % | 1 % | 1 % | 1 % | 2.43 % |
| **1e-9 bar, 100** | 0 % | 0 % | 0 % | 0 % | 0 % | 0 % | 2.62 % |

- The number of layers does not matter here: 200 layers do not repair 1e-6 bar, and 100 are enough for 1e-9 bar.
- 1e-9 bar is the reference and PLATON's limit, so its own remaining error is not measured.
- Rejected planets are light and hot (median 0.11–0.13 M_J, 2,500 K).
