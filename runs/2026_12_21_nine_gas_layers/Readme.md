# Slice 018: the supervisor's checks of the top pressure and of the CH4 / NH3 opacities (2026-12-21)
`run.py` (GPU, < 1 min) → `out/{run.log,result.json,layers.png}`; `opacity_T.py` (CPU) → `out/opacity.log`.

## Top pressure and number of layers
The 150 planets of `notebooks/slice_018_top_pressure.py` (147 accepted) and its three examples. Ariel bins, assumed noise 30 ppm per bin of R = 100.
143 layers to 1e-9 bar = the layer thickness of 100 layers to 1e-6 bar. Largest difference in any Ariel bin:

| comparison | example 50 % | example 85 % | example 95 % | all: median / 95 % | planets > 1σ in a bin | same, constant offset removed |
|---|---|---|---|---|---|---|
| 1e-9 bar, 143 − 1e-6 bar, 100 (**only the top**) | 1.8 ppm | 44 ppm | 265 ppm | 2.3 / 319 ppm | 28 % | 28 % |
| 1e-9 bar, 100 − 1e-6 bar, 100 (top and thickness) | 1.9 ppm | 45 ppm | 281 ppm | 2.9 / 344 ppm | 32 % | 28 % |
| 1e-9 bar, 143 − 1e-9 bar, 100 (**only the layers**) | 0.1 ppm | 1.5 ppm | 15 ppm | 0.6 / 14 ppm | 14 % | 2 % |
| 1e-6 bar, 143 − 1e-6 bar, 100 (**only the layers**) | 0.1 ppm | 1.0 ppm | 10 ppm | 0.4 / 9.7 ppm | 10 % | 1 % |

- The effect is the top, not the layers. Thicker layers give a nearly constant offset (absorbed by R_p); the top changes only the strong bands.
- Check without PLATON's solver, from the opacity files (tau = k x sqrt(2 pi R H)): at 1e-6 bar the limb is still opaque (tau > 1) in the strongest lines of all three examples,
  largest tau 17 / 15 / 9, at 0.3-1.1 % of the wavelengths; tau > 0.1 at 3-5 %.

## CH4 and NH3 at high temperature
PLATON 7's files have both up to **4000 K** (100-4000 K in steps of 100 K, no gaps). Line lists (PLATON 6 paper, arXiv:2410.22398, Table 2): CH4 ExoMol MM, NH3 ExoMol CoYuTe.
They are not complete there. Band strength (cross section over wavenumber, 0.5-20 µm, 1 mbar) relative to **1500 K**; a complete list does not fall much:

| | 2000 K | 2500 K | 3000 K |
|---|---|---|---|
| CH4 | 0.78 | 0.53 | 0.35 |
| NH3 | 0.96 | 0.80 | 0.61 |
| H2O (for comparison) | 1.15 | 1.26 | 1.35 |

Not relative to 300 K: there NH3 and H2O depend on where the range is cut (part of the cold rotational band lies beyond it; NH3 at 3000 K: 41-78 % for cuts at 12-29 µm and 1e-5 to 0.1 bar).
Relative to 1500 K, NH3 at 3000 K is 59-61 % for all of these.

PLATON II (arXiv:2004.09513, Table 10) gives 1500 K as the maximum temperature of CoYuTe. Cancels if PLATON does the retrieval, not for real planets.
The MM paper (Yurchenko et al. 2024, doi 10.1093/mnras/stae148) expects MM to be complete up to 1500 K, up to 2000 K only at lower wavenumbers (≈ 7000 cm⁻¹).

## Checked (2026-12-21)
PLATON's own `compute_depths` with its own binning gives the differences of the three examples to within 1 % of `run.py` (e.g. 267 and 265 ppm). A second run of `run.py` is identical.
