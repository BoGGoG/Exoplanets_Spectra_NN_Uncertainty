# 018: Nine-gas PLATON database for any binning (0.2–29 µm)
Status: in progress | Created: 2026-12-21 | Depends on: 017 | Branch: `slice-018-nine-gas-data` (worktree `../Exoplanets_Marco_018`, from `main` at `c536427`)

## Goal
A noise-free database of transmission spectra with nine gases, fine enough for JWST, Hubble WFC3 and Ariel, from which **any binning** can be made. Plus
**fixed test sets** (bins and noise saved) on which PLATON retrievals and networks can be compared.

## Scope
- In: prior, checks of ranges and resolution, pilot, large set, fixed test sets, timing of binning during training, timing of a few PLATON retrievals, notebook.
- Out (later slices): changing and training the network; the full retrieval comparison; clouds, Na / K; realistic JWST noise for training.

## Requirements
**Supervisor's email (2026-12-21):** 0.2–29 µm (JWST, WFC3, Ariel) · at least JWST's resolution · Gaurav's parameter table, new gases with the same range ·
**noiseless** spectra, because error bars depend on instrument and observation.

**Prior** (`data/Gaurav/Gaurav_Summary_Table.png`, all independent and uniform):

| R_s | R_p | M_p | T | log10 X of H2O, CO2, CH4, CO, NH3, HCN, SO2, C2H2, CS2 |
|---|---|---|---|---|
| 0.5–2 R_sun | 0.1–2 R_J | 0.01–5 M_J | 300–3000 K | −9 to −3 each |

Text next to the table: isothermal, constant composition, 100 layers, 10 to 1e-6 bar, R_p at 10 bar, He / H2 = 0.17. We use PLATON, the table's text describes petitRADTRANS.
- Differs from `runs/2026_12_21_platon_9gas/config.toml`: there CO starts at −6, CO2 and NH3 end at −4, and the planets are the ABC ones.
- No caps on CH4 / NH3 at high T (Gaurav's PLATON file has them, the table does not), see "CH4 and NH3 caps".

## Checked for this plan (2026-12-21, CPU, no spectra computed)
- PLATON's grid is 0.2–30.0 µm at R = 20,000: the range fits (99,534 points).
- **Below ≈ 0.5 µm there is almost only Rayleigh scattering** from our gases (CH4 starts at 0.83, C2H2 1.00, SO2 1.25, CS2 1.32 µm). Real planets have Na, K, TiO, hazes there.
- **The planet prior has many planets without a visible atmosphere** (400,000 draws, mean molecular weight 2.3): one scale height changes the depth by 22 ppm
  (median), but by **< 3.5 ppm for 25 %** of the planets. **20 % are denser than 25 g/cm³, 10 % denser than 100** (small radius with large mass: not physical).
  At the other end 1.2 % have H / R_p > 0.05 (puffy; many of them will be rejected as unbound).

## Design: how to get many binnings

| option | for | against |
|---|---|---|
| A. PLATON computes each binning | – | recompiles for each new layout |
| B. store several binned copies | simple files | few fixed layouts, network can memorize them; new instrument = new data set |
| **C. store one fine spectrum per planet, bin during training** | any layout, new bins **and** new noise at every use; new instrument needs no new data | larger files; loader needed |

**Proposal: C for training, fixed files for testing.**
1. **Database:** one fine noise-free spectrum per planet, computed at R = 20,000, stored as averages (as in 017).
2. **Training:** every step draws planets, a random layout and noise, and bins on the GPU (cumulative sum + differences at the bin edges: exact and cheap).
   Same principle as now with the made-up generator; only the source of the spectra changes.
3. **Validation and test:** other seeds, never used in training. Layouts, σ and one noise draw are **saved**, so every network and every retrieval sees identical numbers.

**Stored resolution** (99,534 points at full resolution; int16 = one offset and one scale per spectrum):

| stored R | cells | 100k spectra, int16 | 300k, int16 | 300k, float32 |
|---|---|---|---|---|
| 2,500 (as in 017) | 12,441 | 2.5 GB | 7.5 GB | 15 GB |
| **5,000 (Marco, 2026-12-21)** | 24,883 | 5.0 GB | 15 GB | 30 GB |
| 10,000 | 49,767 | 10 GB | 30 GB | 60 GB |

- JWST: NIRSpec high-resolution gratings R ≈ 2,700 nominal, but **1,850–3,700** over their ranges (see the instrument table), MIRI MRS ≈ 3,750 (5 µm) to ≈ 1,330 (28 µm), see "MIRI MRS" below. So the 2,500 of 017 is **too coarse** for the requirement.
- Free disk: 50 GB after archiving old runs (2026-12-21).
- **Limit:** PLATON's grid has only ≈ 7 points per bin at R = 2,700, so single lines are not resolved. In 017, using every 2nd point cost 0.5 σ. Storing finer does not
  repair this. It cancels when PLATON also does the retrieval, **not** for real data. Measured in step 2.
- Bins are plain averages (top hat): no instrument line shape, no weighting with the star's spectrum.

## Plan (each step with Marco's OK; GPU runs and large files separately)

### Part A: decide the settings
- [x] 1. **Generator and instrument table** (2026-12-21)**:** uniform planet prior as an option in `Config` (old defaults unchanged), int16 storage, 0.2–29 µm; tests. Collect resolutions and bin edges of the
  instruments with sources: Ariel, WFC3 (UVIS, G102, G141), NIRISS SOSS, NIRSpec PRISM / G395H, MIRI LRS / MRS.
- [x] 2. **Resolution** (done 2026-12-21, result below) (300 planets, GPU, short): error of storing at R = 2,500 / 5,000 / 10,000 for bins of R = 100, 1,000, 2,700, 3,700. Next to it PLATON's own sampling
  error (even against odd points) and the int16 rounding.
- [x] 3. **Top pressure** (done 2026-12-21, result below)**:** 1e-6 bar (table) against PLATON's limit of 1e-9 bar: strong line cores at high resolution may reach above 1e-6 bar. Also count rejected planets.
- [x] 4. **Gas ranges (Marco's question)** (done 2026-12-21, result below)**:** for each gas log X = −9, −8.5, …, −3, other gases and planet from the prior, compared with the same planet **without** the gas.
  - Measure: rms change in ppm and in σ, for Ariel, PRISM and G395H bins, at 10 / 30 / 100 ppm noise (σ for a bin of R = 100, scaled with bin width).
  - Result per gas: the share of planets where the gas is visible (> 1 σ rms, offset removed) against log X, and the log X where it reaches 5 % and 50 %.
  - Also: does **CO** become visible at high resolution? (0 % with 52 Ariel bins, `runs/2026_12_21_platon_9gas/`.) How weak is CS2 when hot?
- [x] 5. **Pilot** (done 2026-12-21, result below)**:** 10,000 spectra (≈ 0.5 GB at R = 5,000). Checks: finite, prior as in the table, rejected planets, feature sizes, example spectra.
- [ ] **Decision with Marco (and supervisor):** gas ranges, planet prior, stored R, top pressure, number of spectra. Everything after this is expensive to change.

### Part B: production
- [x] 6. **Large set** (done 2026-12-22: `out/{train,val,test}`, notebook `notebooks/slice_018_nine_gas_data.py`)**:** proposal 300,000 for training + 10,000 validation + 10,000 test, own seeds. Computing takes minutes (0.33 ms per spectrum for five gases on the
  full range in 017; nine gases slower, measured in step 5).
- [x] 7. **Binning during training** (done 2026-12-21, result below)**:** time of read + bin + noise for a batch of 512, against ≈ 40 ms per training step now. 15 GB does not fit on the shared GPU next to a
  training: keep the set in RAM (54 GB) and send batches, or keep a part on the GPU and exchange it.
- [ ] 8. **Fixed test sets** (plan with Marco 2026-12-22; replaces the first sketch). **A-C done 2026-12-22** (`runs/2026_12_22_nine_gas_test_sets/`, notebook `notebooks/slice_018_test_sets.py`); **D inputs done 2026-12-22** (`make_d.py`), D retrievals ready, not started. Each part with Marco's OK.
  - **Source:** the test set `out/test` (seed 2, 10,000 planets, never used for training or model selection; validation = `out/val`).
    **All sets use the same planets** (A-C: all 10,000; D: a subset), so differences between sets come from the binning or instrument alone (paired comparison).
  - **A. Random layouts as in training:** `mixed_layout` (same recipe and R ≤ 300), edges moved to the stored edges (`loader.snap`). One layout per planet, seed fixed.
    Tests the network in its own training distribution.
  - **B. Same layouts, exact edges:** the layouts of A **before** moving the edges, binned with `store.rebin` (stored cells split by the fraction inside the bin).
    The network gets these exact edges. Paired with A: shows whether the network depends on the edges lying on our grid (real data never do).
    Expected small: at R ≤ 300 the stored R = 5,000 is fine (step 2), and the edges move by ≤ half a stored cell.
  - **C. One set per instrument:** fixed bins from `binning/instruments.py`, R capped at 300 (decided 2026-12-22): Ariel (52 bins), WFC3 G280, G102, G141,
    NIRISS SOSS (orders 1 + 2), NIRSpec PRISM, G140H, G235H, G395H, MIRI LRS, MIRI MRS (11 sets), plus **SOSS + G395H + LRS combined** (Marco 2026-12-22). Exact edges (`store.rebin`).
  - **D. Retrieval subset (decided, Marco 2026-12-22):** planets **0-99** of the test set (random draw of the prior, fixed before any result; the same 100 in every D set),
    the "visible atmosphere" ones (S/N > 10, step 9 rule) reported separately as well. Bins, σ and noise draw z of **C_ariel, C_nirspec_prism, C_soss_g395h_lrs and
    A_random_snapped**, at **30 ppm** only → files `D_ariel`, `D_nirspec_prism`, `D_soss_g395h_lrs`, `D_random_snapped` (`make_d.py`, done 2026-12-22, CPU).
    Spectra recomputed at **full resolution** (R = 20,000), binned exactly. **Network and retrieval both get these y** (Marco: "new D files, full res"), because
    the C sets binned from the stored R = 5,000 cells differ from full resolution by up to 0.55 / 2.7 / 3.0 σ in single bins of deep spectra (Ariel / PRISM /
    combined; median 0.0005 σ; A: 0.005 σ). The network is evaluated on the C rows of the same planets too: that shows what the storage resolution costs it. Retrieval: dynesty on `platon_sim/forward.py` as in step 9, all 13 parameters free with the database prior,
    **250 live points, one sampler seed** (Marco 2026-12-22); saves weighted posterior samples, ln Z and its error per planet
    (`runs/2026_12_22_nine_gas_retrievals/`, queue of ≈ 17-20 h GPU, **not started**: needs Marco's OK).
    Compare network and retrieval: posterior means and sd, quantile of the truth (coverage), per-parameter distance between the distributions
    (e.g. Wasserstein / KS on the samples), 2-d plots for the R_p–M_p–R_s ridge.
  - **Noise in A-D (σ recipe decided, Marco 2026-12-22):**
    - **Level L** per set: **10, 30 and 100 ppm** = σ of a bin with R = 100. Every set A-C exists at each of the three levels (same bins, same y_clean).
    - **σ of a bin:** σ = L × sqrt(R_bin / 100), R_bin = bin center / bin width (photon noise: twice the width, twice the photons, σ / sqrt 2; same photons per
      ln λ everywhere). Same rule as steps 2-4 and step 9 (`runs/2026_12_21_nine_gas_resolution/check.py`, `runs/2026_12_21_nine_gas_retrieval_timing/run.py`).
      At L = 30: Ariel photometer (R ≈ 4) 6 ppm, AIRS (R ≈ 50) 21 ppm, R = 300 bin 52 ppm.
    - **Noise is added:** y = y_clean + ε, ε ~ N(0, σ²) independent per bin, **drawn once** (fixed seed per set and level) and stored. The network gets (edges, y, σ)
      per bin (σ as ln σ, as the Set Transformer of 011-015); the σ it gets is exactly the σ the noise was drawn with, like a published spectrum with error bars.
      y_clean is stored too, so other noise can be drawn later on the same bins.
    - **Retrievals (D)** get the same bins, σ and the same ε as the matching C file, Gaussian likelihood with that σ: network and retrieval differ only by method,
      not by noise. The truth is not at the posterior center for one draw; coverage is measured over all planets of D. D's y_clean comes from full resolution
      (differs from C's by the storage error, < 1 ppm), ε is C's.
    - **Left out on purpose:** σ is the same for every planet (slice 015: σ tied to the planet lets the network read θ from σ); flat over 0.2-29 µm (real σ depends
      on star brightness and spectrum, throughput, number of transits; in the mid-infrared real σ is much larger, so 30 ppm there is optimistic). Hence three levels.
      Instrument-realistic σ (e.g. PandExo) later (IDEAS).
  - **Files:** `runs/2026_12_22_nine_gas_test_sets/out/<set>/data.npz` + `meta.json`: index into `out/test`, theta, R_p, M_p, R_s, lo, hi (the edges the network gets),
    number of bins (padded arrays), y_clean, σ, y; recipe, seeds, versions in meta.json. Code: a small module in `source_jax/platon_sim/` with tests + a script in the run.
  - **Cost:** A-C on the CPU from the stored test set, < 1 min, 2.4 GB (float64, edges stored per spectrum). D: ≈ 3 min GPU per planet (five side by side, step 9), so **100 planets ≈ 5 h per instrument / noise setting**.
  - **Open (Marco):**
    1. ~~σ recipe~~: **decided (Marco, 2026-12-22): as proposed**, see "Noise in A-D" above.
    2. ~~D: which instruments and how many planets?~~ **Decided (Marco, 2026-12-22):** Ariel, PRISM, SOSS+G395H+LRS and the A layouts; 30 ppm; 100 planets;
       250 live points, one seed; data at full resolution for both methods; worked on in this slice.
    3. ~~Combined observations~~: **yes (Marco, 2026-12-22):** one more set in C, NIRISS SOSS + NIRSpec G395H + MIRI LRS (as for real JWST targets like WASP-39b).
  - **Notebook `notebooks/slice_018_test_sets.py`** (Marco 2026-12-22; as `slice_018_nine_gas_data.py`, static, little text, HTML export):
    - the sets A-D: what each tests, sizes, planets (same as `out/test`), number of bins per spectrum, R of the bins, disk size;
    - **every choice** (explicit / default / implicit, with source) as a table, as in the database notebook: layouts and their seed, edge moving vs exact edges,
      instrument list and R cap 300, combined set, levels, σ rule, noise seeds, D's planet rule and retrieval settings;
    - **the noise reasoning** of the bullet "Noise in A-D" (recipe, examples, that the noise is added and the same σ is given, why one draw, what is left out),
      with a figure: σ per bin for each instrument at the three levels;
    - **noise of the training data:** the database stays noise-free; noise is drawn new at every training step (step 7 / design C). Its recipe is decided in
      the network slice (open: the same rule with L drawn from a range, or the slice 015 "independent" / "broad" shapes, which cover only 0.5-7.8 µm). The notebook says this
      and how the test-set rule relates to it;
    - examples: the same planets through A, B and a few instruments, y with error bars over y_clean; checks (A vs B difference, σ follows the rule, noise has sd σ).
- [x] 9. **Retrieval timing** (done 2026-12-22, result in `runs/2026_12_21_nine_gas_retrieval_timing/Readme.md`)**:** dynesty on our forward model (not `run_dynesty`, see the Readme) on 5 spectra: time, convergence, does it find the truth. Then plan the full comparison as its own slice.
  - **Fair only with the same information:** same prior, σ and bins; R_p, M_p, R_s must be free in the retrieval too, if the network does not get them.

### Part C
- [ ] 10. Notebook `notebooks/slice_018_nine_gas_data.py` (static figures), RUNBOOK, RESULTS, Outcome.

## About the lower limit of −9
- "No difference between −9 and −7" always means **at a given noise and resolution**, so step 4 gives curves, not one number.
- Invisible low abundances are not wrong: there the right answer is an upper limit, and the retrieval returns one too. The cost is training data spent on spectra that say nothing about that gas.
- **Decide before the large set.** Cutting later is wasteful: keeping only log X > −7 for all nine gases leaves (4/6)⁹ = 2.6 % of the spectra.
- Proposal: keep −9 if a gas is visible in ≥ 5 % of the planets somewhere below −7 for the best instrument; otherwise raise its limit to where that starts.

## Keep in mind: the planet prior (Marco keeps Gaurav's table, 2026-12-21)
- R_p and M_p are drawn independently, so unphysical planets occur: 0.3 R_J with 2.5 M_J has ≈ 115 g/cm³. 20 % are above 25 g/cm³, 10 % above 100.
- Depth of one scale height ∝ T / (density × R_s²): these spectra are almost flat, whatever the gases. For 25 % of all planets it is < 3.5 ppm.
- Possible effects: training spent on spectra that show almost nothing; the network learns "flat = very dense planet", which can shift its answers for real planets
  with weak features. So **report results also for planets with a visible atmosphere only**, and keep this in mind for WASP-39b.
- **Can be changed later at little cost:** M_p and R_p are stored, so a density limit (e.g. 25 g/cm³) only drops ≈ 20 % of the spectra. A retrieval must then use the
  same limit. A mass–radius relation would need new spectra (or weights).

## MIRI MRS (looked up 2026-12-21)
- Medium Resolution Spectrometer: integral field unit, 4.9–27.9 µm in 4 channels; one exposure covers about a third of each channel, so 3 grating settings for everything.
- R from the STScI table (per band): channel 1 (4.9–7.65 µm) 3,100–3,750; 2 (7.5–11.7) 2,750–3,300; 3 (11.6–18.0) 1,790–2,880; 4 (17.7–27.9) 1,330–1,930.
  Argyriou et al. 2023 (arXiv:2303.13469, in flight): 3,700–1,300 over 5–28 µm. JDISCS (arXiv:2311.17020) finds more in channel 4, ≈ 2,000–3,000.
- Other modes: MIRI LRS 5–14 µm, R ≈ 40 (5 µm), 100 (7.5 µm), 160 (10 µm); NIRSpec PRISM 0.6–5.3 µm, R ≈ 100; NIRISS SOSS 0.6–2.8 µm, R ≈ 700.
- Transits: not found in use for a published transmission spectrum (quick search); tested on an eclipsing binary (arXiv:2407.15937), nearly photon-limited above 5.2 µm.
- Stored points per resolution element at 5–7 µm: 1.3 at R = 5,000, 2.7 at R = 10,000 (PLATON's own grid: 5.3). NIRSpec gratings at R = 5,000: 1.9.
- Checked against STScI's own table on 2026-12-21: correct. Channel 4 LONG is listed as "1,630–1,330".

## Instrument table (2026-12-21)
Code: `source_jax/binning/instruments.py`, `layout(name, r_max=None)` gives the bins, one per resolution element; `r_max=100` gives coarser ones. Sources there.

| instrument | range (µm) | R | bins | bins, R ≤ 100 | stored cells per finest bin |
|---|---|---|---|---|---|
| Ariel (52 ABC bins, Tier 2) | 0.50–7.51, gap 3.76–3.90 | 3–5 (photometers), 10, 50, 15 | 52 | – | 100 |
| WFC3 G280 | 0.20–0.80 | 70 at 0.3 µm | 140 | 116 | 27 |
| WFC3 G102 | 0.80–1.15 | 210 at 1.0 µm | 74 | 37 | 21 |
| WFC3 G141 | 1.075–1.70 | 130 at 1.4 µm | 59 | 46 | 31 |
| NIRISS SOSS order 2 | 0.60–0.90 used (0.6–1.4) | 700 at 0.63 µm | 334 | 41 | 5.0 |
| NIRISS SOSS order 1 | 0.90–2.80 | 700 at 1.4 µm | 950 | 114 | 3.6 |
| NIRSpec PRISM | 0.60–5.30 | 30 (1.2 µm) to 320 (5.3 µm) | 185 | 133 | 15 |
| NIRSpec G140H/F100LP | 0.97–1.83, gap 1.31–1.35 | 1,840–3,660 | 1,590 | 62 | 1.4 |
| NIRSpec G235H | 1.66–3.07, gap 2.20–2.27 | 1,880–3,660 | 1,549 | 60 | 1.4 |
| NIRSpec G395H | 2.87–5.18, gap 3.72–3.82 | 1,930–3,670 | 1,520 | 57 | 1.4 |
| MIRI LRS | 5.0–14.0 | 40 (5 µm), 100 (7.5), 160 (10) | 119 | 90 | 31 |
| MIRI MRS | 4.90–27.90 | 3,750 → 1,330 | 4,966 | 183 | 1.3 |

- **R = 5,000 is above every instrument, but only by a factor 1.3–1.4** for the NIRSpec gratings and MRS (tested in step 2).
- Assumptions: grisms have a constant bin width in µm; LRS stays at 160 above 10 µm (no source for more); MRS uses the highest R of each band; SOSS order 1 uses
  700 at 1.4 µm (STScI also writes 1.25 µm on another page). NIRSpec gaps are approximate (STScI says so).
- No instrument here covers 27.9–29 µm. G280 starts at 0.19 µm, PLATON at 0.2 µm. The medium NIRSpec gratings (R ≈ 1,000) have the same ranges and are left out.
- Literature: ArielRad (arXiv:2009.07824) gives R ≈ 15 for AIRS-CH1 in Tier 2, as in ABC; arXiv:2510.19594 writes 10.
- Published spectra are often coarser than the resolution, e.g. 10 nm bins for G280 (HAT-P-41b, arXiv:2003.00536).

## Result of step 2: stored resolution (2026-12-21)
Table and method: `runs/2026_12_21_nine_gas_resolution/Readme.md`. 30 ppm noise per bin of R = 100; estimated shift of the retrieved parameters.
- **R = 5,000 is fine up to R ≈ 1,400** (Ariel, WFC3, SOSS, PRISM): ≤ 2 % of the planets have a parameter shifted by > 0.5 of its uncertainty.
- **Not fine with exact bin edges for the NIRSpec gratings (10 %) and MRS (21 %).** R = 10,000 only halves this (4 %, 9 %) for twice the disk space.
- **Fix without more disk space: bin edges on the stored edges** → no error (≤ 0.002 of an uncertainty). **Decided (Marco, 2026-12-21):**
  - *Training:* random layouts, edges moved to the nearest stored edge. The network gets the moved edges, so its input stays correct.
  - *Fixed test sets:* binned from full-resolution spectra with the exact instrument edges (10,000 spectra ≈ 2 GB, `coarsen = 1`).
- **PLATON's own wavelength sampling is larger than the storage error except for MRS** (7–13 % of the planets, rough estimate). It cancels when PLATON does the retrieval, not for real data.
- 11 of 311 draws rejected as unbound (3.5 %; Gaurav's list ≈ 1 %, probably cleaned beforehand): look at it in step 3.

## Result of step 3: top pressure (2026-12-21)
Table: `runs/2026_12_21_nine_gas_top_pressure/Readme.md`.
- **1e-6 bar (Gaurav's table) makes strong bands too weak:** compared with 1e-9 bar, 21 % of the planets have a parameter shifted by > 0.5 of its uncertainty with Ariel bins
  (PRISM 13 %, G395H 11 %, MRS 19 %, G141 0 %). More layers do not help.
- **Why:** the missing gas matters in two ways: line cores that are opaque above 1e-6 bar, and thin gas that blocks a little light at many wavelengths. Among the most
  affected quarter of 150 planets, line cores make up a third of the difference (median; 10–90 %: 7–74 %).
  Figures for the supervisor: `notebooks/slice_018_top_pressure.py` (marimo, HTML export next to it; needs PLATON and `out/result.json` to run again).
- **1e-9 bar with the same 100 layers** agrees with 286 layers (0 %). Cost: 2.6 instead of 2.1 % of the draws rejected.
- The error cancels if training and retrieval both use 1e-6 bar, not for real data. The ABC data go up to 1e-10 bar.
- 1e-9 bar is not "truth" either: real atmospheres are not isothermal with constant composition up there.
- **Proposal:** 1e-9 bar, 100 layers (deviates from Gaurav's table). **For now 1e-6 bar (Marco, 2026-12-21)**; the supervisor has not answered yet.
- **Decided (Marco, 2026-12-22): 1e-9 bar with 143 layers** (as thick as Gaurav's 100 to 1e-6 bar). In `config.toml` since 2026-12-22. The pilot (1e-6 bar, 100 layers) must be regenerated.
- Rejected planets: 2.05 % at Gaurav's pressure; Gaurav's list has 982 of 98,725 (1.0 %), so it was probably cleaned before (100,000 − 98,725 = 1,275 missing: a guess).

## Result of step 4: gas ranges (2026-12-21)
Tables and method: `runs/2026_12_21_nine_gas_gas_ranges/Readme.md`. Visible = S/N > 3 over all bins, assumed noise, everything else known (upper limit).
- **With 10 ppm noise every gas is visible below -7 in ≥ 5 % of the planets** (starts between -8.9 for CO2 and -7.6 for H2O and HCN). With 30 ppm six gases clearly are,
  H2O (-7.0), CO and HCN (-6.9) are at the limit.
- **Decided (Marco, 2026-12-21): keep -9 to -3 for all nine gases.** By the rule below -9 stays at 10 ppm; -9 to -8 is almost empty except for CO2, CS2 and CH4.
- Not tested: MIRI. It could only make more gases visible.
- The result does not depend on the top pressure (≤ 3 percentage points).
- **CO is visible at high resolution, but weakest of all:** G395H from -6.9 (R = 100: -6.0) in 5 % of the planets; at -3 in 44 %.
- **CS2 is too weak when hot:** PLATON's opacity keeps 62 % of its band strength at 1500 K, 38 % at 2000 K, 12 % at 3000 K. CH4, SO2, C2H2 lose 54-65 % at 3000 K.
  It cancels when PLATON does the retrieval, not for real hot planets (abundance overestimated).
- 25 % of the planets show no gas even at -3 (30 ppm), mostly the very dense ones.

## Result of step 5: pilot (2026-12-21)
10,000 spectra, 1e-6 bar, R = 5,000: `runs/2026_12_21_nine_gas_database/` (`check_pilot.py`, `out/examples.png`).
- 0.50 GB, 13 s of computing (4.3 s per 5,000 after the start). **300,000 spectra: 15 GB, ≈ 5 min.**
- All values finite; every parameter inside its range and uniform, except the mass (light planets are missing); no correlations beyond chance. 1.94 % of the draws rejected as unbound.
- uint16 rounding: median 0.002 ppm; > 0.1 ppm for 2.2 % of the spectra, at most 3.4 ppm (there the features are 440,000 ppm).
- Feature size in the Ariel bins: median 198 ppm, **< 30 ppm for 24 %** of the planets (90 % of those denser than 25 g/cm³).
- **Extreme puffy planets:** for 1.7 % the largest depth is more than twice (R_p / R_s)², with R_p at 10 bar; the most extreme radius is 6 R_p. Light planets that PLATON still
  counts as bound; not physical in practice, follows from the prior.
- **Artificial jump at 1.00 µm:** the C2H2 opacity starts there, so abundant C2H2 gives a step (≈ 1,000 ppm in one example with log X = -3). SO2 (1.25 µm) and CS2 (1.32 µm) also start
  abruptly. Real spectra have no such steps: a network can use them to find these gases. Cancels when PLATON does the retrieval.

## Result of step 7: binning during training (2026-12-21)
Table: `runs/2026_12_21_nine_gas_loader/Readme.md`. Code: `source_jax/platon_sim/loader.py` (tested, not yet used by a trainer).
- **Not a bottleneck: 3.3 ms per batch of 512** (random layouts, R ≤ 100, 0.2-29 µm) against ≈ 40 ms per training step; made in the background the trainer waits 0.3 ms.
- **Whole set in RAM (15 GB), binning on the CPU**, only the binned spectra go to the GPU. Faster than binning on the GPU (9.4 ms) and more exact (< 0.01 ppm; GPU up to 1.2 ppm
  for fine bins, float32). So the set does not have to fit on the GPU.
- Edges are moved to stored edges (`loader.snap`), as decided in step 2.
- Fine layouts (R up to 3,000, 15,000 bins) take 45 ms, mostly copying padded arrays: group by length when a network for so many bins exists.
- `generate.load` joins the shards in memory, so 15 GB need about 30 GB for a moment (54 GB available): change it before the large set is used.

## Random layouts (2026-12-21)
Code: `layouts.mixed_layout` (tests `tests_jax/test_mixed_layout.py`); `random_layout` is unchanged. Figures: `notebooks/slice_018_binning.py`, section 2.
- **25 % real instruments** (one of the 12 in the table, all bins, R capped at one of 12 values from 10 to 300; Ariel: its 52 bins). The rest: R log-uniform in 0.5-300, on the full range (20 %)
  or on a piece uniform in log wavelength with last / first wavelength ≥ 1.4; edges moved, merges, dropped bins and gap as in `random_layout`.
- Marco agreed to the proposal; the numbers 25 %, 20 %, 1.4 and the lowest cap 10 are Claude's first choices, accepted by Marco.
  **They are choices, not tuned and not tested with a network: maybe revisit them** (`docs/IDEAS.md`, "Random layouts").
- 10,000 layouts each, old → new: end below 5.5 µm 1 → 36 %; no whole bin below 5.3 µm 30 → 6 %; median 15 → 34 bins, 95 % below 249 → 520, at most ≈ 1,500.
- **To-do for the trainer (Marco agrees): draw the layouts beforehand.** Drawing and preparing 512 new layouts for every batch takes 48 ms (old recipe 29 ms; binning itself 1.4 ms; `bench_mixed.py`, CPU only).
  The 3.3 ms of step 7 are with 5,000 layouts drawn beforehand.

## Binning code
**Decided (Marco, 2026-12-21): `store.rebin`.**
**Refined (Marco, 2026-12-22):** `store.rebin` whenever a given grid is needed (real data, test sets). Training data keep moving the random bin edges to the next stored edge (step 7, as in the binning notebook).
`store.rebin` (ours), not `spectres` (Gaurav's). Same average over the bin (checked in 017: < 1e-6 relative for equal edges). Difference: `spectres` takes bin *centers* and puts
the edges halfway between them; ours takes the edges, so gaps, unequal and overlapping bins are right. 9 of the 52 Ariel bins get another width with `spectres`.

## CH4 and NH3 caps in Gaurav's PLATON file (checked 2026-12-21)
- In `platon7_params.npy` (98,725 planets) CH4 is −9 to **−7** above 2000 K and NH3 is −9 to **−7** above 1600 K, with sharp edges; below that, and for the other
  three gases, −9 to −3. Table and text do not mention it. The ABC data have no such caps.
- **Likely reason: chemistry** (our guess, ask Gaurav). PLATON's equilibrium abundances at solar composition, 0.1 bar: CH4 falls below 1e-7 above ≈ 1400 K,
  NH3 above ≈ 1200 K. With C/O ≥ 1, CH4 stays above 1e-7 up to ≈ 2400 K or more. Mixing can also raise them. So the caps are plausible, not strict.
- **The new gases** would need their own rule: HCN and C2H2 are never above 1e-7 at solar composition, but reach 1e-5 or more when hot and C/O ≥ 1.
- With our prior **43 %** of the planets break a cap (CH4 25 %, NH3 35 %). They can be **dropped later**: the rest then has exactly the capped prior. Adding them later is impossible.
- The caps change answers: a network trained with them reports little CH4 above 2000 K even if the spectrum shows it. Retrievals must use the same prior.
- Proposal: no caps; one sentence to the supervisor, the question about the reason to Gaurav.

## Open questions
1. ~~Planet prior~~: **decided (Marco, 2026-12-21): keep Gaurav's table as it is.** See "Keep in mind" below.
2. ~~MIRI MRS at full resolution~~: **decided (Marco, 2026-12-22): the proposal, for now.** Cover 4.9-27.9 µm, stored R = 5,000, network inputs at R ≤ 300
   (MRS data binned down before they go into the network). **Revisit later** (with the supervisor; when high-resolution inputs become a goal, see IDEAS).
3. ~~M_p and R_s as inputs~~: **decided (Marco, 2026-12-22): not for now.** The network gets the spectrum only (and predicts R_p, M_p, R_s if it predicts them).
   **Probably added later** (Marco asks the supervisor): an easy improvement that removes the R_p ∝ R_s, M_p ∝ R_s ridge of step 9. Stored in the database in any case.
5. ~~How to draw random layouts for 0.2-29 µm~~: **decided (Marco, 2026-12-21): the proposal**, see "Random layouts". Largest R for now 300; gratings later.
4. ~~CO hard to see at Ariel's resolution~~: **decided (Marco, 2026-12-22): yes, we want a general model.** (CO visible at log X = -3 in 44 % of the planets with
   the best of Ariel, PRISM, G395H, mostly from G395H; with the 52 Ariel bins alone ≈ 0 %.) **Keep in mind for retrievals on Ariel data:** CO there is close to the prior.

## Definition of done
- One command reproduces the database; settings in `config.toml` and `meta.json`.
- Stored resolution, gas ranges and top pressure justified with numbers.
- Test sets saved, with a Readme that explains the files.
- marimo notebook `notebooks/slice_018_nine_gas_data.py` shows the results.

## Log
- 2026-12-21: slice created from Marco's points and the supervisor's email. Prior and PLATON grid checked on the CPU; nothing generated.
- 2026-12-21: Marco: keep Gaurav's planet prior, stored R = 5,000, start step 1 (generator only, no data).
- 2026-12-21: generator extended (`source_jax/platon_sim/generate.py`, `store.py`): `[planet_ranges]` (uniform planets), `t_star`, `storage = "uint16"`, `--n`, `--seed`,
  `--dry-run`; config `runs/2026_12_21_nine_gas_database/config.toml` with the source of every setting. Old defaults unchanged (017 pilot loads, same draws).
  Test with three planets: equal to PLATON called with Gaurav's settings (tolerance 2e-4). Top pressure = Gaurav's 1e-6 bar, not our old 1e-9 bar.
  PLATON never returns its first grid point (0.2 µm): the first stored cell is stretched by half a point to start at 0.2.

- 2026-12-21: instrument table and `source_jax/binning/instruments.py` with tests; caps in Gaurav's file measured and compared with equilibrium chemistry. Step 1 done.

- 2026-12-21: step 2 done: R = 5,000 is enough if bin edges in training sit on stored edges and test sets are binned from full resolution (Marco agrees).

- 2026-12-21: step 3 done: an atmosphere ending at 1e-6 bar is cut too early, proposal 1e-9 bar with 100 layers (open: Marco / supervisor).

- 2026-12-21: marimo notebook on the top pressure for the supervisor (`notebooks/slice_018_top_pressure.py`). Marco asks about top pressure and `spectres`; step 4 in the next session, with both pressures.

- 2026-12-21: Marco: own binning (`store.rebin`), top pressure 1e-6 bar for now. Step 4 script written (`runs/2026_12_21_nine_gas_gas_ranges/`), tested on the CPU.

- 2026-12-21: step 4 done (GPU, 82 s): proposal to keep -9 to -3 for all gases; hot lines of CS2 missing in PLATON's opacities. Marco: keep the ranges.

- 2026-12-21: step 5 done: pilot of 10,000 spectra generated and checked. What to address later is in `docs/IDEAS.md` (Marco).

- 2026-12-21: step 7 done before step 6 (Marco): loader written and timed.

- 2026-12-21: notebook `notebooks/slice_018_binning.py` (binning, how layouts are drawn, speed). It shows that the present random layouts do not fit 0.2-29 µm (open question 5).
  Also explains why edges are moved in training and how a given layout is binned (exact edges, cells split, from R = 20,000).

- 2026-12-21: Marco agrees to the proposed random layouts: `mixed_layout` written, tested, notebook section 2 rewritten. Found: the times of step 7 need layouts drawn beforehand.

- 2026-12-21: step 9: script `runs/2026_12_21_nine_gas_retrieval_timing/run.py` written and tested with 30 live points (Readme there). Estimate for 250: 7-13 min per planet, five side by side.
  Full run not started (Marco's OK).

- 2026-12-21: **supervisor's answers.** (1) Binning: `store.rebin` is fine if the value belongs to the bin center; NASA archive spectra come as central wavelength and band width
  (lo, hi = center ∓ width / 2; whether the archive's width is the full width is not stated in its documentation: check per spectrum against the spacing of the centers).
  (2) Top pressure: asked for 1e-6 bar / 100, 1e-9 bar / 100 and 1e-9 bar / 143 layers. Done, `runs/2026_12_21_nine_gas_layers/`: the difference comes from the top, not the layers.
  The decision on the pressure is open. (3) CH4 / NH3 caps: come from Cerberus, which has no opacities when hot. Go to 3000 K if PLATON does: its files reach 4000 K, so **no caps**
  (as in our config). Caveat: the line lists are incomplete when hot (at 3000 K, CH4 keeps 35 % and NH3 about 60 % of the band strength at 1500 K).

- 2026-12-22: Marco: **top pressure 1e-9 bar**; `store.rebin` for given grids, moved edges for training. Top-pressure notebook figures list all parameters (`45c68e0`).
  Leave-one-gas-out analysis documented in `notebooks/slice_018_gases.py` (`gases.py` now also saves `out/gases.npz`; rerun identical to ~1e-6).
  **New: the effect follows the scale height** (correlation 0.90 of log worst difference and log scale height; all 11 planets above 500 km affected, 10 of 102 below 200 km;
  the puffiest differs by 17,700 ppm). Matters for the open question of cutting very puffy planets from the prior.

- 2026-12-22: Marco: is the top-pressure effect numerical, does it converge? `runs/2026_12_22_top_pressure_convergence/` (GPU, 2 min; tops 1e-6 → 1e-12 bar, beyond 1e-9 bar
  cross sections held at the table edge; 2x layers as check). **Not numerical** (2x layers: ≤ 1 % of the effect). **Converges** ≈ 6x per decade. At 1e-9 bar converged
  except for scale heights > 1,000 km (1e-9 → 1e-10 bar: 2 planets > 1σ); the puffiest turn unbound before converging → argument for cutting them from the prior.
  Notebook `slice_018_gases.py` section 5; also illustrations of a puffy planet (to scale) and of the grazing ray.

- 2026-12-22: Marco: **keep the puffy planets** in the prior for now (1e-9 bar not converged for scale heights > ≈ 1,000 km, see above); **143 layers, 1e-9 bar**.
  `config.toml` changed (`p_top = 1e-4` Pa, `n_layers = 143`); tests `test_config018_is_the_table` and `test_generate018_end_to_end` follow the config (24 passed).
  Scripts of steps 2 and 3 that build the model from `config.toml` without overriding the top (`runs/2026_12_21_nine_gas_resolution/{bias,check}.py`) would now use the new top on a rerun; their results were made with 1e-6 bar.

- 2026-12-22: **pilot regenerated** with 1e-9 bar / 143 layers (Marco), old one kept in `out/pilot_1e-6bar_100layers/`. Checks pass except **3 of 10,000 spectra with
  transit depth > 1** (up to 24; scale height ≈ 5,000 km, PLATON calls them bound): impossible, open question for Marco (drop them?). Details in the database Readme.
  Gases notebook reviewed for the supervisor: corrected Jupiter's scale height (≈ 25 km), PLATON's unbound criterion (Hill radius), the cross-section numbers, CO2 4.6 µm,
  shell size in the schematic, and the decisions (143 layers, puffy planets kept).

- 2026-12-22: Marco: **drop spectra with transit depth > 1.** New `generate.Config.max_depth` (default `None`; 018 config: 1.0), replaced by new draws like unbound planets,
  counted as `too_deep` in meta.json. Test `test_make_shard_replaces_too_deep_spectra`; `test_uniform_prior`'s stand-in depth lowered below 1. All JAX tests pass.
  Pilot regenerated with the cut: the 3 impossible spectra replaced, deepest kept 0.43, largest uint16 half-step 2.2 ppm.

- 2026-12-22: **step 9 done** (Marco: start it). 5 planets × sampler seeds 0, 1, Ariel bins, 250 live points, pilot with 1e-9 bar: **9-14 min per planet** (five side by side;
  180k-330k likelihoods, 2.6-2.9 ms each). Seeds agree (medians ≤ 0.4 sd apart except broad one-sided gases; ln Z 0.5-1.0 apart, 1-2× dynesty's error).
  Truth inside the central 68 % for 55 / 62 % of the 65 parameters, inside 90 % for 85 / 86 % (5 planets: too few to judge). Planet 0: R_p, M_p, R_s truths at quantile 0.00
  in both seeds, from the ridge R_p ∝ R_s, M_p ∝ R_s (ratios recovered; truth at the ridge's end next to R_s = 0.5). Undetected gases: broad, one-sided posteriors ending at
  the prior bound. One process failed at start (no CUDA device, five starting at once under WSL) and was restarted. Small inconsistency: `run.py` rejects unbound planets
  but not depth > 1 (the database's `max_depth`); negligible (3 in 10,000).

- 2026-12-22: test sets A-C rerun after commit `e27b2b4` (meta `dirty: false`), byte-identical. **Set D decided** (Marco): Ariel, PRISM, SOSS+G395H+LRS, A layouts;
  30 ppm; planets 0-99; 250 live points, one seed. Smoke test found that the C sets (binned from the stored R = 5,000 cells with exact edges) differ from full
  resolution by up to 3 σ in single bins of deep spectra (≈ ±1 σ over the whole range for the worst, several % deep); the plan's "< 1 ppm" counted only the uint16 error. Marco: D files at full resolution for
  network and retrieval. New `platon_sim/retrieval.py` (`bin_gather`, `full_resolution`, `signal_to_noise`; tests), `make_d.py` (D files written), retrieval
  `run.py` + `queue.sh` (CPU smoke test passed). "centre" → "center" in the 018 code, notebooks and docs.

- 2026-12-22: `generate.load` fills preallocated arrays shard by shard (peak = result + one shard; was all shards + concatenation + unpacked copy, ≈ 60 GB for 300k).
  Identical arrays on the pilot (packed and unpacked), peak 2.7 instead of 4.4 GB; PLATON tests pass. Marco decided open questions 2-4 (MRS at R ≤ 300 for now, revisit;
  no M_p / R_s inputs for now, probably later; CO near the prior with Ariel is fine, general model). **Step 6 started** (Marco's OK): `runs/2026_12_21_nine_gas_database/make_large.sh`.
- 2026-12-22: **step 6 done.** 300,000 / 10,000 / 10,000 spectra (seeds 0 / 1 / 2), 16.0 GB, 9 + 0.5 + 0.5 min GPU; 2.9 % of draws unbound in each set, 18 deeper than 1.
  The validation process crashed after ≈ 30 s (`CUDA_ERROR_UNKNOWN` inside a batch, three processes on the GPU; log `out/crash_val_cuda_unknown.log`) and was rerun alone
  (so the script reports fail=1). Checks: no identical planets across the sets, first 10,000 training spectra = the pilot, all depths ≤ 0.951, storage error ≤ 1 ppm for 99.9 %
  (max 7.1 ppm). Notebook `notebooks/slice_018_nine_gas_data.py` (+ `.html`): sets, **every choice** (explicit / default / implicit, with source), prior after rejections,
  depths, ten example spectra, checks. It already covers part of step 10.

- 2026-12-22: **step 8, sets A-C done** (Marco's OK). Module `source_jax/platon_sim/testsets.py` (6 tests), `runs/2026_12_22_nine_gas_test_sets/make.py`: 14 sets
  (A, B, 12 C) × 10,000 test planets × levels 10 / 30 / 100 ppm, 2.4 GB, < 1 min CPU. Details beyond the plan: ragged storage; A and B share the noise draw z, the levels
  share z (y differs only by the noise scale); SOSS orders 1 + 2 in one set; the G395H / LRS overlap (5.0-5.18 µm) kept in the combined set.
  Found: (1) `instruments.layout` rounds up to whole bins, so capped instruments reach R ≤ 307 (2.3 % above 300; the same in training). (2) 8 % of the A / B bins
  have R > 300 (up to 728): `random_layout`'s random edge moves narrow some bins (training recipe). (3) **A vs B:** < 0.1 σ (30 ppm) in every bin for 9,287 of 10,000
  spectra; 713 have a bin > 0.1 σ, 54 > 1 σ (largest 15 σ), all with very deep features (median depth of these bins 5 % vs 0.7 %): moving an edge by half a stored cell
  (≈ 1 % of the bin width) matters at S/N of thousands. Not an error (both are exact averages over their own edges): the network must use the edges it is given.
  Notebook `notebooks/slice_018_test_sets.py` (+ `.html`): sets, every choice, the noise reasoning (test sets and training), σ per instrument, examples, checks.

- 2026-12-22/23: **set D retrievals started** (Marco's OK), from the detached worktree `../Exoplanets_Marco_run018d` (`c8e6628`), its three `out/` symlinked to this
  worktree's. **D_ariel, D_nirspec_prism, D_soss_g395h_lrs done** (100 / 100 each; five slots; median 6.1 / 6.0 / 9.8 min per planet, longest 24 / 25 / 41 min;
  visible (S/N > 10) 64 / 59 / 66; ≈ 12 / 12 / 19 GPU-process hours). Stopped once by Marco (21:15, GPU needed; 5 PRISM planets lost) and resumed (01:49); slot logs
  of the earlier attempts in `out/logs_before_stop/`, `logs_before_crash/`, `logs_2slots/`. Dashboard `out/progress.py` (`watch -n 30 $JPY .../progress.py`, untracked).
  **D_random_snapped crashed the PC** (2026-12-23 ≈ 08:50, black screen, forced off): each planet needs its own full-resolution model (up to 99,556 wavelengths), the
  five processes asked for 4-8 GB each and logged `CUDA_ERROR_OUT_OF_MEMORY` from 08:06. With two slots GPU memory grew 11.8 → 19.6 GB in 30 min (desktop almost
  unusable), stopped. Now **one slot with `XLA_PYTHON_CLIENT_ALLOCATOR=platform`** (`out/queue_random_1slot.sh`, timeout 24 h): ≈ 7 GB total (≈ 3.5 GB for the
  process), no OOM; planet 14 (583 bins, 99,556 wavelengths) took 45 min, 7.6 ms per likelihood. A guard (Claude session) stops the queue if the GPU total exceeds 20 GB. No result file
  was broken by the crash (all load, `finished`). Results not analyzed yet. RUNBOOK: stopping queues with `timeout`, GPU memory and the platform allocator.

- 2026-12-23 17:04: **D queue stopped** (Marco: GPU for training plots for the supervisor; resume 2026-12-24 or later). D_random_snapped 44 / 100 (planet 44 lost
  after 40 min). One slot ran 09:43-17:04: 23 planets, ≈ 18 min per planet wall clock, GPU total ≈ 7 GB with the queue alone, no OOM.
- 2026-12-24: D queue resumed 21:31 (one slot). Step 10 started: coverage of the three finished D sets (`check_d.py`, RESULTS). The low Ariel coverage (62.8 %) is mostly the draw of the 100 planets.
  Notebook section 7 (coverage, measured parameters, time, error of ln Z) added for the three finished sets.
  Open in step 10: D_random_snapped (then `check_d.py D_random_snapped`), Outcome.

## Outcome
(open; draft by Claude, 2026-12-24)
- **Database:** 300k / 10k / 10k noise-free spectra with nine gases, 0.2-29 um, stored at R = 5,000, 16 GB; any binning is made during training.
- **Test sets:** A-C (14 sets, 10,000 planets, 10 / 30 / 100 ppm) and D (100 planets on four binnings, full resolution) with PLATON retrievals.
- **Retrievals:** three of four sets finished; no evidence of a problem in their coverage (corrected 65.3 / 67.6 / 69.6 % in the 68 % interval).
- **Limits:** exact edges are not resolved by the stored cells in very deep spectra (up to 3 sigma per bin at 30 ppm); no clouds, no realistic instrument noise.
- **Missing:** D_random_snapped.
