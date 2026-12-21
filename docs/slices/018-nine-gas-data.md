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
- No caps on CH4 / NH3 at high T (Gaurav's PLATON file has them, the table does not).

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

- JWST: NIRSpec high-resolution gratings R ≈ 2,700 (nominal, 0.8–5.3 µm), MIRI MRS ≈ 3,750 (5 µm) to ≈ 1,330 (28 µm), see "MIRI MRS" below. So the 2,500 of 017 is **too coarse** for the requirement.
- Free disk: 50 GB after archiving old runs (2026-12-21).
- **Limit:** PLATON's grid has only ≈ 7 points per bin at R = 2,700, so single lines are not resolved. In 017, using every 2nd point cost 0.5 σ. Storing finer does not
  repair this. It cancels when PLATON also does the retrieval, **not** for real data. Measured in step 2.
- Bins are plain averages (top hat): no instrument line shape, no weighting with the star's spectrum.

## Plan (each step with Marco's OK; GPU runs and large files separately)

### Part A: decide the settings
- [ ] 1. **Generator** (code and tests done 2026-12-21; instrument table open)**:** uniform planet prior as an option in `Config` (old defaults unchanged), int16 storage, 0.2–29 µm; tests. Collect resolutions and bin edges of the
  instruments with sources: Ariel, WFC3 (UVIS, G102, G141), NIRISS SOSS, NIRSpec PRISM / G395H, MIRI LRS / MRS.
- [ ] 2. **Resolution** (300 planets, GPU, short): error of storing at R = 2,500 / 5,000 / 10,000 for bins of R = 100, 1,000, 2,700, 3,700. Next to it PLATON's own sampling
  error (even against odd points) and the int16 rounding.
- [ ] 3. **Top pressure:** 1e-6 bar (table) against PLATON's limit of 1e-9 bar: strong line cores at high resolution may reach above 1e-6 bar. Also count rejected planets.
- [ ] 4. **Gas ranges (Marco's question):** for each gas log X = −9, −8.5, …, −3, other gases and planet from the prior, compared with the same planet **without** the gas.
  - Measure: rms change in ppm and in σ, for Ariel, PRISM and G395H bins, at 10 / 30 / 100 ppm noise (σ for a bin of R = 100, scaled with bin width).
  - Result per gas: the share of planets where the gas is visible (> 1 σ rms, offset removed) against log X, and the log X where it reaches 5 % and 50 %.
  - Also: does **CO** become visible at high resolution? (0 % with 52 Ariel bins, `runs/2026_12_21_platon_9gas/`.) How weak is CS2 when hot?
- [ ] 5. **Pilot:** 10,000 spectra (≈ 0.5 GB at R = 5,000). Checks: finite, prior as in the table, rejected planets, feature sizes, example spectra.
- [ ] **Decision with Marco (and supervisor):** gas ranges, planet prior, stored R, top pressure, number of spectra. Everything after this is expensive to change.

### Part B: production
- [ ] 6. **Large set:** proposal 300,000 for training + 10,000 validation + 10,000 test, own seeds. Computing takes minutes (0.33 ms per spectrum for five gases on the
  full range in 017; nine gases slower, measured in step 5).
- [ ] 7. **Binning during training:** time of read + bin + noise for a batch of 512, against ≈ 40 ms per training step now. 15 GB does not fit on the shared GPU next to a
  training: keep the set in RAM (54 GB) and send batches, or keep a part on the GPU and exchange it.
- [ ] 8. **Fixed test sets** (files with lo, hi, σ, y, noise-free depth, all true parameters):
  - *Instruments:* the same 1,000 test planets with Ariel, WFC3 G141, PRISM, G395H, SOSS and MIRI LRS bins.
  - *Random layouts:* 10,000 test planets, one random layout each.
  - *Retrieval subset:* 100 of the 1,000 planets, chosen by a rule fixed beforehand (visible atmosphere, spread over T).
- [ ] 9. **Retrieval timing:** PLATON's `run_dynesty` (installed) on ≈ 5 spectra: time, convergence, does it find the truth. Then plan the full comparison as its own slice.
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
- The STScI numbers were read through page summaries, not copied from the table by hand: check once more when the instrument table is made (step 1).

## Open questions
1. ~~Planet prior~~: **decided (Marco, 2026-12-21): keep Gaurav's table as it is.** See "Keep in mind" below.
2. **MIRI MRS (supervisor):** at its full resolution, or is it enough to cover its wavelengths at lower resolution? Proposal: the second, R = 5,000.
3. **M_p and R_s:** known for real planets. Should the network (and the retrieval) get them as inputs? The database stores them in any case.
4. Is it fine if CO stays invisible at Ariel's resolution?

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

## Outcome
(open)
