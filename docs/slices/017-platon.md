# 017: PLATON 7: test the installation, benchmark it on the GPU, learn to generate data sets
Status: done (2026-12-21, Marco's OK) | Created: 2026-12-16 | Depends on: – (independent of 015 and 016) | Branch: `slice-017-platon` (worktree `../Exoplanets_Marco_017`, from `main` at `83f9c65`)

## Goal
Find out whether PLATON 7 can replace the made-up generator of slice 011 as our simulator: does it run correctly here, how fast is it on the
RTX 4090, and how do we make a data set with it. Ends with a small pilot data set and a recommendation, **not** with a trained network.

## Scope
- In: opacity download, PLATON's own tests, a check against our ABC spectra, CPU / GPU benchmark, a batched generator, a pilot data set, notebook.
- Out (later slices): training on PLATON data, retrievals (nested sampling), WASP-39b, emission spectra, the large production data set.

## What we know already (read from the code, 2026-12-16; nothing has been run)
**Installation**
- PLATON 7.0 (`d1cff72`, one commit after tag `v7.0`), editable install from `~/Programs/platon` in env `exoplanets-jax`; `pip check` is clean.
- **The opacities are missing:** there is no `platon/data/`. The first calculator downloads them: zip 11.0 GB, unpacked 14.7 GB, both on disk
  for a while (≈ 25.6 GB). Free now: 45 GB, afterwards ≈ 30 GB.
- The docs offer `stellar_grid="newera"`, but its file is not in the zip. The built-in stellar spectra are enough for us.

**Physics limits**
- T 100–4000 K, P 1e-4–1e8 Pa, λ 0.2–30 µm at R = 20,000 (54,946 points in our 0.5–7.8 µm).
- Our prior goes to 5476 K: **0.6 % of the ABC planets are above 4000 K** and cannot be computed; none is below 100 K.
- Free chemistry (`logZ=None, CO_ratio=None, gases=[...], vmrs=[...]`) gives our five gases directly. H2 and He must be passed as gases too.
- Also possible, not in ABC: clouds, hazes, SO2 / H2S / Na / K, equilibrium chemistry, star spots, non-isothermal profiles.

**Speed**
- `compute_depths` does one spectrum per call, and there is no batched function. The core (`_forward_model._transit_depths_only`) is a pure JAX
  function of one packed input vector, so `jax.vmap` should work. This is a private function: pin the PLATON version.
- Changing the wavelength bins rebuilds arrays and recompiles, so our random layouts must be binned **by our own operator** from a fine spectrum.

**Side effects:** `import platon` changes JAX for the whole process (x64 off, matmul precision "highest", an XLA flag). Import it only in the
generator process and before JAX is used, never in the trainer.

## Plan (each step with Marco's OK)

### Part A: does it work? (CPU only, can start while the GPU is busy)
- [x] 1. **Download the opacities** (PLATON's own downloader, which checks the md5 sum). Check the free disk space before and after.
- [x] 2. **PLATON's own tests** on the CPU, from `~/Programs/platon`, without changing that checkout:
  `JAX_PLATFORMS=cpu $JPY -m pytest tests`. Record passed / failed / skipped; explain each failure. Then `transit_depth_example.py` without a display.
- [x] 3. **Simple physics checks** (our tests, `tests_jax/test_platon_sim.py`; skipped if the opacities are missing):
  no gas absorption, only Rayleigh → slope dR / d ln λ = −4 H; more H2O → deeper H2O bands; cloud deck → flat spectrum; H ∝ T / (μ g).
- [x] 4. **Against our ABC data (the most important check).** `data/abc/abc_level1.npz` has the true T, abundances, R_p, M_p, R⋆ of all 105,887
  planets, so each TauREx spectrum can be recomputed with PLATON on the same 52 bins. ≈ 500 planets, spread over T, at least 50 per gas where that gas matters.
  - Same conventions as ABC: isothermal, clear, He / H2 = 0.17, R_p defined at 10 bar (`ref_pressure=1e6`; PLATON's default is 1 bar), opaque
    below 10 bar.
  - Before using the file: the columns `planet_mass_kg` / `planet_radius_m` hold Jupiter units, not SI. `depth` is noise-free (checked 2026-12-16).
  - Compare per spectrum: constant offset, then the shape as in the reading rules, also per bin and vs T.
  - **Side-by-side plots for Marco:** PLATON over ABC with the ABC noise, and the difference below; typical, best and worst planets, cold to hot,
    and examples for each gas. Chosen by a fixed rule, not by hand.

### Part B: how fast is it? (GPU, only when it is free: the 015 broad run uses it now)
- [x] 5. **Batched forward model** `source_jax/platon_sim/forward.py`: `vmap` over the core, only our five opacities. Must agree with `compute_depths`
  (relative difference ≤ 1e-5 on 100 random planets). Written and tested on the CPU first.
- [x] 6. **Benchmark** `runs/<date>_platon_benchmark/` (script, Readme, results as CSV). First compile time, then time per spectrum after warm-up
  (`block_until_ready`, median of repeats) and peak GPU memory:
  - public `compute_depths` on CPU and GPU · batched with batch 1, 8, 32, 64, 128, … until memory is full
  - full R = 20,000 grid, our range only, the 52 Ariel bins · 5 gases vs the default 14 · isothermal vs a T–P profile · clear vs partly cloudy
  - Reference: the slice 011 generator on the same GPU.
  - Written down with it: driver, JAX version, what else used the GPU. Ask before starting, as for training runs.

### Part C: how do we make a data set?
- [x] 7. **How fine must the stored spectrum be?** Full resolution is 220 kB per spectrum (100k spectra = 22 GB, too much for this disk).
  Compare stored grids of R ≈ 1000, 3000, 10,000: bin to the Ariel bins and to random layouts, compare with binning at full resolution.
  Take the coarsest one with an error below 10 % of the noise for 99 % of the bins. (R = 3000 would be ≈ 33 kB, 100k spectra ≈ 3.3 GB.)
- [x] 8. **Generator script** `source_jax/platon_sim/generate.py` with a `config.toml`: prior, seed, number of spectra, stored grid. Writes shards,
  can resume, and stores **all** inputs per spectrum (θ, R_p, M_p, R⋆, T⋆), the PLATON commit and the number of rejected planets (unbound, T out of range).
  Noise is **not** stored: it is added during training, so slice 015's noise model can be used unchanged.
- [x] 9. **Pilot data set:** 10,000 spectra with the ABC prior and the real ABC planets (T ≤ 4000 K). Checks: no NaN, reproducible from the seed,
  distributions next to ABC and the slice 011 generator (as in step 2 of 011).
- [x] 10. **Recommendation:** from the measured speed, the cost of 100k / 1M spectra, and whether fresh spectra for every batch are possible
  (our 100k-step runs use 512 × 100k ≈ 51M spectra) or a stored pool is needed.

### Part D
- [x] 11. **Notebook** `notebooks/slice_017_platon.py`: short how-to (one planet → spectrum; what T, each gas and clouds do), PLATON vs ABC, benchmark,
  pilot data set, recommendation. It reads stored results, so it opens without a GPU. Little text.
- [x] 12. Recipe and gotchas to `docs/RUNBOOK.md`, numbers to `docs/RESULTS.md`, Outcome here.

## Reading rules (2026-12-16, before step 4; accepted by Marco as a starting point, next to his judgement by eye)
The first proposal (median |shape difference| ≤ 10 % of the feature size) was **useless**: the made-up generator of slice 011 scores 9.6 % against
ABC, a flat line 14 %, and leaving out a whole gas only 0.0–0.6 %. New rule, per planet, with ABC's own noise σ as the unit
(median feature ≈ 15 σ), after removing a constant offset; medians over the planets:

| measure | good | look for the reason | catches |
|---|---|---|---|
| rms difference / σ | ≤ 0.5 | > 1.5 | general (made-up generator: 4.3) |
| the same, only planets where gas k matters, for each of the 5 gases | ≤ 0.5 | > 1.5 | a missing or wrong gas (1.5–3.3) |
| slope of PLATON's features against ABC's | 0.95–1.05 | outside 0.9–1.1 | T (+10 % → 1.11), no He (1.16), radius |
| constant offset in scale heights | ≤ 0.5 | > 1 | R_p at 1 bar instead of 10 bar (2.4) |

- In between = *usable, differences described*. "Gas k matters" = removing it changes the spectrum by > 1 σ rms (19–43 % of the planets per gas).
- Tested with deliberate mistakes in the made-up generator (`runs/2026_12_16_platon_tests/checks/`), so the numbers are approximate.
- Different line lists make some difference normal. We only fix conventions; **we do not tune PLATON to match ABC.**

## Definition of done
- PLATON's tests run and every failure is explained; the ABC comparison has a verdict.
- Benchmark table: time per spectrum and memory, CPU / GPU, single / batched.
- A pilot data set that one command reproduces, and the recommendation of step 10.
- marimo notebook `notebooks/slice_017_platon.py` shows the results.

## Decisions (Marco, 2026-12-16)
1. Download the opacities and run PLATON's tests: yes (running).
2. Planets above 4000 K are **dropped** (609 of 105,887 spectra, 33 of 6301 planets); clipping would make their labels too low by 302 K (median), up to 1476 K.
   They carry 14 % of the variance of T (sd 665 → 619 K): compare T errors with older runs in K, on T ≤ 4000 K.
3. The pilot uses **exactly the ABC setup** (clear, five gases). Clouds, SO2, Na / K for WASP-39b: first extension, next slice.
4. The reading rules are a **starting point**, not the only verdict: Marco also judges by eye from PLATON and ABC spectra side by side.

## Log
- 2026-12-16: slice created. Read the PLATON 7 source, the index of the opacity zip (remote, not downloaded), the ABC file. Nothing run or downloaded.
- 2026-12-16: download failed at 31 % (dropped connection; PLATON cannot resume), restarted with `curl`. Evaluated the open questions on the ABC data;
  first reading rule replaced (see there).
- 2026-12-16, 16:21: opacities installed (md5 ok; 31 GB disk left). **PLATON's tests on the CPU: 66 passed, 0 failed, 4 skipped, 417 s.** The four are
  disabled by PLATON's authors: the download itself, one Mie case ("stalls on OS X VMs"), and the two comparisons of whole spectra with the older code
  ExoTransmit (no reason given). So PLATON's tests do not compare a transit spectrum with another code: our ABC check (step 4) has to.
- 2026-12-16, evening (GPU, Marco's OK): example script runs; six physics checks pass (`tests_jax/test_platon_sim.py`).
  **PLATON vs ABC** (`runs/2026_12_16_platon_abc/`, 494 of 500 planets, medians): rms difference **0.41 σ** (95 %: 1.62), slope **1.002**, offset +0.08 H;
  per gas H2O 0.41, CO2 0.43, **CH4 0.60**, CO 0.36, NH3 0.32. By the rules: everything good, CH4 just above (usable, difference described).
  61 % of the planets are ≤ 0.5 σ, 5.5 % > 1.5 σ. Control: without He 1.25 σ, slope 1.17; R_p at 1 bar: offset −2.7 H.
  - **Differences sit in two bins:** 0.95 µm (median −1.3 σ, down to −27 σ; grows with CH4) and 4.31 µm (−0.8 σ; grows with CO2). Without them 0.26 σ.
    Not our settings (bin edges, 400 layers, top pressure). PLATON's CH4 opacity is exactly 0 below ≈ 0.8 µm; that part is measured, a different line
    list as the reason for the rest is a guess.
  - 6 of 500 planets rejected by PLATON ("unbound", puffy planets); its limit uses the star temperature, the Sun's if none is given (4 rejected with the real star temperature) → decide in step 8.
- 2026-12-16, evening: Marco accepts the ABC comparison ("yes", incl. the CH4 gap near 0.95 µm). **Batched model** `source_jax/platon_sim/forward.py`
  agrees with `compute_depths` to 1e-5 on 100 random planets, same rejections (isothermal and T–P profile). `lax.map` (one after the other on the
  device) is the mode to use; `vmap` is slower and needs ≈ 0.55 GB per spectrum.
  **Benchmark** (`runs/2026_12_16_platon_benchmark/Readme.md`): 0.17 ms per spectrum in batches of 512 (PLATON's own function 1.9 ms, CPU 35 ms,
  slice 011 generator 0.006 ms), 1.1 GB. → 100k spectra ≈ 17 s, 1M ≈ 3 min, 51M (fresh for a 100k-step run) ≈ 2.4 h; without writing and re-binning.
- 2026-12-16, evening, **Part C** (`runs/2026_12_16_platon_pilot/Readme.md`):
  - **Stored grid R = 2,500** (28 kB per spectrum; averages of 8 points): 99 % of the bins < 0.04 σ (Ariel, training layouts), < 0.1 σ (R 150–300), 0.14 σ
    (R 300–1000). The rule alone would allow R = 500 for the Ariel and training layouts; finer chosen for the test layouts C. Skipping wavelengths
    instead of averaging costs 0.5 σ, so compute at full resolution. This also hints at a sampling error of PLATON's R = 20,000 grid itself (not measured).
  - **Generator** `source_jax/platon_sim/generate.py` (resumes, one seed per shard, all inputs stored, no noise) and `store.py` (binning). Unbound check
    now with the real star temperature.
  - **Pilot** 10,000 spectra in 12 s: 1.2 % of the draws rejected (puffy planets, so the set is slightly biased against them), feature size median 347 ppm (ABC 368, 011 generator 278), median
    shape within 0.2 % of the depth of ABC's (011: 1.7 %).
  - **Recommendation:** make a large noise-free set once, new noise and bins in every training step (as now). 300k spectra ≈ 8.3 GB, ≈ 1.5 min; 1M = 28 GB
    does not fit the disk now. A 100k-step run uses 51M spectra, so each of 300k is seen ≈ 170 times, each time with other noise and bins. If training
    overfits to the set (check on planets left out), replace parts of it during training: ten uses per spectrum need 5M new ones, ≈ 15–20 min
    per run. All fresh: ≈ 2.4 h per run, not needed as a first step. Generate in a separate process (PLATON changes JAX settings).
- 2026-12-18 (Marco's OK, 32 s GPU): **our generator on Gaurav's 98,725 parameter rows** (`runs/2026_12_18_platon_gaurav/Readme.md`). Same simulator:
  median |rel| per bin 8e-5, shape rms 1.2 ppm. Differences only for puffy planets (scale height ≳ 1000 km): our top pressure 1e-4 Pa vs his 0.1 Pa
  (also 643 extra "unbound" rejections), rest ≈ 9 % for the 30 worst, probably his (unknown) binning to the 52 bins.
- 2026-12-18, second step (Marco's OK, 240 s GPU): **his notebook unchanged** (only the input path; `h5py` installed) reproduces his 982 failures exactly;
  his 52-bin file = its R = 1000 output averaged over bins with edges at the **midpoints between the centres** (median 2.5e-7), not the ABC bins
  (differ in 9 bins: the photometric ones, 1.88-1.97 µm, the gap at 3.8 µm, the red end). The earlier outliers: top pressure + these edges.
- 2026-12-20: Gaurav's binning (`spectres_numba`, edges at the midpoints of the centres) on the unchanged notebook output reproduces his
  `platon7_binned_spec.npy` **bitwise** (float32, all rows). Installed into `exoplanets-jax`: `h5py` 3.16.0, `spectres` 3.0.0, `numba` 0.68.1.
- 2026-12-21: notebook `notebooks/slice_017_gaurav.py`: his file reproduced bit for bit; his bins (spectres: edges halfway between the centres) against the
  Ariel bins (ABC `instrument_width`). 9 of 52 widths differ; typical change 0.9–1.4 σ (typical ABC noise) at 0.70, 0.95, 1.16 µm. **Correction** of 2026-12-18:
  the typical difference between our generator and his file comes from these bins, not from the top pressure (which dominates only the extreme cases); gap in ABC is 3.76–3.90 µm.
- 2026-12-21: JWST bins of our WASP-39b spectrum (`runs/2026_12_21_wasp39b_bins/`): MIRI edges published, PRISM edges reconstructed from the pixel grouping and
  checked with the published light curves; shown next to the Ariel and spectres bins in `notebooks/slice_017_gaurav.py`, with the sources of all binnings.
- 2026-12-21: **generator settings into the config** (Marco's OK): pressures, layers, He / H2, gases and ranges are fields of `Config` and saved in `meta.json`, with
  PLATON's physics switches. Defaults unchanged: 250 spectra of the pilot made again, inputs identical, depths to 1.3e-6 (CPU vs GPU). Old sets can be continued.
- 2026-12-21: **HCN, SO2, C2H2, CS2** possible through the config (`runs/2026_12_21_platon_9gas/`, wish of the supervisor); no data set generated. With nine gases CO is
  covered by the others (> 1 sigma in 0 % of 200 planets; 9 % with five gases). CS2 is probably too weak in hot planets (hot lines missing). Tests: whole `tests_jax` passed (CPU).

## Outcome
Written 2026-12-21.
- **PLATON 7 can replace the made-up generator.** Its own tests pass (4 are disabled by its authors). It agrees with ABC: 0.41 σ rms, slope 1.002 (medians).
  CH4 is at 0.60 σ, just above our limit of 0.5; the differences sit at 0.95 µm (CH4) and 4.3 µm (CO2). Accepted by Marco.
- **Fast enough:** 0.17 ms per spectrum with our batched version on the GPU.
- **Data sets with one command** (`source_jax/platon_sim/generate.py`); pilot of 10,000 spectra that looks like ABC. All physics settings and the gases are in
  `config.toml` and saved in `meta.json`.
- **Gaurav's data** reproduced bit for bit. His 52 bins are not the Ariel bins (9 widths differ): do not mix his binned file with ABC spectra.
- **WASP-39b** bins with real edges (MIRI published, PRISM reconstructed). The networks were not rerun with them.
- **Nine gases** (+ HCN, SO2, C2H2, CS2) work through the config; no data set yet. CO is then hidden by the other gases.
- **Limits:** T ≤ 4000 K; about 1 % of the planets rejected (very puffy ones); clear and isothermal only.
- **Recommendation:** ≈ 300k noise-free spectra, new noise and bins in every training step.
- **Left open:** ranges of the new gases and the nine-gas pilot (slice 018); prior, top pressure and bin edges shared with Gaurav; training on PLATON
  spectra; clouds, Na / K for WASP-39b.
- Numbers: `docs/RESULTS.md` from 2026-12-16 on. Notebooks: `slice_017_platon.py`, `slice_017_gaurav.py` (the nine-gas check is only in its run Readme).
