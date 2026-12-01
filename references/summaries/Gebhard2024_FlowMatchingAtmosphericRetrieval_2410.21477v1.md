# Gebhard et al. 2024: Flow matching for atmospheric retrieval (reliability + adaptive noise levels)

Gebhard, Wildberger, Dax, Kofler, Angerhausen, Quanz, Schölkopf (MPI-IS Tübingen, ETH). arXiv:2410.21477 **v1** (Oct 2024; accepted in A&A,
cited elsewhere as Gebhard et al. 2025). PDF: `../papers/sbi/Gebhard2024_FlowMatchingAtmosphericRetrieval_2410.21477v1.pdf`.
Code: github.com/timothygebhard/fm4ar. Summary written 2026-12-01 from the full text (appendices skimmed).

## In one sentence
Amortized retrieval with **flow matching posterior estimation (FMPE)** and, as baseline, NPE with discrete flows; both **conditioned on the noise level σ**
so one network serves any error-bar size; **importance sampling (IS)** with the true likelihood corrects the network's posterior, flags failures and gives the evidence.

## Setup
- Emission spectra of a gas giant (setup of Vasist et al. 2023 / HR 8799 e), petitRADTRANS, 16 parameters, uniform prior, R = 400, 0.95–2.45 µm, **379 bins**.
- **2^25 ≈ 33.5 M training spectra** (+1 M validation), ≈ 12 500 CPU h to simulate. ≈ 310 M parameter networks; FMPE 55 h, NPE 163 h on one H100.
- Noise added on the fly: σ ~ U(0.05, 0.5) (units 1e-16 W m⁻² µm⁻¹), n ~ N(0, σ² I); the network gets (x + n, σ).

## Method in brief
- NPE: minimize −E log q(θ | x) with a discrete normalizing flow.
- FMPE: a continuous normalizing flow; a network v(t, θ_t, x, σ) is trained by regression onto the vector field of a Gaussian path from N(0, I) to
  N(θ_true, σ_min²) (conditional flow matching, Lipman 2022 / Dax 2023). Free architecture, faster training; sampling and density need an ODE solve
  (16 s for 65 k samples, 258 s with log-densities, vs ~1 s for NPE).
- Both are mass-covering (tend to be conservative), which is what IS needs.
- IS: weights w = p(x|θ) p(θ) / q(θ|x); sampling efficiency ε = N_eff / N as quality measure (ε ≳ 1 % counts as good); log Z from the mean weight.

## Results
- Benchmark spectrum: FMPE-IS, NPE-IS and nautilus agree; MultiNest is over-confident (also log Z off by ~5). Even nautilus seems slightly over-confident
  (misses mass at log Kzz > 11 that IS keeps). ε: FMPE 19 %, NPE 12 % (noise-free spectrum).
- Changing the assumed σ: some posteriors widen, but for some parameters (T3) the **mode shifts** away from the truth; nested sampling shows the same,
  so it is the true posterior, not an artefact.
- **Mis-specified noise is detected:** data noise 0.1 / assumed 0.5 → ε = 22.6 %; data noise 0.5 / assumed 0.1 → ε = 1.5e-5.
- Calibration on 500 test spectra (P–P plots of the quantile of the truth): well calibrated for all parameters, FMPE ≈ NPE.
- FMPE has higher ε than NPE on average; IS-corrected and raw posteriors differ less for FMPE (JSD).
- log Z of FMPE-IS and NPE-IS agree within 1σ in > 50 %, within 3σ in 98 % of cases.
- App. E: ε grows steadily with training set size from 1 M to 32 M spectra.

## Limitations / future work they name
Only white noise with one σ (no per-bin σ, no correlations; suggest conditioning on GP kernel parameters); IS needs a tractable likelihood and
extra simulator calls; simulated data only.

## Relevance for us
- **Noise slice:** the recipe for training with noise of variable size (sample σ, add noise, give σ as input) is what we need for per-bin error bars like
  WASP-39b's. Their observation that the posterior mode can move with σ is a warning for interpreting our σ_syst.
- IS efficiency is a per-spectrum trust measure; we have no likelihood (no simulator), so not directly usable, but the idea (a per-spectrum check
  of the predicted uncertainty) matches our hold-out problem.
- Scale contrast: 33 M spectra vs our ~10^5; their results improve steadily with N.
