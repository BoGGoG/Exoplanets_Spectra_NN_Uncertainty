# Schmidt et al. 2025: A comprehensive reanalysis of K2-18 b's JWST NIRISS+NIRSpec transmission spectrum

Schmidt, MacDonald, Tsai, Radica, Wang, Ahrer, Bell, Fisher, Thorngren, Wogan, May, Ferrari, Bennett, Rustamkulov, López-Morales, Sing.
AJ 170, 298 (2025), doi:10.3847/1538-3881/ae019a; arXiv:2501.18477.
PDF: `../papers/retrieval/Schmidt2025_K218bReanalysis_NIRISS_NIRSpec_2501.18477.pdf`. Summary written 2026-12-03 (abstract, Sec. 2–4.2 skimmed for binning/resolution).

## In one sentence
Re-reduces the K2-18 b NIRISS SOSS + NIRSpec G395H data with several pipelines (exoTEDRF, FIREFLy, Eureka!, ...) at several resolutions,
**60 data treatments and > 250 retrievals** (POSEIDON and BeAR): CH4 is robust (≈ 4σ), CO2 and DMS are not.

## Binning / resolution content
- Data binned at R ≈ 25 and 100 (NIRISS) and R ≈ 100, 200, 300 and pixel level (NIRSpec); 2-pixel binning as in Madhusudhan 2023.
- CH4 significance rises from ≈ 3.3σ (NIRISS R ≈ 25) to ≈ 4.5σ (R ≈ 100): at low R, CH4 bands blend with H2O.
- Marginal DMS evidence appears only for R ≈ 100–200 exoTEDRF NIRSpec data and **disappears at higher resolution**; for one data combination DMS
  has a peak with exoTEDRF but only an upper limit with FIREFLy. "Any marginal evidence for CO2 or DMS depends on either the choice of a specific data
  reduction code or insufficient data resolution."
- R ≈ 100 FIREFLy vs exoTEDRF differ more than at pixel level (systematics / limb darkening matter more after binning).

## Relevance for us
- Real example where bin width changes a detection, and where reduction choices and binning are entangled: rebinning one spectrum numerically
  (our network's task) and re-reducing the light curves at another resolution are different experiments (plan Sec. 3).
- Opacities computed at R = 10^5–10^6, sampled at R = 6×10^4–10^5: a reference for the fine-grid resolution check (plan Sec. 4, check 2).
