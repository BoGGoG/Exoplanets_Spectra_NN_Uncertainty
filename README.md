# Exoplanets: Spectra -> Atmospheric Parameters with NN Uncertainty

Neural-network retrieval of exoplanet atmospheric parameters (temperature and log abundances of
H2O, CO2, CH4, CO, NH3) from transmission spectra. Aleatoric uncertainty comes from a Gaussian NLL,
epistemic uncertainty from deep ensembles. Applied to simulated data and to WASP-39b.
Also explores hybrid quantum models.

- Project state: [`docs/STATE.md`](docs/STATE.md)
- Results: [`docs/RESULTS.md`](docs/RESULTS.md) · Ideas: [`docs/IDEAS.md`](docs/IDEAS.md)
- Work items: [`docs/slices/`](docs/slices/README.md)
- Code layout, commands and conventions: [`CLAUDE.md`](CLAUDE.md)

Quick start (conda env `pennylane`):
```bash
python -m pytest
python -m source.training.train_ensemble --config runs/<run>/config.ini
```
