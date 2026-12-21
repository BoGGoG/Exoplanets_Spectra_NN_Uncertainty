# PLATON 7: opacity download and PLATON's own tests (slice 017, steps 1 and 2)
- `run.sh`: resumable download (`curl -C -`), `install_data.py` (md5 check, unpack), then PLATON's test suite on the CPU. Output in `out/` (ignored).
- Result 2026-12-16: **66 passed, 0 failed, 4 skipped** (disabled by PLATON's authors), 417 s on the CPU. PLATON 7.0 `d1cff72`, env `exoplanets-jax`.
- `checks/`: scripts behind the reading rules (run from the repo root with `python - < script`, `JAX_PLATFORMS=cpu`).
