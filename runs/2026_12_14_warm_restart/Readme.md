# Warm restarts of the 100k Set Transformer (slice 014, step 1)
Parent: `runs/2026_12_12_model_improvements/out_st_s{0,1}` (100k steps, cosine 2e-3 → 1e-5). Start from its final weights, fresh Adam,
cosine 1e-3 → 1e-5 over 50k, then 5e-4 → 1e-5 over 50k (`config.toml`). Snapshots `snap_{raw,ema}_{50000,100000}.eqx`.
Outputs `out_s{0,1}/` (gitignored). Launch: `launch.sh`. Results: `docs/slices/014-lr-training.md`, `docs/RESULTS.md`.
