# Set Transformer on planet-independent noise (slice 015, steps 2-3)

- `check_independence.py` (CPU, no training): how much the noise level tells about T, default vs `noise = "independent"` (RESULTS 2026-12-15).
- `config.toml`: the 100k recipe of slice 012 (`out_st_s*`: Set Transformer, 5 members, batch 512 = 128 × 4, lr 2e-3, warmup 500, cosine to 1e-5,
  EMA, keep_best) with `[train] noise = "independent"` (generator: level 0.3–300 ppm log-uniform at 1.5 µm / 0.1 µm, random ABC noise shape).
- `launch.sh 0 1`: seeds 0 and 1 in parallel, outputs `out/st_s<seed>/` (ignored). From a detached worktree (RUNBOOK).
- Reference (old noise, same recipe): `runs/2026_12_12_model_improvements/out_st_s{0,1}`.
