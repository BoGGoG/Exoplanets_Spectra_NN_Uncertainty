# Smaller batches (slice 014, step 2b)
Base: the 100k Set Transformer of slice 012 (`runs/2026_12_12_model_improvements/out_st_s{0,1}`, batch 512 = 128 × 4, lr 2e-3, 100k steps).
lr = 2e-3 · √(B / 512): 512 2e-3, 256 1.41e-3, 128 1.0e-3, 64 7.1e-4; warmup 500, cosine to 1e-5 over each run's steps.
- **steps** (same 100k steps): b256, b128, b64; compare with `out_st_s*` (b512, 100k).
- **spectra** (same 12.8M spectra seen): b512 25k, b256 50k, b128 100k (= the "steps" run), b64 200k.
`bash launch.sh <seed> steps|spectra` starts one group of one seed (3 runs in parallel). Outputs `out_<name>_s<seed>/` (gitignored).
Plan, time estimate and reading rule: `docs/slices/014-lr-training.md`, step 2b.
