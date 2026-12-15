#!/usr/bin/env bash
# Slice 014 step 2b: test-set evaluation (CPU, source_jax.atmo.evaluate) of the finished batch-size runs (the trainer's selection:
# best validation NLL, raw or EMA). Usage: bash evaluate.sh <out_dir>...  (default: every out_*_s* with meta.json and no eval yet).
# Run from the repo root. Runs evaluate in parallel (≈ 45 min for 3–4 on the CPU).
set -u
R=runs/2026_12_14_batch_size
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
dirs=("$@"); [ ${#dirs[@]} -eq 0 ] && dirs=($R/out_*_s[0-9])
for d in "${dirs[@]}"; do
  [ -f $d/meta.json ] || { echo "$d not finished, skipped"; continue; }
  [ -f $d/eval/summary.json ] && { echo "$d evaluated, skipped"; continue; }
  JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1 PYTHONPATH=. $JPY -m source_jax.atmo.evaluate --out $d > $d.eval.log 2>&1 &
  echo "$d: eval pid $!"
done
wait
echo done
