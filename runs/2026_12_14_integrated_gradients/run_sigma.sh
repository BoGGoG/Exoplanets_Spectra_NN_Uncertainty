#!/usr/bin/env bash
# Slice 014: IG w.r.t. the error bars (ln sigma; depths fixed) of the final Set Transformer, first 1000 spectra of ariel and A.
# Baseline "scaled" (all sigma / 2; sigma / 4 was out of the training range, see attribution.py) on ariel and A, "flat" (mean ln sigma) on ariel. GPU (shared: no preallocation), one after another.
# Outputs: out/ig_<set>_sigma_<baseline>.npz, out/<set>_sigma_<baseline>.log.
set -euo pipefail
cd "$(dirname "$0")/../.."
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
MODEL=../Exoplanets_Marco/runs/2026_12_12_model_improvements/out_dec200_st_s0
OUT=runs/2026_12_14_integrated_gradients/out
mkdir -p $OUT
for job in "ariel scaled" "A scaled" "ariel flat"; do
  set -- $job
  XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 PYTHONPATH=. $JPY -m source_jax.atmo.attribution --out $MODEL --set $1 --n 1000 \
    --wrt log_sigma --sigma-baseline $2 --sigma-scale 2 --n-steps 256 --dest $OUT > $OUT/$1_sigma_$2.log 2>&1
done
