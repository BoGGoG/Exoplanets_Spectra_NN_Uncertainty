#!/usr/bin/env bash
# Slice 014, step 4: integrated gradients of the final Set Transformer (out_dec200_st_s0, ensemble of 5) on the first 1000 spectra of the
# 012 test sets ariel and A (CPU, both sets in parallel). Outputs: out/ig_<set>_frozen.npz, out/<set>.log.
set -euo pipefail
cd "$(dirname "$0")/../.."
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
MODEL=../Exoplanets_Marco/runs/2026_12_12_model_improvements/out_dec200_st_s0
OUT=runs/2026_12_14_integrated_gradients/out
mkdir -p $OUT
for SET in ariel A; do
  JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1 PYTHONPATH=. $JPY -m source_jax.atmo.attribution --out $MODEL --set $SET --n 1000 --dest $OUT \
    > $OUT/$SET.log 2>&1 &
done
wait
