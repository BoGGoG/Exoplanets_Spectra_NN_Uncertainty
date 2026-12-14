#!/usr/bin/env bash
# Slice 014 step 2b: smaller batches, one seed and one group, the group's three runs in parallel (GPU memory: ≈ 7 GB each).
#   bash launch.sh <seed> steps      same 100k steps:            b256, b128, b64
#   bash launch.sh <seed> spectra    same 12.8M spectra seen:    b512 25k, b256 50k, b64 200k   (b128 100k of "steps" is the 4th member)
# From the repo root of a detached worktree, from a /tmp copy (RUNBOOK). lr = 2e-3 * sqrt(B / 512) (Adam); warmup 500, cosine to 1e-5
# over each run's own steps. Interrupted runs resume (--resume); finished ones (meta.json) are skipped.
set -u
S=${1:?seed}; G=${2:?group: steps or spectra}
R=runs/2026_12_14_batch_size
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
#              name        micro-batch  accum  lr         steps
case $G in
  steps)   SPECS=("b256        128          2      1.414e-3   100000"
                  "b128        128          1      1.0e-3     100000"
                  "b64         64           1      7.07e-4    100000") ;;
  spectra) SPECS=("b512_25k    128          4      2.0e-3     25000"
                  "b256_50k    128          2      1.414e-3   50000"
                  "b64_200k    64           1      7.07e-4    200000") ;;
  *) echo "group must be steps or spectra"; exit 1 ;;
esac
for spec in "${SPECS[@]}"; do
  read -r name mb acc lr steps <<< "$spec"
  out=$R/out_${name}_s$S
  [ -f $out/meta.json ] && { echo "$out done, skipped"; continue; }
  mkdir -p $out
  PYTHONUNBUFFERED=1 PYTHONPATH=. nohup $JPY -m source_jax.atmo.train --config $R/config.toml --out $out --resume --set train.seed=$S \
    --set train.batch_size=$mb --set train.grad_accum=$acc --set train.lr=$lr --set train.steps=$steps >> $out.log 2>&1 &
  echo "$name seed $S: pid $!"
done
