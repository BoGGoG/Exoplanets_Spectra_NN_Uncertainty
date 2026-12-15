#!/usr/bin/env bash
# Slice 015 step 3: the 100k recipe on noise = "independent", seeds given as arguments, in parallel (≈ 7 GB GPU memory each).
#   bash launch.sh 0 1
# From the repo root of a detached worktree, from a /tmp copy (RUNBOOK). Interrupted runs resume (--resume); finished ones (meta.json) are skipped.
set -u
R=runs/2026_12_15_noise_independent
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
for S in "$@"; do
  out=$R/out/st_s$S
  [ -f $out/meta.json ] && { echo "$out done, skipped"; continue; }
  mkdir -p $out
  PYTHONUNBUFFERED=1 PYTHONPATH=. nohup $JPY -m source_jax.atmo.train --config $R/config.toml --out $out --resume --set train.seed=$S \
    >> $out.log 2>&1 &
  echo "seed $S: pid $!"
done
