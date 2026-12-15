#!/usr/bin/env bash
# Slice 014 step 2: both seeds in parallel (as step 1). Run from the repo root of a (detached) worktree, from a /tmp copy (RUNBOOK).
# Interrupted runs continue from their checkpoint (--resume); finished ones (meta.json) are skipped. Start only with Marco's OK.
set -u
R=runs/2026_12_14_constant_lr
P=/home/bigbogo/Documents/Projects/Exoplanets/Exoplanets_Marco/runs/2026_12_12_model_improvements
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
for s in 0 1; do
  [ -f $R/out_s$s/meta.json ] && { echo "out_s$s done, skipped"; continue; }
  mkdir -p $R/out_s$s
  PYTHONUNBUFFERED=1 PYTHONPATH=. nohup $JPY -m source_jax.atmo.train --config $R/config.toml --out $R/out_s$s --resume \
    --set train.seed=$s --set "train.init_from=\"$P/out_dec200_st_s$s/ensemble_last.eqx\"" >> $R/out_s$s.log 2>&1 &
  echo "seed $s: pid $!"
done
