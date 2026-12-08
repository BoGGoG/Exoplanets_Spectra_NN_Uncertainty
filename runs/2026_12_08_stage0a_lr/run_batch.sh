#!/usr/bin/env bash
# Run several variants of config.toml in parallel on the GPU, then evaluate each (eval0a test sets A-E, CPU) and write BATCH_DONE.
# Usage (copy first: bash reads a script while it runs): cp run_batch.sh /tmp/lrbatch.sh && nohup bash /tmp/lrbatch.sh REPO TAG "name|--set a=1 --set b=2" ... &
set -u
repo=$1; tag=$2; shift 2
run=$repo/runs/2026_12_08_stage0a_lr
JPY=${JPY:-$HOME/miniconda3/envs/exoplanets-jax/bin/python}
cd "$repo"
pids=()
for spec in "$@"; do
  name=${spec%%|*}; sets=${spec#*|}
  PYTHONUNBUFFERED=1 $JPY -m source_jax.binning.train0a --config $run/config.toml $sets --out $run/out_$name > $run/out_$name.log 2>&1 &
  pids+=($!); echo "$(date +%T) start $name ($sets) pid $!" >> $run/batch_$tag.log
done
for p in "${pids[@]}"; do wait $p; echo "$(date +%T) pid $p exit $?" >> $run/batch_$tag.log; done
for spec in "$@"; do
  name=${spec%%|*}
  [ -f $run/out_$name/meta.json ] && JAX_PLATFORMS=cpu $JPY -m source_jax.binning.eval0a --out $run/out_$name --no-new >> $run/out_$name.log 2>&1 &
done
wait
echo "$(date +%T) done" >> $run/batch_$tag.log; touch $run/BATCH_DONE_$tag
