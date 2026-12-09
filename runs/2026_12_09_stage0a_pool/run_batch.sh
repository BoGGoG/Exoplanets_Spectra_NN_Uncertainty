#!/usr/bin/env bash
# Run variants of RUN/config.toml in parallel on the GPU from a code snapshot (RUN/out_code_TAG: source_jax + HEAD + uncommitted diff, so the
# worktree stays free for edits), then evaluate each (eval0a test sets A-E, CPU). Progress and the final "done" line: RUN/batch_TAG.log.
# Usage (copy first: bash reads a script while it runs):
# CONFIG=name.toml selects another config in RUN (default config.toml).
#   cp run_batch.sh /tmp/x.sh && nohup bash /tmp/x.sh REPO RUN TAG "name|--set a=1 --set b=2" ... > /dev/null 2>&1 &
set -u
repo=$1; run=$repo/$2; tag=$3; shift 3
JPY=${JPY:-$HOME/miniconda3/envs/exoplanets-jax/bin/python}
code=$run/out_code_$tag
mkdir -p "$code" && cp -r "$repo/source_jax" "$code/" && git -C "$repo" rev-parse HEAD > "$code/HEAD" && git -C "$repo" diff HEAD -- source_jax > "$code/uncommitted.diff"
cd "$repo"
pids=()
for spec in "$@"; do
  name=${spec%%|*}; sets=${spec#*|}
  PYTHONUNBUFFERED=1 PYTHONPATH="$code" $JPY -m source_jax.binning.train0a --config $run/${CONFIG:-config.toml} $sets --out $run/out_$name > $run/out_$name.log 2>&1 &
  pids+=($!); echo "$(date +%T) start $name ($sets) pid $!" >> $run/batch_$tag.log
done
for p in "${pids[@]}"; do wait $p; echo "$(date +%T) pid $p exit $?" >> $run/batch_$tag.log; done
for spec in "$@"; do
  name=${spec%%|*}
  [ -f $run/out_$name/meta.json ] && JAX_PLATFORMS=cpu PYTHONPATH="$code" $JPY -m source_jax.binning.eval0a --out $run/out_$name --no-new >> $run/out_$name.log 2>&1 &
done
wait
echo "$(date +%T) done" >> $run/batch_$tag.log
