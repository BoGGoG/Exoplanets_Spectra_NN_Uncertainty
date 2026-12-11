#!/usr/bin/env bash
# Run variants of RUN/config.toml in parallel on the GPU from a code snapshot (RUN/out_code_TAG: source_jax + HEAD + uncommitted diff, so the
# worktree stays free for edits), then evaluate each (source_jax.atmo.evaluate, CPU). Progress and the final "done" line: RUN/batch_TAG.log.
# Usage (copy first: bash reads a script while it runs):
# CONFIG=name.toml selects another config in RUN (default config.toml).
#   cp run_batch.sh /tmp/x.sh && nohup bash /tmp/x.sh REPO RUN TAG "name|--set a=1 --set b=2" ... > /dev/null 2>&1 &
#
# Stop:   bash RUN/stop_batch.sh RUN TAG  (every run checkpoints its current step and exits; no evaluation).
# Resume: the same command again. It reuses the snapshot out_code_TAG (the code of the first start), continues every run from
#         out_<name>/ckpt (--resume), skips finished runs (out_<name>/meta.json) and evaluates runs without eval/summary.json.
# Watchdog per run (RUNBOOK: a GPU reset leaves the CUDA process spinning forever): out_<name>.log unchanged for STALL_MIN minutes → kill,
#   resume from the checkpoint (at most MAX_STALLS times); a crash (exit code not 0 / 3) → resume after 60 s (at most MAX_CRASHES times).
set -u
repo=$1; run=$repo/$2; tag=$3; shift 3
JPY=${JPY:-$HOME/miniconda3/envs/exoplanets-jax/bin/python}
STALL_MIN=${STALL_MIN:-20}    # the log gets a line every eval_every steps (1M runs: 10k steps ≈ 5 min); start-up ≈ 1 min
MAX_STALLS=${MAX_STALLS:-3}
MAX_CRASHES=${MAX_CRASHES:-3}
code=$run/out_code_$tag
blog=$run/batch_$tag.log
say() { echo "$(date '+%F %T') $*" >> $blog; }
if [ -d "$code/source_jax" ]; then
  say "resume: reusing the code snapshot $code (HEAD $(cat $code/HEAD))"
else
  mkdir -p "$code" && cp -r "$repo/source_jax" "$code/" && git -C "$repo" rev-parse HEAD > "$code/HEAD" && git -C "$repo" diff HEAD -- source_jax > "$code/uncommitted.diff"
fi
stopf=$code/STOP
rm -f "$stopf"
echo $$ > "$code/RUNNING"  # removed at the end; stop_batch.sh waits for that
cd "$repo"

supervise() {  # supervise NAME "SETS": train with --resume until finished, stopped, or given up
  local name=$1 sets=$2 out=$run/out_$1 log=$run/out_$1.log stalls=0 crashes=0 pid rc stalled
  while :; do
    [ -f $out/meta.json ] && { say "$name finished"; return 0; }
    [ -f "$stopf" ] && return 3
    PYTHONUNBUFFERED=1 PYTHONPATH="$code" $JPY -m source_jax.atmo.train --config $run/${CONFIG:-config.toml} $sets --resume --out $out >> $log 2>&1 &
    pid=$!; stalled=0
    say "start $name ($sets) pid $pid"
    while kill -0 $pid 2>/dev/null; do
      sleep 20
      if [ -f "$stopf" ]; then
        kill -TERM $pid 2>/dev/null; wait $pid; say "$name stopped on request (exit $?)"; return 3
      fi
      if [ $(( $(date +%s) - $(stat -c %Y $log) )) -gt $(( STALL_MIN * 60 )) ]; then
        stalled=1; say "stall $name: log unchanged for $STALL_MIN min, killing pid $pid"
        kill -TERM $pid 2>/dev/null; sleep 60; kill -9 $pid 2>/dev/null
        break
      fi
    done
    wait $pid; rc=$?
    say "$name pid $pid exit $rc"
    if [ $stalled = 1 ]; then
      stalls=$((stalls + 1)); [ $stalls -ge $MAX_STALLS ] && { say "give up $name after $stalls stalls"; return 1; }
    elif [ $rc = 0 ]; then
      continue  # meta.json written: "finished" above
    elif [ $rc = 3 ]; then
      say "$name stopped (--stop-at reached, or a signal from outside; resume: start this batch again without --stop-at)"; return 3
    else
      crashes=$((crashes + 1)); [ $crashes -ge $MAX_CRASHES ] && { say "give up $name after $crashes crashes (see $log)"; return 1; }
    fi
    sleep 60
  done
}

sup=()
for spec in "$@"; do
  supervise "${spec%%|*}" "${spec#*|}" &
  sup+=($!)
done
wait "${sup[@]}"
if [ -f "$stopf" ]; then
  rm -f "$stopf" "$code/RUNNING"; say "stopped; resume with the same run_batch.sh command"; exit 0
fi
for spec in "$@"; do
  name=${spec%%|*}
  [ -f $run/out_$name/meta.json ] && [ ! -f $run/out_$name/eval/summary.json ] && \
    JAX_PLATFORMS=cpu PYTHONPATH="$code" $JPY -m source_jax.atmo.evaluate --out $run/out_$name >> $run/out_$name.log 2>&1 &
done
wait
rm -f "$code/RUNNING"
say "done"
