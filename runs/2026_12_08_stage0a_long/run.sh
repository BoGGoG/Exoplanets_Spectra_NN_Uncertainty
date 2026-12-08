#!/usr/bin/env bash
# Run (and resume) the training with a stall watchdog. Copy to /tmp before running (bash reads a script while it runs):
#   cp runs/2026_12_08_stage0a_long/run.sh /tmp/run009.sh && nohup bash /tmp/run009.sh "$PWD" > /dev/null 2>&1 &
# The code is a snapshot in out/code (copied on the first start), so the worktree stays free for edits while it runs.
# Output is unbuffered (else train.log changes only at exit and the watchdog kills a healthy run). Stall: train.log unchanged for STALL_MIN min (an eval line every ~2.5 min) -> kill and resume from out/ckpt; a crash -> resume;
# at most MAX_RESTARTS restarts. GPU / CPU log: out/sysmon.csv. Done marker: out/DONE; give-up marker: out/FAILED.
set -u
repo=$1; run=$repo/runs/2026_12_08_stage0a_long; out=$run/out
JPY=${JPY:-$HOME/miniconda3/envs/exoplanets-jax/bin/python}
STALL_MIN=${STALL_MIN:-15}; MAX_RESTARTS=${MAX_RESTARTS:-3}
mkdir -p "$out"
[ -d "$out/code/source_jax" ] || { mkdir -p "$out/code" && cp -r "$repo/source_jax" "$out/code/" && git -C "$repo" rev-parse HEAD > "$out/code/HEAD" \
  && git -C "$repo" diff HEAD -- source_jax > "$out/code/uncommitted.diff"; }
cp "$repo/runs/2026_12_02_repulsion_unlabeled/checks/sysmon.sh" /tmp/sysmon009.sh
restarts=0
while :; do
  echo "start $(date)" >> "$out/runner.log"
  PYTHONUNBUFFERED=1 PYTHONPATH="$out/code" "$JPY" -m source_jax.binning.train0a --config "$run/config.toml" --out "$out" --resume >> "$out/train.log" 2>&1 &
  pid=$!
  bash /tmp/sysmon009.sh "$out/sysmon.csv" $pid 8 &
  stalled=0
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    if [ $(( $(date +%s) - $(stat -c %Y "$out/train.log") )) -gt $(( STALL_MIN * 60 )) ]; then
      stalled=1; echo "stall: train.log unchanged for $STALL_MIN min, killing $pid $(date)" >> "$out/runner.log"; kill -9 $pid; sleep 5
    fi
  done
  wait $pid; rc=$?
  if [ $stalled -eq 0 ] && [ $rc -eq 0 ] && [ -f "$out/meta.json" ]; then echo "done $(date)" >> "$out/runner.log"; touch "$out/DONE"; break; fi
  restarts=$((restarts + 1)); echo "exit $rc (stalled $stalled), restart $restarts $(date)" >> "$out/runner.log"
  if [ $restarts -gt $MAX_RESTARTS ]; then echo "give up $(date)" >> "$out/runner.log"; touch "$out/FAILED"; break; fi
  sleep 10
done
