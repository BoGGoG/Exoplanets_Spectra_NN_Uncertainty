#!/usr/bin/env bash
# Slice 006, stage 6 (exploratory, reported only; uses the time freed because stage 5 was skipped). Starts when the 12 h queue (PID $1) has ended:
#   nohup bash runs/2026_11_26_hold_out/queue_extra.sh <pid of queue12h.sh> >> runs/2026_11_26_hold_out/out/queue.log 2>&1 &
# Same schedule as stages 1-4 (cosine, from stage 0). Restartable like queue12h.sh.
set -u
PY=~/miniconda3/envs/exoplanets-jax/bin/python
HO=runs/2026_11_26_hold_out
while kill -0 "$1" 2>/dev/null; do sleep 60; done
SCHED=$($PY -c "import json; print(json.load(open('runs/2026_11_26_lr_decay/out/checks/schedule.json'))['overrides'])")
HOT='data.holdout={"label":"planet_temp","low":2000,"high":1e9}'
CO2='data.holdout={"label":"log(X_CO2)","low":-4.5,"high":1e9}'

run_job() {  # as in queue12h.sh
  local cfg=$1 out=$2; shift 2
  if grep -q "^saved to" "$out/train.log" 2>/dev/null; then echo "skip $out"; return; fi
  mkdir -p "$out"
  for attempt in $(seq 1 20); do
    echo "start $out attempt $attempt $(date)"
    $PY -m source_jax.run --config "$cfg" --out "$out" --set "$@" > "$out/train.log" 2>&1
    rc=$?
    echo "done $out exit $rc $(date)"
    if [ $rc -ne 0 ] && grep -q "Unable to initialize backend 'cuda'\|no supported devices found" "$out/train.log"; then sleep 60; continue; fi
    break
  done
}

echo "=== stage 6 start $(date)"
run_job $HO/config.toml $HO/out/hot_loglik1e5_seed0 "$HOT" $SCHED train.seed=0 train.beta=1e5 train.repulsion_space=loglik
run_job $HO/config.toml $HO/out/co2_b0_seed0 "$CO2" $SCHED train.seed=0
run_job $HO/config.toml $HO/out/co2_loglik3e4_seed0 "$CO2" $SCHED train.seed=0 train.beta=3e4 train.repulsion_space=loglik
echo "=== stage 6 end $(date)"
