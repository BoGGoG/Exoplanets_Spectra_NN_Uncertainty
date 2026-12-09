#!/usr/bin/env bash
# Stop a batch of run_batch.sh so that it can be resumed:  bash stop_batch.sh RUN_DIR TAG
# Sets the stop flag RUN_DIR/out_code_TAG/STOP. Within 20 s every run's supervisor sends SIGTERM to its training process, which finishes the
# current step, writes a checkpoint and exits (out_<name>.log: "stopped after step ..."); no evaluation. Waits until the batch has ended.
# Resume: start run_batch.sh again with the same arguments.
set -u
run=$1; tag=$2
code=$run/out_code_$tag
[ -f "$code/RUNNING" ] || { echo "batch $tag is not running ($code/RUNNING missing)"; exit 1; }
touch "$code/STOP"
echo "stop flag set; waiting for the checkpoints (≤ a few min; longer if a run is still starting up) ..."
for i in $(seq 1 120); do
  [ -f "$code/RUNNING" ] || { tail -n 8 "$run/batch_$tag.log"; echo "stopped"; exit 0; }
  sleep 10
done
echo "batch $tag still running after 20 min: check $run/batch_$tag.log"; exit 2
