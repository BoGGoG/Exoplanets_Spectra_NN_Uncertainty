#!/usr/bin/env bash
# Step 6 of slice 018 (Marco's OK 2026-12-22): training 300,000 (seed 0), validation 10,000 (seed 1), test 10,000 (seed 2).
# Run from the repo root. Starts a few seconds apart (WSL CUDA start-up problem, RUNBOOK), waits for all, exits 1 if any failed.
set -u
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
D=runs/2026_12_21_nine_gas_database
export XLA_PYTHON_CLIENT_PREALLOCATE=false
pids=()
for spec in "train 300000 0" "val 10000 1" "test 10000 2"; do
  set -- $spec
  mkdir -p $D/out/$1
  $JPY -m source_jax.platon_sim.generate --config $D/config.toml --n $2 --seed $3 --out $D/out/$1 > $D/out/generate_$1.log 2>&1 &
  pids+=($!)
  sleep 8
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
grep -l Traceback $D/out/generate_*.log && fail=1
echo "done, fail=$fail"
exit $fail
