#!/usr/bin/env bash
# Sequential queue of ensemble runs (GPU is shared). Usage: bash queue.sh "<name> <overrides...>" ...
# Retries a run (up to 20 times, 60 s apart) if CUDA cannot be initialized: WSL intermittently blocks GPU access
# for new processes ("GPU access blocked by the operating system").
set -u
PY=~/miniconda3/envs/exoplanets-jax/bin/python
CFG=runs/2026_11_25_grouped_split/config.toml
while pgrep -f "source_jax.run --config $CFG" > /dev/null; do sleep 30; done
for job in "$@"; do
  read -r name overrides <<< "$job"
  out=runs/2026_11_25_grouped_split/out/$name
  # skip only complete runs: a crash can leave 0-byte files (2026-11-11)
  [ -s "$out/predictions_test.npz" ] && [ -s "$out/ensemble.eqx" ] && { echo "skip $name"; continue; }
  mkdir -p "$out"
  for attempt in $(seq 1 20); do
    echo "start $name attempt $attempt $(date)"
    $PY -m source_jax.run --config $CFG --out "$out" --set $overrides > "$out/train.log" 2>&1
    rc=$?
    echo "done $name exit $rc $(date)"
    if [ $rc -ne 0 ] && grep -q "Unable to initialize backend 'cuda'\|no supported devices found" "$out/train.log"; then
      sleep 60
      continue
    fi
    break
  done
done
