#!/bin/bash
# All configurations, one process each (clean peak memory). From the repo root.
R=runs/2026_12_16_platon_benchmark; PY=/home/bigbogo/miniconda3/envs/exoplanets-jax/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
rm -f $R/out/results.jsonl
nvidia-smi --query-gpu=driver_version,memory.used,utilization.gpu,temperature.gpu --format=csv > $R/out/gpu_before.txt
for c in $($PY $R/bench.py list); do timeout 280 $PY $R/bench.py $c > $R/out/$c.log 2>&1 || echo "{\"name\": \"$c\", \"failed\": true}" >> $R/out/results.jsonl; done
for c in public_ariel map_ariel_8; do JAX_PLATFORMS=cpu timeout 280 $PY $R/bench.py $c > $R/out/cpu_$c.log 2>&1 || echo "{\"name\": \"$c\", \"backend\": \"cpu\", \"failed\": true}" >> $R/out/results.jsonl; done
nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv > $R/out/gpu_after.txt
