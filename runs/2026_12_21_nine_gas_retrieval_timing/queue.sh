#!/bin/bash
# Copy of the script that ran (it ran from out/queue.sh, logs to out/queue.log); seed 0 slot 0 was restarted by hand (Readme).
# Retrieval timing queue (slice 018, step 9), started 2026-12-22: seed 0 then seed 1, five planets side by side.
cd /home/bigbogo/Documents/Projects/Exoplanets/Exoplanets_Marco_018
JPY=~/miniconda3/envs/exoplanets-jax/bin/python; R=runs/2026_12_21_nine_gas_retrieval_timing
for S in 0 1; do
  for k in 0 1 2 3 4; do $JPY $R/run.py --only $k --seed $S > $R/out/seed${S}_$k.log 2>&1 & done; wait
  if grep -l Traceback $R/out/seed${S}_*.log; then echo "FAILED seed $S"; exit 1; fi
  echo "seed $S done $(date)"
done
echo ALL_DONE
