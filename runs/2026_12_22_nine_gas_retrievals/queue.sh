#!/bin/bash
# Set D retrievals (slice 018, step 8): the four D sets one after the other, five processes side by side (slots), started 10 s apart
# (five starting at once under WSL failed once with "no supported devices found for platform CUDA", step 9).
# Run from a detached worktree of the commit (RUNBOOK), with out/ symlinked to the slice worktree's out/. Copy this file before running it.
# A slot that fails (no DONE: Traceback, e.g. CUDA_ERROR_UNKNOWN, or timeout) is restarted once; finished planets are skipped. Each process has a 12 h timeout.
cd "${1:?usage: bash queue.sh <worktree to run from>}" || exit 1
JPY=~/miniconda3/envs/exoplanets-jax/bin/python; R=runs/2026_12_22_nine_gas_retrievals; SLOTS=5
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for SET in D_ariel D_nirspec_prism D_soss_g395h_lrs D_random_snapped; do
  for TRY in 1 2; do
    for k in $(seq 0 $((SLOTS - 1))); do
      log=$R/out/${SET}_slot$k.log; [ "$TRY" = 2 ] && { grep -q "^DONE" "$log" && continue; mv "$log" "$log.failed1"; }
      timeout 12h $JPY $R/run.py --set $SET --slot $k --slots $SLOTS > "$log" 2>&1 &
      sleep 10
    done; wait
    failed=$(grep -l Traceback $R/out/${SET}_slot*.log 2>/dev/null; for k in $(seq 0 $((SLOTS - 1))); do grep -q '^DONE' $R/out/${SET}_slot$k.log || echo "$k no DONE"; done)
    [ -z "$failed" ] && break
    echo "$SET try $TRY failed: $failed $(date)"
    [ "$TRY" = 2 ] && { echo "FAILED $SET"; exit 1; }
  done
  echo "$SET done $(date)"
done
echo ALL_DONE
