#!/usr/bin/env bash
# Slice 006, 12 h queue (plan in docs/slices/006-repulsion-hold-out.md). Run from the repo root:
#   nohup bash runs/2026_11_26_hold_out/queue12h.sh >> runs/2026_11_26_hold_out/out/queue.log 2>&1 &
# Restartable: complete runs ("saved to" in train.log) are skipped, interrupted runs resume from their checkpoint.
# Stage 0: constant_decay at lr 1e-3 and 6e-4 -> decide.py picks the schedule (rule fixed beforehand) -> stages 1-5 use it.
set -u
PY=~/miniconda3/envs/exoplanets-jax/bin/python
HO=runs/2026_11_26_hold_out
LRD=runs/2026_11_26_lr_decay
NT=runs/2026_11_26_ntrain_wsd
HOT='data.holdout={"label":"planet_temp","low":2000,"high":1e9}'
BAND='data.holdout={"label":"planet_temp","low":1000,"high":1200}'

run_job() {  # run_job <config> <out dir> <overrides...>
  local cfg=$1 out=$2; shift 2
  if grep -q "^saved to" "$out/train.log" 2>/dev/null; then echo "skip $out"; return; fi
  mkdir -p "$out"
  for attempt in $(seq 1 20); do
    echo "start $out attempt $attempt $(date)"
    $PY -m source_jax.run --config "$cfg" --out "$out" --set "$@" > "$out/train.log" 2>&1
    rc=$?
    echo "done $out exit $rc $(date)"
    # WSL intermittently blocks GPU access for new processes: retry
    if [ $rc -ne 0 ] && grep -q "Unable to initialize backend 'cuda'\|no supported devices found" "$out/train.log"; then sleep 60; continue; fi
    break
  done
}

echo "=== queue12h start $(date)"
# ---- stage 0: schedule
run_job $LRD/config.toml $LRD/out/wsd1e-3_seed0 train.lr=1e-3
run_job $LRD/config.toml $LRD/out/wsd6e-4_seed0 train.lr=6e-4
JAX_PLATFORMS=cpu PYTHONPATH=. $PY $LRD/checks/decide.py 2>&1 | grep -v Warning
SCHED=$($PY -c "import json; print(json.load(open('$LRD/out/checks/schedule.json'))['overrides'])")
NAME=$($PY -c "import json; print(json.load(open('$LRD/out/checks/schedule.json'))['name'])")
echo "=== schedule: $NAME ($SCHED)"

# ---- stages 1-3: hold-out test, seeds interleaved
for s in 0 1 2; do
  for region in hot band; do
    if [ $region = hot ]; then H=$HOT; else H=$BAND; fi
    run_job $HO/config.toml $HO/out/${region}_b0_seed$s "$H" $SCHED train.seed=$s
    run_job $HO/config.toml $HO/out/${region}_loglik3e4_seed$s "$H" $SCHED train.seed=$s train.beta=3e4 train.repulsion_space=loglik
    run_job $HO/config.toml $HO/out/${region}_mu1e3_seed$s "$H" $SCHED train.seed=$s train.beta=1e3 train.repulsion_space=mu
  done
done

# ---- stage 4: new beta = 0 reference on the full data (seed 0 = the stage-0 run)
for s in 1 2; do
  run_job $HO/config.toml $HO/out/full_b0_seed$s $SCHED train.seed=$s
done

# ---- stage 5: B, N_train scan with the chosen schedule (skipped for cosine: done in slice 005)
if [ "$NAME" != cos52 ]; then
  for s in 0 1 2; do
    for n in 1000 3000 10000 30000; do
      run_job $NT/config.toml $NT/out/n$((n / 1000))k_seed$s $SCHED data.n_train=$n data.subset_seed=$s train.seed=$s
    done
  done
fi
echo "=== queue12h end $(date)"
