#!/usr/bin/env bash
# Slice 014 step 1: test-set evaluation (CPU, source_jax.atmo.evaluate) of
#   out_s{0,1}      after restart 2 (= the trainer's selection: best validation NLL, raw or EMA)
#   out_s{0,1}_c1   after restart 1 (step 50k; raw or EMA snapshot, whichever has the lower validation NLL at 50k)
# out_s*_c1 is a folder with the run's meta.json and the chosen snapshot as ensemble.eqx. Run from the repo root.
set -eu
R=runs/2026_12_14_warm_restart
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
for s in 0 1; do
  c1=$R/out_s${s}_c1
  mkdir -p $c1
  cp $R/out_s$s/meta.json $c1/meta.json
  v=$($JPY -c "
import json
r = next(json.loads(l) for l in open('$R/out_s$s/history.jsonl') if json.loads(l)['step'] == 50000)
print('raw' if r['nll_ensemble'] <= r['ema']['nll_ensemble'] else 'ema')")
  cp $R/out_s$s/snap_${v}_50000.eqx $c1/ensemble.eqx
  echo "seed $s, restart 1: $v weights at 50k" | tee $c1/which.txt
done
for d in out_s0 out_s1 out_s0_c1 out_s1_c1; do
  [ -f $R/$d/eval/summary.json ] && { echo "$d evaluated, skipped"; continue; }
  JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1 PYTHONPATH=. $JPY -m source_jax.atmo.evaluate --out $R/$d > $R/$d.eval.log 2>&1 &
done
wait
echo done
