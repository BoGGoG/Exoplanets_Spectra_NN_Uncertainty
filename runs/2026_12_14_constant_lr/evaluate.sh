#!/usr/bin/env bash
# Slice 014 step 2: test-set evaluation (CPU, source_jax.atmo.evaluate) of
#   out_s{0,1}       after the decay (= the trainer's selection: best validation NLL, raw or EMA)
#   out_s{0,1}_h80   at the end of the constant phase (step 80k; raw or EMA snapshot, whichever has the lower validation NLL at 80k)
# out_s*_h80 is a folder with the run's meta.json and the chosen snapshot as ensemble.eqx. Run from the repo root.
set -eu
R=runs/2026_12_14_constant_lr
JPY=~/miniconda3/envs/exoplanets-jax/bin/python
for s in 0 1; do
  h=$R/out_s${s}_h80
  mkdir -p $h
  cp $R/out_s$s/meta.json $h/meta.json
  v=$($JPY -c "
import json
r = next(json.loads(l) for l in open('$R/out_s$s/history.jsonl') if json.loads(l)['step'] == 80000)
print('raw' if r['nll_ensemble'] <= r['ema']['nll_ensemble'] else 'ema')")
  cp $R/out_s$s/snap_${v}_80000.eqx $h/ensemble.eqx
  echo "seed $s, end of the constant phase: $v weights at 80k" | tee $h/which.txt
done
for d in out_s0 out_s1 out_s0_h80 out_s1_h80; do
  [ -f $R/$d/eval/summary.json ] && { echo "$d evaluated, skipped"; continue; }
  JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1 PYTHONPATH=. $JPY -m source_jax.atmo.evaluate --out $R/$d > $R/$d.eval.log 2>&1 &
done
wait
echo done
