# 2026_11_25_lr_schedule

Is the result of slice 005 (no dropout, β = 0) limited by the learning rate schedule? Plan and criteria: docs/slices/005-no-dropout-repulsion.md
(2026-11-25); background in docs/IDEAS.md. M = 10, no dropout, β = 0, otherwise as `runs/2026_11_24_nodropout`. Reference: its `beta0_seed{0,1,2}`
(123 epochs, lr 1e-3, warmup 3). Separate directory because the slice 005 notebook discovers every run in its own `out/`.

Test 1 (spikes): `lr3e-4_seed0`, `warmup10_seed0` (130 epochs, so that the last cycle ends at lr 0).
Test 2 (convergence): `cyc5_seed{0,1,2}` = 198 epochs (one more restart cycle, the first 123 epochs follow the same schedule),
`onecos198_seed0` = 198 epochs, one cosine without restarts.

From the repo root (add `setsid nohup ... >> $S/out/queue.log 2>&1 < /dev/null & disown` to run it in the background; `mkdir -p $S/out` first):
```bash
S=runs/2026_11_25_lr_schedule
bash $S/queue.sh "lr3e-4_seed0 train.seed=0 train.lr=3e-4" "warmup10_seed0 train.seed=0 train.warmup_epochs=10 train.epochs=130" \
  "cyc5_seed0 train.seed=0 train.epochs=198" "cyc5_seed1 train.seed=1 train.epochs=198" "cyc5_seed2 train.seed=2 train.epochs=198" \
  "onecos198_seed0 train.seed=0 train.epochs=198 train.cycle_epochs=195"
```
Evaluation: `checks/evaluate.py`.
Complete runs are skipped, an interrupted run resumes from its checkpoint.
