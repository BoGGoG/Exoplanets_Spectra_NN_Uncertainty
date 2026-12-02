# 2026_11_26_lr_decay

Slice 006, step A, second scan. The constant-lr scan (`runs/2026_11_26_constant_lr`, RESULTS 2026-11-26) found no usable constant lr: without a decay the
member val NLL stays at about −22.8 against −27.3 with the cosine schedule. Marco agreed (2026-11-26) to one fixed schedule with a final decay for all runs:
`lr_schedule = "constant_decay"` (warmup 3 epochs, constant lr, linear decay over the last 25 % of the epochs, i.e. epochs 112–149 of 150, to lr/39).
Rules fixed before the runs: `docs/slices/006-repulsion-hold-out.md`, "Step A, second scan".

Runs (seed 0, M = 10, β = 0, no dropout, split by planet, 52 bins):
- `wsd1e-4_seed0`, `wsd3e-4_seed0`: constant_decay, 150 epochs, lr 1e-4 / 3e-4.
- `cos52_seed0`: the cosine schedule of the reference (123 epochs, lr 1e-3) with 52 bins; compared with `runs/2026_11_25_grouped_split/out/grouped_seed{0,1,2}`
  (same split, 51 bins), to check that the 52nd bin is not part of the gap.

From the repo root (background: `setsid nohup ... >> $S/out/queue.log 2>&1 < /dev/null & disown`):
```bash
S=runs/2026_11_26_lr_decay
bash $S/queue.sh "wsd1e-4_seed0 train.lr=1e-4 train.seed=0" "wsd3e-4_seed0 train.lr=3e-4 train.seed=0" \
  "cos52_seed0 train.lr_schedule=cosine_restarts train.epochs=123 train.lr=1e-3 train.seed=0"
```
Evaluation: `checks/evaluate.py`.

## Stage 0 of the 12 h queue (2026-11-26 evening)
After the second scan: the RMSE of constant_decay 3e-4 stayed far behind cosine, so two more peaks, run by `runs/2026_11_26_hold_out/queue12h.sh`:
`wsd1e-3_seed0` (train.lr=1e-3) and `wsd6e-4_seed0` (train.lr=6e-4). `checks/decide.py` applies the rule fixed beforehand (slice 006, "Rule of stage 0")
and writes `out/checks/schedule.json`; the rest of the queue uses its `overrides`.
