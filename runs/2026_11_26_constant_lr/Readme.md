# 2026_11_26_constant_lr

Slice 006, step A: which **constant learning rate** for all new runs (Marco, 2026-11-26: constant lr for comparability; a decaying schedule only later,
for the best model). Selection rules fixed before the runs: `docs/slices/006-repulsion-hold-out.md`, "Step A".

Setup: new defaults (split by planet, 52 bins, `lr_schedule = "constant"` with the 3-epoch linear warmup), no dropout, β = 0, M = 10, 150 epochs,
per-member selection at the best validation epoch. Runs: `lr{3e-4,1e-4,1e-3,3e-5}_seed0` (one seed each); then the chosen value with seeds 1, 2
(the new β = 0 reference for slices 006 B and C). ~28 min per 123 epochs before, so ~35 min per run.

Also measured (not a selection rule): the test of Butter et al. 2026 (Sec. 3.2, Eq. 21): on noise-free data the smallest learned σ_syst should scale like √η
(0.1 quantile of σ_syst per target against η).

From the repo root (background: `setsid nohup ... >> $S/out/queue.log 2>&1 < /dev/null & disown`):
```bash
S=runs/2026_11_26_constant_lr
bash $S/queue.sh "lr3e-4_seed0 train.lr=3e-4 train.seed=0" "lr1e-4_seed0 train.lr=1e-4 train.seed=0" \
  "lr1e-3_seed0 train.lr=1e-3 train.seed=0" "lr3e-5_seed0 train.lr=3e-5 train.seed=0"
```
Complete runs are skipped, an interrupted run resumes from its checkpoint. Evaluation: `checks/evaluate.py` (to be written while the runs train).
