# 2026_11_26_ntrain_scan

Slice 005 step 5: how do accuracy, calibration and the epistemic part change with the number of training spectra, and does repulsion help when data are scarce?
Choices and criteria (fixed before the runs): docs/slices/005-no-dropout-repulsion.md (2026-11-26 00:40).

- Grouped split (by planet, `split_seed = 42`, as `runs/2026_11_25_grouped_split`), so test and val never share a planet with train. Validation and test are the full
  grouped sets at every N; the subset is drawn from the grouped train part (`data.subset_seed` = `train.seed`).
- M = 10, no dropout, batch 32, lr 1e-3. **Constant gradient steps** (~260k, as 123 epochs at full N): schedule scaled per N, see `jobs.sh`.
- β = 0 at N = 1k, 3k, 10k, 30k (seeds 0, 1); loglik repulsion at N = 1k, seed 0, β = 1e2, 3e2, 1e3. Full-N reference: `../2026_11_25_grouped_split/out/grouped_seed{0,1,2}`.
- About 30–35 min per run (same number of steps as a full-N run).

From the repo root (`setsid nohup ... >> $S/out/queue.log 2>&1 < /dev/null & disown` for the background):
```bash
S=runs/2026_11_26_ntrain_scan; mkdir -p $S/out
source $S/jobs.sh; bash $S/queue.sh "${JOBS[@]}"
```
Started 2026-11-26 behind the grouped split seeds 1, 2:
`bash runs/2026_11_25_grouped_split/queue.sh "grouped_seed1 train.seed=1" "grouped_seed2 train.seed=2"; source $S/jobs.sh; bash $S/queue.sh "${JOBS[@]}"`.
Seed 2 at every N (`JOBS2`) was appended 01:40 and runs after that chain: `source $S/jobs.sh; bash $S/queue.sh "${JOBS2[@]}"`.
Control arm at constant epochs (`JOBS3`, names `e123_*`) appended 01:55 after seeing `n1k_seed0` (members selected at the lr peak, see slice 005), runs last.
Follow-up of loglik β = 1e2 (`JOBS4`, 04:40) runs after that.
Complete runs are skipped, an interrupted run resumes from its checkpoint. `history.jsonl` has one record per *evaluated* epoch (`train.eval_every`).
