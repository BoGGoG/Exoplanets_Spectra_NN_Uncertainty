# 2026_11_25_grouped_split

Do our networks profit from knowing the planets? In the default split 99.5 % of the test spectra have their T value (planet) in train (docs/IDEAS.md, "Data and split").
Here whole T values go to train, val or test (`[data] split = "grouped"`, `split_seed = 42`; `source_jax/data.py`). Otherwise as `runs/2026_11_24_nodropout/out/beta0_seed0`
(M = 10, β = 0, no dropout, 123 epochs). Criteria, fixed before the run: docs/slices/005-no-dropout-repulsion.md (2026-11-25 19:59).

```bash
S=runs/2026_11_25_grouped_split; mkdir -p $S/out
bash $S/queue.sh "grouped_seed0 train.seed=0" "grouped_seed1 train.seed=1" "grouped_seed2 train.seed=2"
for s in 0 1 2; do JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python $S/checks/evaluate.py $s; done
```
`evaluate.py <seed>` prints the criteria and writes `out/checks/grouped_seed<seed>.json` (read by the slice 005 notebook and slide 61). Seeds 0–2 done 2026-11-26: no effect (RESULTS).
The grouped runs are also the full-N point of `runs/2026_11_26_ntrain_scan`.
The scaler is fitted on the train + val rows of this split, rows index [train CSV, test CSV]. Complete runs are skipped, an interrupted run resumes from its checkpoint.
