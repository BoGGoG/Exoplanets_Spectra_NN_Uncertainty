#!/usr/bin/env bash
# Job list of the N_train scan, in queue order (most important first). Schedule at constant gradient steps: the full-N run
# (grouped split, 67,745 train rows, 2,117 steps per epoch, 123 epochs = 260,391 steps) is scaled by k = 2117 / steps per epoch at N:
# warmup 3k, cycle 15k (rounded), epochs = warmup + the 4 cycles (last cycle ends at lr 0), validation every round(k/2) epochs
# (~250 evaluations per run), checkpoint every 10 evaluations. Usage: source jobs.sh; bash queue.sh "${JOBS[@]}"
s1k="data.n_train=1000 train.epochs=8258 train.warmup_epochs=198 train.cycle_epochs=992 train.eval_every=33 train.checkpoint_every=330"
s3k="data.n_train=3000 train.epochs=2813 train.warmup_epochs=68 train.cycle_epochs=338 train.eval_every=11 train.checkpoint_every=110"
s10k="data.n_train=10000 train.epochs=839 train.warmup_epochs=20 train.cycle_epochs=101 train.eval_every=3 train.checkpoint_every=30"
s30k="data.n_train=30000 train.epochs=282 train.warmup_epochs=7 train.cycle_epochs=34 train.eval_every=1 train.checkpoint_every=10"
seed() { echo "data.subset_seed=$1 train.seed=$1"; }
JOBS=(
  "n1k_seed0 $s1k $(seed 0)" "n3k_seed0 $s3k $(seed 0)" "n10k_seed0 $s10k $(seed 0)" "n30k_seed0 $s30k $(seed 0)"
  "n1k_seed1 $s1k $(seed 1)"
  "n1k_loglik1e2_seed0 $s1k $(seed 0) train.beta=100" "n1k_loglik3e2_seed0 $s1k $(seed 0) train.beta=300"
  "n1k_loglik1e3_seed0 $s1k $(seed 0) train.beta=1000"
  "n3k_seed1 $s3k $(seed 1)" "n10k_seed1 $s10k $(seed 1)" "n30k_seed1 $s30k $(seed 1)"
)
# Appended 2026-11-26 01:40 (the runs are faster than estimated, ~22 min): seed 2 for every N, started after the chain above exits.
JOBS2=("n1k_seed2 $s1k $(seed 2)" "n3k_seed2 $s3k $(seed 2)" "n10k_seed2 $s10k $(seed 2)" "n30k_seed2 $s30k $(seed 2)")
# Appended 2026-11-26 01:55, after seeing n1k_seed0 (best epochs 164-362 of 8,258, i.e. selected at the lr peak; val NLL then explodes): control arm at
# CONSTANT EPOCHS (the inherited 123-epoch schedule, as at full N), so that lr anneals near the small-N optimum. Cheap: 3.9k steps at N = 1k.
JOBS3=()
for sd in 0 1 2; do
  JOBS3+=("e123_n1k_seed$sd data.n_train=1000 train.checkpoint_every=25 $(seed $sd)" "e123_n3k_seed$sd data.n_train=3000 train.checkpoint_every=25 $(seed $sd)"
          "e123_n10k_seed$sd data.n_train=10000 $(seed $sd)" "e123_n30k_seed$sd data.n_train=30000 $(seed $sd)")
done
for b in 100 300 1000; do JOBS3+=("e123_n1k_loglik${b}_seed0 data.n_train=1000 train.checkpoint_every=25 $(seed 0) train.beta=$b"); done
# Appended 2026-11-26 04:40: loglik beta = 1e2 passed R (steps arm, gain 0.0049 vs spread 0.0043), so the follow-up fixed in R: seeds 1, 2 and N = 3k, in both arms.
JOBS4=("n1k_loglik1e2_seed1 $s1k $(seed 1) train.beta=100" "n1k_loglik1e2_seed2 $s1k $(seed 2) train.beta=100" "n3k_loglik1e2_seed0 $s3k $(seed 0) train.beta=100"
       "e123_n1k_loglik100_seed1 data.n_train=1000 train.checkpoint_every=25 $(seed 1) train.beta=100"
       "e123_n1k_loglik100_seed2 data.n_train=1000 train.checkpoint_every=25 $(seed 2) train.beta=100"
       "e123_n3k_loglik100_seed0 data.n_train=3000 train.checkpoint_every=25 $(seed 0) train.beta=100")
