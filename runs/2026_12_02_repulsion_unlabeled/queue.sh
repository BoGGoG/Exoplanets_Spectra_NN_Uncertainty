#!/usr/bin/env bash
# Slice 008 queue. Run from the repo root:  nohup bash runs/2026_12_02_repulsion_unlabeled/queue.sh <stage> >> runs/2026_12_02_repulsion_unlabeled/out/queue.log 2>&1 &
# Stages: "today" (first look, 2026-12-02), "now" (one weaker A run), "night" (stage 2a revised: hot, seed 0), "day" (2026-12-03: band
#   stage 2b + hot A seeds 1, 2), "pt" (per-target kernel, hot, seed 0), "night2" (2026-12-04, seed 0), "a0" (2026-12-07: A0 controls at the passing settings), "night2s" (seeds 1, 2 of at most two
#   night2 settings passing V and P, chosen by checks/select_seeds.py; run after night2). Restartable: complete runs ("saved to" in train.log) are skipped,
# interrupted ones resume from their checkpoint. One job at a time (GPU shared) unless PARALLEL=n is set (jobs of one stage in n lanes).
# beta from checks/calibrate_beta.py on the trained slice 006 beta = 0 ensemble (hot, h = 10 h0, gradient ratio 1 / 10 / 100 %): 3e4, 3e5, 3e6.
# h0 = 6.94e-4 (hot), 9.88e-4 (band): out/checks/reference.json.
set -u
PY=~/miniconda3/envs/exoplanets-jax/bin/python
D=runs/2026_12_02_repulsion_unlabeled
HOT='data.holdout={"label":"planet_temp","low":2000,"high":1e9}'
BAND='data.holdout={"label":"planet_temp","low":1000,"high":1200}'
H0_HOT=6.94e-4

# Stall watchdog (2026-12-06): a GPU reset (Windows nvlddmkm Event 153) leaves the CUDA process spinning forever (2026-12-04: 47 h at epoch 10).
# If train.log has not changed for STALL_MIN minutes (epochs are <= 20 s apart, startup + final evaluation ≈ 30 s), kill the run and resume it
# from its checkpoint; at most MAX_STALLS stalls per job, then the job is given up and the queue moves on. The stalled log is kept as train.log.stall<n>.
STALL_MIN=${STALL_MIN:-10}
MAX_STALLS=${MAX_STALLS:-3}
run_job() {  # run_job <out name> <overrides...>
  local out=$D/out/$1; shift
  if grep -q "^saved to" "$out/train.log" 2>/dev/null; then echo "skip $out"; return; fi
  mkdir -p "$out"
  local stalls=0
  for attempt in $(seq 1 20); do
    echo "start $out attempt $attempt $(date)"
    $PY -m source_jax.run --config $D/config.toml --out "$out" --set "$@" > "$out/train.log" 2>&1 &
    local pid=$! stalled=0
    while kill -0 $pid 2>/dev/null; do
      sleep 30
      if [ $(( $(date +%s) - $(stat -c %Y "$out/train.log") )) -gt $(( STALL_MIN * 60 )) ]; then
        stalled=1
        echo "stall $out: train.log unchanged for $STALL_MIN min, killing pid $pid $(date)"
        kill $pid 2>/dev/null; sleep 30; kill -9 $pid 2>/dev/null
        break
      fi
    done
    wait $pid; rc=$?
    echo "done $out exit $rc $(date)"
    if [ $stalled -eq 1 ]; then
      stalls=$((stalls + 1))
      cp "$out/train.log" "$out/train.log.stall$stalls"
      if [ $stalls -ge $MAX_STALLS ]; then echo "give up $out after $stalls stalls $(date)"; break; fi
      sleep 60; continue
    fi
    # WSL intermittently blocks GPU access for new processes: retry
    if [ $rc -ne 0 ] && grep -q "Unable to initialize backend 'cuda'\|no supported devices found" "$out/train.log"; then sleep 60; continue; fi
    break
  done
}

h() { $PY -c "print($1 * $H0_HOT)"; }  # h = multiple of h0 (hot)

# job lines: <name> <overrides...>
jobs_today() {
  echo "hot_A_b3e5_h10_seed0 $HOT train.beta=3e5 train.repulsion_points=unlabeled train.bandwidth=$(h 10) train.seed=0"
  echo "hot_A_b3e6_h10_seed0 $HOT train.beta=3e6 train.repulsion_points=unlabeled train.bandwidth=$(h 10) train.seed=0"
  echo "hot_B2_s3_seed0 $HOT model.prior_scale=3.0 train.seed=0"
}
jobs_now() {  # 2026-12-02 16:30 (Marco: one more run now, a weaker push): 1 % gradient ratio and the shortest range (h = h0)
  echo "hot_A_b3e4_h1_seed0 $HOT train.beta=3e4 train.repulsion_points=unlabeled train.bandwidth=$(h 1) train.seed=0"
}
jobs_night() {  # stage 2a, hot, seed 0, revised 2026-12-02 after A at 3e5 / 3e6 overshot (w 0.05-0.36); runs of "today" and "now" are skipped
  jobs_today
  jobs_now
  # A: weaker pushes (the plan's 100 h0 is dropped: a larger bandwidth only pushes further)
  echo "hot_A_b3e4_h10_seed0 $HOT train.beta=3e4 train.repulsion_points=unlabeled train.bandwidth=$(h 10) train.seed=0"
  # 2026-12-02 17:10 (Marco's OK): A 3e3 / 10 h0 swapped for a neighbour of hot_A_b3e4_h1 (the first setting passing V and P3)
  echo "hot_A_b1e4_h1_seed0 $HOT train.beta=1e4 train.repulsion_points=unlabeled train.bandwidth=$(h 1) train.seed=0"
  # A0: same kernel, beta, h at the training batch (control: does the place matter?)
  echo "hot_A0_b3e5_h10_seed0 $HOT train.beta=3e5 train.repulsion_points=batch train.bandwidth=$(h 10) train.seed=0"
  echo "hot_A0_b3e4_h1_seed0 $HOT train.beta=3e4 train.repulsion_points=batch train.bandwidth=$(h 1) train.seed=0"
  # B: diversity without repulsion
  echo "hot_B1_seed0 $HOT train.bootstrap=true train.seed=0"
  echo "hot_B2_s1_seed0 $HOT model.prior_scale=1.0 train.seed=0"
  # added 2026-12-02 15:35 (Marco's OK) after hot_B2_s3 hurt validation badly (val NLL +15): a smaller prior
  echo "hot_B2_s0.3_seed0 $HOT model.prior_scale=0.3 train.seed=0"
}

H0_BAND=9.88e-4
hb() { $PY -c "print($1 * $H0_BAND)"; }  # h = multiple of h0 (band)
jobs_day() {  # 2026-12-03 (Marco: 5-6 h of runs): stage 2b (band, seed 0) for the hot choices, then seeds 1, 2 of the hot A choice
  echo "band_A_b3e4_h1_seed0 $BAND train.beta=3e4 train.repulsion_points=unlabeled train.bandwidth=$(hb 1) train.seed=0"
  echo "band_A0_b3e4_h1_seed0 $BAND train.beta=3e4 train.repulsion_points=batch train.bandwidth=$(hb 1) train.seed=0"
  echo "band_A_b1e4_h1_seed0 $BAND train.beta=1e4 train.repulsion_points=unlabeled train.bandwidth=$(hb 1) train.seed=0"
  echo "band_B2_s0.3_seed0 $BAND model.prior_scale=0.3 train.seed=0"
  echo "hot_A_b3e4_h1_seed1 $HOT train.beta=3e4 train.repulsion_points=unlabeled train.bandwidth=$(h 1) train.seed=1"
  echo "hot_A_b3e4_h1_seed2 $HOT train.beta=3e4 train.repulsion_points=unlabeled train.bandwidth=$(h 1) train.seed=2"
}

# per-target kernel (2026-12-03): h0_d per target from checks/calibrate_per_target.py (hot); beta for a gradient ratio of 0.3 / 1 / 3 % (540 / 1800 / 5400)
HD_HOT='[8.51e-06,1.43e-05,1.29e-05,5.72e-06,8.69e-05,1.73e-05]'
jobs_pt() {  # one kernel per target at h = h0_d, hot, seed 0 (does every target get its share of the push?)
  echo "hot_Apt_b5e2_h1_seed0 $HOT train.beta=5e2 train.repulsion_kernel=per_target train.repulsion_points=unlabeled train.bandwidth=$HD_HOT train.seed=0"
  echo "hot_Apt_b2e3_h1_seed0 $HOT train.beta=2e3 train.repulsion_kernel=per_target train.repulsion_points=unlabeled train.bandwidth=$HD_HOT train.seed=0"
  echo "hot_Apt_b5e3_h1_seed0 $HOT train.beta=5e3 train.repulsion_kernel=per_target train.repulsion_points=unlabeled train.bandwidth=$HD_HOT train.seed=0"
}

# 2026-12-04 night (interim report docs/notes/slice_008_results.pdf, Sec. "Proposed next runs"): seed 0, ≈ 3 h
jobs_night2() {
  # per-target kernel weaker: the gradient-ratio calibration underestimated its push ≈ ×10 (end spread ∝ β^0.55 ⇒ β ≈ 5e1-1.5e2)
  echo "hot_Apt_b1.5e2_h1_seed0 $HOT train.beta=1.5e2 train.repulsion_kernel=per_target train.repulsion_points=unlabeled train.bandwidth=$HD_HOT train.seed=0"
  echo "hot_Apt_b5e1_h1_seed0 $HOT train.beta=5e1 train.repulsion_kernel=per_target train.repulsion_points=unlabeled train.bandwidth=$HD_HOT train.seed=0"
  # band: does the validation cost (≈ 1 nat at 1e4-3e4) fall faster than T widens?
  echo "band_A_b3e3_h1_seed0 $BAND train.beta=3e3 train.repulsion_points=unlabeled train.bandwidth=$(hb 1) train.seed=0"
  echo "band_A_b1e3_h1_seed0 $BAND train.beta=1e3 train.repulsion_points=unlabeled train.bandwidth=$(hb 1) train.seed=0"
  # random priors smaller still (s = 0.3: val NLL +4.8)
  echo "hot_B2_s0.1_seed0 $HOT model.prior_scale=0.1 train.seed=0"
}
jobs_night2s() {  # seeds 1, 2 for at most two night2 settings passing V and P1-P4 at seed 0 (checks/select_seeds.py; rule fixed before the runs)
  jobs_night2 | JAX_PLATFORMS=cpu PYTHONPATH=. $PY $D/checks/select_seeds.py
}

# 2026-12-07 (Marco's OK): A0 controls at the two settings that pass with 3 seeds (same kernel, beta, h, at the training batch), seed 0
jobs_a0() {
  echo "hot_A0pt_b5e1_h1_seed0 $HOT train.beta=5e1 train.repulsion_kernel=per_target train.repulsion_points=batch train.bandwidth=$HD_HOT train.seed=0"
  echo "band_A0_b3e3_h1_seed0 $BAND train.beta=3e3 train.repulsion_points=batch train.bandwidth=$(hb 1) train.seed=0"
}

stage=${1:?stage}
echo "=== queue $stage start $(date)"
lanes=${PARALLEL:-1}
mapfile -t JOBS < <(jobs_$stage)
for lane in $(seq 0 $((lanes - 1))); do
  (
    for i in "${!JOBS[@]}"; do
      [ $((i % lanes)) -eq $lane ] || continue
      # word-split the job line on purpose (bash): name + overrides
      run_job ${JOBS[$i]}
    done
  ) &
done
wait
echo "=== queue $stage end $(date)"
