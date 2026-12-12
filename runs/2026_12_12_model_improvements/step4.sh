#!/usr/bin/env bash
# Slice 012 step 4: Set Transformer G s0, s1 and SP s0, 200k steps (cosine over 1M, stopped) + 50k linear-decay branches.
# Runs from the detached worktree ../Exoplanets_Marco_run012 (its runs/2026_12_12_model_improvements is a symlink to the 012 worktree's).
#   bash runs/2026_12_12_model_improvements/step4.sh start    # start, or resume after a stop / crash / reboot (finished parts are skipped)
#   bash runs/2026_12_12_model_improvements/step4.sh stop     # checkpoint every run and stop (≤ a few min); resume with "start"
#   python3 runs/2026_12_12_model_improvements/progress.py    # progress
# Losses: a stop loses nothing; a crash or reboot loses at most the steps since the last checkpoint (every 10k steps).
set -u
P=/home/bigbogo/Documents/Projects/Exoplanets/Exoplanets_Marco_012/runs/2026_12_12_model_improvements
W=/home/bigbogo/Documents/Projects/Exoplanets/Exoplanets_Marco_run012
R=runs/2026_12_12_model_improvements
ST='--set model.c_weighted=true --set model.amp_norm=true --set model.snr_sigma=true --set train.batch_size=128 --set train.grad_accum=4 --set model.encoder="settransformer" --set train.steps=1000000 --set train.eval_every=5000'

case "${1:-}" in
start)
  if pgrep -f "s012_chain.sh .* F[123] " > /dev/null; then echo "step 4 chains already running"; exit 1; fi
  [ -d $W ] || { echo "run worktree $W missing (git worktree add --detach $W 7d02a59; data and run-dir symlinks: run dir Readme)"; exit 1; }
  rm -f $P/STOP_F1 $P/STOP_F2 $P/STOP_F3
  cp $P/chain.sh /tmp/s012_chain.sh     # bash reads a script while it runs: run a copy
  cd $W
  export STALL_MIN=60                   # watchdog: one log line per evaluation (5k steps ≈ 20+ min with three runs)
  # a 200k phase that already reached its stop is left out (a resume with --stop-at would train one step more)
  a_item() {  # a_item TAG NAME SETS → the chain item, or nothing if out_NAME is at step 200000
    local f=$P/out_$2/ckpt/state.json
    if [ -f $f ] && [ "$(python3 -c "import json; print(json.load(open('$f'))['step'])")" -ge 200000 ]; then return; fi
    printf '%s' "$1|$2|$3"
  }
  launch() {  # launch SLOT A_ITEM B_ITEM
    if [ -n "$2" ]; then nohup bash /tmp/s012_chain.sh "$PWD" $R $1 "$2" "$3" > /dev/null 2>&1 &
    else nohup bash /tmp/s012_chain.sh "$PWD" $R $1 "$3" > /dev/null 2>&1 &
    fi
  }
  launch F1 "$(a_item f1a long_st_s0 "$ST --set train.seed=0 --stop-at 200000")" \
    "f1b|dec200_st_s0|$ST --set train.seed=0 --set train.branch_from=\"$P/out_long_st_s0\" --set train.branch_steps=50000"
  launch F2 "$(a_item f2a long_st_s1 "$ST --set train.seed=1 --stop-at 200000")" \
    "f2b|dec200_st_s1|$ST --set train.seed=1 --set train.branch_from=\"$P/out_long_st_s1\" --set train.branch_steps=50000"
  launch F3 "$(a_item f3a long_stsp_s0 "$ST --set train.seed=0 --set train.layout_set=\"ariel\" --stop-at 200000")" \
    "f3b|dec200_stsp_s0|$ST --set train.seed=0 --set train.layout_set=\"ariel\" --set train.branch_from=\"$P/out_long_stsp_s0\" --set train.branch_steps=50000"
  echo "started (chain logs: $P/chain_F{1,2,3}.log)"
  ;;
stop)
  # first the chain stop flags (otherwise a chain would go on to the decay branch of a stopped 200k run), then stop the running batches
  touch $P/STOP_F1 $P/STOP_F2 $P/STOP_F3
  for t in f1a f2a f3a f1b f2b f3b; do
    [ -f $P/out_code_$t/RUNNING ] && bash $P/stop_batch.sh $P $t &
  done
  wait
  echo "stopped; resume with: bash $0 start"
  ;;
*) echo "usage: bash $0 start|stop"; exit 1 ;;
esac
