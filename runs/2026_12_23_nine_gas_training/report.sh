#!/bin/bash
# Slice 019: all evaluation plots of one finished run or combined ensemble. CPU only, 2-3 min for one network; development data only (validation planets, D_ariel, D_nirspec_prism, D_soss_g395h_lrs).
#   bash runs/2026_12_23_nine_gas_training/report.sh gauss_n300k_s0        from the repo root -> notebooks/slice_019_preliminary_<run>.html
set -u
RUN=$1; D=runs/2026_12_23_nine_gas_training; O=$D/out/$RUN; E=~/miniconda3/envs/exoplanets-jax/bin; LOG=$(mktemp -d)
export JAX_PLATFORMS=cpu PYTHONPATH=. OMP_NUM_THREADS=6 NUMBA_NUM_THREADS=6 NINE_GAS_RUN=$RUN PATH=$E:$PATH
[ -f "$O/result.json" ] || { echo "$O is not a finished run"; exit 1; }
pids=()
# low priority: a training may be running and needs the CPU for its batches
part() { nice -n 15 python $D/diagnose.py "${@:2}" --run "$O" > "$LOG/$1.log" 2>&1 & pids+=($!); }
(nice -n 15 python $D/evaluate_dev.py "$O" && nice -n 15 python $D/diagnose.py outliers --run "$O") > "$LOG/0.log" 2>&1 & pids+=($!)      # outliers needs dev.npz
part 1 val A_random_snapped B_random_exact
part 2 C_soss_g395h_lrs
part 3 C_miri_mrs C_ariel
part 4 C_niriss_soss C_wfc3_g102 C_wfc3_g141
part 5 C_nirspec_prism C_nirspec_g140h C_miri_lrs
part 6 C_nirspec_g235h C_nirspec_g395h C_wfc3_g280
for p in "${pids[@]}"; do wait "$p" || { echo "failed, see $LOG"; exit 1; }; done
[ ! -f "$O/members.json" ] || python $D/compare.py "$O" || exit 1      # against its single networks (they need their own report first)
marimo export html --no-include-code notebooks/slice_019_preliminary.py -o "notebooks/slice_019_preliminary_$RUN.html" -f || exit 1
echo "done: notebooks/slice_019_preliminary_$RUN.html"
