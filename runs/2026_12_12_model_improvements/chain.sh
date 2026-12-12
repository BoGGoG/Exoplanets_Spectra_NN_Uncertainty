#!/usr/bin/env bash
# Run single-run batches one after the other (one GPU "slot"). Usage (copy first):
#   cp chain.sh /tmp/c.sh && nohup bash /tmp/c.sh REPO RUN SLOT "tag|name|--set ..." ... > /dev/null 2>&1 &
# Each item: run_batch.sh REPO RUN tag "name|sets" (code snapshot out_code_tag, resume, watchdog, CPU evaluation). Progress: RUN/chain_SLOT.log.
# A file RUN/STOP_SLOT makes the chain stop before its next item.
set -u
repo=$1; rel=$2; slot=$3; shift 3
run=$repo/$rel
clog=$run/chain_$slot.log
cp "$run/run_batch.sh" /tmp/s012_rb_$slot.sh
for item in "$@"; do
  [ -f "$run/STOP_$slot" ] && { echo "$(date '+%F %T') stop file found, chain ends" >> $clog; exit 0; }
  tag=${item%%|*}; spec=${item#*|}
  echo "$(date '+%F %T') start $tag ($spec)" >> $clog
  bash /tmp/s012_rb_$slot.sh "$repo" "$rel" "$tag" "$spec"
  echo "$(date '+%F %T') end $tag: $(tail -n 1 $run/batch_$tag.log)" >> $clog
done
echo "$(date '+%F %T') chain done" >> $clog
