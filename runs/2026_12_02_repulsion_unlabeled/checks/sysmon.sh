#!/usr/bin/env bash
# sysmon.sh <log file> <pid to follow> [hours]: one line every 10 s (GPU + CPU load), fsynced so the last lines survive a hard hang.
# Stops when the PID is gone or after <hours> h (3rd argument, default 16).
log=$1; pid=$2; end=$(( $(date +%s) + ${3:-16}*3600 ))
[ -s "$log" ] || echo "time,temp_C,power_W,power_limit_W,clock_gr_MHz,clock_mem_MHz,util_gpu_pct,mem_MiB,fan_pct,throttle_reasons,load1,load5,mem_avail_MiB" > "$log"
while kill -0 "$pid" 2>/dev/null && [ "$(date +%s)" -lt "$end" ]; do
  g=$(nvidia-smi --query-gpu=temperature.gpu,power.draw,power.limit,clocks.gr,clocks.mem,utilization.gpu,memory.used,fan.speed,clocks_throttle_reasons.active --format=csv,noheader,nounits 2>&1 | tr -d ' ' | head -1)
  read -r l1 l5 _ < /proc/loadavg
  m=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  echo "$(date '+%F %T'),$g,$l1,$l5,$m" >> "$log"
  sync "$log"
  sleep 10
done
echo "$(date '+%F %T'),sysmon end (pid $pid gone or timeout)" >> "$log"
