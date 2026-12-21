#!/bin/bash
# Resumable download of PLATON's opacities, install, then PLATON's test suite on the CPU.
R=$(cd "$(dirname "$0")" && pwd); O=$R/out; Z=$O/zip/data.zip; P=/home/bigbogo/Programs/platon
PY=/home/bigbogo/miniconda3/envs/exoplanets-jax/bin/python
MD5=8a209c5acecef4805d64d2714587df2f; SIZE=10971372872; URL=https://astro.uchicago.edu/~mz/data_$MD5.zip
log() { echo "$* $(date)" | tee -a $O/status.txt; }
mkdir -p $O/zip
if [ ! -d $P/platon/data ]; then
  log "curl start"
  for i in $(seq 1 60); do
    have=$(stat -c %s $Z 2>/dev/null || echo 0); [ "$have" -ge $SIZE ] && break
    curl -sS -f -L -C - --connect-timeout 30 --speed-limit 10000 --speed-time 60 -o $Z $URL 2>> $O/curl.log
    log "curl attempt $i exit $? bytes $(stat -c %s $Z 2>/dev/null)"
    sleep 10
  done
  [ "$(stat -c %s $Z)" = $SIZE ] || { log "download FAILED"; exit 1; }
  $PY -I $R/install_data.py $Z $P/platon $MD5 > $O/install.log 2>&1 || { log "install FAILED"; tail -5 $O/install.log; exit 1; }
  log "installed"; rm $Z
fi
df -h ~ >> $O/disk.txt; du -sh $P/platon/data >> $O/disk.txt
cd $P || exit 1
log "pytest start"
JAX_PLATFORMS=cpu MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
  $PY -m pytest tests -v -p no:cacheprovider --durations=15 -rs > $O/pytest_cpu.log 2>&1
rc=$?; log "pytest exit $rc"; cat $O/disk.txt; tail -50 $O/pytest_cpu.log; git status --short; exit $rc
